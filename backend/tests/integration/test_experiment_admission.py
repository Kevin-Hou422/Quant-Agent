"""实验准入仅作用于一份策略。合成档案与本地 SQLite 演练。"""

import hashlib
import json
import sqlite3
from copy import deepcopy
from types import SimpleNamespace

import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api import router
from app.config import settings
from app.core.execution import golive
from app.core.lifecycle.validation_design import register_design, design_hash
from app.core.portfolio_manager.executable_spec import build_spec, spec_hash
from app.db import experiment as ex
from app.db.alpha_store import AlphaResult, AlphaStore
from app.db.evidence_store import EvidenceStore
from app.db.strategy_store import StrategyStore, StrategyConfig, IllegalStrategyTransition
from app.db.trial_ledger import BoundaryStore, TrialLedger
from app.tasks import daily_trading_loop as daily
from tests.conftest import _make_dataset
from tools.research.propose_experiment import propose


def setup_report(monkeypatch, account=42, *, aum=10000):
    for k, value in dict(paper_dataset=ex.DATASET, price_source="moomoo", moomoo_trd_acc_id=account,
                         tr_experiment_mode=True, execution_mode="off", paper_aum=aum,
                         trading_allow_short=False, trading_broker="moomoo_us").items():
        monkeypatch.setattr(settings, k, value)
    design = register_design(now=pd.Timestamp("2020-01-01"))
    spec = build_spec({"1": ex.DSL}, {"1": 1.0}, "ic_weighted", aum, 0.01)
    h = spec_hash(spec)
    segment = dict(evaluated=True, passed=False, segments=[dict(days=10)] * 5, scored_days=50,
                   sharpe=1.0, deflated_sharpe=0.35, t_stat=1.5)
    boundary = dict(passed=True, evaluated=True, test_start="2026-12-14", dataset_key=ex.DATASET)
    gates = dict(frozen_spec=segment, procedure_oos=deepcopy(segment), research_boundary=boundary,
                 fundamentals_quality=dict(evaluated=True, passed=True),
                 fundamentals_policy=dict(evaluated=True, passed=True))
    v = dict(gates=gates, passed=False, sharpe=1.0, paper_grade="B", paper_entry=dict(allowed=True),
             executable_spec=spec, spec_hash=h, evaluated_spec_hash=h, validation_design=design,
             validation_design_hash=design_hash(design), n_trials=2, clock_version=spec["clock"])
    factor = dict(passed=False, dsl=ex.DSL, reasons=["DSR"], research_boundary="registered", diagnostic_only=False,
                  partition=dict(pinned_start="2026-12-14", degraded=False, n_test=0), held_out_test=None,
                  clock_version=spec["clock"], valid_folds=5, n_folds=5, min_oos_sharpe=-1, deflated_sharpe=0.3,
                  t_stat=0.4, n_trials_source="global", n_trials=2, fold_reports=[dict(scored_days=10)] * 5)
    return dict(scope="isolated_preview", candidate_id_in_copy="1", strategy=v,
                proposal_metrics=dict(turnover_ann=0.5, risk_report={}), factor_gate=factor,
                comparisons={}, input=dict(price_source="moomoo", clock_version=spec["clock"]))


def test_admission_boundaries(monkeypatch):
    candidate = SimpleNamespace(id=1, status="candidate", dsl=ex.DSL)
    boundary = SimpleNamespace(actor="reviewer", reason="registered", test_start="2026-12-14")
    def evaluate(report, ok=False):
        v = report["strategy"]
        v["experiment_scope"] = dict(factor_id="1", factor_gate=report["factor_gate"], input=report["input"])
        if ok:
            ex.validate(v, candidate, boundary)
        else:
            with pytest.raises(IllegalStrategyTransition):
                ex.validate(v, candidate, boundary)
    bad = setup_report(monkeypatch)
    v = bad["strategy"]
    v["executable_spec"] = build_spec({"1": ex.DSL}, {"1": 1.0}, "equal_weight", 10000, 0.01)
    v["spec_hash"] = v["evaluated_spec_hash"] = spec_hash(v["executable_spec"])
    evaluate(bad)
    evaluate(setup_report(monkeypatch, 0))
    r = setup_report(monkeypatch)
    evaluate(r, True)
    for path, value in [
        ("strategy.paper_grade", "C"), ("strategy.paper_entry.allowed", False),
        ("strategy.degraded", ["missing"]), ("strategy.gates.fundamentals_policy.passed", False),
        ("strategy.gates.extra", dict(evaluated=True, passed=False)),
        ("strategy.gates.procedure_oos.scored_days", 0), ("strategy.gates.procedure_oos.t_stat", float("nan")),
        ("strategy.gates.frozen_spec.evaluated", False), ("strategy.gates.frozen_spec.segments", []),
        ("strategy.evaluated_spec_hash", "other"), ("strategy.validation_design_hash", "other"),
        ("factor_gate.partition.n_test", 1), ("factor_gate.partition.degraded", True),
        ("factor_gate.partition.pinned_start", "2027-01-01"), ("factor_gate.diagnostic_only", True),
        ("factor_gate.n_trials", 3), ("factor_gate.valid_folds", 4), ("factor_gate.deflated_sharpe", float("nan")),
        ("factor_gate.fold_reports", []), ("factor_gate.dsl", "rank(volume)"), ("input.price_source", "other"),
    ]:
        bad = deepcopy(r)
        *keys, leaf = path.split(".")
        obj = bad
        for k in keys:
            obj = obj[k]
        obj[leaf] = value
        evaluate(bad)
    candidate.status = "retired"
    evaluate(r)
    candidate.status = "candidate"
    boundary.actor = " "
    evaluate(r)
    boundary.actor = "tester"
    monkeypatch.setattr(settings, "tr_experiment_mode", False)
    evaluate(r)
    monkeypatch.setattr(settings, "tr_experiment_mode", True)
    monkeypatch.setattr(settings, "paper_aum", 10001)
    evaluate(r)


def prepare(tmp_path, monkeypatch, *, aum=10000):
    db = tmp_path / "copy.db"
    url = "sqlite:///" + db.as_posix()
    monkeypatch.setattr(settings, "database_url", url)
    monkeypatch.setenv("DATABASE_URL", url)
    r = setup_report(monkeypatch, aum=aum)
    BoundaryStore().register(ex.DATASET, pd.Timestamp("2026-12-14"), "reviewer", "freeze")
    TrialLedger().add(1)
    ss = StrategyStore()
    a = AlphaStore()
    path = tmp_path / "preview.json"
    path.write_text(json.dumps(r), encoding="utf8")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    proof = dict(actor="tester", reason="test", spec_hash=r["strategy"]["spec_hash"])
    return ss, a, path, sha, proof


def test_proposal_rolls_back_old_schema_and_trial(tmp_path, monkeypatch):
    ss, a, path, sha, proof = prepare(tmp_path, monkeypatch)
    db = tmp_path / "copy.db"
    with sqlite3.connect(db) as conn:
        conn.execute("ALTER TABLE alpha_records DROP COLUMN ic_mean")
        conn.execute("CREATE TABLE paper_fills (id INTEGER PRIMARY KEY)")
    with pytest.raises(IllegalStrategyTransition):
        propose(path, "wrong", proof["spec_hash"])
    monkeypatch.setattr(settings, "tr_experiment_mode", False)
    with pytest.raises(IllegalStrategyTransition):
        propose(path, sha, proof["spec_hash"])
    with sqlite3.connect(db) as conn:
        assert "ic_mean" not in {c[1] for c in conn.execute("pragma table_info(alpha_records)")}
        assert len(conn.execute("pragma table_info(paper_fills)").fetchall()) == 1
    assert TrialLedger().total() == 1 and not ss.query()
    monkeypatch.setattr(settings, "tr_experiment_mode", True)
    assert propose(path, sha, proof["spec_hash"]) == 1
    with sqlite3.connect(db) as conn:
        assert len(conn.execute("pragma table_info(paper_fills)").fetchall()) == 3
    with pytest.raises(IllegalStrategyTransition):
        propose(path, sha, proof["spec_hash"])
    assert TrialLedger().total() == 2 and len(a.query()) == len(ss.query()) == 1


def test_new_scale_reuses_candidate_and_preserves_prior_spec(tmp_path, monkeypatch):
    ss, a, path, sha, proof = prepare(tmp_path, monkeypatch)
    first = propose(path, sha, proof["spec_hash"])
    original = ss.get(first).verdict
    r = setup_report(monkeypatch, aum=1_000_000)
    r["strategy"]["n_trials"] = r["factor_gate"]["n_trials"] = 3

    def submit(candidate):
        r["reuse_candidate"] = candidate
        path.write_text(json.dumps(r), encoding="utf8")
        return propose(path, hashlib.sha256(path.read_bytes()).hexdigest(), r["strategy"]["spec_hash"])

    for bad in (True, "1", 2):
        with pytest.raises(IllegalStrategyTransition):
            submit(bad)
    with sqlite3.connect(tmp_path / "copy.db") as conn:
        conn.execute("UPDATE alpha_records SET clock_version='c1'")
    with pytest.raises(IllegalStrategyTransition):
        submit(1)
    assert TrialLedger().total() == 2
    with sqlite3.connect(tmp_path / "copy.db") as conn:
        conn.execute("UPDATE alpha_records SET clock_version=?", (r["strategy"]["clock_version"],))
    second = submit(1)
    assert second != first and ss.get(first).verdict == original
    assert ss.get(second).status == "pending_admit" and ss.get(second).aum == 1_000_000
    assert len(a.query()) == 1 and TrialLedger().total() == 3


def test_experiment_lifecycle(tmp_path, monkeypatch):
    ss, a, path, sha, proof = prepare(tmp_path, monkeypatch)
    h = proof["spec_hash"]
    sid = propose(path, sha, h)
    app = FastAPI()
    app.include_router(router.router)
    app.dependency_overrides[router.get_strategy_store] = lambda: ss
    app.dependency_overrides[router.get_store] = lambda: a
    c = TestClient(app)
    def act(action, code=200, **overrides):
        res = c.post(f"/api/strategies/{sid}/{action}", json=proof | overrides)
        assert res.status_code == code, res.text
        return res.json()
    original = ss.get(sid).verdict
    assert c.get("/api/strategies/pending").json()[0]["status"] == "pending_admit"
    act("approve", 409)
    act("admit", 409, actor="human")
    act("admit", 409, spec_hash="other")
    act("admit", 409, reason="")
    act("admit", 409, activate=True)
    with pytest.raises(IllegalStrategyTransition):
        ss.update_status(sid, "proposed")
    assert not ss.get_decisions(sid)
    from sqlalchemy import event
    statements = []
    event.listen(ss._engine, "before_cursor_execute",
                 lambda conn, cursor, statement, *rest: statements.append(statement))
    assert act("admit")["status"] == "proposed"
    assert "BEGIN IMMEDIATE" in statements
    act("admit", 409)
    act("approve", 409, activate=True)
    act("approve", 409, spec_hash="bad")
    assert act("approve")["status"] == "approved"
    act("activate", 409)
    act("integration", 409, reason="")
    statements.clear()
    assert act("integration")["status"] == "integration"
    assert "BEGIN IMMEDIATE" in statements
    assert golive._active_strategy_problem(settings)[0]
    loop = daily.DailyTradingLoop(store=a)
    panel = _make_dataset(265, 12)
    assert loop._record_strategy_evidence(panel, None, "moomoo", None) == {}
    act("activate", 409, spec_hash="bad")
    assert act("activate")["status"] == "paper_running"
    assert not c.get("/api/strategies/pending").json()
    with monkeypatch.context() as m:
        m.setattr(loop.broker.store, "last_pnl_date", lambda _: panel["close"].index[-1].date())
        result = loop._run_portfolio(panel, data_source="moomoo")
        assert result["active_config"] == sid and not result["used_baseline"] and result["spec_hash"] == h
        assert loop._archived_at(f"strategy:{sid}", panel["close"].index[-1])
        m.setattr(a, "get_by_id", lambda _: SimpleNamespace(id=1, dsl=ex.DSL, status="retired"))
        result = loop._run_portfolio(panel, data_source="moomoo")
        assert result["reason"] == "no active factors" and not result["used_baseline"]
    act("verify", 409, reason="")
    act("verify", 409)
    with pytest.raises(IllegalStrategyTransition):
        ss.apply_transitions([(sid, "verified_active", "verify", "test", "tester", h)])
    ev = EvidenceStore()
    for i, day in enumerate(pd.bdate_range("2024-01-02", periods=70)):
        ev.record_strategy_ic(sid, h, day, 0.08 + 0.01 * (i % 3), day, day)
    act("verify", 409, reason=" ")
    assert act("verify")["verified"]
    assert ss.latest_running().verdict == original and not ss.get(sid).passed
    assert a.get_by_id(1).status == "candidate"
    assert [d.decision for d in ss.get_decisions(sid)] == list(ex.ACTIONS)
    with pytest.raises(IllegalStrategyTransition):
        ss.update_status(sid, "retired")
    with ss._Session() as session:
        rec = ss.get(sid)
        rec.passed = True
        with pytest.raises(IllegalStrategyTransition):
            ex.check_record(session, rec)
        rec = ss.get(sid)
        rec.aum += 1
        with pytest.raises(IllegalStrategyTransition):
            ex.check_record(session, rec)
        rec = ss.get(sid)
        rec.status = "approved"
        with pytest.raises(IllegalStrategyTransition):
            ex.check_record(session, rec)
    a.update_status(1, "retired")
    with pytest.raises(IllegalStrategyTransition):
        ss.latest_running()
    res = loop._run_portfolio(panel, data_source="moomoo")
    assert res["reason"] == "active_config_unreadable" and not res["used_baseline"]


def test_ordinary_strategy_cannot_borrow_admission(tmp_path, monkeypatch):
    ss, a, path, sha, proof = prepare(tmp_path, monkeypatch)
    cfg = StrategyConfig(["1"], {"1": 1.0}, 10000, name=ex.NAME)
    with pytest.raises(IllegalStrategyTransition):
        ss.save(cfg)
    cfg.name = "normal"
    cfg.status = "pending_admit"
    with pytest.raises(IllegalStrategyTransition):
        ss.save(cfg)
    cfg.status = "proposed"
    sid = ss.save(cfg)
    ss.apply_transitions([(sid, "approved", "approve", "", "reviewer")])
    ss.update_status(sid, "integration")
    assert not golive._active_strategy_problem(settings)[0]
    a.save(AlphaResult(dsl=ex.DSL))
    assert "不在可交易状态" in golive._active_strategy_problem(settings)[1]
    assert not ex.experimental(ss.get(sid))
    from app.db.strategy_store import StrategyConfigRecord
    with ss._Session.begin() as session:
        session.get(StrategyConfigRecord, sid).status = "pending_admit"
    with pytest.raises(IllegalStrategyTransition):
        ss.update_status(sid, "proposed")
    with ss._Session.begin() as session:
        session.get(StrategyConfigRecord, sid).status = "integration"
    assert ex.experimental(SimpleNamespace(name=ex.NAME))
    assert ex.experimental(SimpleNamespace(verdict='{"experiment_scope":{}}'))
    result = daily.DailyTradingLoop(store=a)._run_portfolio(_make_dataset(), data_source="moomoo")
    assert result["reason"] == "no active factors" and not result["used_baseline"]


def test_reject_or_abandon(tmp_path, monkeypatch):
    ss, _, path, sha, proof = prepare(tmp_path, monkeypatch)
    sid = propose(path, sha, proof["spec_hash"])
    router.strategy_reject(sid, router.StrategyDecisionRequest(reason="withdraw"), sstore=ss)
    assert ss.get(sid).status == "rejected"
    assert [d.decision for d in ss.get_decisions(sid)] == ["reject"]
    assert ss.latest_running() is None
    with pytest.raises(IllegalStrategyTransition):
        ss.apply_transitions([(sid, "proposed", "admit", "test", "tester", proof["spec_hash"])])


def test_equal_timestamps_keep_queue_and_ledger_order(tmp_path):
    from datetime import datetime
    from app.db.strategy_store import StrategyConfigRecord, StrategyDecision
    ss = StrategyStore("sqlite:///" + (tmp_path / "queue.db").as_posix())
    ids = [ss.save(StrategyConfig(["1"], {"1": 1.0}, 10000)) for _ in range(3)]
    ss.apply_transitions([(ids[0], "approved", "approve", "test", "tester"),
                          (ids[0], "integration", "start_integration", "test", "tester")])
    with ss._Session.begin() as s:
        s.query(StrategyConfigRecord).update({"created_at": datetime(2026, 1, 1)})
        s.query(StrategyDecision).update({"decided_at": datetime(2026, 1, 1)})
    assert [r.id for r in ss.query(limit=2)] == ids[::-1][:2]
    assert [r.decision for r in ss.get_decisions(ids[0])] == ["approve", "start_integration"]
