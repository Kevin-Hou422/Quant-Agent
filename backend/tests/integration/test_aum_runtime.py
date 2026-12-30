"""独立资金账本只在合成的正式决策、模拟时钟和临时库上运行。"""
from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace
import zlib

from fastapi import HTTPException
import pytest

from app.api.router import aum_pair_summary
from app.config import settings
from app.core.data_engine import input_identity, market_calendar as cal
from app.core.data_engine.pit_store import PITStore
from app.db.forward_record import ForwardRecordStore
from app.tasks import aum_pair, backup, scheduler, shadow
from app.tasks.snapshot_manifest import read_manifest
from tests.integration.test_aum_ledger import sample
from tests.integration.test_experiment_admission import prepare
from tools.ops.recovery_drill import run_snapshot_drill
from tools.research import aum_runtime as runtime, shadow_cohort
from tools.research.aum_ledger import FILENAME
from tools.research.propose_experiment import propose

job = aum_pair.aum_pair_job


def utc(day, hour=21, minute=39):
    return datetime(2026, 12, day, hour, minute, tzinfo=timezone.utc)


@pytest.fixture
def env(tmp_path, monkeypatch, sample, request):
    root = tmp_path / "live"
    root.mkdir()
    ss, alpha, path, sha, proof = prepare(root, monkeypatch, aum=getattr(request, "param", 1_000_000))
    sid = propose(path, sha, proof["spec_hash"])
    h = proof["spec_hash"]
    db, sch, pit = root / "copy.db", root / "schedule.db", root / "pit"
    for k, v in dict(aum_pair_start_session="2026-12-15", aum_pair_strategy_id=sid, shadow_start_session="",
                     enable_backup=True, enable_paper_trading=True, scheduler_timezone="UTC",
                     backup_dir=str(tmp_path / "backup"), pit_store_dir=str(pit),
                     scheduler_db_url="sqlite:///" + sch.as_posix()).items():
        monkeypatch.setattr(settings, k, v)
    with closing(sqlite3.connect(sch)) as conn:
        conn.execute("CREATE TABLE fixture(id integer)")
    for status, action in [("proposed", "admit"), ("approved", "approve"),
                           ("integration", "start_integration"), ("paper_running", "start_paper_running")]:
        ss.apply_transitions([(sid, status, action, "test", "tester", h)])
    ss._engine.dispose()
    alpha._engine.dispose()
    monkeypatch.setattr(input_identity, "code_version", lambda: "123456789abc")

    class Clock(datetime):
        at = utc(15)

        @classmethod
        def now(cls, tz=None):
            return cls.at

    events = []
    for module in [runtime, aum_pair, shadow, shadow_cohort]:
        monkeypatch.setattr(module, "datetime", Clock)
    monkeypatch.setattr(aum_pair, "emit_safely", events.append)
    monkeypatch.setattr(shadow, "emit_safely", events.append)
    monkeypatch.setattr(shadow, "_verified", None)
    forward = ForwardRecordStore(db_url=settings.database_url)
    bars = sample[1]
    for frame in bars.values():
        frame.index = cal.trading_days("2025-01-02", "2026-12-18")[-256:]
    forward.start(sid, h, "tester", "test", started_at=utc(14), benchmark_universe=list(bars["close"]))
    store = PITStore(pit)
    store.write_meta({"price_source": "moomoo"}, name=runtime.DATASET)

    def ingest(day=15, *, formal=True, vintage=None):
        Clock.at = utc(day)
        asof = vintage or utc(day, 21, 10)
        data = {k: v.iloc[:day-15+253].copy() for k, v in bars.items()}
        store.append(data, asof, name=runtime.DATASET)
        panel = store.load_pit(name=runtime.DATASET, as_of=asof)
        info = input_identity.identify(panel, price_source="moomoo", vintage=asof.isoformat()).to_dict()
        forward.record_day(dict(strategy_id=sid, decision_date=info["last_day"], spec_hash=h,
                                code_version=info["code_version"], data_identity=dict(info, source_verified=True),
                                targets_generated_at=utc(day, 21, 15).isoformat(),
                                formal=formal, formal_reason="test", target_weights={"AAPL": .01}))

    yield SimpleNamespace(db=db, root=root, file=root / FILENAME, store=store, bars=bars,
                          clock=Clock, events=events, ingest=ingest)
    forward._engine.dispose()


def test_job_lifecycle_and_notifications(env, monkeypatch):
    env.clock.at = utc(14)
    assert job() == "pending"
    env.clock.at = utc(15, 21, 29)
    assert job() == "pending"
    env.clock.at = utc(15, 21, 30)
    assert job() == "waiting_data" and not env.events
    env.clock.at = utc(15, 22, 45)
    assert job() == "failed" and env.events[-1].kind == "aum_pair_gap"
    assert aum_pair_summary()["status"] == "gap"
    assert not env.file.exists()
    env.ingest()
    assert job() == "completed"
    assert scheduler.create_scheduler(settings.scheduler_db_url).get_job("aum_pair").max_instances == 1
    settings.aum_pair_start_session = ""
    assert job() == "disabled" and aum_pair_summary()["status"] == "paused"
    assert scheduler.create_scheduler(settings.scheduler_db_url).get_job("aum_pair") is None


@pytest.mark.parametrize("env", [10_000, 1_000_000], indirect=True)
def test_paired_registration_vintage_and_restart(env, monkeypatch):
    assert aum_pair_summary()["status"] == "pending"
    env.ingest()
    # 正式决策后、调度归档前修订，取正式决策的时点。
    newer = {k: v.iloc[[252]].copy() for k, v in env.bars.items()}
    newer["volume"] *= 10
    env.store.append(newer, utc(15, 21, 20), name=runtime.DATASET)
    assert job() == "completed"
    first = aum_pair_summary()
    assert first["days"] == 0 and first["books"]["control"]["net"] is None
    assert job() == "verified" and aum_pair_summary() == first
    env.ingest(16)
    assert job() == "completed"
    report = aum_pair_summary()
    assert report["parent_aum"] == settings.paper_aum
    assert report["status"] == "current" and report["days"] == 1
    assert report["trial"] == first["trial"] and report["tip"] != first["tip"]
    assert len(report["curve"]) == 2 and set(report["books"]) == {"control", "million"}
    for key, amount in [("control", 10000), ("million", 1000000)]:
        book = report["books"][key]
        assert book["initial"] == amount and book["orders"] == first["books"][key]["pending"]
        assert book["net"] == pytest.approx(book["value"] / amount - 1)
        assert book["fees"] > 0 and book["turnover"] > 0
    with closing(sqlite3.connect(env.file)) as db:
        blobs = [json.loads(zlib.decompress(b)) for b, in db.execute("SELECT payload FROM vintages ORDER BY day")]
        assert [len(x["volume"]["data"]) for x in blobs] == [253, 1]
        assert blobs[0]["volume"]["data"][-1][0] == env.bars["volume"].iloc[252, 0]
    with closing(sqlite3.connect(env.db)) as db:
        assert db.execute("SELECT run_id,n FROM trial_runs WHERE source='aum_pair'").fetchall() == [(first["trial"], 1)]
        assert db.execute("SELECT status,aum FROM strategy_configs WHERE id=?", (settings.aum_pair_strategy_id,)).fetchone() == ("paper_running", settings.paper_aum)
        assert db.execute("SELECT COUNT(*) FROM forward_days").fetchone() == (2,)
    assert not env.events


def test_preflight_checks_the_scheduled_parent(env, monkeypatch):
    from app.core.execution.golive import _active_strategy_problem
    assert _active_strategy_problem(settings)[0]
    monkeypatch.setattr(settings, "aum_pair_strategy_id", settings.aum_pair_strategy_id + 1)
    ok, detail = _active_strategy_problem(settings)
    assert not ok and "父策略" in detail


def test_parent_scale_drift_preserves_archive(env, monkeypatch):
    env.ingest()
    assert job() == "completed"
    before = env.file.read_bytes()
    for amount in (10_000, 50_000):
        monkeypatch.setattr(settings, "paper_aum", amount)
        with pytest.raises(HTTPException):
            aum_pair_summary()
        assert job() == "failed" and env.file.read_bytes() == before
    settings.aum_pair_start_session = ""
    assert aum_pair_summary()["parent_aum"] == 1_000_000


def test_joint_recovery_and_broken_receipt(env, tmp_path):
    settings.shadow_start_session = settings.aum_pair_start_session
    for day in (15, 16, 17):
        env.ingest(day)
        assert shadow.shadow_experiment_job() == "completed"
        assert job() == "completed"
    cfg = aum_pair_summary()
    settings.aum_pair_start_session = ""
    settings.shadow_start_session = ""
    snap = backup.run_daily_backup()
    assert snap.ok, snap.errors
    path = Path(snap.snapshot_dir)
    manifest = read_manifest(path)
    assert manifest["quiet_window"]["before"]["aum_pair"]["sha256"]
    assert set(manifest["items"]) == {"copy.db", "schedule.db", "shadow.sqlite", FILENAME, "pit_store.zip"}
    assert backup.backup_health()[0]
    restored = tmp_path/"recovered"
    drill = run_snapshot_drill(path, restored)
    assert drill["ok"] and drill["aum_pair"]["tip"] == cfg["tip"]
    assert drill["shadow"]["paired"] == 1 and drill["aum_pair"]["settled"] == 2
    assert runtime.reg.summary(restored/"copy.db", restored/FILENAME)["books"] == cfg["books"]
    with closing(sqlite3.connect(path/FILENAME)) as db, db:
        db.execute("DELETE FROM vintages WHERE day='2026-12-15'")
    assert not run_snapshot_drill(path, tmp_path/"tampered")["ok"]
    assert backup.backup_health()[::2] == (False, True)
    (path/FILENAME).unlink()
    assert not run_snapshot_drill(path, tmp_path/"incomplete")["ok"]


def test_no_new_bar_uses_only_versions_visible_at_decision(env):
    env.ingest()
    with closing(sqlite3.connect(env.db)) as db, db:
        row = json.loads(db.execute("SELECT payload FROM forward_days").fetchone()[0])
        row["data_identity"]["vintage"] = ""
        db.execute("UPDATE forward_days SET payload=?", (json.dumps(row),))
    future = {k: v.iloc[[252]].copy() for k, v in env.bars.items()}
    future["volume"] *= 3
    env.store.append(future, utc(15, 21, 20), name=runtime.DATASET)
    assert job() == "completed" and job() == "verified"
    assert datetime.fromisoformat(aum_pair_summary()["as_of"]) == utc(15, 21, 10)


def test_deletion_and_wrong_ledger_never_restart(env):
    env.ingest()
    assert job() == "completed"
    with closing(sqlite3.connect(env.db)) as db, db:
        db.execute("UPDATE trial_runs SET n=2 WHERE source='aum_pair'")
    assert job() == "failed"
    with pytest.raises(HTTPException) as err:
        aum_pair_summary()
    assert err.value.status_code == 409
    env.file.unlink()
    assert job() == "failed" and not env.file.exists()
    settings.aum_pair_start_session = ""
    assert not backup.run_daily_backup().ok
    with pytest.raises(HTTPException):
        aum_pair_summary()


def test_protocol_change_bad_vintage_and_crossing_open(env, monkeypatch):
    env.ingest()
    with monkeypatch.context() as m:
        m.setattr(input_identity, "code_version", lambda: "123456789abc+dirty")
        assert job() == "failed" and env.events[-1].kind == "aum_pair_failed"
    assert not env.file.exists()
    assert job() == "completed"
    before = aum_pair_summary()
    env.ingest(16)
    with monkeypatch.context() as m:
        m.setattr(settings, "risk_halt_on_drawdown", not settings.risk_halt_on_drawdown)
        assert job() == "failed"
    original = runtime.Observation.before_commit

    def late(obs):
        env.clock.at = utc(17, 14, 30)
        original(obs)

    with monkeypatch.context() as m:
        m.setattr(runtime.Observation, "before_commit", late)
        assert job() == "failed"
    assert aum_pair_summary()["tip"] == before["tip"]
    assert job() == "failed" and env.events[-1].kind == "aum_pair_gap"
    env.ingest(17)
    assert job() == "failed" and aum_pair_summary()["days"] == 0


def test_historical_correction_and_formal_only(env):
    env.ingest(formal=False)
    assert job() == "waiting_data" and not env.file.exists()
    with closing(sqlite3.connect(env.db)) as db, db:
        db.execute("DELETE FROM forward_days")
    env.ingest()
    assert job() == "completed"
    env.bars["volume"].iloc[252, 0] *= 2
    env.ingest(16)
    assert job() == "failed" and "修订" in env.events[-1].detail
    assert aum_pair_summary()["days"] == 0


def test_interrupted_registration_reuses_trial(env, monkeypatch):
    env.ingest()

    def interrupted(*args, **kwargs):
        raise RuntimeError("模拟中断")

    with monkeypatch.context() as m:
        m.setattr(runtime.Observation, "freeze", interrupted)
        assert job() == "failed"
    assert job() == "completed"
    with closing(sqlite3.connect(env.db)) as db:
        assert db.execute("SELECT COUNT(*) FROM trial_runs WHERE source='aum_pair'").fetchone() == (1,)


def test_persisted_job_replaced_and_retired(env, monkeypatch):
    from apscheduler.schedulers.background import BackgroundScheduler
    from app.core import host_power
    from unittest.mock import MagicMock
    monkeypatch.setattr(BackgroundScheduler, "resume", lambda self: None)
    monkeypatch.setattr(host_power, "KeepAwake", MagicMock())
    monkeypatch.setattr(host_power, "SuspendWatch", MagicMock())
    monkeypatch.setattr(scheduler, "_scheduler", None)
    monkeypatch.setattr(scheduler, "_host_guards", [])
    for start in ["2026-12-15", "2026-12-15", ""]:
        settings.aum_pair_start_session = start
        try:
            s = scheduler.start_scheduler(settings.scheduler_db_url)
            observed = [(j.id, j.coalesce) for j in s.get_jobs() if j.id == "aum_pair"]
            assert observed == ([("aum_pair", True)] if start else [])
        finally:
            scheduler.shutdown_scheduler()
    assert aum_pair_summary() == {"status": "disabled"}


def test_pair_only_snapshot_and_alert_on_wrong_source(env, tmp_path):
    env.ingest()
    env.store.write_meta({"price_source": "other"}, name=runtime.DATASET)
    assert job() == "failed" and not env.file.exists()
    env.store.write_meta({"price_source": "moomoo"}, name=runtime.DATASET)
    assert job() == "completed"
    snap = backup.run_daily_backup()
    assert snap.ok and backup.backup_health()[0]
    assert run_snapshot_drill(Path(snap.snapshot_dir), tmp_path/"pair_only")["ok"]
    with closing(sqlite3.connect(env.file)) as db, db:
        db.execute("UPDATE vintages SET payload=x'ff'")
    assert job() == "failed"
    assert not backup.run_daily_backup().ok
