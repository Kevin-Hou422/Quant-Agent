"""资金规模配对账本。合成行情、审批快照与独立 SQLite。"""
from contextlib import closing
from copy import deepcopy
import json
import sqlite3

import numpy as np
import pandas as pd
import pytest

from app.config import settings
from app.core.data_engine import market_calendar as cal
from app.core.data_engine.dataset_registry import registry_spec
from app.core.data_engine.pit_store import PITStore
from app.core.execution import broker_gateway
from app.core.portfolio_manager.strategy_contract import StrategyContract
from tests.integration.test_experiment_admission import prepare, setup_report
from tools.research import aum_ledger as ledger, aum_replay as runner
from tools.research.propose_experiment import propose


@pytest.fixture
def sample(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("资金规模试验访问了交易网关")

    monkeypatch.setattr(broker_gateway, "make_gateway_from_settings", forbidden)
    monkeypatch.setattr(broker_gateway, "_import_sdk", forbidden)
    spec = setup_report(monkeypatch)["strategy"]["executable_spec"]
    source = StrategyContract(spec)
    days = cal.trading_days("2024-01-02", "2025-03-21")[-256:]
    names = sorted(registry_spec(runner.DATASET).universe)
    rng = np.random.default_rng(931)
    close = pd.DataFrame(110 * np.exp(rng.normal(0, .01, (len(days), len(names))).cumsum(0)),
                         index=days, columns=names)
    high = close * (1 + rng.uniform(.0005, .009, close.shape))
    low = close * (1 - rng.uniform(.0005, .009, close.shape))
    data = dict(close=close, open=close.copy(), high=high, low=low,
                volume=close * 10000, sector=close * 0 + (np.arange(len(names)) % 10))
    return source, data, [str(d.date()) for d in days[-4:]]


def advance(dest, sample, i, **options):
    contract, data, days = sample
    panel = {k: v.iloc[i:i+253].copy() for k, v in data.items()}
    args = dict(start=days[0], version="test", halt_on_drawdown=False, create=i == 0)
    return ledger.advance(dest, contract, panel, **(args | options))


def rows(dest):
    with closing(sqlite3.connect(dest / ledger.FILENAME)) as db:
        return db.execute("SELECT day, body, stamp FROM ledger ORDER BY day").fetchall()


def test_approved_replay_keeps_production_and_experiment_separate(tmp_path, sample, monkeypatch):
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    ss, alpha, path, sha, proof = prepare(snapshot, monkeypatch)
    sid = propose(path, sha, proof["spec_hash"])
    db = snapshot / "copy.db"
    pending = snapshot / "pending.db"
    with closing(sqlite3.connect(db)) as old, closing(sqlite3.connect(pending)) as new:
        old.backup(new)
    with pytest.raises(ValueError, match="已批准"):
        runner.approved(pending, sid)
    for status, action in [("proposed", "admit"), ("approved", "approve")]:
        ss.apply_transitions([(sid, status, action, "check", "tester", proof["spec_hash"])])
    ss._engine.dispose()
    alpha._engine.dispose()
    # 用 SQLite 备份形成与恢复演练相同的单文件快照。
    src = snapshot / "recovered.db"
    with closing(sqlite3.connect(db)) as old, closing(sqlite3.connect(src)) as new:
        # 审批夹具的连接池可延至垃圾回收时才关闭。先完成 WAL 检查点，再对比文件字节。
        assert old.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] == 0
        old.backup(new)
    _, data, days = sample
    pit = tmp_path / "prices"
    store = PITStore(pit)
    store.append(data, days[-1], name=runner.DATASET)
    store.write_meta({"price_source": "moomoo"}, name=runner.DATASET)
    dest = tmp_path / "pair"
    args = dict(snapshot=src, pit=pit, strategy_id=sid, folder=dest, start=days[0], end=days[1])
    files = {p: p.read_bytes() for p in [src, db, *pit.rglob("*.parquet")]}
    config = settings.model_dump()
    with pytest.raises(ValueError, match="Test"):
        runner.replay(**(args | {"end": "2026-12-14"}))
    with pytest.raises(ValueError, match="独立"):
        runner.replay(**(args | {"folder": snapshot / "pair"}))
    report = runner.replay(**args)
    assert report["parent_spec"] == proof["spec_hash"] and report["scope"] == "replay"
    assert report["books"]["million"]["value"] > 900000
    assert runner.replay(**args, resume=days[1]) == report
    assert len(rows(dest)) == 2
    assert settings.model_dump() == config
    for p, raw in files.items():
        assert p.read_bytes() == raw, p.name


def test_next_session_fill_gap_cash_and_sizing(tmp_path, sample):
    source, data, days = sample
    original = deepcopy(source.spec)
    dest = tmp_path / "pair"
    first = advance(dest, sample, 0)
    # T+1：整组向下跳空，模拟开盘价更低。核对 T 日冻结股数及实际支付的现金。
    for field in ("open", "close", "high", "low"):
        data[field].iloc[-3] = data["close"].iloc[-4] * .90
    second = advance(dest, sample, 1)
    assert source.spec == original
    for name, capital in ledger.CAPITAL.items():
        base = first["books"][name]
        assert base["state"]["cash"] == capital and not base["state"]["fills"]
        orders = base["plan"]["orders"]
        assert orders and base["plan"]["session"] == days[1]
        assert sum(o["qty"] * o["limit"] for o in orders.values()) <= capital + 1e-6
        state = second["books"][name]["state"]
        assert state["shares"] == {k: x["qty"] for k, x in orders.items()}
        spent = sum(x["qty"] * data["open"].iloc[-3][k] for k, x in orders.items())
        assert state["cash"] == pytest.approx(capital - spent - state["fees"], abs=1e-6)
        assert state["value"] == pytest.approx(capital - state["fees"], abs=1e-6)
    assert first["books"]["million"]["plan"]["orders"] != first["books"]["control"]["plan"]["orders"]


def test_unreached_limits_and_no_lookahead(tmp_path, sample):
    dest = tmp_path / "pair"
    a = advance(dest, sample, 0)
    for field in ("open", "close", "high", "low"):
        sample[1][field].iloc[-3] = sample[1]["close"].iloc[-4] * 1.08
    assert advance(tmp_path / "other", sample, 0) == a
    b = advance(dest, sample, 1)
    for name, capital in ledger.CAPITAL.items():
        state = b["books"][name]["state"]
        assert state["cash"] == capital and not state["shares"]
        assert state["fills"] and all(x["reason"] == "limit_not_reached" and x["price"] is None
                                      for x in state["fills"])


def test_restart_and_interrupted_pair(tmp_path, sample, monkeypatch):
    dest = tmp_path / "pair"
    first = advance(dest, sample, 0)
    before = rows(dest)
    assert advance(dest, sample, 0, create=False) == first
    with pytest.raises(ValueError, match="连续"):
        advance(dest, sample, 2)
    with pytest.raises(ValueError, match="协议"):
        advance(dest, sample, 1, version="changed")
    original = ledger._book

    def stop(contract, *args):
        if contract.aum == 1_000_000:
            raise RuntimeError("第二组中断")
        return original(contract, *args)

    with monkeypatch.context() as m:
        m.setattr(ledger, "_book", stop)
        with pytest.raises(RuntimeError, match="中断"):
            advance(dest, sample, 1)
    assert rows(dest) == before
    advance(dest, sample, 1)
    other = tmp_path / "reference"
    for i in (0, 1):
        advance(other, sample, i)
    assert rows(dest) == rows(other)


def test_input_revision_and_tamper(tmp_path, sample):
    dest = tmp_path / "pair"
    advance(dest, sample, 0)
    sample[1]["volume"].iloc[-4, 0] *= 1.1
    with pytest.raises(ValueError, match="同日"):
        advance(dest, sample, 0, create=False)
    with pytest.raises(ValueError, match="修订"):
        advance(dest, sample, 1)
    with closing(sqlite3.connect(dest / ledger.FILENAME)) as db:
        payload = json.loads(rows(dest)[0][1])
        payload["books"]["million"]["state"]["cash"] += 1
        db.execute("UPDATE ledger SET body=?", (json.dumps(payload),))
        db.commit()
    with pytest.raises(ValueError, match="摘要"):
        advance(dest, sample, 1)


def test_missing_file_and_unrelated_database(tmp_path, sample):
    with pytest.raises(ValueError, match="独立"):
        advance(tmp_path, sample, 1)
    f = tmp_path / ledger.FILENAME
    with closing(sqlite3.connect(f)) as db:
        db.execute("CREATE TABLE exec_orders(id INTEGER)")
    before = f.read_bytes()
    with pytest.raises(FileExistsError):
        advance(tmp_path, sample, 0)
    with pytest.raises(sqlite3.OperationalError, match="protocol"):
        advance(tmp_path, sample, 1)
    assert f.read_bytes() == before


def test_invalid_prices_and_missing_sector_block_the_pair(sample):
    source, panel, days = sample
    names = list(panel["close"].columns)
    day = days[0]
    sector = panel["sector"].iloc[-4, 0]
    panel["sector"].iloc[-4, 0] = np.nan
    with pytest.raises(ValueError, match="行业"):
        runner.checked_panel(panel, names, day, source)
    panel["sector"].iloc[-4, 0] = sector
    panel["high"].iloc[-4, 0] = panel["low"].iloc[-4, 0] * .99
    with pytest.raises(ValueError, match="OHLC"):
        runner.checked_panel(panel, names, day, source)


def test_first_day_recovery_and_dropped_tail(tmp_path, sample, monkeypatch):
    dest = tmp_path / "pair"
    with monkeypatch.context() as m:
        m.setattr(StrategyContract, "signals", lambda *args: {})
        with pytest.raises(ValueError, match="单因子"):
            advance(dest, sample, 0)
    assert rows(dest) == []
    advance(dest, sample, 0, create=False)
    with closing(sqlite3.connect(dest / ledger.FILENAME)) as db:
        db.execute("DELETE FROM ledger")
        db.commit()
    with pytest.raises(ValueError, match="末日"):
        advance(dest, sample, 1)


def test_recomputed_order_mismatch_and_mismatched_parent(tmp_path, sample):
    dest = tmp_path / "pair"
    first = advance(dest, sample, 0)
    old = first["books"]["million"]
    tk = next(iter(old["plan"]["orders"]))
    old["plan"]["orders"][tk]["qty"] += 1
    contract = StrategyContract(dict(sample[0].spec, aum=1_000_000.))
    with pytest.raises(ValueError, match="冻结股数"):
        ledger._settle(old, {k: v.iloc[:254] for k, v in sample[1].items()}, contract)
    sample[0].spec["no_trade_band"] += .001
    with pytest.raises(ValueError, match="源策略指纹"):
        advance(dest, sample, 1)
    assert len(rows(dest)) == 1


def test_commit_failure_rolls_back_fills_and_protocol_together(tmp_path, sample):
    dest = tmp_path / "pair"
    advance(dest, sample, 0)
    before = rows(dest)
    with closing(sqlite3.connect(dest / ledger.FILENAME)) as db:
        db.execute("""CREATE TRIGGER fail_tip BEFORE UPDATE ON protocol
                      BEGIN SELECT RAISE(ABORT, 'interrupted'); END""")
        with pytest.raises(sqlite3.IntegrityError, match="interrupted"):
            advance(dest, sample, 1)
        assert rows(dest) == before
        db.execute("DROP TRIGGER fail_tip")
    advance(dest, sample, 1)
    assert len(rows(dest)) == 2


def test_independent_drawdown_and_frozen_costs(tmp_path, sample, monkeypatch):
    original = ledger.grounded_cost_params
    a = advance(tmp_path / "a", sample, 0, halt_on_drawdown=True)
    b = advance(tmp_path / "b", sample, 0, halt_on_drawdown=True)
    assert a == b

    def new_estimate(*args, **kwargs):
        params = original(*args, **kwargs)
        params.fixed_bps += 3
        return params

    day = advance(tmp_path / "a", sample, 1, halt_on_drawdown=True)
    monkeypatch.setattr(ledger, "grounded_cost_params", new_estimate)
    other = advance(tmp_path / "b", sample, 1, halt_on_drawdown=True)
    for name in ledger.CAPITAL:
        assert day["books"][name]["state"] == other["books"][name]["state"]
        assert day["books"][name]["plan"]["cost"] != other["books"][name]["plan"]["cost"]
    # 仅对内部百万组施加高水位压力，下一次决策清零。
    contract, data, _ = sample
    panel = {k: v.iloc[2:255] for k, v in data.items()}
    million = StrategyContract(dict(contract.spec, aum=1_000_000.))
    previous = deepcopy(other["books"]["million"])
    previous["state"]["peak"] = 2_000_000.
    signals = contract.signals(panel)
    stressed = ledger._book(million, previous, panel, signals, True)
    assert stressed["plan"]["halt"] and not any(stressed["plan"]["target"].values())
    assert not other["books"]["control"]["plan"]["halt"]
