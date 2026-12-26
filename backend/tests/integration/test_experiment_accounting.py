from datetime import datetime, timezone
import sqlite3

import numpy as np
import pandas as pd
import pytest

from tools.research.audit_momentum import replay_cash
from tools.research import shadow_cohort as sc


def test_cash_reconciling_open_trade_fee_and_overnight():
    px = pd.DataFrame({"X": [10., 12., 13.]}, index=pd.date_range("2025-01-01", periods=3))
    fills = pd.DataFrame([(px.index[1], "X", "BUY", 2., 11., 1.), (px.index[2], "X", "SELL", 1, 14., 1.)],
                         columns=["date","ticker","direction","shares","price","cost_usd"])
    nav = pd.Series([1., 1.01, 1.03], index=px.index)
    assert replay_cash(px, fills, nav, 100)["final_usd"] == 103.
    with pytest.raises(ValueError):
        replay_cash(px, fills, nav + .01, 100)
    with pytest.raises(ValueError):
        replay_cash(px, fills, nav, float("nan"))
    with pytest.raises(ValueError, match="日终现金"):
        replay_cash(px, fills, nav, 20)
    fills.loc[0, "shares"] = 2.1
    with pytest.raises(ValueError):
        replay_cash(px, fills, nav, 100)


NOW = datetime(2025, 3, 7, 22, tzinfo=timezone.utc)
END = datetime(2025, 3, 11, 21, tzinfo=timezone.utc)


def market():
    idx = sc.cal.trading_days("2023-12-01", "2025-03-11")
    rng = np.random.default_rng(54)
    return {k: pd.DataFrame(np.exp(rng.normal(0, .02, (len(idx), 30)).cumsum(axis=0)),
                            index=idx, columns=[f"Q{i}" for i in range(30)]) for k in ("close","open","volume")}


def test_shadow_prefix_permutation_label_and_clock(monkeypatch):
    from app.core.data_engine import input_identity
    monkeypatch.setattr(input_identity, 'code_version', lambda:"unit")
    p = market()
    names = list(p["close"])
    f = sc.freeze(p, names, NOW)
    assert (f["decision"], f["entry"], f["exit"]) == ("2025-03-07", "2025-03-10", "2025-03-11")
    pure = {k:v.loc[:"2025-03-07", names[::-1]] for k,v in p.items()}
    assert sc.freeze(pure, names, NOW) == f
    assert f["ranks"]["low_volume_20"] == (-pure["volume"].tail(20).mean()).rank(pct=True).to_dict()
    with pytest.raises(ValueError):
        sc.freeze(p, names, datetime(2025,3,10,13,30,tzinfo=timezone.utc))
    with pytest.raises(ValueError):
        sc.settle(p, f, NOW)
    with pytest.raises(ValueError, match="标签归档"):
        sc.settle(p, f, datetime(2025, 3, 12, 13, 30, tzinfo=timezone.utc))
    outcome = sc.settle(p, f, END)
    assert set(outcome["arms"]) == set(sc.ARMS)
    ret = p["open"].iloc[-1] / p["open"].iloc[-2] - 1
    np.testing.assert_allclose(pd.Series(outcome["returns"]).reindex(names), ret)
    expected = ret.rank().corr(pd.Series(f["ranks"]["momentum_252"]))
    assert outcome["arms"]["momentum_252"]["rank_ic"] == pytest.approx(expected)
    p["open"].iloc[-1, 1] = np.nan
    with pytest.raises(ValueError):
        sc.settle(p, f, END)


def test_zero_volume_blocks_whole_cohort():
    p = market()
    p["volume"].loc["2025-03-07","Q0"] = 0.
    with pytest.raises(ValueError):
        sc.freeze(p, list(p["close"]), NOW)


def test_archive_is_insert_only():
    db = sqlite3.connect(":memory:")
    try:
        db.execute("CREATE TABLE records(kind TEXT,day TEXT,body TEXT,sha TEXT,PRIMARY KEY(kind,day))")
        sc.save(db, "prediction", "2025-03-07", {"a":1})
        with pytest.raises(sqlite3.IntegrityError):
            sc.save(db, "prediction", "2025-03-07", {"a":2})
        assert db.execute("SELECT sha FROM records").fetchone()[0] == sc.digest({"a":1})
    finally:
        db.close()


def test_daily_pit_freeze_retry_and_settlement(tmp_path, monkeypatch):
    from tools.research.shadow_report import report
    from app.core.data_engine import input_identity
    from app.core.data_engine.dataset_registry import registry_spec
    from contextlib import closing
    import json

    monkeypatch.setattr(input_identity, 'code_version', lambda: "a12345678")
    tickers = list(registry_spec(sc.DATASET).universe)
    days = sc.cal.trading_days("2023-12-01", "2025-03-11")
    rng = np.random.default_rng(92)
    data = {k: pd.DataFrame(rng.uniform(95,105,(len(days),len(tickers))),index=days,columns=tickers)
            for k in ("close","open","volume")}
    data["high"] = np.maximum(data["open"], data["close"]) + 1
    data["low"] = np.minimum(data["open"], data["close"]) - 1
    bad = {**data, "high": data["high"].copy()}
    bad["high"].loc["2025-03-06", tickers[0]] = 1
    with pytest.raises(ValueError, match="OHLC"):
        sc.checked_window(bad, tickers, NOW)
    pit = tmp_path / "input"
    out = tmp_path / "out"
    def run(source, folder):
        folder.mkdir(exist_ok=True)
        main = folder / "ledger.db"
        main.touch(exist_ok=True)
        return sc.run(source, folder, main=main, start="2025-03-07")
    store = sc.PITStore(pit)
    store.append({k:v.loc[:"2025-03-07"] for k,v in data.items()}, NOW, name=sc.DATASET)
    store.append({k:v.tail(2) for k,v in data.items()}, END, name=sc.DATASET)
    (pit/sc.DATASET/"meta.json").write_text('{"price_source":"moomoo"}',encoding='utf8')
    class Clock(datetime):
        at = NOW

        @classmethod
        def now(cls, tz=None):
            return cls.at
    monkeypatch.setattr(sc, "datetime", Clock)
    assert run(pit, out) == run(pit, out) == "2025-03-07"
    monkeypatch.setattr(input_identity, "code_version", lambda: "b12345678")
    with pytest.raises(ValueError, match="协议"):
        run(pit, out)
    monkeypatch.setattr(input_identity, "code_version", lambda: "a12345678")
    late = tmp_path / "missed"
    run(pit, late)
    Clock.at = END
    assert run(pit, out) == "2025-03-11"
    archive = out / "shadow.sqlite"
    before = archive.read_bytes()
    summary = report(archive, "2025-03-11", END)
    assert summary["n"] == 1 and summary["paired_days"] == ["2025-03-07"]
    assert summary["missing_decisions"] == ["2025-03-10"]
    assert summary["immature"] == ["2025-03-11"]
    assert summary["metrics"]["control"]["mean_ic_minus_control"] == 0
    assert set(summary["metrics"]) == set(sc.ARMS)
    early = report(archive, "2025-03-07", END)
    assert early["n"] == 0
    assert early["metrics"]["control"]["mean_rank_ic"] is None
    with pytest.raises(ValueError, match="截止日"):
        report(archive, "2025-03-12", END)
    assert archive.read_bytes() == before
    with closing(sqlite3.connect(archive)) as db:
        assert dict(db.execute("select kind,count(*) from records group by kind")) == dict(
            manifest=1,prediction=2,outcome=1,missed_decision=1)
        assert db.execute("select day from records where kind='missed_decision'").fetchone()[0] == "2025-03-10"
        item = json.loads(db.execute("select body from records where kind='outcome'").fetchone()[0])
        assert len(item["returns"]) == 95
        item["arms"]["control"]["rank_ic"] += .1
        with db:
            db.execute("update records set body=?,sha=? where kind='outcome'", (json.dumps(item),sc.digest(item)))
        with pytest.raises(ValueError, match="截面结果复算"):
            report(archive, "2025-03-11", END)
        item["returns"][tickers[0]] += .03
        with db:
            db.execute("update records set body=?,sha=? where kind='outcome'", (json.dumps(item),sc.digest(item)))
        with pytest.raises(ValueError, match="标签收益复算"):
            report(archive, "2025-03-11", END)
        with db:
            db.execute("update records set sha='changed' where kind='outcome'")
    Clock.at = datetime(2025, 3, 12, 21, tzinfo=timezone.utc)
    store.append({k:v.tail(1).set_axis([pd.Timestamp("2025-03-12")]) for k,v in data.items()},
                 Clock.at, name=sc.DATASET)
    assert run(pit, late) == run(pit, late) == "2025-03-12"
    missed = report(late/"shadow.sqlite", "2025-03-12", Clock.at)
    assert missed["due_without_label"] == ["2025-03-07"]
    assert missed["missing_decisions"] == ["2025-03-10", "2025-03-11"]
    with closing(sqlite3.connect(late/"shadow.sqlite")) as db:
        assert db.execute("SELECT kind FROM records WHERE day='2025-03-07' AND kind!='prediction'").fetchall() == [("gap",)]
    with pytest.raises(ValueError, match="摘要"):
        run(pit, out)


def test_paired_report_full_month_with_holiday_early_close_and_tail(tmp_path):
    from contextlib import closing
    from datetime import timedelta
    from app.core.data_engine.dataset_registry import registry_spec
    from tools.research.shadow_report import report

    names = sorted(registry_spec(sc.DATASET).universe)
    days = sc.cal.trading_days("2025-11-03", "2025-12-03")
    assert len(days) == 22 and pd.Timestamp("2025-11-27") not in days
    assert sc.cal.session_close_utc(pd.Timestamp("2025-11-28")).hour == 18
    path = tmp_path / "paired.sqlite"
    source = "test-only"
    rng = np.random.default_rng(42)
    data = {"open": pd.DataFrame(rng.uniform(90, 110, size=(len(days), len(names))),
                                  columns=names, index=days)}
    expected, pending = [], {}
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE records(kind TEXT, day TEXT, body TEXT, sha TEXT, PRIMARY KEY(kind,day))")
        sc.save(db, "manifest", sc.VERSION, dict(first_decision="2025-11-03", version=sc.VERSION,
                tickers=names, source="moomoo", clock="c2", arms=list(sc.ARMS), code_version=source))
        for t in days:
            session = str(t.date())
            close = sc.cal.session_close_utc(t) + timedelta(minutes=15)
            d1, d2 = sc.dates(t)
            ranks = pd.DataFrame(rng.integers(0, 12, size=(len(names), 10)), index=names,
                                 columns=sc.ARMS).rank(pct=True)
            pred = dict(decision=session, entry=str(d1.date()), exit=str(d2.date()), health=1.,
                        asof=close.isoformat(), pit_asof=close.isoformat(), ranks=ranks.to_dict(),
                        code_version=source)
            sc.save(db, "prediction", session, pred)
            pending[d2] = pred
            if t in pending:
                mature = pending.pop(t)
                outcome = sc.settle(data, mature, close)
                expected.append(outcome["arms"]["momentum_252"]["rank_ic"])
                sc.save(db, "outcome", mature["decision"], outcome)
    result = report(path, "2025-12-03", close)
    assert result["decisions"] == result["expected"] == 22
    assert result["n"] == 20 and result["immature"] == ["2025-12-02", "2025-12-03"]
    assert result["missing_decisions"] == result["due_without_label"] == []
    assert result["metrics"]["momentum_252"]["mean_rank_ic"] == pytest.approx(np.mean(expected))
    earlier = report(path, "2025-11-28", close)
    assert earlier["immature"] == ["2025-11-26", "2025-11-28"]
