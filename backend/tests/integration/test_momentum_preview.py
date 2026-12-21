"""动量预演使用独立研究副本和冻结日前的行情。"""

import json
import os
import sqlite3
from types import SimpleNamespace

import pandas as pd
import pytest

from app.config import settings
from app.db.trial_ledger import BoundaryStore
from tests.conftest import _make_dataset
from tools.research import momentum_preview as mp


@pytest.fixture
def deployment(tmp_path, monkeypatch):
    source = tmp_path / "source" / "alphas.db"
    source.parent.mkdir()
    url = f"sqlite:///{source.as_posix()}"
    monkeypatch.setattr(settings, "database_url", url)
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.setattr(settings, "paper_dataset", mp.DATASET)
    monkeypatch.setattr(settings, "price_source", "moomoo")
    monkeypatch.setattr(settings, "paper_start", "2023-01-01")
    monkeypatch.setattr(settings, "paper_end", "2027-12-31")
    store = BoundaryStore()
    store.register(mp.DATASET, pd.Timestamp("2026-12-14"), actor="tester", reason="候选预演")
    store._engine.dispose()
    return source


def test_momentum_only_preview_uses_the_snapshot_and_leaves_test_empty(deployment, tmp_path, monkeypatch):
    days = mp.trading_days("2023-01-01", "2026-12-11")
    panel = _make_dataset(len(days), 12)
    for frame in panel.values():
        frame.index = days
    universe = panel["close"].columns
    monkeypatch.setattr(mp, "registry_spec", lambda name: SimpleNamespace(universe=universe))
    monkeypatch.setattr("app.core.data_engine.dataset_registry.registry_spec",
                        lambda name: SimpleNamespace(universe=universe))

    def load(name, **kwargs):
        assert name == mp.DATASET
        assert kwargs["end"] == "2026-12-11" and kwargs["health_fail_closed"]
        assert not kwargs["use_cache"] and not kwargs["with_fundamentals"]
        return SimpleNamespace(data=panel)

    monkeypatch.setattr(mp, "load_registry_dataset", load)
    before = deployment.read_bytes()
    out = tmp_path / "preview"
    report = mp.preview(out)
    json.dumps(report, allow_nan=False)
    assert deployment.read_bytes() == before
    assert os.environ["DATABASE_URL"] == settings.database_url == f"sqlite:///{deployment.as_posix()}"
    assert report["context"]["test_start"] == "2026-12-14"
    assert report["factor_gate"]["research_boundary"] == "registered"
    assert report["factor_gate"]["partition"]["n_test"] == 0
    verdict = report["strategy"]
    assert verdict["gates"]["research_boundary"]["passed"]
    assert verdict["gates"]["procedure_oos"]["evaluated"]
    assert verdict["scored_days"] == 718
    assert report["factor_gate"]["valid_folds"] == 5
    wf = verdict["procedure_oos"]
    assert wf["method"] == "single_factor_execution_refit"
    assert wf["scored_days"] == 575
    assert [f["days"] for f in wf["segments"]] == [115] * 5
    assert wf["segments"][-1]["end"] == report["context"]["selection_end"]
    for f, w in zip(report["factor_gate"]["fold_reports"], wf["segments"]):
        assert f["scored_days"] == 115
        assert (f["oos_start"], f["oos_end"]) == (w["start"], w["end"])
        assert days.get_loc(w["start"]) - days.get_loc(w["train_end"]) == 21
    comparison = report["comparisons"]["frozen_spec"]
    assert comparison["start"] == str(days[252].date())
    expected = panel["close"].iloc[252:970].pct_change(fill_method=None).iloc[1:].mean(axis=1)
    assert comparison["benchmark"]["cumulative"] == pytest.approx((1 + expected).prod() - 1)
    assert comparison["cumulative_difference"] == pytest.approx(
        comparison["strategy"]["cumulative"] - comparison["benchmark"]["cumulative"]
    )
    assert verdict["spec_hash"] == verdict["evaluated_spec_hash"]
    spec = verdict["executable_spec"]
    key = report["candidate_id_in_copy"]
    assert spec["factors"] == {key: mp.MOMENTUM}
    assert spec["combo_weights"] == {key: 1.0}
    assert report["shadow_only"] == mp.SHADOW
    with sqlite3.connect(out / "research.db") as conn:
        assert conn.execute("SELECT dsl, status FROM alpha_records").fetchall() == [(mp.MOMENTUM, "candidate")]
        assert conn.execute("SELECT count(*) FROM holdout_usages").fetchone() == (0,)


def test_wrong_source_and_out_of_range_bars_are_refused(deployment, tmp_path, monkeypatch):
    out = tmp_path / "preview"
    monkeypatch.setattr(settings, "price_source", "yahoo")
    with pytest.raises(mp.PreviewRefused, match="moomoo"):
        mp.preview(out)
    assert not out.exists()
    monkeypatch.setattr(settings, "price_source", "moomoo")
    bad = pd.DataFrame({"A": [1.0]}, index=[pd.Timestamp("2026-12-14")])
    monkeypatch.setattr(mp, "load_registry_dataset", lambda *a, **kw: SimpleNamespace(data={"open": bad}))
    with pytest.raises(mp.PreviewRefused, match="交易日"):
        mp.preview(out)
    assert settings.database_url == os.environ["DATABASE_URL"] == f"sqlite:///{deployment.as_posix()}"
    assert not (out / "momentum_preview.json").exists()


def test_benchmark_keeps_missing_constituents_and_resets_both_books():
    dates = pd.bdate_range("2024-01-01", periods=5)
    close = pd.DataFrame({"a": [100, None, 120, 50, 55], "b": [100, 110, 110, 110, 110]}, index=dates)
    net = pd.Series([0, 0.1, 0, 0, -0.2], index=dates)
    comp = mp._compare(close, net, [dates[0], dates[3]])
    assert comp["benchmark"]["cumulative"] == pytest.approx(1.05 * 1.1 * 1.05 - 1)
    assert comp["strategy"]["cumulative"] == pytest.approx(1.1 * 0.8 - 1)
    with pytest.raises(mp.PreviewRefused):
        mp._compare(close, net.drop(dates[2]), [dates[0]])
    with pytest.raises(mp.PreviewRefused):
        mp._compare(close, net, [dates[0], dates[1]])


def test_single_factor_refit_is_causal_and_keeps_zero_return_days(monkeypatch):
    from app.core.portfolio_manager import strategy_gate as gate
    from app.core.backtest_engine.scoring import first_signal
    from app.core.portfolio_manager import strategy_contract as contract

    panel = _make_dataset(300, 12)
    dates = panel["close"].index
    signal = panel["close"].rank(axis=1)
    signal.iloc[:20] = float("nan")
    signal.iloc[180] = float("nan")
    assert first_signal(signal) == 20
    seen = []
    original = contract.generate_targets

    def capture(*args, **kwargs):
        targets = original(*args, **kwargs)
        start = kwargs["score_start"]
        assert (targets.weights.loc[targets.weights.index < start] == 0).all().all()
        seen.append(start)
        return targets

    monkeypatch.setattr(contract, "generate_targets", capture)
    monkeypatch.setattr(settings, "pm_no_trade_band", 0.0)
    r, folds = gate._single_factor_oos({"f": signal}, panel, 10000, "ic_weighted", 2, 20, None)
    assert seen == [dates[160], dates[230]]
    assert r.index.equals(dates[160:]) and r.loc[seen].eq(0).all()
    assert folds[0]["train_end"] == str(dates[139].date())
    # 第二折价格区间被扰动。此前的净收益及两折训练参数须逐项保持一致。
    panel["high"].iloc[230:] *= 1.2
    altered, after = gate._single_factor_oos({"f": signal}, panel, 10000, "ic_weighted", 2, 20, None)
    pd.testing.assert_series_equal(altered.iloc[:70], r.iloc[:70])
    for key in ("spread_bps", "band"):
        assert [f[key] for f in folds] == [f[key] for f in after]


def test_strategy_refuses_too_short_oos():
    from app.core.portfolio_manager.strategy_gate import StrategyGate
    panel = _make_dataset(258, 8)
    gate = StrategyGate(n_segments=2, embargo_days=20, use_global_trials=False)
    verdict = gate.evaluate({"f": panel["close"].rank(axis=1)}, panel, single_factor_oos=True)
    assert not verdict.passed and not verdict.segments
    assert "有效观测不足" in verdict.reasons[0]
