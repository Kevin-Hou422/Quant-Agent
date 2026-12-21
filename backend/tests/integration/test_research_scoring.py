"""固定研究评分窗口、有效观测和单因子前推边界。"""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from tests.conftest import _make_dataset


def test_scoring_folds():
    from app.core.backtest_engine import scoring
    panel = _make_dataset(40, 6)
    dates = panel["close"].index
    frame = panel["close"].copy()
    frame.iloc[:10] = np.nan
    assert scoring.first_signal(frame) == 10
    with pytest.raises(ValueError):
        scoring.first_signal(frame.iloc[:10])
    folds = scoring.scoring_folds(panel, 10, 2, 0, 20)
    assert folds[0].is_days == 30 and folds[-1].oos_end == dates[-1]
    assert folds[0].oos_days == 5
    with pytest.raises(ValueError, match="预热后"):
        scoring.scoring_folds(panel, 11, 2, 0, 20)
    folds = scoring.scoring_folds(panel, 2, 2, 3, 20)
    assert folds[0].is_days == 23 and folds[0].oos_start == dates[26]
    folds = scoring.scoring_folds(panel, 2, 3, 1, 20)
    assert folds[0].is_days == 24 and folds[0].oos_start == dates[25]
    assert folds[-1].oos_end == dates[-1]


def test_combiner_warmup():
    from app.core.backtest_engine.alpha_combiner import AlphaCombiner
    signal = pd.DataFrame([[np.nan] * 6, [-10, 0, 0, 0, 0, 10], [0, 1, 2, 3, 4, 5]])
    before = signal.copy()
    cap = signal.std(axis=1, ddof=0) * 1.5
    result = AlphaCombiner._winsorize(signal, k=1.5)
    pd.testing.assert_frame_equal(signal, before)
    assert result.iloc[0].isna().all()
    assert result.iloc[1, 0] == pytest.approx(-cap.iloc[1])
    assert result.iloc[1, -1] == pytest.approx(cap.iloc[1])
    pd.testing.assert_series_equal(result.iloc[2], signal.iloc[2])


def test_wf_metrics():
    from app.core.backtest_engine import realistic_backtester as bt
    panel = _make_dataset(245, 6)
    values = iter([0, 0.25])
    def run(self, dsl, dataset, *, oos_dataset, feature_history):
        assert feature_history["close"].index[-1] < oos_dataset["close"].index[0]
        oos = SimpleNamespace(sharpe_ratio=next(values), max_drawdown=-0.1,
                              ann_turnover=0.12, ic_ir=np.nan)
        return SimpleNamespace(is_report=SimpleNamespace(sharpe_ratio=0.5), oos_report=oos,
                               oos_warmup={"scored_days": 60},
                               oos_result=SimpleNamespace(net_returns=pd.Series(np.ones(60))))

    with patch.object(bt.RealisticBacktester, "run", run):
        wf = bt.WalkForwardBacktester(bt.SimulationConfig(), 2, 5).run("rank(close)", panel)
    assert wf.valid_folds == 2
    assert wf.pct_positive == 0.5 and wf.mean_oos_sharpe == 0.125
    assert wf.mean_overfitting == 0.75
    assert wf.fold_reports[0].oos_sharpe == 0 and wf.fold_reports[1].oos_ic_ir is None
    assert wf.fold_reports[0].oos_turnover == 0.12
    assert "+0.1250" in wf.summary()
    values = iter([0.0, 0.25])
    original = run
    def tiny_is(*args, **kwargs):
        report = original(*args, **kwargs)
        report.is_report.sharpe_ratio = 1e-9
        return report
    with patch.object(bt.RealisticBacktester, "run", tiny_is):
        tiny = bt.WalkForwardBacktester(bt.SimulationConfig(), 2, 5).run("rank(close)", panel)
    assert tiny.mean_overfitting is None


def test_validation_effective_samples():
    from app.core.lifecycle.validation_gate import ValidationGate
    gate = ValidationGate(n_splits=2, use_global_trials=False, three_way=False)
    panel = _make_dataset(100, 6)
    result = gate._net_returns("rank(ts_delta(close,20))", panel)
    assert len(result) == 80
    wf = SimpleNamespace(n_folds=2, valid_folds=2, mean_oos_sharpe=1., min_oos_sharpe=0.5,
                         pct_positive=1.)
    with patch.object(gate, "_walk_forward", return_value=wf), patch.object(
        gate, "_deflated_sharpe_and_tstat", return_value=(0.99, 3.2)
    ):
        passed = gate.evaluate("rank(close)", panel)
        assert passed.passed, passed.reasons
        payload = passed.to_dict()
        assert payload["mean_oos_sharpe"] == payload["pct_folds_positive"] == 1.
        assert payload["min_oos_sharpe"] == 0.5
        wf.min_oos_sharpe = 0.
        assert not gate.evaluate("rank(close)", panel).passed
        wf.min_oos_sharpe = 0.5
        wf.valid_folds = 1
        assert not gate.evaluate("rank(close)", panel).passed


def test_strategy_oos():
    from app.config import settings
    from app.core.portfolio_manager import strategy_gate as sg
    from app.core.portfolio_manager import strategy_contract as sc
    data = _make_dataset(260, 6)
    sigs = {"x": data["close"].rank(axis=1)}
    fit = SimpleNamespace(rebalance_band=0.005, spread_bps=pd.Series([25.]))
    gate = sg.StrategyGate(aum=10000, n_segments=2, embargo_days=20, use_global_trials=False)
    with patch.object(settings, "pm_no_trade_band", 0.0), patch(
        "app.core.trading_context.context.TradingContext.analyze", return_value=fit
    ):
        r, folds = sg._single_factor_oos(sigs, data, 10000, "ic_weighted", 2, 20, None)
    assert len(r) == 120 and r.iloc[0] == 0 and r.iloc[60] == 0
    assert folds[0]["band"] == 0.005 and folds[1]["days"] == 60
    fit.rebalance_band = 0.0
    with patch.object(settings, "pm_no_trade_band", 0.0), patch(
        "app.core.trading_context.context.TradingContext.analyze", return_value=fit
    ):
        _, zero = sg._single_factor_oos(sigs, data, 10000, "ic_weighted", 2, 20, None)
    assert zero[0]["band"] == 0
    with pytest.raises(ValueError, match="组合风控"):
        sg.strategy_net_returns(sigs, data, apply_risk=False, score_start=r.index[0])
    cold = sc.generate_targets(sigs, data, aum=10000, method="ic_weighted",
                               limits=sc._es.risk_limits_from_settings(), band=0,
                               score_start=r.index[0])
    assert cold.weights.iloc[:140].abs().sum().sum() == 0
    assert cold.weights.iloc[140].abs().sum() > 0
    assert sg._signal_start(sigs, {"x": 1.}) == data["close"].index[0]
    assert not gate.evaluate({"x": sigs["x"], "y": sigs["x"]}, data, single_factor_oos=True).passed
    with pytest.raises(ValueError):
        sg._signal_start(sigs, {"x": 0.})
    with patch.object(sg, "strategy_net_returns", return_value=(r.iloc[:30], None)):
        short = sg.StrategyGate(n_segments=6, use_global_trials=False).evaluate(sigs, data)
        assert short.n_segments == 6
    for kw in ({"no_trade_band": 0.1}, {"fixed_combo_weights": {"x": 1}}):
        result = gate.evaluate(sigs, data, single_factor_oos=True, **kw)
        assert any("独立估计" in reason for reason in result.reasons)
    with patch.object(sg, "strategy_net_returns", return_value=(r, None)):
        res = gate.evaluate(sigs, data)
        assert res.n_segments == 2
        assert not any("计算失败" in reason for reason in res.reasons)


def test_single_factor_short_procedure_has_no_grade_a():
    from app.core.portfolio_manager.strategy_builder import build_strategy_config
    data = _make_dataset(130, 6)
    cfg = build_strategy_config({"f": data["close"].rank(axis=1)}, data, aum=10000,
                                factor_dsl={"f": "rank(close)"})
    verdict = cfg.verdict
    assert verdict["procedure_oos"]["method"] == "single_factor_execution_refit"
    assert not verdict["procedure_oos"]["evaluated"]
    assert verdict["paper_grade"] != "A"


def test_gap_features_are_contiguous():
    from app.core.backtest_engine import realistic_backtester as bt
    ds = _make_dataset(280, 6)
    original = bt.RealisticBacktester.run
    observed = []
    def check(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        observed.append(result.oos_warmup["history_days"])
        return result
    with patch.object(bt.RealisticBacktester, "run", check):
        wf = bt.WalkForwardBacktester(bt.SimulationConfig(), 2, 20).run("rank(close)", ds)
    assert observed == [210, 280]
    assert wf.valid_folds == 2
