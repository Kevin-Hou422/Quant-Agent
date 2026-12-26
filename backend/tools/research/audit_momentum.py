"""核对已封存的单因子动量选择段。仅读取截止日及以前的价格，独立按逐笔成交重建每日现金与持仓。"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def replay_cash(prices, trades, equity, capital):
    """长仓、整股、无外部现金流。费用按逐笔 cost_usd 只扣一次。"""
    if not equity.index.equals(prices.index) or not prices.index.is_unique or not prices.index.is_monotonic_increasing:
        raise ValueError("净值日历与价格日历应逐行对应")
    if not prices.columns.is_unique or not np.isfinite(equity).all() or prices.empty or not np.isfinite(capital) or capital <= 0:
        raise ValueError("净值或价格面板无效")
    qty = dict.fromkeys(prices.columns, 0)
    cash = low = capital
    by_day = dict(tuple(trades.groupby("date", sort=False)))
    if not set(by_day).issubset(prices.index[1:]) or sum(map(len, by_day.values())) != len(trades):
        raise ValueError("成交日期超出可交易区间")
    nav, exposure = [], []
    for day, row in prices.iterrows():
        if day in by_day:
            for t in by_day[day].itertuples():
                if (t.direction not in ("BUY", "SELL") or t.ticker not in qty or
                        not np.isfinite([t.price, t.shares, t.cost_usd]).all() or t.price <= 0
                        or t.cost_usd < 0 or round(t.shares) < 1 or abs(t.shares - round(t.shares)) > 1e-7):
                    raise ValueError(f"异常成交 {day} {t.ticker}")
                signed = round(t.shares) * (1 if t.direction == "BUY" else -1)
                cash -= signed * t.price + t.cost_usd
                qty[t.ticker] += signed
                if qty[t.ticker] < 0:
                    raise ValueError("持仓出现空头")
        low = min(cash, low)
        held = [k for k, v in qty.items() if v]
        if any(not np.isfinite(row[k]) or row[k] <= 0 for k in held):
            raise ValueError(f"持仓缺价 {day}")
        nav.append(cash + sum(qty[k] * row[k] for k in held))
        if not np.isfinite(nav[-1]) or nav[-1] <= 0 or cash < -1e-5:
            raise ValueError(f"切片资产或日终现金异常 {day}")
        exposure.append(1 - cash / nav[-1])
    error = float(np.max(np.abs(nav - equity.to_numpy() * capital)))
    if error > 1e-5:
        raise ValueError(f"逐笔现金与持仓重建净值差额 {error:.8f}")
    return dict(_exposure=pd.Series(exposure,index=prices.index), _returns=pd.Series(nav,index=prices.index).pct_change(fill_method=None).fillna(0.), days=len(nav), trades=len(trades), max_abs_error_usd=error, min_end_cash_usd=low,
                fee_topup_usd=float((1-trades.cost_usd).clip(lower=0.).sum()),
                costs_usd=float(trades.cost_usd.sum()), final_usd=nav[-1])


def statistics(returns, trials):
    """用原始矩与标准库正态分布复核历史归档的 DSR 和均值 t。"""
    from statistics import NormalDist
    x = np.asarray(returns, dtype=float)
    z = (x-x.mean())/x.std()
    sr = x.mean()/x.std(ddof=1)
    variance = (1 - (z**3).mean()*sr + ((z**4).mean()-1)*sr**2/4)/(len(x)-1)
    euler = np.euler_gamma
    norm = NormalDist()
    correction = 0 if trials <= 1 else ((1-euler)*norm.inv_cdf(1-1/trials)
                                          + euler*norm.inv_cdf(1-1/(trials*np.e)))
    return dict(t_stat=sr*np.sqrt(len(x)), deflated_sharpe=norm.cdf(sr/np.sqrt(variance)-correction))


def check(panel_dir, report):
    from unittest.mock import patch
    from app.core.alpha_engine.dsl_executor import Executor
    from app.core.alpha_engine.signal_processor import SignalProcessor
    from app.core.backtest_engine.backtest_engine import BacktestEngine
    from app.core.data_engine.input_identity import identify
    from app.core.portfolio_manager.executable_spec import signal_config, spec_hash
    from tools.research.momentum_preview import MOMENTUM, _comparisons

    v = report["strategy"]
    spec = v["executable_spec"]
    if spec_hash(spec) != v["spec_hash"] or list(spec["factors"].values()) != [MOMENTUM]:
        raise ValueError("动量规格或哈希异常")
    end = pd.Timestamp(report["input"]["last_day"])
    frames = {p.stem: pd.read_parquet(p).loc[:end] for p in panel_dir.glob("*.parquet")}
    if identify(frames).data_digest != report["input"]["data_digest"]:
        raise ValueError("行情指纹不匹配")
    close = frames["close"]
    raw = Executor().run_expr(MOMENTUM, frames)
    changes = np.log(close).diff(252)
    independent = (changes.rank(axis=1) - 1).div(changes.count(axis=1) - 1, axis=0)
    np.testing.assert_allclose(raw, independent, rtol=0, atol=1e-10, equal_nan=True)
    signals = {next(iter(spec["factors"])): SignalProcessor(signal_config()).process(raw)}
    books = []
    engine_run = BacktestEngine.run

    def observe(engine, weights, prices, *args, **kwargs):
        result = engine_run(engine, weights, prices, *args, **kwargs)
        books.append(replay_cash(prices, result.trade_log, result.equity_curve, engine.initial_capital))
        return result

    with patch.object(BacktestEngine, "run", observe):
        comparisons = _comparisons(frames, signals, v)
    if len(books) != 1 + len(v["procedure_oos"]["segments"]):
        raise ValueError("分折账本数量异常")
    for key in ("frozen_spec", "procedure_oos"):
        row = comparisons[key]
        old = report["comparisons"][key]
        for field in ("start", "end", "days", "initial_closes"):
            if row[field] != old[field]:
                raise ValueError(f"样本边界发生变化 {key} {field}")
        for side in ("strategy", "benchmark"):
            for metric, value in old[side].items():
                np.testing.assert_allclose(row[side][metric], value, rtol=0, atol=1e-10)
        # 逐日 b2 复核。每折首行归一、收盘决策，另算连续持有基准供敏感性比较。
        from app.core.benchmark import ew_universe_return
        prices = close.loc[row["start"]:]
        continuous = prices.pct_change(fill_method=None).mean(axis=1, skipna=False)
        if not np.isfinite(continuous.iloc[1:]).all():
            raise ValueError("连续等权敏感性复核要求完整价格")
        continuous.iloc[0] = 0
        reset = continuous.copy()
        reset.loc[pd.to_datetime(row["initial_closes"])] = 0
        np.testing.assert_allclose((1 + reset).prod() - 1, row["benchmark"]["cumulative"], atol=1e-12, rtol=0)
        for d in prices.index[1::60]:
            b2 = ew_universe_return(close, d, list(close.columns))["return"]
            np.testing.assert_allclose(b2, continuous.at[d], rtol=0, atol=1e-12)
        row["continuous_ew"] = float((1 + continuous).prod() - 1)
        row["non_initial_sessions"] = len(prices) - len(row["initial_closes"])
        active_books = books[:1] if key == "frozen_spec" else books[1:]
        starts = row["initial_closes"]
        rets = pd.concat([b["_returns"].loc[d:] for b,d in zip(active_books,starts,strict=True)])
        prev = pd.concat([b["_exposure"].loc[d:].shift().fillna(0.)
                          for b,d in zip(active_books,starts,strict=True)])
        if not prev.index.equals(reset.index) or not rets.index.equals(reset.index):
            raise ValueError("现金重建与折日历未对齐")
        metrics = statistics(rets, v["n_trials"])
        saved = v if key == "frozen_spec" else v["procedure_oos"]
        for metric, val in metrics.items():
            np.testing.assert_allclose(val, saved[metric], rtol=0, atol=5.01e-5)
        row["statistics"] = metrics
        row["mean_prior_close_net"] = float(prev.mean())
        row["prior_close_matched_ew"] = float((1 + prev*reset).prod() - 1)
        row["min_fee_1usd_fixed_trades"] = float(np.prod([
            (b["final_usd"] - b["fee_topup_usd"]) / spec["aum"] for b in active_books]) - 1)
        np.testing.assert_allclose(np.prod([b["final_usd"] / spec["aum"] for b in active_books]) - 1,
                                   row["strategy"]["cumulative"], atol=1e-9, rtol=0)
    for b in books:
        del b["_exposure"], b["_returns"]
    return dict(spec_hash=v["spec_hash"], input_digest=report["input"]["data_digest"],
                selection_end=str(end.date()), books=books, comparisons=comparisons)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    result = check(args.panel, json.loads(args.archive.read_text(encoding="utf-8-sig")))
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, allow_nan=False, indent=2)
