"""12 个月动量首轮隔离预演。仅在新建副本中登记候选，输出研究门与规格供核对。"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from app.config import settings
from app.core.alpha_engine.dsl_executor import Executor
from app.core.alpha_engine.signal_processor import SignalProcessor
from app.core.data_engine.dataset_registry import load_registry_dataset, registry_spec
from app.core.data_engine.input_identity import identify
from app.core.data_engine.market_calendar import calendar_available, trading_days
from app.core.data_engine.research_context import open_research
from app.core.lifecycle.validation_gate import ValidationGate
from app.core.portfolio_manager.executable_spec import signal_config, spec_hash
from app.core.portfolio_manager.strategy_builder import build_strategy_config
from app.db.alpha_store import AlphaResult, AlphaStore
from app.db.trial_ledger import BoundaryStore, TrialLedger
from app.tasks.backup import _sqlite_path_from_url
from tools.research.factor_metrics_dry_run import PreviewRefused, _settings_pointing_at, snapshot_live

DATASET = "us_broad_large"
MOMENTUM = "rank(ts_delta(log(close),252))"
SHADOW = "rank((-ts_mean(volume,20)))"


def _load_history(cutoff: pd.Timestamp) -> dict:
    if not calendar_available():
        raise PreviewRefused("需要交易所日历核对研究区间")
    days = trading_days(settings.paper_start, cutoff - pd.Timedelta(days=1))
    if days.empty or days[-1] > pd.Timestamp(settings.paper_end):
        raise PreviewRefused("研究区间与部署配置不符")
    panel = load_registry_dataset(
        DATASET, start=settings.paper_start, end=str(days[-1].date()),
        use_cache=False, with_fundamentals=False, health_fail_closed=True,
    ).data
    universe = pd.Index(registry_spec(DATASET).universe)
    for field in ("open", "high", "low", "close", "volume"):
        frame = panel[field]
        if not frame.index.equals(days) or not frame.columns.equals(universe):
            raise PreviewRefused(f"{field} 交易日或股票池与登记范围不一致")
        if frame.isna().all().any():
            raise PreviewRefused(f"{field} 存在整列缺失")
    return panel


def _compare(close: pd.DataFrame, net: pd.Series, starts: list) -> dict:
    """D16 历史比较。每段初始收盘归一，两本账从同一日、同一净值起算。"""
    from app.core.benchmark import freeze_universe, ew_universe_return
    from app.core.portfolio_manager.strategy_gate import _sharpe

    first = net.index[0]
    if (not net.index.equals(close.loc[first:].index) or not net.index.is_unique
            or not net.index.is_monotonic_increasing or not np.isfinite(net).all()):
        raise PreviewRefused("基准与净收益日期或数值异常")
    initial = pd.DatetimeIndex(starts)
    if initial[0] != first or not initial.is_unique or not net.loc[initial].eq(0).all():
        raise PreviewRefused("比较起点须为空仓初始收盘")
    universe = freeze_universe(close.columns)
    if universe["n"] != close.shape[1]:
        raise PreviewRefused("基准成分重复")
    # 完整面板的向量化路径与 b2 单日公式相同。缺价时由 b2 处理持有和恢复。
    if np.isfinite(close.to_numpy()).all() and (close > 0).all().all():
        ew = close.pct_change(fill_method=None).loc[net.index].mean(axis=1, skipna=False)
    else:
        ew = pd.Series([ew_universe_return(close, day, universe["tickers"])["return"]
                        for day in net.index], index=net.index, dtype=float)
    ew.loc[initial] = 0.0
    if not np.isfinite(ew).all():
        raise PreviewRefused("等权基准估值异常")

    def summary(series):
        equity = (1 + series).cumprod()
        days = (series.index[-1] - first).days
        return dict(cumulative=float(equity.iloc[-1] - 1),
                    cagr=float(equity.iloc[-1] ** (365.25 / days) - 1),
                    drawdown=float((equity / equity.cummax() - 1).min()),
                    sharpe=_sharpe(series))

    strategy, benchmark = summary(net), summary(ew)
    return dict(name=universe["name"], version=universe["rules_version"], n=universe["n"],
                start=str(first.date()), end=str(net.index[-1].date()), days=len(net),
                initial_closes=[str(d.date()) for d in initial], strategy=strategy, benchmark=benchmark,
                cumulative_difference=strategy["cumulative"] - benchmark["cumulative"],
                cagr_difference=strategy["cagr"] - benchmark["cagr"])


def _comparisons(selected, signals, verdict):
    from app.core.portfolio_manager.strategy_gate import (
        StrategyGate, _single_factor_oos, strategy_net_returns, _sharpe,
    )

    spec = verdict["executable_spec"]
    gate = StrategyGate(aum=spec["aum"], method=spec["method"])
    frozen, _ = strategy_net_returns(
        signals, selected, aum=gate.aum, method=gate.method,
        fixed_combo_weights=spec["combo_weights"], no_trade_band=spec["no_trade_band"],
    )
    if round(_sharpe(frozen), 4) != verdict["sharpe"]:
        raise PreviewRefused("冻结规格重放与研究门结果不符")
    close = selected["close"]
    full = frozen.reindex(close.index, fill_value=0.0)
    comparisons = {
        "selection_including_warmup": _compare(close, full, [full.index[0]]),
        "frozen_spec": _compare(close, frozen, [frozen.index[0]]),
    }
    procedure = verdict["procedure_oos"]
    if procedure["evaluated"]:
        oos, folds = _single_factor_oos(
            signals, selected, gate.aum, gate.method, gate.n_segments, gate.embargo_days, None,
        )
        if folds != procedure["segments"] or not np.isclose(_sharpe(oos), procedure["sharpe"]):
            raise PreviewRefused("前推重放与研究门结果不符")
        comparisons["procedure_oos"] = _compare(close, oos, [f["start"] for f in folds])
    return comparisons


def _evaluate(reuse_candidate: int | None = None) -> dict:
    boundary = BoundaryStore().status(DATASET)
    if boundary is None or boundary[1] != "registered":
        raise PreviewRefused("需要人工登记的研究边界")
    cutoff = boundary[0]
    panel = _load_history(cutoff)
    ctx = open_research(panel, DATASET, "momentum_preview")
    if ctx.formal_boundary_problem() or ctx.test_start != str(cutoff.date()) or ctx.split.n_test:
        raise PreviewRefused("研究上下文与登记起点或取数范围不符")
    ctx.check_panels([panel])
    selected = ctx.selection
    with ctx.active():
        raw = Executor().run_expr(MOMENTUM, selected)
        signal = SignalProcessor(signal_config()).process(raw)
        if not signal.notna().any().any():
            raise PreviewRefused("选择段缺少有效动量信号")
        store = AlphaStore()
        try:
            if reuse_candidate is None:
                key = str(store.save(AlphaResult(dsl=MOMENTUM, hypothesis="12 个月动量隔离预演")))
            else:
                candidate = store.get_by_id(reuse_candidate)
                if (not candidate or candidate.status != "candidate" or candidate.dsl != MOMENTUM
                        or candidate.clock_version != identify(selected).clock_version):
                    raise PreviewRefused("复用候选须匹配动量表达式、状态与交易时钟")
                key = str(candidate.id)
        finally:
            store._engine.dispose()
        # 仅在本次工作副本追加一个研究试验，影子表达式不参与拟合或选优。
        TrialLedger().add(1, source="momentum_preview")
        factor = ValidationGate(embargo_days=ctx.split.embargo_days).evaluate(
            MOMENTUM, panel, dataset_key=DATASET, report_test=False,
        )
        cfg = build_strategy_config(
            {key: signal}, selected, aum=float(settings.paper_aum),
            factor_dsl={key: MOMENTUM}, name="momentum-preview",
        )
    verdict = cfg.verdict
    spec = verdict["executable_spec"]
    if spec["factors"] != {key: MOMENTUM} or spec_hash(spec) != verdict["spec_hash"]:
        raise PreviewRefused("预演规格的成分或摘要核对失败")
    return {
        "proposal_metrics": {"risk_report": cfg.risk_report, "turnover_ann": cfg.turnover_ann},
        "scope": "isolated_preview", "reuse_candidate": reuse_candidate, "candidate_id_in_copy": key, "shadow_only": SHADOW,
        "input": identify(selected, price_source=settings.price_source).to_dict(),
        "context": ctx.describe(), "factor_gate": factor.to_dict(), "strategy": verdict,
        "comparisons": _comparisons(selected, {key: signal}, verdict),
    }


def preview(out: Path, *, reuse_candidate: int | None = None) -> dict:
    if settings.paper_dataset != DATASET or settings.price_source != "moomoo":
        raise PreviewRefused("首轮评估要求 us_broad_large 和 moomoo")
    live = _sqlite_path_from_url(settings.database_url)
    if live is None or not live.is_file():
        raise PreviewRefused("需要本机部署主库")
    receipt = snapshot_live(live, out)
    if not receipt["live_unchanged"] or not receipt["restore"]["ok"]:
        raise PreviewRefused("快照一致性或恢复核对失败")
    work = out.resolve() / "research.db"
    with Path(receipt["copy"]).open("rb") as source, work.open("xb") as dest:
        shutil.copyfileobj(source, dest)
    # 独立 CLI 进程中，部分 Store 优先读取环境变量，两个入口必须指向同一副本。
    original = os.environ.get("DATABASE_URL")
    with _settings_pointing_at(work):
        os.environ["DATABASE_URL"] = settings.database_url
        try:
            return _evaluate() if reuse_candidate is None else _evaluate(reuse_candidate)
        finally:
            if original is None:
                os.environ.pop("DATABASE_URL", None)
            else:
                os.environ["DATABASE_URL"] = original


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="主库目录外的新目录")
    parser.add_argument("--reuse-candidate", type=int, help="复用已登记的同表达式、同时钟候选编号")
    args = parser.parse_args()
    report = preview(args.out, reuse_candidate=args.reuse_candidate)
    path = args.out / "momentum_preview.json"
    encoded = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(encoded)
    print(path)


if __name__ == "__main__":
    main()
