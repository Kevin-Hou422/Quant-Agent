"""
router.py — Quant Agent FastAPI 路由层

端点：
  POST /api/agent/run       → AlphaAgent 假设驱动 DSL 生成 + 评估
  POST /api/gp/evolve       → PopulationEvolver GP 进化（并发限 1，超时 300s）
  POST /api/backtest/run    → 单条 DSL 完整回测 + RiskReport
  GET  /api/report/query    → AlphaStore 历史 Alpha 查询
  GET  /api/datasets        → 注册数据集元信息列表
"""

from __future__ import annotations

import asyncio
import json
import logging
import queue as _queue
import threading
from threading import Lock
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.dependencies import get_store, get_strategy_store
from app.core.alpha_engine.ic_metrics import from_workflow_metrics, not_computed
from app.core.alpha_engine.ic_metrics import status_of as ic_status_of
from app.db.alpha_store import AlphaStore

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api")

# One GP evolution at a time — prevents OOM from concurrent long-running jobs.
# Guards ALL endpoints that run GP evolution: /gp/evolve, /workflow/generate,
# /workflow/optimize and both /stream variants (Task 1.5).
_gp_lock = Lock()


def _acquire_gp_slot() -> None:
    """Non-blocking acquire of the global GP slot; raises 429 when busy."""
    if not _gp_lock.acquire(blocking=False):
        raise HTTPException(
            status_code=429,
            detail="GP 任务正在运行，请稍后重试",
        )

# Shared field description — must be defined before any Pydantic model that references it
_DATASET_FIELD_DESC = (
    "Real dataset name — leave empty for synthetic data. "
    "Options (US + Crypto focus): us_broad_large, us_tech_large, us_financials, "
    "us_healthcare, us_energy, crypto_major, crypto_alt"
)


# ---------------------------------------------------------------------------
# 合成数据集（演示/测试用，与 CLI 保持一致）
# ---------------------------------------------------------------------------

def _data_source_label(dataset_name: str) -> str:
    """
    数据来源标识（"real:<name>" / "synthetic"）。

    B-11：`realistic` / `multi` / `simulate` / `optimize` 四个端点此前**写死合成数据**
    且响应不带任何来源标识 —— 名字再像"真实回测"，返回的 Sharpe/风险报告也是随机游走。
    与 Phase A 的聊天路径同一纪律：**结果必须自报来源**。
    _resolve_dataset 在真实数据加载失败时抛 502（不静默降级），故来源可由入参确定。
    """
    return f"real:{dataset_name}" if dataset_name else "synthetic"


def _clock_delay() -> int:
    from app.core.clock import SIGNAL_DELAY
    return SIGNAL_DELAY


def _resolve_dataset(
    dataset_name:  str,
    dataset_start: str,
    dataset_end:   str,
    n_tickers:     int,
    n_days:        int,
    seed:          int,
    oos_ratio:     float,
    allow_synthetic_fallback: bool = False,
):
    """
    Return (full_data, is_data, oos_data).

    数据来源契约（Task 6.1，消除静默降级 B5）：
      - dataset_name 为空 → 显式合成数据（"leave empty for synthetic" 契约）
      - dataset_name 非空且加载成功 → 真实数据
      - dataset_name 非空但加载失败：
          · allow_synthetic_fallback=False（默认）→ **抛 HTTP 502**，绝不静默
            用随机游走合成数据冒充真实数据（避免研究结论建立在噪声上）
          · allow_synthetic_fallback=True → 降级合成数据（仅供测试/离线显式开启）
    """
    if dataset_name:
        try:
            from app.core.data_engine.dataset_registry import load_registry_dataset
            ds       = load_registry_dataset(dataset_name, start=dataset_start, end=dataset_end)
            full     = ds.data
            logger.info("Loaded real dataset '%s' [%s→%s]", dataset_name, dataset_start, dataset_end)
        except Exception as exc:
            if not allow_synthetic_fallback:
                logger.error("Real dataset '%s' load failed: %s — 返回 502（不静默降级）", dataset_name, exc)
                raise HTTPException(
                    status_code=502,
                    detail=(
                        f"真实数据集 '{dataset_name}' 加载失败：{exc}。"
                        f" 为避免用合成数据冒充真实数据，本请求已终止。"
                        f" 如需离线合成数据，请将 dataset_name 置空。"
                    ),
                ) from exc
            logger.warning(
                "Real dataset '%s' load failed: %s — 显式降级合成数据（allow_synthetic_fallback）",
                dataset_name, exc,
            )
        else:
            # 复审 2026-10-19 N09：IS / OOS（给响应里的 PnL 曲线用）只在**研究窗口**里切。此前对全量切 70/30，
            # 后 30% 正好压在冻结 Test 段上 —— 人看着这段曲线挑因子，Test 就成了选择集。
            from app.core.data_engine.data_partitioner import FrozenBoundaryError
            from app.core.data_engine.research_context import open_research
            try:
                window = open_research(full, dataset_name, "api.resolve").selection     # N09-c
            except FrozenBoundaryError as exc:
                raise HTTPException(status_code=422, detail=str(exc))
            is_, oos = _partition_dataset(window, oos_ratio)
            return full, is_, oos

    full     = _make_synthetic_dataset(n_tickers, n_days, seed)
    is_, oos = _partition_dataset(full, oos_ratio)
    return full, is_, oos


def _three_way(dataset, dataset_name: str, purpose: str):
    """
    Phase S.1+S.2：把**所有** /api/backtest/* 路径收进三段切割。

    返回 `(work_panel, split, meta)`：
      · `work_panel` —— 端点接下来唯一被允许看的数据（IS+embargo+Validate）。
      · `split`      —— ThreeWaySplit 或 None（切不动时）。
      · `meta`       —— 直接塞进响应体的口径说明。

    为什么这件事必须在**端点**做而不是在引擎里做
    ------------------------------------------------
    `/backtest/run` 此前对全量数据跑一遍就把 Sharpe 返回了，`/backtest/realistic`
    只切两段 —— 于是"最近两年"既参与了人挑因子，又被当成样本外证据汇报。
    引擎不知道调用者会不会拿结果去做选择，所以口径只能在入口统一。

    切不动时**不静默**：`meta["three_way"]=False` + `reason`，响应体里看得见。
    """
    ctx, meta = _research(dataset, dataset_name, purpose)
    return ctx.selection, ctx.split, meta


def _research(dataset, dataset_name: str, purpose: str):
    """
    研究上下文（复审 2026-10-19 N09-c）+ 响应体里的口径说明。与 CLI / chat / 工作流 / 验证门同一个
    `open_research`：s_three_way_enabled=False 关不掉已冻结的边界；只有"数据太短、又没有边界"才看全量；
    其它异常不再退回全量（此前任何异常都退回全量面板）。
    """
    from app.core.data_engine.data_partitioner import FrozenBoundaryError
    from app.core.data_engine.research_context import open_research
    try:
        ctx = open_research(dataset, dataset_name, purpose)
    except FrozenBoundaryError as exc:
        # 有冻结边界却切不出选择段：退回全量就是把 Test 段交给调用方（F04），只能拒绝
        raise HTTPException(status_code=422, detail=str(exc))
    if ctx.split is None:
        reason = "disabled_by_config" if ctx.note.startswith("three_way_disabled") else ctx.note
        return ctx, {"three_way": False, "reason": reason, "research_context": ctx.describe()}
    meta = {"three_way": True, **ctx.split.to_dict(), "dataset_key": dataset_name or "synthetic",
            "research_context": ctx.describe()}
    return ctx, meta


def _held_out_report(split, dataset_name: str, purpose: str, fn) -> Dict[str, Any]:
    """
    动用一次冻结 Test 段：先记账（S.2），再用 `fn(split.test)` 算要汇报的数字。

    记账**先于**计算：算失败也已经看过这段数据了，次数不能因为失败就不记
    —— 否则反复"失败重试"就能把一个已被看过 N 次的段刷成"还没用过"。
    """
    from app.core.data_engine.data_partitioner import account_holdout_use

    payload = account_holdout_use(split, dataset_key=dataset_name or "synthetic",
                                  purpose=purpose)
    try:
        payload.update(fn(split.test))
    except Exception as exc:
        logger.warning("[S.2] %s 的 Test 段汇报失败: %s", purpose, exc)
        payload["error"] = str(exc)
    return payload


# Task 6.5：可复现性台账写入点。best-effort（失败绝不影响主流程）。
_run_manifest_store = None


def _record_run_manifest(
    run_type: str,
    dataset:  Dict[str, pd.DataFrame],
    seed:     int,
    config:   Dict[str, Any],
    summary:  Dict[str, Any],
) -> Optional[int]:
    """记录一条 RunManifest（数据哈希 + git + seed + config + summary）。"""
    global _run_manifest_store
    try:
        if _run_manifest_store is None:
            from app.db.run_manifest import RunManifestStore
            _run_manifest_store = RunManifestStore()
        return _run_manifest_store.record(
            run_type=run_type, dataset=dataset, seed=seed,
            config=config, summary=summary,
        )
    except Exception as exc:
        logger.debug("RunManifest 记录失败（不影响主流程）: %s", exc)
        return None


def _make_synthetic_dataset(
    n_tickers: int = 20,
    n_days: int = 120,
    seed: int = 42,
) -> Dict[str, pd.DataFrame]:
    rng     = np.random.default_rng(seed)
    dates   = pd.bdate_range("2022-01-03", periods=n_days)
    tickers = [f"T{i:03d}" for i in range(n_tickers)]
    close   = pd.DataFrame(
        100 * np.cumprod(1 + rng.normal(0, 0.01, (n_days, n_tickers)), axis=0),
        index=dates, columns=tickers,
    )
    volume = pd.DataFrame(
        rng.integers(500_000, 5_000_000, (n_days, n_tickers)).astype(float),
        index=dates, columns=tickers,
    )
    high    = close * (1 + rng.uniform(0, 0.02, close.shape))
    low     = close * (1 - rng.uniform(0, 0.02, close.shape))
    open_   = close.shift(1).fillna(close)
    vwap    = (high + low + close) / 3
    returns = close.pct_change().fillna(0.0)
    return {
        "close": close, "open": open_, "high": high,
        "low": low, "volume": volume, "vwap": vwap, "returns": returns,
    }


# ---------------------------------------------------------------------------
# Pydantic request / response schemas
# ---------------------------------------------------------------------------

class AgentRunRequest(BaseModel):
    hypothesis:    str = Field("momentum", description="市场假设（自然语言）")
    dataset_name:  str = Field("us_tech_large", description=_DATASET_FIELD_DESC)
    dataset_start: str = Field("2021-01-01")
    dataset_end:   str = Field("2024-01-01")
    # Legacy synthetic-data fields (kept for backward compat; ignored when dataset_name set)
    n_tickers: int = Field(20, ge=5, le=200)
    n_days:    int = Field(120, ge=60, le=1000)
    seed:      int = Field(42)


class AgentRunResponse(BaseModel):
    hypothesis: str
    initial_dsls: List[str]
    final_dsl: Optional[str]
    final_metrics: Dict[str, Any]
    n_changes: int
    summary: str
    # `final_dsl=""` 此前既可能表示"所有候选都没过 IC-IR 门"，也可能表示
    # "agent 内部出错返回了空 log" —— 调用方无从分辨。显式给出结论与来源。
    passed: bool = False
    data_source: str = "unknown"
    #: 三段切割口径（Phase S.2）。final_metrics 只来自 selection 段。
    partition: Dict[str, Any] = Field(default_factory=dict)


class GPEvolveRequest(BaseModel):
    pop_size:      int = Field(20, ge=5, le=200)
    n_gen:         int = Field(5, ge=1, le=50)
    n_workers:     int = Field(1, ge=1, le=8)
    n_tickers:     int = Field(20, ge=5, le=200)
    n_days:        int = Field(120, ge=60, le=1000)
    seed:          int = Field(42)
    # 数据契约一致性（外部审计修复）：原默认 "" → 不传就跑合成数据，与 /backtest/run
    # 默认 us_tech_large 的口径相反。统一为**默认真实数据集**；要合成需显式传空并开 allow_synthetic。
    dataset_name:  str = Field("us_tech_large", description=_DATASET_FIELD_DESC)
    dataset_start: str = Field("2021-01-01")
    dataset_end:   str = Field("2024-01-01")


class GPAlphaItem(BaseModel):
    dsl: str
    fitness: float
    sharpe: float
    ic_ir: Optional[float] = None
    ann_return: float
    ann_turnover: float


class GPEvolveResponse(BaseModel):
    n_hof: int
    hof: List[GPAlphaItem]
    saved_ids: List[int]
    #: 三段切割口径（Phase S.2）。hof 里的 sharpe 来自 selection 段，
    #: 且 GP 是照着它挑的 —— 不是样本外数字。
    partition: Dict[str, Any] = Field(default_factory=dict)


class BacktestRequest(BaseModel):
    # B-10：dsl 此前有默认值 —— 调用方漏传字段时端点返回 **200 + 完整回测报告**，
    # 报告里是那个默认 DSL 的结果，调用方却会以为测的是自己的因子。改为必填 → 422。
    dsl:           str = Field(..., min_length=1, description="Alpha DSL 表达式（必填）")
    dataset_name:  str = Field("us_tech_large", description=_DATASET_FIELD_DESC)
    dataset_start: str = Field("2021-01-01")
    dataset_end:   str = Field("2024-01-01")
    # Legacy synthetic-data fields (kept for backward compat)
    n_tickers: int = Field(20, ge=5, le=200)
    n_days:    int = Field(120, ge=60, le=1000)
    seed:      int = Field(42)
    # Phase S.2：是否**动用一次**冻结 Test 段做汇报。默认 False —— 常规回测
    # 不该碰它；置 True 会被记进 holdout 使用台账，并在响应里带上已用次数。
    report_test: bool = Field(False, description="动用一次冻结 holdout 汇报（会被记账）")


class BacktestResponse(BaseModel):
    dsl: str
    report: Dict[str, Any]
    #: 三段切割口径（Phase S.1/S.2）。`report` 里的数字**只来自 selection 段**；
    #: `three_way=False` 时说明本次没切成，数字含本该冻结的数据。
    partition: Dict[str, Any] = Field(default_factory=dict)
    #: 冻结 Test 段的一次性汇报（仅 report_test=True 时非空）。
    held_out_test: Optional[Dict[str, Any]] = None


class SimulationConfigSchema(BaseModel):
    delay:            int   = Field(0,    ge=0, le=20)   # 时钟 c2：信号不额外延迟（T+1 执行由引擎负责）
    decay_window:     int   = Field(0,    ge=0, le=60)
    truncation_min_q: float = Field(0.05, ge=0.0, le=0.5)
    truncation_max_q: float = Field(0.95, ge=0.5, le=1.0)
    portfolio_mode:   str   = Field("long_short")
    top_pct:          float = Field(0.10, gt=0.0, lt=0.5)


class RealisticBacktestRequest(BaseModel):
    dsl:       str                  = Field("rank(ts_delta(log(close),5))")
    config:    SimulationConfigSchema = Field(default_factory=SimulationConfigSchema)
    # B-11：此前**没有**这三个字段，端点写死 _make_synthetic_dataset —— 一个叫
    # "realistic" 的端点返回的全是随机游走。置空 = 显式请求合成数据。
    dataset_name:  str = Field("", description=_DATASET_FIELD_DESC)
    dataset_start: str = Field("2021-01-01")
    dataset_end:   str = Field("2024-01-01")
    n_tickers: int                  = Field(20, ge=5, le=200)
    n_days:    int                  = Field(120, ge=60, le=1000)
    oos_ratio: float                = Field(0.30, ge=0.0, lt=1.0)
    seed:      int                  = Field(42)
    report_test: bool = Field(False, description="动用一次冻结 holdout 汇报（会被记账）")


class RealisticBacktestResponse(BaseModel):
    dsl:    str
    data_source: str = "unknown"      # "real:<name>" / "synthetic"
    is_report:  Dict[str, Any]
    #: **Validate 段**的报告（Phase S.2 起）。此前这里是"最后一截"，
    #: 既用来挑因子又用来报成绩；现在冻结 Test 段不在其中。
    oos_report: Optional[Dict[str, Any]]
    config: Dict[str, Any]
    partition: Dict[str, Any] = Field(default_factory=dict)
    held_out_test: Optional[Dict[str, Any]] = None


class FilterConfigSchema(BaseModel):
    """Dynamic filter applied AFTER dataset selection."""
    market_cap:      Optional[str] = Field(None, description="mega_cap|large_cap|mid_cap|small_cap")
    liquidity:       Optional[str] = Field(None, description="ultra_high|high|medium|low")
    volatility:      Optional[str] = Field(None, description="high_vol|medium_vol|low_vol")
    regime:          Optional[str] = Field(None, description="bull|bear|sideways")
    beta:            Optional[str] = Field(None, description="high_beta|low_beta")
    correlation:     Optional[str] = Field(None, description="high_corr|low_corr")
    momentum_regime: Optional[str] = Field(None, description="strong_uptrend|strong_downtrend")
    earnings_window: Optional[str] = Field(None, description="pre_earnings|post_earnings (US/HK only)")


class MultiDatasetBacktestRequest(BaseModel):
    dsl:           str                         = Field("rank(ts_delta(log(close),5))")
    datasets:      List[str]                   = Field(
        ["us_tech_large"],
        description=(
            "Dataset names (US + Crypto focus): us_broad_large, us_tech_large, "
            "us_financials, us_healthcare, us_energy, crypto_major, crypto_alt"
        ),
    )
    filters:       FilterConfigSchema          = Field(default_factory=FilterConfigSchema)
    aggregation:   str                         = Field("mean", description="'mean' or 'min'")
    is_split:      float                       = Field(0.70, ge=0.5, lt=1.0)
    start:         str                         = Field("2021-01-01")
    end:           str                         = Field("2024-01-01")
    use_synthetic: bool                        = Field(
        False,
        description="True = synthetic random data (for testing); False = fetch real market data",
    )
    # Synthetic-mode only
    n_tickers:     int                         = Field(20, ge=5, le=200)
    n_days:        int                         = Field(252, ge=60, le=2000)
    seed:          int                         = Field(42)


class MultiDatasetBacktestResponse(BaseModel):
    dsl:               str
    # 结果必须自报来源（与 realistic/simulate/optimize 同一纪律）。
    # 该端点默认走真实数据（use_synthetic=False），但响应此前无从分辨实际用的是哪种。
    data_source:       str = "unknown"
    aggregated_sharpe: float
    aggregation_mode:  str
    datasets_passed:   int
    datasets_total:    int
    pass_rate:         float
    per_dataset:       Dict[str, Any]
    filter_results:    Dict[str, Any]
    errors:            List[str]
    #: 逐数据集的三段切割口径（Phase S.2）。per_dataset 的数字只来自各自的
    #: selection 段；某个数据集 `three_way=False` 时，它那一份含冻结段数据。
    partitions:        Dict[str, Any] = Field(default_factory=dict)


class AlphaRecord(BaseModel):
    id: int
    dsl: str
    hypothesis: Optional[str]
    sharpe: Optional[float]
    ic_ir: Optional[float]
    #: 审计决定 2：IC 均值与 IC-IR 分列；ic_status = evaluated / not_computed / never_evaluated / legacy_unknown …
    ic_mean: Optional[float] = None
    ic_status: str = "legacy_unknown"
    ic_metrics: Dict[str, Any] = Field(default_factory=dict)
    ann_turnover: Optional[float]
    status: Optional[str]
    created_at: Optional[str]


class ReportQueryResponse(BaseModel):
    total: int
    records: List[AlphaRecord]


# ---------------------------------------------------------------------------
# POST /api/agent/run
# ---------------------------------------------------------------------------

@router.post("/agent/run", response_model=AgentRunResponse, tags=["Agent"])
def agent_run(
    req: AgentRunRequest,
    store: AlphaStore = Depends(get_store),
) -> AgentRunResponse:
    """
    使用 AlphaAgent（LangChain + GPT-4o）执行一轮假设→DSL→评估→修正循环。
    无 OPENAI_API_KEY 时自动使用内置默认 DSL 列表（降级模式）。
    """
    from app.agent.alpha_agent import AlphaAgent

    full, _, _ = _resolve_dataset(
        req.dataset_name, req.dataset_start, req.dataset_end,
        req.n_tickers, req.n_days, req.seed, oos_ratio=0.0,
    )
    # Phase S.2：agent 会按 IC-IR 在候选之间挑 —— 那是一次选择，
    # 所以它看的数据必须与其他选择路径同口径：冻结段不可见。
    ctx, partition = _research(full, req.dataset_name, "agent/run")
    dataset = ctx.selection
    agent = AlphaAgent(store=store)

    try:
        with ctx.active():
            log = agent.run(hypothesis=req.hypothesis, dataset=dataset)
    except Exception as exc:
        logger.exception("AlphaAgent.run failed")
        raise HTTPException(status_code=500, detail=str(exc))

    return AgentRunResponse(
        passed       = bool(log.final_dsl),
        data_source  = _data_source_label(req.dataset_name),
        hypothesis   = log.hypothesis,
        initial_dsls = log.initial_dsls or [],
        final_dsl    = log.final_dsl,
        final_metrics = log.final_metrics or {},
        n_changes    = len(log.changes),
        summary      = log.summary(),
        partition    = partition,
    )


# ---------------------------------------------------------------------------
# POST /api/gp/evolve
# ---------------------------------------------------------------------------

@router.post("/gp/evolve", response_model=GPEvolveResponse, tags=["GP"])
def gp_evolve(
    req: GPEvolveRequest,
    store: AlphaStore = Depends(get_store),
) -> GPEvolveResponse:
    """
    启动 GP 遗传规划进化（PopulationEvolver + 真实 IS/OOS 分区），
    返回 Pool Top-5 并持久化到 AlphaStore。
    并发限制：同时只允许一个 GP 任务运行（超额请求返回 429）。
    超时：300 秒（通过线程 join 控制）。
    """
    _acquire_gp_slot()

    timed_out = False
    try:
        from app.core.gp_engine.population_evolver import PopulationEvolver
        from app.db.alpha_store import AlphaResult

        full, _, _ = _resolve_dataset(
            req.dataset_name, req.dataset_start, req.dataset_end,
            req.n_tickers, req.n_days, req.seed, oos_ratio=0.0,
        )
        # Phase S.1/S.2：GP 在 selection 段里搜索与择优，冻结 Test 段全程不可见。
        # 此前这里是两段切割 —— GP 直接按最后一段择优，那段就成了第二个样本内。
        ctx, gp_partition = _research(full, req.dataset_name, "gp/evolve")
        is_data, oos_data = _partition_dataset(ctx.selection, 0.30)

        evolver = PopulationEvolver(
            is_data       = is_data,
            oos_data      = oos_data,
            pop_size      = req.pop_size,
            n_generations = req.n_gen,
        )

        result_holder: list = []
        error_holder:  list = []

        def _run() -> None:
            try:
                with ctx.active():                      # 线程不继承 contextvar
                    result_holder.append(evolver.run(n_optuna_trials=5))
            except Exception as exc:
                error_holder.append(exc)

        t = threading.Thread(target=_run, daemon=True)
        t.start()
        t.join(timeout=300)

        if t.is_alive():
            # The runaway thread cannot be cancelled — keep holding the GP slot
            # until it actually exits, otherwise a second job could start while
            # this one still consumes CPU/RAM (the exact scenario the lock防范).
            timed_out = True

            def _release_when_done() -> None:
                t.join()
                _gp_lock.release()
                logger.info("Timed-out GP thread finished; GP slot released")

            threading.Thread(target=_release_when_done, daemon=True).start()
            raise HTTPException(status_code=408, detail="GP 任务超时（300s），请缩小种群规模后重试")
        if error_holder:
            logger.exception("PopulationEvolver.run failed: %s", error_holder[0])
            raise HTTPException(status_code=500, detail=str(error_holder[0]))

        gp_result = result_holder[0]
    finally:
        if not timed_out:
            _gp_lock.release()

    # Task 6.5：记录可复现性 manifest（数据哈希 + seed + config + 结果摘要）
    _record_run_manifest(
        run_type="gp",
        dataset=is_data,
        seed=req.seed,
        config={"pop_size": req.pop_size, "n_gen": req.n_gen,
                "dataset_name": req.dataset_name, "oos_ratio": 0.30,
                # S.2：切割口径进台账 —— 否则回放时无从知道这次 GP 看过哪段数据
                "partition": gp_partition},
        summary={"best_dsl": gp_result.best_dsl,
                 "metrics": gp_result.metrics,
                 "generations_run": gp_result.generations_run},
    )

    pool_top5 = gp_result.pool_top5   # list[dict]

    saved_ids: List[int] = []
    for entry in pool_top5:
        try:
            ar = AlphaResult(
                dsl          = entry["dsl"],
                sharpe       = entry.get("sharpe_oos", 0.0),
                ann_turnover = entry.get("turnover",   0.0),
                status       = "candidate",
                # 审计决定 2：GP 池给的是适应度（fitness），不是 IC-IR —— 不再写进 ic_ir
                **not_computed("api/gp_evolve", "GP 池只给了适应度（fitness），没有按统一口径算 IC"),
            )
            saved_ids.append(store.save(ar))
        except Exception:
            pass

    hof_items = [
        GPAlphaItem(
            dsl         = e["dsl"],
            fitness     = e.get("fitness",    0.0),
            sharpe      = e.get("sharpe_oos", 0.0),
            ic_ir       = None,                       # 审计决定 2：适应度不是 IC-IR
            ann_return  = e.get("sharpe_oos", 0.0),
            ann_turnover= e.get("turnover",   0.0),
        )
        for e in pool_top5
    ]

    return GPEvolveResponse(
        n_hof     = len(hof_items),
        hof       = hof_items,
        saved_ids = saved_ids,
        partition = gp_partition,
    )


# ---------------------------------------------------------------------------
# POST /api/backtest/run
# ---------------------------------------------------------------------------

@router.post("/backtest/run", response_model=BacktestResponse, tags=["Backtest"])
def backtest_run(req: BacktestRequest) -> BacktestResponse:
    """
    对单条 Alpha DSL 执行完整回测（解析 → 验证 → 信号生成 → 组合构建 → 回测 → RiskReport）。
    """
    from app.core.alpha_engine.parser import Parser
    from app.core.alpha_engine.validator import AlphaValidator
    from app.core.alpha_engine.dsl_executor import Executor
    from app.core.backtest_engine.backtest_engine import BacktestEngine
    from app.core.backtest_engine.portfolio_constructor import (
        SignalWeightedPortfolio, NeutralizationLayer,
    )
    from app.core.backtest_engine.risk_report import RiskReport

    full, _, _ = _resolve_dataset(
        req.dataset_name, req.dataset_start, req.dataset_end,
        req.n_tickers, req.n_days, req.seed, oos_ratio=0.0,
    )
    # Phase S.1/S.2：此前这里直接把**全量**数据（含本该冻结的最近两年）
    # 跑成一份报告返回。现在只跑 selection 段。
    dataset, split, partition = _three_way(full, req.dataset_name, "backtest/run")

    # 1. 解析 + 验证
    try:
        node = Parser().parse(req.dsl)
        AlphaValidator().validate(node)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"DSL 解析/验证失败: {exc}")

    def _run_on(panel) -> Dict[str, Any]:
        signal = Executor().run_expr(req.dsl, panel)
        weights = SignalWeightedPortfolio().construct(signal)
        NeutralizationLayer.market_neutral(weights)
        result = BacktestEngine().run(
            weights=weights, prices=panel["close"],
            volume=panel["volume"], signal=signal, ohlc=panel,     # 时钟 c2
        )
        return RiskReport.from_result(result, prices=panel.get("open")).to_dict()   # 时钟 c2：标签用开盘价

    # 2-5. 信号 → 权重 → 回测 → RiskReport
    try:
        report_dict = _run_on(dataset)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"回测失败: {exc}")

    held_out = None
    if req.report_test and split is not None and split.n_test > 0:
        held_out = _held_out_report(
            split, req.dataset_name, "backtest/run",
            lambda panel: {"report": _run_on(panel)})

    return BacktestResponse(dsl=req.dsl, report=report_dict,
                            partition=partition, held_out_test=held_out)


# ---------------------------------------------------------------------------
# POST /api/backtest/walk_forward  — Walk-Forward 多折验证（Task 2.1）
# ---------------------------------------------------------------------------

class WalkForwardRequest(BaseModel):
    dsl:           str = Field("rank(ts_delta(log(close),5))")
    dataset_name:  str = Field("us_tech_large", description=_DATASET_FIELD_DESC)
    dataset_start: str = Field("2020-01-01")
    dataset_end:   str = Field("2024-01-01")
    n_splits:      int   = Field(5, ge=2, le=10, description="Walk-Forward 折数")
    embargo_days:  int   = Field(20, ge=0, le=60, description="IS/OOS 间隔天数")
    portfolio_mode: str  = Field("long_short")
    delay:         int   = Field(0, ge=0, le=10)   # 时钟 c2
    # B-2：这三个字段此前**不存在**，而端点内部写死 20/120/42 —— 调用方传了也被静默忽略。
    # B-1：写死的 n_days=120 恰好等于 WalkForwardBacktester.min_train_days=120，
    #      导致合成路径在**所有**合法参数组合下都无法成功（实测 12/12 全部 ValueError→500）。
    #      默认值改为 750（≈3 年），足够 min_train(120) + n_splits×30。
    n_tickers:     int   = Field(20,  ge=5,   le=200, description="合成数据集标的数（dataset_name 为空时生效）")
    n_days:        int   = Field(750, ge=210, le=5000, description="合成数据集交易日数（下限须 ≥ min_train + n_splits×30）")
    seed:          int   = Field(42,  description="合成数据集随机种子")
    min_train_days: int  = Field(120, ge=30, le=2000, description="每折 IS 最少交易日")


class WalkForwardFoldReportSchema(BaseModel):
    fold_idx:     int
    is_start:     str
    is_end:       str
    oos_start:    str
    oos_end:      str
    is_days:      int
    oos_days:     int
    scored_days:  int = 0
    is_sharpe:    Optional[float]
    oos_sharpe:   Optional[float]
    oos_maxdd:    Optional[float]
    oos_turnover: Optional[float]
    oos_ic_ir:    Optional[float]
    overfitting:  Optional[float]


class WalkForwardResponse(BaseModel):
    dsl:              str
    n_folds:          int
    valid_folds:      int
    mean_oos_sharpe:  Optional[float]
    std_oos_sharpe:   Optional[float]
    min_oos_sharpe:   Optional[float]
    pct_positive:     Optional[float]
    mean_overfitting: Optional[float]
    fold_reports:     List[WalkForwardFoldReportSchema]
    partition:        Dict[str, Any] = Field(default_factory=dict)


def _walk_forward_to_response(dsl: str, result,
                              partition: Optional[Dict[str, Any]] = None) -> WalkForwardResponse:
    """WalkForwardResult → WalkForwardResponse（/backtest/walk_forward 与
    /alphas/{id}/walk_forward 共用）。"""
    return WalkForwardResponse(
        partition        = partition or {},
        dsl              = result.dsl or dsl,
        n_folds          = result.n_folds,
        valid_folds      = getattr(result, "valid_folds", result.n_folds),
        mean_oos_sharpe  = result.mean_oos_sharpe,
        std_oos_sharpe   = result.std_oos_sharpe,
        min_oos_sharpe   = result.min_oos_sharpe,
        pct_positive     = result.pct_positive,
        mean_overfitting = result.mean_overfitting,
        fold_reports     = [WalkForwardFoldReportSchema(**r.to_dict()) for r in result.fold_reports],
    )


@router.post("/backtest/walk_forward", response_model=WalkForwardResponse, tags=["Backtest"])
def walk_forward_backtest(req: WalkForwardRequest) -> WalkForwardResponse:
    """
    Walk-Forward 多折验证：对 DSL 在滚动扩展窗口上运行 n_splits 次 IS+OOS 回测，
    返回各折汇总统计，量化 Alpha 的稳健性和过拟合程度。
    """
    from app.core.alpha_engine.signal_processor import SimulationConfig
    from app.core.backtest_engine.realistic_backtester import WalkForwardBacktester

    # Load full dataset — WalkForwardPartitioner handles splits internally
    # B-2：这三个参数此前写死为 20/120/42，请求里传的值被静默丢弃。
    full_data, _, _ = _resolve_dataset(
        req.dataset_name, req.dataset_start, req.dataset_end,
        req.n_tickers, req.n_days, req.seed, oos_ratio=0.0,
    )

    # Phase S.2：WF 的各折也只在 selection 段里滚，冻结 Test 段不参与。
    wf_data, _, partition = _three_way(full_data, req.dataset_name,
                                       "backtest/walk_forward")

    # B-1：数据不够是**调用方的请求问题**（4xx），不是服务端故障（5xx）。
    # 提前校验并给出可执行的修改建议，而不是让底层 ValueError 冒成 500。
    # 口径同步（S.2）：这里要按**切完之后**的可用天数校验 —— 按全量算会放过
    # 那些"总长够、但 selection 段不够"的请求，随后在引擎里冒成 500。
    n_available = len(next(iter(wf_data.values())))
    required    = req.min_train_days + req.n_splits * 30 + req.embargo_days
    if n_available < required:
        raise HTTPException(
            status_code=422,
            detail=(
                f"数据不足以做 Walk-Forward：三段切割后可用 {n_available} 个交易日"
                f"（总 {len(next(iter(full_data.values())))} 天，"
                f"最近一段已冻结为 holdout），需要 ≥{required}"
                f"（min_train={req.min_train_days} + "
                f"n_splits={req.n_splits}×30 + embargo={req.embargo_days}）。"
                f"请增大 n_days、减少 n_splits/min_train_days，或改用更长历史的 dataset_name。"
            ),
        )

    cfg = SimulationConfig(
        delay          = req.delay,
        portfolio_mode = req.portfolio_mode,
    )

    bt = WalkForwardBacktester(
        config         = cfg,
        n_splits       = req.n_splits,
        embargo_days   = req.embargo_days,
        min_train_days = req.min_train_days,
    )

    try:
        result = bt.run(req.dsl, wf_data)
    except ValueError as exc:
        # 参数/数据范围问题 → 422（可由调用方修正），不是服务端崩溃
        logger.warning("WalkForward 参数不可行: %s", exc)
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        logger.exception("WalkForwardBacktester failed")
        raise HTTPException(status_code=500, detail=str(exc))

    return _walk_forward_to_response(req.dsl, result, partition=partition)


# ---------------------------------------------------------------------------
# POST /api/alpha/save  — persist a manually-run backtest result
# ---------------------------------------------------------------------------

class SaveAlphaRequest(BaseModel):
    dsl:          str   = Field(...)
    hypothesis:   str   = Field("")
    sharpe:       float = Field(0.0)
    #: 审计决定 2：IC 均值与 IC-IR 分列；没给就是空，不是 0（手工保存没有样本与来源 → values_without_provenance）
    ic_ir:        Optional[float] = Field(None)
    ic_mean:      Optional[float] = Field(None)
    ann_turnover: float = Field(0.0)
    ann_return:   float = Field(0.0)


class SaveAlphaResponse(BaseModel):
    id:     int
    status: str


@router.post("/alpha/save", response_model=SaveAlphaResponse, tags=["Phase2"])
def alpha_save(
    req:   SaveAlphaRequest,
    store: AlphaStore = Depends(get_store),
) -> SaveAlphaResponse:
    """Persist a backtest result to the AlphaStore ledger."""
    from app.db.alpha_store import AlphaResult

    ar = AlphaResult(
        dsl          = req.dsl,
        hypothesis   = req.hypothesis or req.dsl[:60],
        sharpe       = req.sharpe,
        ann_return   = req.ann_return,
        ann_turnover = req.ann_turnover,
        ic_ir        = req.ic_ir,
        ic_mean      = req.ic_mean,
        status       = "candidate",
    )
    alpha_id = store.save(ar)
    return SaveAlphaResponse(id=alpha_id, status="saved")


# ---------------------------------------------------------------------------
# GET /api/datasets  — registry metadata (no data loading)
# ---------------------------------------------------------------------------

class DatasetInfoResponse(BaseModel):
    name:      str
    region:    str
    industry:  str
    provider:  str
    universe:  List[str]
    n_assets:  int
    start:     str


class DatasetsListResponse(BaseModel):
    datasets: List[DatasetInfoResponse]
    total:    int


@router.get("/datasets", response_model=DatasetsListResponse, tags=["Data"])
def list_datasets():
    """Return metadata for all registered datasets (no data loading)."""
    from app.core.data_engine.dataset_registry import _SPECS
    items = [
        DatasetInfoResponse(
            name     = spec.name,
            region   = spec.region,
            industry = spec.industry,
            provider = spec.provider,
            universe = spec.universe,
            n_assets = len(spec.universe),
            start    = spec.start,
        )
        for spec in _SPECS.values()
    ]
    # stable order: US broad first, then US sectors, then Crypto
    order = ["us_broad_large", "us_tech_large", "us_financials", "us_healthcare",
             "us_energy", "crypto_major", "crypto_alt"]
    items.sort(key=lambda x: order.index(x.name) if x.name in order else 99)
    return DatasetsListResponse(datasets=items, total=len(items))


# ---------------------------------------------------------------------------
# GET /api/datasets/{name}/fundamentals  — 基本面字段与披露时点（FE-10）
# ---------------------------------------------------------------------------

@router.get("/datasets/{name}/fundamentals", tags=["Data"])
def dataset_fundamentals(name: str):
    """
    该数据集的基本面字段清单、各字段覆盖率，以及每只票的**最近披露日**（这批数字从哪天之后
    可见）。只读本地已存的事实，不向 SEC / 行情源发任何请求，也不加载价格。

    `enabled=false` 时字段不会挂到数据集上（引用它们的表达式会报错）；本地若有以前同步的
    事实，状态仍然如实返回。
    """
    from app.config import settings
    from app.core.alpha_engine.fields import FIELD_NOTES, field_class
    from app.core.data_engine.dataset_registry import _SPECS
    from app.core.data_engine.fundamentals.service import fundamentals_dir, store_status
    from app.core.data_engine.fundamentals.store import FundamentalsStore

    if name not in _SPECS:
        raise HTTPException(status_code=404, detail=f"Unknown dataset '{name}'")
    spec = _SPECS[name]
    supported = spec.region == "US"
    status = (store_status(FundamentalsStore(fundamentals_dir(settings)), spec.universe)
              if supported else
              {"n_tickers": len(spec.universe), "n_with_facts": 0, "n_stale": 0,
               "coverage": {}, "tickers": [], "max_stale_days": None})
    return {
        "dataset": name,
        "supported": supported,                      # 基本面来自 SEC，只有美股有
        "enabled": bool(getattr(settings, "enable_fundamentals", False)) and supported,
        "identity_configured": "@" in str(getattr(settings, "edgar_user_agent", "") or ""),
        "visibility_rule": "披露日之后的第一个交易日起可见；超过 "
                           f"{status['max_stale_days'] or 200} 天没有新披露则置空",
        "fields": [{"name": f, "class": field_class(f), "note": note,
                    "coverage": status["coverage"].get(f)} for f, note in FIELD_NOTES.items()],
        **{k: status[k] for k in ("n_tickers", "n_with_facts", "n_stale", "tickers")},
    }


# ---------------------------------------------------------------------------
# GET /api/datasets/{name}/health  — data-quality check for a dataset
# ---------------------------------------------------------------------------

class DatasetHealthResponse(BaseModel):
    name:          str
    overall_score: float
    n_tickers:     int
    n_dates:       int
    n_gaps:        int
    n_spikes:      int
    n_zero_volume: int
    mean_nan_pct:  float
    notes:         List[str]
    #: 硬性条件的违反项；非空时不论综合分多少，数据都不可用于交易
    hard_failures: List[str] = []
    healthy:       Optional[bool] = None


@router.get("/datasets/{name}/health", response_model=DatasetHealthResponse, tags=["Data"])
def dataset_health(
    name:  str,
    start: str = Query("2020-01-01"),
    end:   str = Query("2024-01-01"),
):
    """
    Run a data-quality health check on the named dataset.
    Loads the dataset (uses cache after first call) and returns
    gap / spike / NaN statistics plus a composite [0, 1] health score.
    """
    from app.core.data_engine.dataset_registry import load_registry_dataset, check_dataset_health

    try:
        ds = load_registry_dataset(name, start=start, end=end)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Dataset load failed: {exc}")

    report = check_dataset_health(ds, min_score=0.0, warn_only=True)
    if report is None:
        # Health checker unavailable — return a neutral score
        close = ds.data.get("close")
        n_t = close.shape[1] if close is not None else 0
        n_d = close.shape[0] if close is not None else 0
        # 检查器不可用：报 0 分 + 不健康，而不是一个看起来正常的 1.0
        return DatasetHealthResponse(
            name=name, overall_score=0.0,
            n_tickers=n_t, n_dates=n_d,
            n_gaps=0, n_spikes=0, n_zero_volume=0,
            mean_nan_pct=0.0, notes=["Health checker unavailable"],
            hard_failures=["健康检查器不可用"], healthy=False,
        )

    nan_pct = float(report.nan_summary["nan_pct"].mean()) if not report.nan_summary.empty else 0.0

    return DatasetHealthResponse(
        name          = name,
        overall_score = float(report.overall_score),
        n_tickers     = int(report.n_tickers),
        n_dates       = int(report.n_dates),
        n_gaps        = len(report.gaps),
        n_spikes      = len(report.spikes),
        n_zero_volume = len(report.zero_volume),
        mean_nan_pct  = float(nan_pct),
        notes         = list(report.notes),
        hard_failures = list(report.hard_failures),
        healthy       = not report.hard_failures,
    )


# ---------------------------------------------------------------------------
# GET /api/regime  — Task 4.1 市场状态识别
# ---------------------------------------------------------------------------

class RegimeResponse(BaseModel):
    dataset:       str
    regime:        str                    # "bull" | "bear" | "sideways" | "high_vol"
    as_of:         str                    # 最近有效交易日
    counts:        Dict[str, int]         # 各 Regime 天数统计
    trend_window:  int
    vol_window:    int
    recent_labels: List[str]              # 最近 20 个交易日的标签（前端迷你时间线用）


@router.get("/regime", response_model=RegimeResponse, tags=["Data"])
def market_regime(
    dataset_name: str = Query("us_tech_large", description=_DATASET_FIELD_DESC),
    start:        str = Query("2020-01-01"),
    end:          str = Query("2024-01-01"),
    trend_window: int = Query(60, ge=20, le=252),
    vol_window:   int = Query(20, ge=5, le=120),
):
    """
    Task 4.1：对数据集的等权市场收益做 Regime 识别。

    市场收益 = 数据集内所有资产 close 日收益的等权均值。
    加载失败直接返回 502（不做合成数据静默降级）。
    """
    from app.core.data_engine.dataset_registry import load_registry_dataset
    from app.core.data_engine.regime_detector import RegimeDetector

    try:
        ds = load_registry_dataset(dataset_name, start=start, end=end)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Dataset load failed: {exc}")

    close = ds.data.get("close")
    if close is None or close.empty:
        raise HTTPException(status_code=500, detail="Dataset has no close prices")

    market_ret = close.pct_change().mean(axis=1).dropna()

    try:
        det = RegimeDetector(trend_window=trend_window, vol_window=vol_window)
        det.fit(market_ret)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    labels = det.predict().dropna()
    recent = [str(v) for v in labels.iloc[-20:].tolist()]

    return RegimeResponse(
        dataset       = dataset_name,
        regime        = det.current_regime(),
        as_of         = str(labels.index[-1].date()) if len(labels) else "",
        counts        = det.regime_counts(),
        trend_window  = trend_window,
        vol_window    = vol_window,
        recent_labels = recent,
    )


# ===========================================================================
# Phase 5 (Task 5.4) — 因子生命周期管理端点
# ===========================================================================

class DashboardRowSchema(BaseModel):
    alpha_id:        int
    dsl:             str
    status:          str
    sharpe:          float
    n_ic_days:       int
    latest_ic:       Optional[float]
    latest_date:     Optional[str]
    rolling_mean_ic: Optional[float]
    rolling_ic_ir:   Optional[float]
    consecutive_neg: int
    has_alert:       bool
    allowed_next:    List[str]


class DashboardResponse(BaseModel):
    rows:     List[DashboardRowSchema]
    n_alerts: int


class ICHistoryPoint(BaseModel):
    date:            str
    realized_ic:     float
    realized_return: float
    clock_version:   str = "c1"     # 2026-10-22 D14：c1 的 IC 是另一种标签，展示时分开


class ICHistoryResponse(BaseModel):
    alpha_id: int
    points:   List[ICHistoryPoint]
    rolling_mean_ic: Optional[float]
    rolling_ic_ir:   Optional[float]
    current_clock:   str = ""        # 滚动统计只用这个时钟的点（前端按它把新旧时钟分两条线）


class StatusPatchRequest(BaseModel):
    status: str = Field(..., description="目标状态：candidate/validated/paper/active/decaying/retired/superseded")


class StatusPatchResponse(BaseModel):
    alpha_id:     int
    old_status:   str
    new_status:   str
    allowed_next: List[str]


class RetrainResponse(BaseModel):
    alpha_id:   int
    new_dsl:    str
    changed:    bool
    metrics:    Dict[str, Any]


def _nan_to_none(v: float) -> Optional[float]:
    return None if (v is None or (isinstance(v, float) and np.isnan(v))) else float(v)


@router.get("/alphas/dashboard", response_model=DashboardResponse, tags=["Lifecycle"])
def alphas_dashboard(store: AlphaStore = Depends(get_store)) -> DashboardResponse:
    """Task 5.4：全部非终态因子的监控摘要（滚动 IC-IR / 衰减告警 / 合法流转）。"""
    from app.core.monitor.alpha_monitor import AlphaMonitor

    rows = AlphaMonitor(store).get_dashboard()
    return DashboardResponse(
        rows=[
            DashboardRowSchema(
                alpha_id        = r.alpha_id,
                dsl             = r.dsl,
                status          = r.status,
                sharpe          = r.sharpe,
                n_ic_days       = r.n_ic_days,
                latest_ic       = _nan_to_none(r.latest_ic),
                latest_date     = r.latest_date,
                rolling_mean_ic = _nan_to_none(r.rolling_mean_ic),
                rolling_ic_ir   = _nan_to_none(r.rolling_ic_ir),
                consecutive_neg = r.consecutive_neg,
                has_alert       = r.has_alert,
                allowed_next    = r.allowed_next,
            )
            for r in rows
        ],
        n_alerts=sum(1 for r in rows if r.has_alert),
    )


@router.get("/alphas/{alpha_id}/ic_history", response_model=ICHistoryResponse, tags=["Lifecycle"])
def alpha_ic_history(
    alpha_id: int,
    limit:    int = Query(250, ge=1, le=2000),
    store:    AlphaStore = Depends(get_store),
) -> ICHistoryResponse:
    """Task 5.4：因子逐日 realized IC 历史（升序）。"""
    from app.core.monitor.alpha_monitor import AlphaMonitor

    if store.get_by_id(alpha_id) is None:
        raise HTTPException(status_code=404, detail=f"Alpha id={alpha_id} 不存在")

    hist = store.get_ic_history(alpha_id, limit=limit, all_clocks=True)   # 展示全部（每行带时钟版本）
    monitor = AlphaMonitor(store)
    from app.core.data_engine.input_identity import clock_version
    cur = clock_version()
    ics  = [h.realized_ic for h in hist if (h.clock_version or "c1") == cur]   # 滚动统计只用当前时钟
    roll = ics[-monitor.rolling_window:]
    return ICHistoryResponse(
        alpha_id = alpha_id,
        points   = [
            ICHistoryPoint(
                date            = str(h.date),
                realized_ic     = h.realized_ic,
                realized_return = h.realized_return,
                clock_version   = h.clock_version or "c1",
            )
            for h in hist
        ],
        rolling_mean_ic = _nan_to_none(float(np.mean(roll))) if roll else None,
        rolling_ic_ir   = _nan_to_none(monitor._ic_ir(roll)),
        current_clock   = cur,
    )


@router.patch("/alphas/{alpha_id}/status", response_model=StatusPatchResponse, tags=["Lifecycle"])
def alpha_patch_status(
    alpha_id: int,
    req:      StatusPatchRequest,
    store:    AlphaStore = Depends(get_store),
) -> StatusPatchResponse:
    """Task 5.4：流转因子状态（经 alpha_lifecycle 状态机校验，非法流转返回 409）。"""
    from app.db.alpha_lifecycle import IllegalTransition, allowed_next

    record = store.get_by_id(alpha_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Alpha id={alpha_id} 不存在")
    old_status = record.status

    try:
        updated = store.update_status(alpha_id, req.status)
    except IllegalTransition as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    return StatusPatchResponse(
        alpha_id     = alpha_id,
        old_status   = old_status,
        new_status   = updated.status,
        allowed_next = allowed_next(updated.status),
    )


@router.post("/alphas/{alpha_id}/retrain", response_model=RetrainResponse, tags=["Lifecycle"])
def alpha_retrain(
    alpha_id:      int,
    pop_size:      int = Query(10, ge=5, le=100),
    n_generations: int = Query(2,  ge=1, le=20),
    dataset_name:  str = Query("", description=_DATASET_FIELD_DESC),
    store:         AlphaStore = Depends(get_store),
) -> RetrainResponse:
    """
    Task 5.4：以该因子当前 DSL 为种子重跑 OptimizationWorkflow（小预算），
    更新记录指标。受全局 GP 锁保护（忙时 429）。
    """
    from app.core.workflows.alpha_workflows import OptimizationWorkflow

    record = store.get_by_id(alpha_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Alpha id={alpha_id} 不存在")

    _acquire_gp_slot()
    try:
        full, _, _ = _resolve_dataset(
            dataset_name, "2021-01-01", "2024-01-01",
            n_tickers=20, n_days=180, seed=42, oos_ratio=0.0,
        )
        # Phase S.2：重训是一次再选择，冻结段同样不可见。
        dataset, _, _ = _three_way(full, dataset_name, "alphas/retrain")
        wf = OptimizationWorkflow(
            pop_size        = pop_size,
            n_generations   = n_generations,
            n_optuna_trials = 0,
            n_mutations     = 4,
        )
        result = wf.run(dsl=record.dsl, dataset=dataset)
    except Exception as exc:
        logger.exception("alpha_retrain failed for id=%d", alpha_id)
        raise HTTPException(status_code=500, detail=str(exc))
    finally:
        _gp_lock.release()

    # 回写最新指标（不改状态——是否采用新版本是运营决策）
    m = result.metrics
    try:
        with store._Session() as session:                       # noqa: SLF001
            rec = session.get(type(record), alpha_id)
            rec.sharpe       = float(m.get("is_sharpe") or 0.0)
            rec.ann_return   = float(m.get("is_return") or 0.0)
            for k, v in from_workflow_metrics(m, source="api/alpha_retrain").items():   # 审计决定 2
                setattr(rec, k, v)
            rec.ann_turnover = float(m.get("is_turnover") or 0.0)
            session.commit()
    except Exception:
        logger.warning("alpha_retrain: metrics write-back failed for id=%d", alpha_id)

    return RetrainResponse(
        alpha_id = alpha_id,
        new_dsl  = result.best_dsl,
        changed  = result.best_dsl.strip() != record.dsl.strip(),
        metrics  = {k: v for k, v in m.items() if isinstance(v, (int, float, str, bool))},
    )


@router.get("/alphas/{alpha_id}/walk_forward", response_model=WalkForwardResponse, tags=["Lifecycle"])
def alpha_walk_forward(
    alpha_id:     int,
    n_splits:     int = Query(5, ge=2, le=10),
    embargo_days: int = Query(20, ge=0, le=60),
    dataset_name: str = Query("", description=_DATASET_FIELD_DESC),
    store:        AlphaStore = Depends(get_store),
) -> WalkForwardResponse:
    """Task 5.4：对已存因子的 DSL 跑 Walk-Forward 多折验证。"""
    record = store.get_by_id(alpha_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Alpha id={alpha_id} 不存在")

    from app.core.backtest_engine.realistic_backtester import WalkForwardBacktester
    from app.core.alpha_engine.signal_processor import SimulationConfig

    full, _, _ = _resolve_dataset(
        dataset_name, "2021-01-01", "2024-01-01",
        n_tickers=20, n_days=400, seed=42, oos_ratio=0.0,
    )
    # Phase S.2：与 /backtest/walk_forward 同口径 —— 冻结段不参与各折。
    dataset, _, partition = _three_way(full, dataset_name, "alphas/walk_forward")
    try:
        wf_bt  = WalkForwardBacktester(
            config       = SimulationConfig(),
            n_splits     = n_splits,
            embargo_days = embargo_days,
        )
        result = wf_bt.run(record.dsl, dataset)
    except Exception as exc:
        logger.exception("alpha_walk_forward failed for id=%d", alpha_id)
        raise HTTPException(status_code=500, detail=str(exc))

    return _walk_forward_to_response(record.dsl, result, partition=partition)


# ---------------------------------------------------------------------------
# POST /api/alphas/{id}/validate — 运行验证门，通过则 CANDIDATE→VALIDATED（Phase 9.3）
# ---------------------------------------------------------------------------

class ValidateResponse(BaseModel):
    alpha_id:   int
    passed:     bool
    new_status: str                       # 通过=validated；否则维持原状态
    result:     dict                      # ValidationResult.to_dict()


@router.post("/alphas/{alpha_id}/validate", response_model=ValidateResponse, tags=["Lifecycle"])
def alpha_validate(
    alpha_id:     int,
    dataset_name: str = Query("us_tech_large", description=_DATASET_FIELD_DESC),
    dataset_start: str = Query("2021-01-01"),
    dataset_end:   str = Query("2024-01-01"),
    n_trials:     Optional[int] = Query(
        None, ge=1, description="产生该候选试过的策略总数，用于 DSR 去膨胀。"
                                "不传 = 用全局试验台账的累计数（外部审查 2026-10-18 F05：此前默认 1）"),
    store:        AlphaStore = Depends(get_store),
) -> ValidateResponse:
    """
    对 CANDIDATE 因子运行自动验证门（WalkForward 全折为正 + DSR>0.90，真实数据）。
    通过则经状态机升 VALIDATED；未通过维持 candidate 并返回原因。
    """
    from app.db.alpha_lifecycle import IllegalTransition
    from app.core.lifecycle.validation_gate import ValidationGate
    from app.core.data_engine.dataset_registry import load_registry_dataset

    record = store.get_by_id(alpha_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Alpha id={alpha_id} 不存在")
    if str(record.status) != "candidate":
        raise HTTPException(
            status_code=409,
            detail=f"仅 CANDIDATE 可运行验证门，当前状态={record.status}",
        )
    try:
        ds = load_registry_dataset(dataset_name, start=dataset_start, end=dataset_end)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"真实数据集加载失败：{exc}")

    result = ValidationGate().evaluate(record.dsl, ds.data, n_trials=n_trials,
                                       dataset_key=dataset_name)
    new_status = record.status
    if result.passed:
        try:
            store.update_status(alpha_id, "validated")
            new_status = "validated"
        except IllegalTransition as exc:
            raise HTTPException(status_code=409, detail=str(exc))

    return ValidateResponse(
        alpha_id=alpha_id, passed=result.passed,
        new_status=new_status, result=result.to_dict(),
    )


# ---------------------------------------------------------------------------
# 人工审批工作流（Phase 9.4）——默认模式：agent 走到 VALIDATED，用户只批准/拒绝
# ---------------------------------------------------------------------------

class ApprovalRequest(BaseModel):
    reason: str = Field("", max_length=1000)
    actor:  str = Field("human", max_length=64)


class ApprovalResponse(BaseModel):
    alpha_id:   int
    decision:   str
    new_status: str


class PendingItem(BaseModel):
    alpha_id:   int
    dsl:        str
    hypothesis: str
    sharpe:     float
    #: 审计决定 2：只放统一口径的 IC-IR；没有 → None（旧行原值保留，状态 legacy_unknown）
    ic_ir:      Optional[float] = None
    ic_mean:    Optional[float] = None
    ic_status:  str = "legacy_unknown"
    #: 表达式用到的基本面字段（name / class / note）；只用价格的因子为空
    sparse_fields:   List[dict] = []
    #: 用到基本面字段时附上可见规则 —— 批准的人应当知道这些数字从哪天起才算"已知"
    visibility_rule: Optional[str] = None


class DecisionItem(BaseModel):
    decision:    str
    from_status: str
    to_status:   str
    reason:      str
    actor:       str
    decided_at:  str


@router.get("/alphas/pending", response_model=List[PendingItem], tags=["Lifecycle"])
def alphas_pending(store: AlphaStore = Depends(get_store)) -> List[PendingItem]:
    """待审批队列：VALIDATED 且等待人工 approve/reject 的候选（FE-9 用）。"""
    from app.core.alpha_engine.fields import fundamental_fields_used
    from app.core.data_engine.fundamentals.panels import MAX_STALE_DAYS

    rule = f"披露日之后的第一个交易日起可见；超过 {MAX_STALE_DAYS} 天没有新披露则置空"
    rows = store.query(status="validated", limit=500)
    out: List[PendingItem] = []
    for r in rows:
        try:
            sparse = fundamental_fields_used(r.dsl)
        except ValueError as exc:
            # 库里有一条解析不了的表达式不该让整个审批队列打不开；但要留痕
            logger.warning("[pending] 因子 #%s 的表达式解析失败，字段信息留空: %s", r.id, exc)
            sparse = []
        out.append(PendingItem(
            alpha_id=r.id, dsl=r.dsl, hypothesis=r.hypothesis or "",
            sharpe=r.sharpe or 0.0, ic_ir=r.ic_ir, ic_mean=r.ic_mean, ic_status=ic_status_of(r)["status"],
            sparse_fields=sparse, visibility_rule=rule if sparse else None,
        ))
    return out


@router.post("/alphas/{alpha_id}/approve", response_model=ApprovalResponse, tags=["Lifecycle"])
def alpha_approve(
    alpha_id: int,
    req:      ApprovalRequest = ApprovalRequest(),
    store:    AlphaStore = Depends(get_store),
) -> ApprovalResponse:
    """批准 VALIDATED→PAPER（默认模式的人工决策点）。仅 VALIDATED 可批准。"""
    from app.db.alpha_lifecycle import IllegalTransition

    record = store.get_by_id(alpha_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Alpha id={alpha_id} 不存在")
    if str(record.status) != "validated":
        raise HTTPException(status_code=409, detail=f"仅 VALIDATED 可批准，当前={record.status}")
    from_status = str(record.status)
    try:
        store.update_status(alpha_id, "paper")
    except IllegalTransition as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    store.record_decision(alpha_id, "approve", from_status, "paper", req.reason, req.actor)
    return ApprovalResponse(alpha_id=alpha_id, decision="approve", new_status="paper")


@router.post("/alphas/{alpha_id}/reject", response_model=ApprovalResponse, tags=["Lifecycle"])
def alpha_reject(
    alpha_id: int,
    req:      ApprovalRequest = ApprovalRequest(),
    store:    AlphaStore = Depends(get_store),
) -> ApprovalResponse:
    """拒绝 → RETIRED（带原因存入谱系）。可拒绝 CANDIDATE 或 VALIDATED。"""
    from app.db.alpha_lifecycle import IllegalTransition

    record = store.get_by_id(alpha_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Alpha id={alpha_id} 不存在")
    if str(record.status) not in ("candidate", "validated"):
        raise HTTPException(
            status_code=409, detail=f"仅 CANDIDATE/VALIDATED 可拒绝，当前={record.status}")
    from_status = str(record.status)
    try:
        store.update_status(alpha_id, "retired")
    except IllegalTransition as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    store.record_decision(alpha_id, "reject", from_status, "retired", req.reason, req.actor)
    return ApprovalResponse(alpha_id=alpha_id, decision="reject", new_status="retired")


@router.get("/alphas/{alpha_id}/decisions", response_model=List[DecisionItem], tags=["Lifecycle"])
def alpha_decisions(alpha_id: int, store: AlphaStore = Depends(get_store)) -> List[DecisionItem]:
    """某因子的审批谱系（append-only）。"""
    return [DecisionItem(
        decision=d.decision, from_status=d.from_status, to_status=d.to_status,
        reason=d.reason or "", actor=d.actor or "", decided_at=str(d.decided_at),
    ) for d in store.get_decisions(alpha_id)]


# ---------------------------------------------------------------------------
# Phase PM.7：策略配置一等实体（审批对象从"因子"升为"组合策略配置"）
# ---------------------------------------------------------------------------

class StrategyDecisionRequest(BaseModel):
    reason: str = ""
    actor:  str = "human"
    spec_hash: str = ""
    activate: bool = False          # approve 时是否同时置 active（开始交易该配置）


@router.post("/strategies/propose", tags=["Strategy"])
def strategy_propose(store: AlphaStore = Depends(get_store),
                     sstore=Depends(get_strategy_store)) -> dict:
    """
    从当前 PAPER/ACTIVE 因子构建一份**策略配置**（边际准入+合成+策略门+风控+换手），
    存为 proposed，返回配置。无可用因子 → 400。
    """
    from app.core.portfolio_manager import propose_from_paper_factors
    from app.core.data_engine.dataset_registry import load_registry_dataset
    from app.db.strategy_store import StrategyStore
    from app.config import settings
    from app.core.data_engine.data_partitioner import FrozenBoundaryError
    from app.core.data_engine.research_context import open_research
    ds = load_registry_dataset(settings.paper_dataset,
                               start=settings.paper_start, end=settings.paper_end).data
    # 外部审查 2026-10-18 F03：边际筛选、权重拟合与策略门此前拿的是**完整**面板（含冻结 Test 段）。
    # 提案属于选择流程，只许看选择段。有冻结边界却切不出来 → 拒绝（退回全量就是把 Test 段交出去）；
    # 数据太短、根本没有 Test 段 → 与其它入口同一口径：全量研究并留痕。
    # 复审 2026-10-19 N09-c：与其它入口同一个研究上下文（同一套切法与兜底）
    try:
        ctx = open_research(ds, settings.paper_dataset, "proposal")
    except FrozenBoundaryError as exc:
        raise HTTPException(status_code=422, detail=f"切不出研究窗口，拒绝用全量数据提案：{exc}")
    with ctx.active():
        cfg = propose_from_paper_factors(store, ctx.selection, aum=float(settings.paper_aum))
    if cfg is None:
        raise HTTPException(status_code=400, detail="无 PAPER/ACTIVE 因子，无法构建策略配置")
    sid = sstore.save(cfg)
    return StrategyStore.to_dict(sstore.get(sid))


@router.get("/strategies/pending", tags=["Strategy"])
def strategy_pending(sstore=Depends(get_strategy_store)) -> List[dict]:
    """待实验准入及待批准的策略配置队列。"""
    from app.db.strategy_store import StrategyStore
    return [StrategyStore.to_dict(r) for state in ("pending_admit", "proposed")
            for r in sstore.query(status=state, limit=200)]


@router.get("/strategies", tags=["Strategy"])
def strategy_list(status: Optional[str] = Query(None), limit: int = Query(100),
                  sstore=Depends(get_strategy_store)) -> List[dict]:
    """列出策略配置（可按 status 过滤：proposed/approved/active/retired/rejected）。"""
    from app.db.strategy_store import StrategyStore
    return [StrategyStore.to_dict(r) for r in sstore.query(status=status, limit=limit)]


@router.get("/strategies/{sid}", tags=["Strategy"])
def strategy_get(sid: int, sstore=Depends(get_strategy_store)) -> dict:
    """某策略配置详情 + 审批谱系。"""
    from app.db.strategy_store import StrategyStore
    rec = sstore.get(sid)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Strategy id={sid} 不存在")
    d = StrategyStore.to_dict(rec)
    d["decisions"] = [{"decision": x.decision, "from_status": x.from_status,
                       "to_status": x.to_status, "reason": x.reason or "",
                       "actor": x.actor or "", "decided_at": str(x.decided_at)}
                      for x in sstore.get_decisions(sid)]
    return d


@router.get("/research/aum-pair", tags=["Strategy"])
def aum_pair_summary() -> dict:
    """资金规模配对观察。读取已核对的账本，隔离交易操作及审批。"""
    from app.config import settings
    from tools.research.aum_runtime import dashboard
    try:
        return dashboard(settings)
    except Exception as exc:
        raise HTTPException(status_code=409, detail="资金规模账本或登记异常，请核对研究告警与最近联合快照") from exc


@router.get("/strategies/{sid}/forward-performance", tags=["Strategy"])
def strategy_forward_performance(sid: int, sstore=Depends(get_strategy_store)) -> list:
    """读取正式结算结果。沿用账本对费用、对账和修订的发布判断。"""
    from sqlalchemy import inspect
    from app.db.forward_record import ForwardRecordStore
    if sstore.get(sid) is None:
        raise HTTPException(status_code=404, detail=f"Strategy id={sid} 不存在")
    if not inspect(sstore._engine).has_table("forward_days"):
        return []
    store = ForwardRecordStore(read_engine=sstore._engine)
    return [{"decision_date": r["decision_date"], "outcome_date": r["outcome_date"],
             "status": r["performance_status"], "missing": r["performance_missing"],
             "observed_slice_change": r["observed_slice_change"],
             "broker_return": r["net_return"]["broker"] if r["net_return"] else None,
             "pending_revision_ids": r["pending_revision_ids"]}
            for r in store.formal_performance(sid)]


@router.post("/strategies/{sid}/admit", tags=["Strategy"])
def strategy_admit(sid: int, req: StrategyDecisionRequest, sstore=Depends(get_strategy_store)) -> dict:
    """实验候选单份准入，生成待人审策略。"""
    from app.db.strategy_store import StrategyStore, IllegalStrategyTransition
    if req.activate:
        raise HTTPException(status_code=409, detail="实验准入与启动分步办理")
    try:
        sstore.apply_transitions([(sid, "proposed", "admit", req.reason, req.actor, req.spec_hash)])
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except IllegalStrategyTransition as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return StrategyStore.to_dict(sstore.get(sid))


@router.post("/strategies/{sid}/approve", tags=["Strategy"])
def strategy_approve(sid: int, req: StrategyDecisionRequest = StrategyDecisionRequest(),
                     sstore=Depends(get_strategy_store),
                     store: AlphaStore = Depends(get_store)) -> dict:
    """
    批准一份策略配置 proposed→approved；`activate=True` 时接着进入 **paper_running**（纸交易、收集前向证据）。
    2026-10-22 用户核验 C6：开始收集证据**不需要**证据，也**不代表**已验证 —— 已验证是另一个状态
    （`POST /strategies/{sid}/verify`，必须过预登记的验证门，没有开关可以绕过）。
    """
    from app.db.strategy_store import StrategyStore, IllegalStrategyTransition
    rec = sstore.get(sid)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Strategy id={sid} 不存在")
    if str(rec.status) != "proposed":
        raise HTTPException(status_code=409, detail=f"仅 proposed 可批准，当前={rec.status}")
    # 2026-10-25 审计：批准时按规格里冻结的校验政策核对表达式（没有凭据的旧规格不追认 —— 重新提案）
    from app.core.alpha_engine.validation_policy import check_frozen
    from app.core.portfolio_manager.executable_spec import approved_spec
    spec = approved_spec(rec)
    problems = check_frozen(spec) if spec is not None else []
    if problems:
        raise HTTPException(status_code=409, detail="表达式校验不通过，不能批准：" + "; ".join(problems))
    # 外部审查 2026-10-18 F14：批准 / 退役旧的 / 开始运行 / 谱系，**一个事务**
    approve = [(sid, "approved", "approve", req.reason, req.actor, req.spec_hash)]
    try:
        if req.activate:
            _start(sstore, sid, req, "paper_running", before=approve)
        else:
            sstore.apply_transitions(approve)
    except IllegalStrategyTransition as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return StrategyStore.to_dict(sstore.get(sid))


def _start(sstore, sid: int, req, target: str, before=None) -> list:
    """
    同一时刻只运行一份策略：开始运行新版本时，正在运行的旧版本一并退役（留谱系）。
    2026-10-25 审计 R7：选出当前运行者、退役、启动、谱系在**同一个**加了写锁的事务里（`StrategyStore.start_running`）；
    此前在事务之外先查运行者，两个并发请求都读到"没有运行策略"，留下两份 paper_running。
    """
    note = ("工程联调：在模拟账户交易，前向证据与正式天数都不计" if target == "integration"
            else "开始纸交易、收集前向证据 —— **未验证**")
    from app.db.experiment import experimental
    from app.db.strategy_store import IllegalStrategyTransition
    scoped = experimental(sstore.get(sid))
    if scoped and (before or not req.reason.strip()):
        raise IllegalStrategyTransition("实验策略请单独审批并填写操作理由")
    proof = {"expected_hash": req.spec_hash} if scoped else {}
    return sstore.start_running(sid, target, f"{req.reason} | {note}".strip(" |"), req.actor,
                                before=before, **proof)


def _active_gate(rec, sid: int):
    # 复审 2026-10-19 N05-d：按这份策略**预登记**的验证设计判（门槛取登记时的，不现读 settings），
    # 只用登记之后、同一规格的 forward 证据（replay / 联调期的不算）
    from app.core.lifecycle.validation_design import check_registered_activation
    from app.db.evidence_store import EvidenceStore
    spec_h = json.loads(rec.verdict or "{}").get("spec_hash", "")
    rows = EvidenceStore().strategy_forward_ic(sid, spec_h) if spec_h else []
    return check_registered_activation(rec, rows)


@router.post("/strategies/{sid}/activate", tags=["Strategy"])
def strategy_activate(sid: int, req: StrategyDecisionRequest = StrategyDecisionRequest(),
                      sstore=Depends(get_strategy_store)) -> dict:
    """approved / integration → **paper_running**（开始纸交易、收集证据；未验证）。正在运行的旧版本同一事务退役。"""
    from app.db.strategy_store import StrategyStore, IllegalStrategyTransition
    rec = sstore.get(sid)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Strategy id={sid} 不存在")
    if str(rec.status) not in ("approved", "integration"):
        raise HTTPException(status_code=409, detail=f"仅 approved / integration 可开始纸交易，当前={rec.status}")
    try:
        _start(sstore, sid, req, "paper_running")
    except IllegalStrategyTransition as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return StrategyStore.to_dict(sstore.get(sid))


@router.post("/strategies/{sid}/integration", tags=["Strategy"])
def strategy_integration(sid: int, req: StrategyDecisionRequest = StrategyDecisionRequest(),
                         sstore=Depends(get_strategy_store)) -> dict:
    """approved → **integration**（工程联调：人工监督下在模拟账户交易；前向证据与正式天数都不计）。"""
    from app.db.strategy_store import StrategyStore, IllegalStrategyTransition
    rec = sstore.get(sid)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Strategy id={sid} 不存在")
    if str(rec.status) != "approved":
        raise HTTPException(status_code=409, detail=f"仅 approved 可进入联调，当前={rec.status}")
    try:
        _start(sstore, sid, req, "integration")
    except IllegalStrategyTransition as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return StrategyStore.to_dict(sstore.get(sid))


@router.post("/strategies/{sid}/verify", tags=["Strategy"])
def strategy_verify(sid: int, req: StrategyDecisionRequest = StrategyDecisionRequest(),
                    sstore=Depends(get_strategy_store)) -> dict:
    """
    paper_running → **verified_active**：只能经验证门 —— 这份策略预登记的设计 + 同规格、登记之后的 forward 证据。
    门没过 → 409，状态不动。**没有配置开关可以绕过**（2026-10-22 用户核验 C6；`tr_enforce_active_gate` 已不起作用）。
    """
    from app.db.strategy_store import StrategyStore, IllegalStrategyTransition
    rec = sstore.get(sid)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Strategy id={sid} 不存在")
    if str(rec.status) != "paper_running":
        raise HTTPException(status_code=409, detail=f"仅 paper_running 可申请验证，当前={rec.status}")
    from app.db.experiment import experimental
    if experimental(rec) and not req.reason.strip():
        raise HTTPException(status_code=409, detail="请填写验证申请理由")
    ok, detail = _active_gate(rec, sid)
    if not ok:
        raise HTTPException(status_code=409,
                            detail=f"验证门未过：{'; '.join(detail.get('reasons', []))}（n={detail.get('n_days')}）")
    try:
        sstore.apply_transitions([(sid, "verified_active", "verify",
                                   (req.reason + f" | 验证门过：n={detail.get('n_days')} "
                                    f"t={detail.get('ic_tstat')}").strip(" |"), req.actor, req.spec_hash)])
    except IllegalStrategyTransition as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return StrategyStore.to_dict(sstore.get(sid))


@router.post("/strategies/{sid}/reject", tags=["Strategy"])
def strategy_reject(sid: int, req: StrategyDecisionRequest = StrategyDecisionRequest(),
                    sstore=Depends(get_strategy_store)) -> dict:
    """拒绝一份策略配置 proposed→rejected（带原因存谱系）。"""
    from app.db.strategy_store import StrategyStore, IllegalStrategyTransition
    rec = sstore.get(sid)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Strategy id={sid} 不存在")
    try:
        sstore.apply_transitions([(sid, "rejected", "reject", req.reason, req.actor)])
    except IllegalStrategyTransition as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return StrategyStore.to_dict(sstore.get(sid))


# ---------------------------------------------------------------------------
# FE-TR：交易现实面板数据源（Phase TR 可视化前置）
# ---------------------------------------------------------------------------

@router.get("/portfolio/diagnostics", tags=["Strategy"])
def portfolio_diagnostics(limit: int = Query(20)) -> List[dict]:
    """
    最近 N 轮 `run_portfolio` 的运行诊断（交易现实/T3账户/门分级/风控/换手/衰减）。
    此前这些只进日志、前端看不见——FE-TR 的数据源。
    """
    from app.db.diagnostics_store import DiagnosticsStore
    return DiagnosticsStore().recent(limit=limit)


@router.get("/trading/status", tags=["Strategy"])
def trading_status() -> dict:
    """
    交易现实的**配置与连通性**快照（轻量，不加载数据集）：价格源、券商档、账户口径、
    OpenD 是否可连、TR.4 门开关。供 FE-TR 顶部状态条。
    """
    import socket
    from app.config import settings

    host = getattr(settings, "moomoo_host", "127.0.0.1")
    port = int(getattr(settings, "moomoo_port", 11111))
    opend_up = False
    s = socket.socket(); s.settimeout(1.0)
    try:
        s.connect((host, port)); opend_up = True
    except Exception:
        opend_up = False
    finally:
        try: s.close()
        except Exception: pass

    return {
        "price_source":   getattr(settings, "price_source", "yahoo"),
        "same_source":    getattr(settings, "price_source", "yahoo") == "moomoo",  # 研究/执行同源?
        "moomoo":         {"host": host, "port": port, "opend_reachable": opend_up},
        "broker":         getattr(settings, "trading_broker", "moomoo_us"),
        "account_type":   getattr(settings, "trading_account_type", "margin"),
        "allow_short":    bool(getattr(settings, "trading_allow_short", False)),
        "paper_aum":      float(getattr(settings, "paper_aum", 0.0)),
        "paper_dataset":  getattr(settings, "paper_dataset", ""),
        "execution_mode": getattr(settings, "execution_mode", "off"),   # Phase 12：off | moomoo_paper
        "gates": {                       # TR.4 门开关——让人一眼看出门是否在真拦
            "experiment_mode":     bool(getattr(settings, "tr_experiment_mode", True)),
            # 2026-10-22 C6：→verified_active 永远要过验证门，没有开关
            "verify_requires_gate": True,
            "min_forward_days":    int(getattr(settings, "tr_min_forward_days", 60)),
            "min_ic_tstat":        float(getattr(settings, "tr_min_ic_tstat", 2.0)),
            "factor_gate_mode":    getattr(settings, "factor_gate_mode", "leak"),
        },
    }


# ---------------------------------------------------------------------------
# Phase 12：执行层（moomoo 纸交易）—— 状态 / 对账 / 一键全平 / 保真度
# ---------------------------------------------------------------------------
#
# 本服务零认证且只绑回环地址（审计 #10）。全平与解除熔断是**影响资金的人工动作**，
# 因此是两步：先 arm 拿一次性令牌（120 秒有效），再 confirm 带上令牌、操作人与原因。
# 单次误触的 POST 不会触发任何券商动作。

_EXEC_TOKEN_TTL_S = 120
_exec_tokens: Dict[str, tuple] = {}
_exec_tokens_lock = Lock()


def get_gateway_factory():
    """依赖注入点：返回一个 () -> BrokerGateway。测试用 dependency_overrides 替换。"""
    from app.core.execution.broker_gateway import make_gateway_from_settings
    return make_gateway_from_settings


def get_open_price_loader():
    """依赖注入点：(start, end) -> 开盘价宽表。默认从 paper 数据集加载。"""
    def _load(start: str, end: str) -> pd.DataFrame:
        from app.config import settings
        from app.core.data_engine.dataset_registry import load_registry_dataset
        return load_registry_dataset(settings.paper_dataset, start=start, end=end,
                                     health_check=False).data["open"]
    return _load


class ExecActionRequest(BaseModel):
    actor:  str = Field(..., min_length=1, max_length=64, description="操作人（写进审计日志）")
    reason: str = Field(..., min_length=1, max_length=500, description="原因（写进审计日志）")


class KillSwitchConfirmRequest(ExecActionRequest):
    token: str = Field(..., min_length=8, max_length=64)


def _open_gateway(factory):
    from app.core.execution.broker_gateway import BrokerError, LiveTradingRefused
    try:
        return factory()
    except LiveTradingRefused as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except BrokerError as exc:
        raise HTTPException(status_code=502, detail=f"券商不可用：{exc}")


def get_opend_probe():
    """依赖注入点：(host, port) -> OpenD 是否在监听。测试用 dependency_overrides 替换。"""
    from app.core.execution.broker_gateway import opend_reachable
    return opend_reachable


@router.post("/execution/preflight", tags=["Execution"])
def execution_preflight(factory=Depends(get_gateway_factory),
                        probe=Depends(get_opend_probe)) -> dict:
    """
    上线预检：执行模式 / 调度开关 / 活数据不在云盘 / 日历 / OpenD / 模拟账户 / 资金对得上 /
    熔断 / 对账。**会对账一次**（与 /execution/reconcile 同一路径），不会下单。
    """
    from app.core.execution.golive import run_preflight
    return run_preflight(gateway_factory=factory, probe=probe).to_dict()


@router.get("/execution/status", tags=["Execution"])
def execution_status_ep() -> dict:
    """执行层只读状态（不连券商）：模式、熔断、最近快照、在途单、近期订单/成交/事件。"""
    from app.core.execution.order_manager import execution_status
    return execution_status()


@router.post("/execution/reconcile", tags=["Execution"])
def execution_reconcile(factory=Depends(get_gateway_factory)) -> dict:
    """立即对账一次（也是崩溃恢复的手动入口）。"""
    from app.core.data_engine.market_calendar import CalendarUnavailable
    from app.core.execution.broker_gateway import BrokerError
    from app.core.execution.order_manager import OrderManager
    gw = _open_gateway(factory)
    try:
        return OrderManager.from_settings(gw).reconcile().to_dict()
    except BrokerError as exc:
        raise HTTPException(status_code=502, detail=f"券商调用失败：{exc}")
    except CalendarUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    finally:
        gw.close()


@router.post("/execution/reconcile/accept", tags=["Execution"])
def execution_reconcile_accept(req: ExecActionRequest,
                               factory=Depends(get_gateway_factory)) -> dict:
    """人工确认对账差异：以券商当前状态为新的可信基准（写审计日志）。"""
    from app.core.data_engine.market_calendar import CalendarUnavailable
    from app.core.execution.broker_gateway import BrokerError
    from app.core.execution.order_manager import OrderManager, ReconcileConflict
    gw = _open_gateway(factory)
    try:
        return OrderManager.from_settings(gw).accept_discrepancies(req.actor, req.reason).to_dict()
    except ReconcileConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except BrokerError as exc:
        raise HTTPException(status_code=502, detail=f"券商调用失败：{exc}")
    except CalendarUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    finally:
        gw.close()


@router.post("/execution/kill_switch/arm", tags=["Execution"])
def kill_switch_arm(action: str = Query(..., pattern="^(engage|reset)$")) -> dict:
    """第一步：申请一次性确认令牌（engage = 全平并停止调仓；reset = 解除熔断）。"""
    import secrets
    import time
    token = secrets.token_urlsafe(16)
    with _exec_tokens_lock:
        now = time.monotonic()
        for k in [k for k, (_, exp) in _exec_tokens.items() if exp < now]:
            _exec_tokens.pop(k, None)
        _exec_tokens[token] = (action, now + _EXEC_TOKEN_TTL_S)
    return {"token": token, "action": action, "expires_in_s": _EXEC_TOKEN_TTL_S}


def _consume_token(token: str) -> str:
    import time
    with _exec_tokens_lock:
        item = _exec_tokens.pop(token, None)
    if item is None:
        raise HTTPException(status_code=409, detail="确认令牌无效或已使用 —— 请重新 arm")
    action, exp = item
    if exp < time.monotonic():
        raise HTTPException(status_code=409, detail="确认令牌已过期 —— 请重新 arm")
    return action


@router.post("/execution/kill_switch/confirm", tags=["Execution"])
def kill_switch_confirm(req: KillSwitchConfirmRequest,
                        factory=Depends(get_gateway_factory)) -> dict:
    """
    第二步：执行。engage 时**先把熔断状态落库再连券商** —— 券商连不上也要保证之后
    不再调仓（下个周期连上后会继续全平），这正是熔断最需要生效的场景。
    """
    from app.core.execution.broker_gateway import BrokerError
    from app.core.execution.order_manager import OrderManager
    from app.db.execution_store import ExecutionStore
    from app.core.alerting.dispatcher import emit_safely
    from app.core.alerting.events import AlertEvent
    action = _consume_token(req.token)
    store = ExecutionStore()
    if action == "reset":
        st = store.set_kill_switch(False, req.actor, req.reason)
        store.add_event("kill_switch_reset", req.actor, req.reason)
        emit_safely(AlertEvent(kind="kill_switch", severity="warning", title="熔断已解除",
                               detail=f"{req.actor}：{req.reason}", dedup_key=f"kill_switch:reset:{st}"))
        return {"action": "reset", "state": st}
    # 先落状态：连券商这一步本身就可能失败（OpenD 没开、网络断），熔断必须在那之前生效
    st = store.set_kill_switch(True, req.actor, req.reason)
    store.add_event("kill_switch_engaged", req.actor, req.reason)
    emit_safely(AlertEvent(kind="kill_switch", severity="critical", title="熔断已开启（全平并停止调仓）",
                           detail=f"{req.actor}：{req.reason}", dedup_key=f"kill_switch:engage:{st}"))
    try:
        gw = factory()
    except BrokerError as exc:
        store.add_event("kill_switch_broker_unavailable", req.actor, str(exc))
        logger.error("[exec] 全平熔断已开启，但券商不可用、全平单未发出（下周期续做）: %s", exc)
        return {"action": "engage", "state": st, "flatten": None,
                "error": f"券商不可用，熔断已生效、全平待续：{exc}"}
    try:
        return {"action": "engage", **OrderManager.from_settings(gw, store=store)
                .engage_kill_switch(req.actor, req.reason, persist_state=False)}
    finally:
        gw.close()


@router.get("/execution/fidelity", tags=["Execution"])
def execution_fidelity(start: str = Query(...), end: str = Query(...),
                       loader=Depends(get_open_price_loader)) -> dict:
    """Phase 12.3 保真度：模拟与券商纸单按冻结委托的决策日、标的和方向配对。"""
    from app.core.execution.fidelity import fidelity_from_stores
    try:
        s, e = pd.Timestamp(start), pd.Timestamp(end)
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=f"日期格式错误：{exc}")
    if e < s:
        raise HTTPException(status_code=400, detail="end 早于 start")
    try:
        open_px = loader(s.strftime("%Y-%m-%d"),
                         (e + pd.Timedelta(days=10)).strftime("%Y-%m-%d"))
    except Exception as exc:
        logger.error("[exec] 保真度报告取开盘价失败: %s", exc)
        raise HTTPException(status_code=502, detail=f"开盘价加载失败：{exc}")
    rep = fidelity_from_stores(s.date(), e.date(), open_px)
    return {**rep.to_dict(), "markdown": rep.to_markdown()}


@router.get("/scheduler/status", tags=["Lifecycle"])
def scheduler_status() -> dict:
    """FE-5.3：调度器运行状态与任务列表。"""
    from app.tasks.scheduler import get_scheduler_status
    return get_scheduler_status()


# ---------------------------------------------------------------------------
# GET /api/paper/{alpha_id}/pnl  — Task 7.4 Paper Trading 净值/持仓
# ---------------------------------------------------------------------------

class PaperPnLPoint(BaseModel):
    date:      str
    net_ret:   Optional[float]
    gross_ret: Optional[float]
    cost_bps:  Optional[float]
    equity:    Optional[float]


class PaperPnLResponse(BaseModel):
    alpha_id:      int
    points:        List[PaperPnLPoint]
    latest_equity: Optional[float]
    n_days:        int
    positions:     Dict[str, Optional[float]]     # 当前持仓权重；未知时保留标的


@router.get("/paper/{alpha_id}/pnl", response_model=PaperPnLResponse, tags=["Paper"])
def paper_pnl(
    alpha_id: int,
    limit:    int = Query(500, ge=1, le=5000),
    store:    AlphaStore = Depends(get_store),
) -> PaperPnLResponse:
    """Task 7.4：某因子的 Paper Trading 逐日净值曲线 + 当前持仓（来自 PositionStore）。"""
    if store.get_by_id(alpha_id) is None:
        raise HTTPException(status_code=404, detail=f"Alpha id={alpha_id} 不存在")
    from app.db.position_store import PositionStore
    ps = PositionStore()
    hist = ps.pnl_history(alpha_id, limit=limit)
    return PaperPnLResponse(
        alpha_id      = alpha_id,
        points        = [
            PaperPnLPoint(date=str(h.date), net_ret=h.net_ret, gross_ret=h.gross_ret,
                          cost_bps=h.cost_bps, equity=h.equity)
            for h in hist
        ],
        latest_equity = ps.latest_equity(alpha_id),
        n_days        = len(hist),
        positions     = ps.latest_positions(alpha_id),
    )


# ---------------------------------------------------------------------------
# GET /api/report/query
# ---------------------------------------------------------------------------

@router.get("/report/query", response_model=ReportQueryResponse, tags=["Report"])
def report_query(
    min_sharpe: float = Query(-999.0, description="最低 Sharpe 过滤"),
    status: Optional[str] = Query(None, description="状态过滤 (active/retired)"),
    limit: int = Query(50, ge=1, le=500),
    alpha_id: Optional[int] = Query(None, description="查询指定 id"),
    store: AlphaStore = Depends(get_store),
) -> ReportQueryResponse:
    """
    查询 AlphaStore 中已保存的 Alpha 记录。
    可按 Sharpe、状态过滤，或通过 alpha_id 精确查询单条记录。
    """
    if alpha_id is not None:
        rec = store.get_by_id(alpha_id)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Alpha id={alpha_id} 不存在")
        records = [rec]
    else:
        records = store.query(min_sharpe=min_sharpe, status=status, limit=limit)

    items = [
        AlphaRecord(
            id           = r.id,
            dsl          = r.dsl,
            hypothesis   = r.hypothesis,
            sharpe       = r.sharpe,
            ic_ir        = r.ic_ir,
            ic_mean      = r.ic_mean,
            ic_status    = ic_status_of(r)["status"],
            ic_metrics   = ic_status_of(r),
            ann_turnover = r.ann_turnover,
            status       = r.status,
            created_at   = str(r.created_at) if r.created_at else None,
        )
        for r in records
    ]
    return ReportQueryResponse(total=len(items), records=items)


# ---------------------------------------------------------------------------
# POST /api/backtest/realistic
# ---------------------------------------------------------------------------

@router.post("/backtest/realistic", response_model=RealisticBacktestResponse, tags=["Backtest"])
def backtest_realistic(req: RealisticBacktestRequest) -> RealisticBacktestResponse:
    """
    执行带信号处理管道（截断→衰减→中性化→延迟）的增强型 IS+OOS 双段回测。
    """
    from app.core.alpha_engine.signal_processor import SimulationConfig
    from app.core.backtest_engine.realistic_backtester import RealisticBacktester
    from app.core.data_engine.data_partitioner import DataPartitioner

    full, _, _ = _resolve_dataset(
        req.dataset_name, req.dataset_start, req.dataset_end,
        req.n_tickers, req.n_days, req.seed, oos_ratio=0.0,
    )
    # Phase S.2：先切三段，IS/OOS 再在 selection 段**内部**切 —— 于是这里汇报的
    # "OOS" 是 Validate 段，冻结 Test 段不参与；此前两段切割下汇报的 OOS 就是
    # 最后那一截，选因子和报成绩用的是同一段数据。
    dataset, split, partition = _three_way(full, req.dataset_name, "backtest/realistic")

    # 构造 SimulationConfig
    cfg = SimulationConfig(
        delay            = req.config.delay,
        decay_window     = req.config.decay_window,
        truncation_min_q = req.config.truncation_min_q,
        truncation_max_q = req.config.truncation_max_q,
        portfolio_mode   = req.config.portfolio_mode,
        top_pct          = req.config.top_pct,
    )

    # IS/OOS 分割
    oos_dataset = None
    if req.oos_ratio > 0:
        try:
            dates = next(iter(dataset.values())).index
            partitioner = DataPartitioner(
                start     = str(dates[0].date()),
                end       = str(dates[-1].date()),
                oos_ratio = req.oos_ratio,
            )
            partitioned = partitioner.partition(dataset)
            is_data  = partitioned.train()
            oos_dataset = partitioned.test()
        except Exception as exc:
            logger.warning("DataPartitioner 分割失败，使用全量数据作 IS: %s", exc)
            is_data = dataset
    else:
        is_data = dataset

    backtester = RealisticBacktester(config=cfg)
    try:
        result = backtester.run(req.dsl, is_data, oos_dataset=oos_dataset)
    except Exception as exc:
        logger.exception("RealisticBacktester.run failed")
        raise HTTPException(status_code=500, detail=str(exc))

    held_out = None
    if req.report_test and split is not None and split.n_test > 0:
        held_out = _held_out_report(
            split, req.dataset_name, "backtest/realistic",
            lambda panel: {"report": RealisticBacktester(config=cfg)
                           .run(req.dsl, panel).is_report.to_dict()})

    return RealisticBacktestResponse(
        dsl         = req.dsl,
        data_source = _data_source_label(req.dataset_name),
        is_report  = result.is_report.to_dict(),
        oos_report = result.oos_report.to_dict() if result.oos_report else None,
        config     = result.to_dict()["config"],
        partition  = partition,
        held_out_test = held_out,
    )


# ---------------------------------------------------------------------------
# POST /api/backtest/multi
# ---------------------------------------------------------------------------

@router.post("/backtest/multi", response_model=MultiDatasetBacktestResponse, tags=["Backtest"])
def backtest_multi(req: MultiDatasetBacktestRequest) -> MultiDatasetBacktestResponse:
    """
    Run IS+OOS backtest across multiple real market datasets with optional
    per-dataset filtering.

    Workflow:
      1. Load each named dataset via its native provider (yfinance / akshare / ccxt)
      2. Apply filters (liquidity, volatility, regime, beta, …) to each dataset
      3. Run IS+OOS backtest on the filtered universe
      4. Aggregate OOS Sharpe across datasets (mean or min)

    Dataset options (US + Crypto focus):
      us_broad_large, us_tech_large, us_financials, us_healthcare, us_energy
      crypto_major, crypto_alt

    Filter options (any combination):
      market_cap: mega_cap | large_cap | mid_cap | small_cap
      liquidity:  ultra_high | high | medium | low
      volatility: high_vol | medium_vol | low_vol
      regime:     bull | bear | sideways
      beta:       high_beta | low_beta
      correlation: high_corr | low_corr
      momentum_regime: strong_uptrend | strong_downtrend
      earnings_window: pre_earnings | post_earnings (US/HK only)
    """
    from app.core.backtest_engine.multi_dataset_backtester import MultiDatasetBacktester
    from app.core.data_engine.dataset_registry import (
        load_registry_dataset, registry_names, registry_spec,
    )
    from app.core.data_engine.dataset_filters import (
        DatasetFilterEngine, FilterConfig, apply_filters, validate_filter_config,
    )

    # ── Validate inputs ────────────────────────────────────────────────
    if req.aggregation not in ("mean", "min"):
        raise HTTPException(status_code=422, detail="aggregation must be 'mean' or 'min'")

    valid_names = set(registry_names())
    for ds_name in req.datasets:
        if ds_name not in valid_names:
            raise HTTPException(
                status_code=422,
                detail=f"Unknown dataset '{ds_name}'. Valid: {sorted(valid_names)}",
            )

    # Validate filter values
    filter_dict = {
        k: v for k, v in req.filters.model_dump().items() if v is not None
    }
    if filter_dict:
        errs = validate_filter_config(filter_dict)
        if errs:
            raise HTTPException(status_code=422, detail="; ".join(errs))

    # Build FilterConfig
    filter_cfg = FilterConfig(
        market_cap      = req.filters.market_cap,
        liquidity       = req.filters.liquidity,
        volatility      = req.filters.volatility,
        regime          = req.filters.regime,
        beta            = req.filters.beta,
        correlation     = req.filters.correlation,
        momentum_regime = req.filters.momentum_regime,
        earnings_window = req.filters.earnings_window,
    )

    # ── Load & filter datasets ─────────────────────────────────────────
    datasets_raw:    Dict[str, Any] = {}
    filter_results:  Dict[str, Any] = {}

    if req.use_synthetic:
        for i, ds_name in enumerate(req.datasets):
            datasets_raw[ds_name] = _make_synthetic_dataset(
                req.n_tickers, req.n_days, seed=req.seed + i
            )
    else:
        for ds_name in req.datasets:
            try:
                ds = load_registry_dataset(ds_name, start=req.start, end=req.end)
            except Exception as exc:
                logger.error("Failed to load dataset '%s': %s", ds_name, exc)
                # 上游数据源不可用 → 502，与 _resolve_dataset 同口径；
                # 500 会被误读成本服务的 bug，也让测试无法区分"网络断"与"代码坏"。
                raise HTTPException(
                    status_code=502,
                    detail=f"Failed to load dataset '{ds_name}': {exc}",
                )

            # Apply filters to this dataset
            region = registry_spec(ds_name).region
            filtered_data, filt_result = apply_filters(
                ds.data, filter_cfg, region=region
            )
            filter_results[ds_name] = filt_result.to_dict()

            if filt_result.n_passed == 0:
                logger.warning(
                    "Dataset '%s': all tickers filtered out — skipping backtest", ds_name
                )
                filter_results[ds_name]["skipped"] = True
                continue

            logger.info(
                "Dataset '%s': %d/%d tickers pass filters. Notes: %s",
                ds_name, filt_result.n_passed, filt_result.n_total,
                "; ".join(filt_result.notes),
            )
            datasets_raw[ds_name] = filtered_data

    if not datasets_raw:
        raise HTTPException(
            status_code=422,
            detail="All datasets were fully filtered out. "
                   "Relax filter conditions or choose different datasets.",
        )

    # ── Phase S.2：逐数据集切三段，只把 selection 段交给回测器 ────────────
    # 这里的 is_split 是**每个数据集内部**的 IS/OOS 切分；不先冻结最后一段的话，
    # 跨数据集聚合出来的 "OOS Sharpe" 同样是选择时用过的那一截。
    partitions: Dict[str, Any] = {}
    for ds_name in list(datasets_raw):
        panel, _, meta = _three_way(datasets_raw[ds_name], ds_name, "backtest/multi")
        datasets_raw[ds_name] = panel
        partitions[ds_name] = meta

    # ── Run multi-dataset backtest ─────────────────────────────────────
    backtester = MultiDatasetBacktester(
        aggregation = req.aggregation,
        is_split    = req.is_split,
    )

    try:
        result = backtester.run(req.dsl, datasets_raw)
    except Exception as exc:
        logger.exception("MultiDatasetBacktester.run failed")
        raise HTTPException(status_code=500, detail=str(exc))

    return MultiDatasetBacktestResponse(
        dsl               = req.dsl,
        data_source       = ("synthetic" if req.use_synthetic
                             else "real:" + ",".join(req.datasets)),
        aggregated_sharpe = result.aggregated_sharpe,
        aggregation_mode  = result.aggregation_mode,
        datasets_passed   = result.datasets_passed,
        datasets_total    = result.datasets_total,
        pass_rate         = result.pass_rate,
        per_dataset       = result.to_dict()["per_dataset"],
        filter_results    = filter_results,
        errors            = result.errors,
        partitions        = partitions,
    )


# ===========================================================================
# Phase 2 — /alpha/simulate  &  /alpha/optimize
# ===========================================================================

# ---------------------------------------------------------------------------
# Phase 2 Pydantic Schemas
# ---------------------------------------------------------------------------

class SearchSpaceSchema(BaseModel):
    delay_range:      List[int]   = Field([0, 5],   min_length=2, max_length=2)
    decay_range:      List[int]   = Field([0, 10],  min_length=2, max_length=2)
    trunc_min_range:  List[float] = Field([0.01, 0.10], min_length=2, max_length=2)
    trunc_max_range:  List[float] = Field([0.90, 0.99], min_length=2, max_length=2)
    portfolio_modes:  List[str]   = Field(["long_short", "decile"])
    allow_neutralize: bool        = Field(False)


class SimulateRequest(BaseModel):
    dsl:       str                   = Field("rank(ts_delta(log(close),5))")
    config:    SimulationConfigSchema = Field(default_factory=SimulationConfigSchema)
    dataset_name:  str = Field("", description=_DATASET_FIELD_DESC)   # B-11
    dataset_start: str = Field("2021-01-01")
    dataset_end:   str = Field("2024-01-01")
    n_tickers: int                   = Field(20, ge=5, le=200)
    n_days:    int                   = Field(252, ge=60, le=2000)
    oos_ratio: float                 = Field(0.30, ge=0.0, lt=1.0)
    seed:      int                   = Field(42)


class OptimizeRequest(BaseModel):
    dsl:          str               = Field("rank(ts_delta(log(close),5))")
    search_space: SearchSpaceSchema = Field(default_factory=SearchSpaceSchema)
    dataset_name:  str = Field("", description=_DATASET_FIELD_DESC)   # B-11
    dataset_start: str = Field("2021-01-01")
    dataset_end:   str = Field("2024-01-01")
    n_trials:     int               = Field(30, ge=1, le=200)
    n_tickers:    int               = Field(20, ge=5, le=200)
    n_days:       int               = Field(252, ge=60, le=2000)
    oos_ratio:    float             = Field(0.30, ge=0.0, lt=1.0)
    seed:         int               = Field(42)


class EvalResponse(BaseModel):
    dsl:               str
    # B-11：结果必须自报来源。"synthetic" 时下面所有 metrics 都出自随机游走。
    data_source:       str = "unknown"
    best_config:       Optional[Dict[str, Any]]
    is_metrics:        Dict[str, Any]
    oos_metrics:       Optional[Dict[str, Any]]
    overfitting_score: float
    is_overfit:        bool
    ic_decay:          Dict[str, Any]
    n_trials_run:      Optional[int]
    # PnL series for visualization (daily net returns, IS then OOS)
    pnl_is:            List[float] = Field(default_factory=list)
    pnl_oos:           List[float] = Field(default_factory=list)
    split_date:        Optional[str] = None
    #: 三段切割口径（Phase S.2）。`oos_metrics` 是 **Validate 段**的数字：
    #: 参数就是照着它调的，所以它**不是**样本外证据；真正的样本外是冻结 Test 段。
    partition:         Dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# 共享辅助：分区 + 评估
# ---------------------------------------------------------------------------

def _partition_dataset(dataset, oos_ratio: float, seed: int = 42):
    """返回 (is_data, oos_data)，oos_ratio=0 时 oos_data=None。"""
    from app.core.data_engine.data_partitioner import DataPartitioner

    if oos_ratio <= 0:
        return dataset, None

    dates = next(iter(dataset.values())).index
    dp = DataPartitioner(
        start     = str(dates[0].date()),
        end       = str(dates[-1].date()),
        oos_ratio = oos_ratio,
    )
    part = dp.partition(dataset)
    return part.train(), part.test()


def _run_evaluate(
    dsl:         str,
    config,                 # SimulationConfig
    is_data:     dict,
    oos_data:    Optional[dict],
    best_config: Optional[dict] = None,
    n_trials:    Optional[int]  = None,
    data_source: str            = "unknown",
    partition:   Optional[Dict[str, Any]] = None,
) -> EvalResponse:
    """
    共享逻辑：用给定 config 执行 IS+OOS 回测 + AlphaEvaluator 高级评估。
    """
    import pandas as pd, numpy as np
    from app.core.backtest_engine.realistic_backtester import RealisticBacktester
    from app.core.ml_engine.alpha_evaluator import AlphaEvaluator

    bt     = RealisticBacktester(config=config)
    result = bt.run(dsl, is_data, oos_dataset=oos_data)

    evaluator = AlphaEvaluator()

    # 时钟 c2：评估器的 IC 标签用开盘价（开盘(T+1) → 开盘(T+2)）
    is_prices = is_data.get("open")
    is_signal = result.processed_signal

    oos_prices = oos_data.get("open") if oos_data else None
    oos_signal: Optional[Any] = None
    if result.oos_result is not None and oos_prices is not None:
        # OOS 段信号：通过重新运行 SignalProcessor 得到
        # （result.processed_signal 是 IS 段的）
        from app.core.alpha_engine.signal_processor import SignalProcessor
        from app.core.alpha_engine.parser import Parser
        from app.core.alpha_engine.dsl_executor import Executor
        node       = Parser().parse(dsl)
        raw_oos    = Executor().run(node, oos_data)
        oos_signal = SignalProcessor(config).process(raw_oos)

    eval_result = evaluator.evaluate(
        is_report  = result.is_report,
        is_prices  = is_prices,
        is_signal  = is_signal,
        oos_report = result.oos_report,
        oos_prices = oos_prices,
        oos_signal = oos_signal,
    )

    # IC Decay 回填到 is_metrics
    eval_dict = eval_result.to_dict()
    eval_dict["is_metrics"]["ic_decay_t1"] = eval_result.ic_decay.get("t1")
    eval_dict["is_metrics"]["ic_decay_t5"] = eval_result.ic_decay.get("t5")

    # Task 4.3: Deflated Sharpe（OOS 段优先；n_trials 来自 Optuna 试验数，simulate=1）
    from app.core.backtest_engine.performance_analyzer import deflated_sharpe_from_returns
    _n_tr = max(int(n_trials or 1), 1)
    if eval_dict.get("oos_metrics") and result.oos_report is not None:
        dsr = deflated_sharpe_from_returns(result.oos_report.net_returns, n_trials=_n_tr)
        eval_dict["oos_metrics"]["deflated_sharpe"] = None if np.isnan(dsr) else float(dsr)
    if result.is_report is not None:
        dsr_is = deflated_sharpe_from_returns(result.is_report.net_returns, n_trials=_n_tr)
        eval_dict["is_metrics"]["deflated_sharpe"] = None if np.isnan(dsr_is) else float(dsr_is)

    # ── Extract PnL series for frontend visualization ───────────────────────

    def _series_to_list(s) -> list:
        """Convert pd.Series / np.ndarray / list to plain Python float list."""
        if s is None:
            return []
        if isinstance(s, pd.Series):
            return [float(v) for v in s.dropna().values]
        if isinstance(s, np.ndarray):
            return [float(v) for v in s[~np.isnan(s)]]
        return list(s)

    pnl_is:   list = []
    pnl_oos:  list = []
    split_dt: str | None = None

    # Try net_returns → equity_curve in that priority
    if result.is_report is not None:
        nr = getattr(result.is_report, "net_returns", None)
        if nr is None:
            nr = getattr(result.is_report, "equity_curve", None)
        pnl_is = _series_to_list(nr)
        if isinstance(nr, pd.Series) and len(nr) > 0:
            split_dt = str(nr.index[-1].date())

    if result.oos_report is not None:
        nr_oos = getattr(result.oos_report, "net_returns", None)
        if nr_oos is None:
            nr_oos = getattr(result.oos_report, "equity_curve", None)
        pnl_oos = _series_to_list(nr_oos)

    return EvalResponse(
        dsl               = dsl,
        data_source       = data_source,
        best_config       = best_config,
        is_metrics        = eval_dict["is_metrics"],
        oos_metrics       = eval_dict["oos_metrics"],
        overfitting_score = eval_result.overfitting_score,
        is_overfit        = eval_result.is_overfit,
        ic_decay          = eval_result.ic_decay,
        n_trials_run      = n_trials,
        pnl_is            = pnl_is,
        pnl_oos           = pnl_oos,
        split_date        = split_dt,
        partition         = partition or {},
    )


# ---------------------------------------------------------------------------
# POST /alpha/simulate
# ---------------------------------------------------------------------------

@router.post("/alpha/simulate", response_model=EvalResponse, tags=["Phase2"])
def alpha_simulate(req: SimulateRequest) -> EvalResponse:
    """
    手动模式：用用户提供的 SimulationConfig 执行 IS+OOS 回测，
    返回 IS 和 OOS 完整高级指标（含过拟合评分、IC Decay）。
    """
    from app.core.alpha_engine.signal_processor import SimulationConfig
    from app.core.alpha_engine.parser import Parser, ParseError
    from app.core.alpha_engine.validator import AlphaValidator, ValidationError

    # ── Step 0: 提前验证 DSL，语法错误返回 400（而非 500）──────────────────
    try:
        node = Parser().parse(req.dsl)
        AlphaValidator().validate(node)
    except (ParseError, ValidationError, SyntaxError, ValueError) as exc:
        raise HTTPException(
            status_code=400,
            detail=f"[Syntax Error] {exc}",
        )

    full, _, _ = _resolve_dataset(
        req.dataset_name, req.dataset_start, req.dataset_end,
        req.n_tickers, req.n_days, req.seed, oos_ratio=0.0,
    )
    # Phase S.2：IS/OOS 在 selection 段**内部**切，冻结 Test 段不参与本次评估。
    selection, _, partition = _three_way(full, req.dataset_name, "alpha/simulate")
    is_data, oos_data = _partition_dataset(selection, req.oos_ratio)

    cfg = SimulationConfig(
        delay            = req.config.delay,
        decay_window     = req.config.decay_window,
        truncation_min_q = req.config.truncation_min_q,
        truncation_max_q = req.config.truncation_max_q,
        portfolio_mode   = req.config.portfolio_mode,
        top_pct          = req.config.top_pct,
    )

    try:
        return _run_evaluate(req.dsl, cfg, is_data, oos_data,
                             data_source=_data_source_label(req.dataset_name),
                             partition=partition)
    except Exception as exc:
        logger.exception("alpha_simulate failed")
        raise HTTPException(status_code=500, detail=str(exc))


# ---------------------------------------------------------------------------
# POST /alpha/optimize
# ---------------------------------------------------------------------------

@router.post("/alpha/optimize", response_model=EvalResponse, tags=["Phase2"])  # noqa: E302
def alpha_optimize(req: OptimizeRequest) -> EvalResponse:
    """
    Auto-ML 模式：
      1. Optuna 在 IS 数据集上搜索最优 SimulationConfig（OOS 全程锁定）
      2. 用最优参数对 IS+OOS 进行最终评估
      3. 返回最优参数 + IS/OOS 高级指标 + 过拟合评分

    严格遵循 Train → Optimize → Lock → Test 工作流。
    """
    from app.core.ml_engine.alpha_optimizer import AlphaOptimizer, SearchSpace
    from app.core.alpha_engine.parser import Parser, ParseError
    from app.core.alpha_engine.validator import AlphaValidator, ValidationError

    # ── Step 0: 提前验证 DSL，语法错误返回 400 ────────────────────────────
    try:
        node = Parser().parse(req.dsl)
        AlphaValidator().validate(node)
    except (ParseError, ValidationError, SyntaxError, ValueError) as exc:
        raise HTTPException(
            status_code=400,
            detail=f"[Syntax Error] {exc}",
        )

    full, _, _ = _resolve_dataset(
        req.dataset_name, req.dataset_start, req.dataset_end,
        req.n_tickers, req.n_days, req.seed, oos_ratio=0.0,
    )
    # Phase S.1/S.2：Optuna 照着 Validate 段调参，所以那段**不是**样本外。
    # 冻结 Test 段在本端点全程不可见（连最终评估也不用它）。
    ctx, partition = _research(full, req.dataset_name, "alpha/optimize")
    is_data, oos_data = _partition_dataset(ctx.selection, req.oos_ratio)

    # Step 2: 构造搜索空间
    ss = req.search_space
    search_space = SearchSpace(
        delay_range      = tuple(ss.delay_range),
        decay_range      = tuple(ss.decay_range),
        trunc_min_range  = tuple(ss.trunc_min_range),
        trunc_max_range  = tuple(ss.trunc_max_range),
        portfolio_modes  = tuple(ss.portfolio_modes),
        allow_neutralize = ss.allow_neutralize,
    )

    # Step 3: Optuna 优化（仅传入 IS）
    try:
        optimizer = AlphaOptimizer(
            dsl          = req.dsl,
            is_dataset   = is_data,   # OOS 完全不传入
            search_space = search_space,
            n_trials     = req.n_trials,
            seed         = req.seed,
        )
        with ctx.active():
            best_config, study_summary = optimizer.optimize()
    except Exception as exc:
        logger.exception("AlphaOptimizer.optimize failed")
        raise HTTPException(status_code=500, detail=f"优化失败: {exc}")

    # Step 4: 最优参数锁定后，执行 IS+OOS 最终评估（OOS 解锁）
    try:
        return _run_evaluate(
            dsl         = req.dsl,
            config      = best_config,
            is_data     = is_data,
            oos_data    = oos_data,
            best_config = study_summary.best_params,
            n_trials    = study_summary.n_trials,
            data_source = _data_source_label(req.dataset_name),
            partition   = partition,
        )
    except Exception as exc:
        logger.exception("alpha_optimize final evaluation failed")
        raise HTTPException(status_code=500, detail=f"最终评估失败: {exc}")


# ===========================================================================
# Workflow API  —  POST /api/workflow/generate  &  POST /api/workflow/optimize
#
# These two endpoints wire together ALL existing engines into the two full
# production pipelines specified by the system design:
#
#   Workflow A (generate):  hypothesis → ≥10 DSLs → GP evolution → Optuna tune
#   Workflow B (optimize):  DSL → expand → GP evolution → targeted mutation → Optuna
#
# Both share PopulationEvolver as the GP core.  Optuna is called ONLY for
# parameter fine-tuning after GP selects the best structure.
# ===========================================================================

class WorkflowGenerateRequest(BaseModel):
    hypothesis:    str   = Field("momentum", description="Natural language market hypothesis")
    n_tickers:     int   = Field(20,   ge=5,  le=200)
    n_days:        int   = Field(252,  ge=120, le=1000)
    n_generations: int   = Field(7,    ge=2,  le=20)
    pop_size:      int   = Field(20,   ge=8,  le=100)
    n_optuna:      int   = Field(10,   ge=0,  le=50)
    n_seed_dsls:   int   = Field(12,   ge=5,  le=30)
    oos_ratio:     float = Field(0.30, ge=0.0, lt=1.0)
    seed:          int   = Field(42)
    dataset_name:  str   = Field("", description=_DATASET_FIELD_DESC)
    dataset_start: str   = Field("2021-01-01")
    dataset_end:   str   = Field("2024-01-01")


class WorkflowOptimizeRequest(BaseModel):
    dsl:           str   = Field("rank(ts_delta(log(close),5))")
    n_tickers:     int   = Field(20,   ge=5,  le=200)
    n_days:        int   = Field(252,  ge=120, le=1000)
    n_generations: int   = Field(7,    ge=2,  le=20)
    pop_size:      int   = Field(20,   ge=8,  le=100)
    n_optuna:      int   = Field(10,   ge=0,  le=50)
    n_mutations:   int   = Field(8,    ge=2,  le=20)
    oos_ratio:     float = Field(0.30, ge=0.0, lt=1.0)
    seed:          int   = Field(42)
    dataset_name:  str   = Field("", description=_DATASET_FIELD_DESC)
    dataset_start: str   = Field("2021-01-01")
    dataset_end:   str   = Field("2024-01-01")


class WorkflowResponse(BaseModel):
    workflow:        str
    best_dsl:        str
    metrics:         Dict[str, Any]
    evolution_log:   List[Dict[str, Any]]
    pool_top5:       List[Dict[str, Any]]
    best_config:     Optional[Dict[str, Any]]
    seed_dsls:       List[str]
    generations_run: int
    explanation:     str
    # PnL series for frontend chart (same format as EvalResponse)
    pnl_is:          List[float] = []
    pnl_oos:         List[float] = []
    split_date:      Optional[str] = None
    # Flat metrics for direct frontend consumption (mirrors EvalResponse fields)
    overfitting_score: float = 0.0
    is_overfit:        bool  = False
    # IC Decay: {"t1": float, "t5": float} — populated by _add_workflow_pnl
    ic_decay:          Dict[str, Any] = Field(default_factory=dict)


_REPORTABLE_RATIOS = ("is_sharpe", "oos_sharpe", "fitness", "overfitting_score",
                      "test_sharpe", "oos_deflated_sharpe", "is_overfit")


def _null_ratios_if_insufficient(metrics: dict) -> dict:
    """
    展示/落库边界（B-6）。内部搜索用 min_obs=0 拿到可比较的数值，但那些数字
    **只配用于排序**：短段年化 Sharpe 的标准误可达 4~5，与噪声无法区分
    （曾观测到 120 天数据报出 OOS Sharpe=15.78 且过拟合检测判 healthy）。
    对外返回前一律置空，并保留 n_obs / SE 让读者看到为什么。
    """
    if not isinstance(metrics, dict) or not metrics.get("insufficient_sample"):
        return metrics
    out = dict(metrics)
    for k in _REPORTABLE_RATIOS:
        if k in out:
            out[k] = None
    out["insufficient_sample"] = True
    logger.info("[workflow] OOS 样本仅 %s 天，比率类指标对外置空", out.get("n_obs_oos"))
    return out


def _add_workflow_pnl(
    response_dict: Dict[str, Any],
    best_dsl:      str,
    best_config:   Optional[Dict],
    is_data:       dict,
    oos_data:      dict,
) -> None:
    """
    Run one final IS+OOS backtest with best_config and inject PnL series,
    flat metrics, and IC decay into response_dict (in-place).
    Used by workflow endpoints to supply chart data to the frontend.
    """
    from app.core.backtest_engine.realistic_backtester import RealisticBacktester
    from app.core.alpha_engine.signal_processor import SimulationConfig
    from app.core.ml_engine.alpha_evaluator import AlphaEvaluator
    import pandas as pd

    try:
        if best_config:
            cfg = SimulationConfig(
                delay            = best_config.get("delay", _clock_delay()),
                decay_window     = best_config.get("decay_window", 0),
                truncation_min_q = best_config.get("truncation_min_q", 0.05),
                truncation_max_q = best_config.get("truncation_max_q", 0.95),
                portfolio_mode   = best_config.get("portfolio_mode", "long_short"),
            )
        else:
            cfg = SimulationConfig(delay=_clock_delay(), decay_window=0,
                                   truncation_min_q=0.05, truncation_max_q=0.95)

        bt     = RealisticBacktester(config=cfg)
        result = bt.run(best_dsl, is_data, oos_dataset=oos_data or None)

        def _to_list(s) -> list:
            if s is None:
                return []
            if isinstance(s, pd.Series):
                return [float(v) for v in s.dropna().values]
            if isinstance(s, np.ndarray):
                return [float(v) for v in s[~np.isnan(s)]]
            return list(s)

        is_nr  = getattr(result.is_report,  "net_returns", None)
        oos_nr = getattr(result.oos_report, "net_returns", None) if result.oos_report else None

        pnl_is  = _to_list(is_nr)
        pnl_oos = _to_list(oos_nr)

        split_dt = None
        if isinstance(is_nr, pd.Series) and len(is_nr) > 0:
            split_dt = str(is_nr.index[-1].date())

        # Overfit score from metrics (already computed by GP)
        m       = response_dict.get("metrics", {})
        s_is    = float(m.get("is_sharpe")  or 0.0)
        s_oos   = float(m.get("oos_sharpe") or 0.0)
        overfit = float(np.clip((s_is - s_oos) / abs(s_is), 0.0, 1.0)) if abs(s_is) > 1e-9 else 0.0

        response_dict["pnl_is"]            = pnl_is
        response_dict["pnl_oos"]           = pnl_oos
        response_dict["split_date"]        = split_dt
        response_dict["overfitting_score"] = overfit
        response_dict["is_overfit"]        = overfit > 0.5

        # Task 4.3: Deflated Sharpe（GP 多重检验校正）
        # n_trials = 各代种群规模之和；trial_sharpes = pool 候选的 OOS Sharpe
        try:
            from app.core.backtest_engine.performance_analyzer import (
                deflated_sharpe_from_returns,
            )
            evo_log  = response_dict.get("evolution_log") or []
            n_trials = sum(int(g.get("population_size", 0)) for g in evo_log) or 1
            pool     = response_dict.get("pool_top5") or []
            trial_sh = [
                float(e.get("sharpe_oos"))
                for e in pool
                if isinstance(e, dict) and e.get("sharpe_oos") is not None
            ]
            dsr_ret = oos_nr if oos_nr is not None else is_nr
            dsr = deflated_sharpe_from_returns(
                dsr_ret, n_trials=n_trials, trial_sharpes=trial_sh or None,
            )
            m["oos_deflated_sharpe"] = None if np.isnan(dsr) else float(dsr)
            m["n_trials"]            = n_trials
            response_dict["metrics"] = m
        except Exception as dsr_exc:
            logger.debug("Workflow DSR computation skipped: %s", dsr_exc)

        # IC Decay — run AlphaEvaluator on IS signal + prices
        try:
            is_prices = is_data.get("open")        # 时钟 c2：标签用开盘价
            is_signal = result.processed_signal
            if is_prices is not None and is_signal is not None:
                evaluator = AlphaEvaluator()
                ic_decay  = evaluator.ic_decay(is_signal, is_prices)
                response_dict["ic_decay"] = {
                    k: (None if (v is None or (isinstance(v, float) and np.isnan(v))) else float(v))
                    for k, v in ic_decay.items()
                }
            else:
                response_dict.setdefault("ic_decay", {})
        except Exception as ic_exc:
            logger.debug("IC decay computation skipped for workflow: %s", ic_exc)
            response_dict.setdefault("ic_decay", {})

    except Exception as exc:
        logger.warning("_add_workflow_pnl failed for '%s': %s", best_dsl[:60], exc)
        response_dict.setdefault("pnl_is",  [])
        response_dict.setdefault("pnl_oos", [])
        response_dict.setdefault("overfitting_score", 0.0)
        response_dict.setdefault("is_overfit", False)
        response_dict.setdefault("ic_decay", {})


# ---------------------------------------------------------------------------
# POST /api/workflow/generate  — Workflow A
# ---------------------------------------------------------------------------

@router.post("/workflow/generate", response_model=WorkflowResponse, tags=["Workflow"])
def workflow_generate(
    req:   WorkflowGenerateRequest,
    store: AlphaStore = Depends(get_store),
) -> WorkflowResponse:
    """
    Workflow A: natural language hypothesis → GP-optimized alpha.

    Pipeline:
      1. Generate ≥n_seed_dsls diverse DSLs (LLM + templates + mutations)
      2. Seed PopulationEvolver with all of them
      3. GP evolution for n_generations
         - fitness = OOS Sharpe − 0.2×turnover − 0.3×max(0, IS−OOS)
         - AlphaPool diversity filter (corr < 0.9)
      4. Optuna fine-tunes execution params of best structure
      5. Auto-save best alpha to AlphaStore ledger
    """
    from app.core.workflows.alpha_workflows import GenerationWorkflow
    from app.db.alpha_store import AlphaResult

    _acquire_gp_slot()
    try:
        dataset, is_data, oos_data = _resolve_dataset(
            req.dataset_name, req.dataset_start, req.dataset_end,
            req.n_tickers, req.n_days, req.seed, req.oos_ratio,
        )
        wf = GenerationWorkflow(
            pop_size        = req.pop_size,
            n_generations   = req.n_generations,
            n_optuna_trials = req.n_optuna,
            n_seed_dsls     = req.n_seed_dsls,
            oos_ratio       = req.oos_ratio,
            seed            = req.seed,
        )

        try:
            result = wf.run(hypothesis=req.hypothesis, dataset=dataset,
                            dataset_key=req.dataset_name or None)
        except Exception as exc:
            logger.exception("workflow_generate failed")
            raise HTTPException(status_code=500, detail=str(exc))

        # Build response dict + inject PnL series for frontend chart
        # (is_data / oos_data already resolved above)
        resp_dict = result.to_dict()
        resp_dict["metrics"] = _null_ratios_if_insufficient(resp_dict.get("metrics") or {})
        _add_workflow_pnl(resp_dict, result.best_dsl, result.best_config, is_data, oos_data)
        _record_run_manifest(
            run_type="workflow_generate", dataset=is_data, seed=req.seed,
            config={"pop_size": req.pop_size, "n_generations": req.n_generations,
                    "dataset_name": req.dataset_name, "oos_ratio": req.oos_ratio},
            summary={"best_dsl": result.best_dsl, "metrics": result.metrics},
        )
    finally:
        _gp_lock.release()

    # Auto-save best alpha
    try:
        m = result.metrics
        store.save(AlphaResult(
            dsl          = result.best_dsl,
            hypothesis   = req.hypothesis,
            sharpe       = float(m.get("is_sharpe") or 0.0),
            ann_return   = float(m.get("is_return") or 0.0),
            ann_turnover = float(m.get("is_turnover") or 0.0),
            reasoning    = result.explanation,
            status       = "candidate",
            **from_workflow_metrics(m, source="api/workflow"),   # 审计决定 2：均值与 IC-IR 分列
        ))
    except Exception:
        pass

    return WorkflowResponse(**resp_dict)


# ---------------------------------------------------------------------------
# POST /api/workflow/optimize  — Workflow B
# ---------------------------------------------------------------------------

@router.post("/workflow/optimize", response_model=WorkflowResponse, tags=["Workflow"])
def workflow_optimize(
    req:   WorkflowOptimizeRequest,
    store: AlphaStore = Depends(get_store),
) -> WorkflowResponse:
    """
    Workflow B: existing DSL → GP-optimized alpha.

    Pipeline:
      1. Parse + validate DSL; quick IS/OOS evaluation to diagnose quality
      2. Expand: original + n_mutations structural variants + targeted variants
         - high turnover → ts_decay_linear wrappers
         - low OOS Sharpe → signal combination / rank wrapping
         - overfitting → ts_mean smoothing
      3. GP evolution with expanded population (same core as Workflow A)
      4. Optuna fine-tunes best structure's execution parameters
      5. Auto-save best alpha to AlphaStore ledger
    """
    from app.core.workflows.alpha_workflows import OptimizationWorkflow
    from app.core.alpha_engine.parser import Parser, ParseError
    from app.core.alpha_engine.validator import AlphaValidator, ValidationError
    from app.db.alpha_store import AlphaResult

    # Pre-validate DSL — return 400 on syntax error
    try:
        node = Parser().parse(req.dsl)
        AlphaValidator().validate(node)
    except (ParseError, ValidationError, SyntaxError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"[Syntax Error] {exc}")

    _acquire_gp_slot()
    try:
        dataset, is_data, oos_data = _resolve_dataset(
            req.dataset_name, req.dataset_start, req.dataset_end,
            req.n_tickers, req.n_days, req.seed, req.oos_ratio,
        )
        wf = OptimizationWorkflow(
            pop_size        = req.pop_size,
            n_generations   = req.n_generations,
            n_optuna_trials = req.n_optuna,
            n_mutations     = req.n_mutations,
            oos_ratio       = req.oos_ratio,
            seed            = req.seed,
        )

        try:
            result = wf.run(dsl=req.dsl, dataset=dataset, dataset_key=req.dataset_name or None)
        except Exception as exc:
            logger.exception("workflow_optimize failed")
            raise HTTPException(status_code=500, detail=str(exc))

        # Build response dict + inject PnL series (is_data / oos_data already resolved above)
        resp_dict = result.to_dict()
        resp_dict["metrics"] = _null_ratios_if_insufficient(resp_dict.get("metrics") or {})
        _add_workflow_pnl(resp_dict, result.best_dsl, result.best_config, is_data, oos_data)
        _record_run_manifest(
            run_type="workflow_optimize", dataset=is_data, seed=req.seed,
            config={"pop_size": req.pop_size, "n_generations": req.n_generations,
                    "dataset_name": req.dataset_name, "oos_ratio": req.oos_ratio},
            summary={"best_dsl": result.best_dsl, "metrics": result.metrics},
        )
    finally:
        _gp_lock.release()

    # Auto-save best alpha
    try:
        m = result.metrics
        store.save(AlphaResult(
            dsl          = result.best_dsl,
            hypothesis   = req.dsl[:100],
            sharpe       = float(m.get("is_sharpe") or 0.0),
            ann_return   = float(m.get("is_return") or 0.0),
            ann_turnover = float(m.get("is_turnover") or 0.0),
            reasoning    = result.explanation,
            status       = "candidate",
            **from_workflow_metrics(m, source="api/workflow"),   # 审计决定 2：均值与 IC-IR 分列
        ))
    except Exception:
        pass

    return WorkflowResponse(**resp_dict)


# ===========================================================================
# SSE Streaming  —  POST /api/workflow/optimize/stream
#                   POST /api/workflow/generate/stream
#
# Events (NDJSON over text/event-stream):
#   {"type": "text",  "text": "...line..."}   — append to chat stream
#   {"type": "ping"}                           — keep-alive
#   {"type": "done",  "result": {...}}         — WorkflowResponse payload
#   {"type": "error", "message": "..."}        — terminal error
# ===========================================================================

async def _sse_run_workflow(
    worker_fn,          # Callable[[Callable[[str], None]], dict]  — runs in thread
    on_finish=None,     # Optional[Callable[[], None]] — called when worker exits
) -> StreamingResponse:
    """
    Generic SSE helper.

    worker_fn(emit_text) should:
      - call emit_text(line: str) for each progress message
      - return the final WorkflowResponse-shaped dict when done

    on_finish (if given) runs in the worker thread's finally block — used to
    release the global GP slot only when the job has actually stopped running.
    """
    event_queue: _queue.Queue = _queue.Queue()

    def _emit_text(line: str) -> None:
        event_queue.put({"type": "text", "text": line})

    def _run() -> None:
        try:
            result_dict = worker_fn(_emit_text)
            event_queue.put({"type": "done", "result": result_dict})
        except Exception as exc:
            logger.exception("SSE workflow worker failed")
            event_queue.put({"type": "error", "message": str(exc)})
        finally:
            if on_finish is not None:
                try:
                    on_finish()
                except Exception:
                    logger.exception("SSE workflow on_finish callback failed")

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    loop = asyncio.get_event_loop()

    async def _generate():
        while True:
            try:
                event = await loop.run_in_executor(
                    None, lambda: event_queue.get(timeout=180)
                )
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
                if event.get("type") in ("done", "error"):
                    break
            except _queue.Empty:
                yield 'data: {"type":"ping"}\n\n'

    return StreamingResponse(
        _generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control":    "no-cache",
            "X-Accel-Buffering": "no",
            "Connection":       "keep-alive",
        },
    )


# ---------------------------------------------------------------------------
# POST /api/workflow/optimize/stream  — Workflow B (streaming)
# ---------------------------------------------------------------------------

@router.post("/workflow/optimize/stream", tags=["Workflow"])
async def workflow_optimize_stream(
    req:   WorkflowOptimizeRequest,
    store: AlphaStore = Depends(get_store),
) -> StreamingResponse:
    """Streaming SSE version of workflow_optimize."""
    from app.core.alpha_engine.parser import Parser, ParseError
    from app.core.alpha_engine.validator import AlphaValidator, ValidationError

    try:
        node = Parser().parse(req.dsl)
        AlphaValidator().validate(node)
    except (ParseError, ValidationError, SyntaxError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"[Syntax Error] {exc}")

    _acquire_gp_slot()

    def _worker(emit_text):
        from app.core.workflows.alpha_workflows import OptimizationWorkflow
        from app.db.alpha_store import AlphaResult

        dataset, is_data, oos_data = _resolve_dataset(
            req.dataset_name, req.dataset_start, req.dataset_end,
            req.n_tickers, req.n_days, req.seed, req.oos_ratio,
        )
        wf = OptimizationWorkflow(
            pop_size        = req.pop_size,
            n_generations   = req.n_generations,
            n_optuna_trials = req.n_optuna,
            n_mutations     = req.n_mutations,
            oos_ratio       = req.oos_ratio,
            seed            = req.seed,
        )
        result = wf.run(dsl=req.dsl, dataset=dataset, on_progress=emit_text,
                        dataset_key=req.dataset_name or None)
        resp_dict = result.to_dict()
        resp_dict["metrics"] = _null_ratios_if_insufficient(resp_dict.get("metrics") or {})
        _add_workflow_pnl(resp_dict, result.best_dsl, result.best_config, is_data, oos_data)

        try:
            m = result.metrics
            store.save(AlphaResult(
                dsl          = result.best_dsl,
                hypothesis   = req.dsl[:100],
                sharpe       = float(m.get("is_sharpe") or 0.0),
                ann_return   = float(m.get("is_return") or 0.0),
                ann_turnover = float(m.get("is_turnover") or 0.0),
                reasoning    = result.explanation,
                status       = "candidate",
                **from_workflow_metrics(m, source="api/workflow"),   # 审计决定 2：均值与 IC-IR 分列
            ))
        except Exception as exc:
            # 静默吞掉 = 流式跑完了但结果**没落库**，用户以为存下了。
            logger.error("[workflow/stream] 结果保存失败，本次产出未入库: %s", exc)
            resp_dict["persist_error"] = str(exc)

        return resp_dict

    return await _sse_run_workflow(_worker, on_finish=_gp_lock.release)


# ---------------------------------------------------------------------------
# POST /api/workflow/generate/stream  — Workflow A (streaming)
# ---------------------------------------------------------------------------

@router.post("/workflow/generate/stream", tags=["Workflow"])
async def workflow_generate_stream(
    req:   WorkflowGenerateRequest,
    store: AlphaStore = Depends(get_store),
) -> StreamingResponse:
    """Streaming SSE version of workflow_generate."""

    _acquire_gp_slot()

    def _worker(emit_text):
        from app.core.workflows.alpha_workflows import GenerationWorkflow
        from app.db.alpha_store import AlphaResult

        dataset, is_data, oos_data = _resolve_dataset(
            req.dataset_name, req.dataset_start, req.dataset_end,
            req.n_tickers, req.n_days, req.seed, req.oos_ratio,
        )
        wf = GenerationWorkflow(
            pop_size        = req.pop_size,
            n_generations   = req.n_generations,
            n_optuna_trials = req.n_optuna,
            n_seed_dsls     = req.n_seed_dsls,
            oos_ratio       = req.oos_ratio,
            seed            = req.seed,
        )
        result = wf.run(hypothesis=req.hypothesis, dataset=dataset, on_progress=emit_text,
                        dataset_key=req.dataset_name or None)
        resp_dict = result.to_dict()
        resp_dict["metrics"] = _null_ratios_if_insufficient(resp_dict.get("metrics") or {})
        _add_workflow_pnl(resp_dict, result.best_dsl, result.best_config, is_data, oos_data)

        try:
            m = result.metrics
            store.save(AlphaResult(
                dsl          = result.best_dsl,
                hypothesis   = req.hypothesis,
                sharpe       = float(m.get("is_sharpe") or 0.0),
                ann_return   = float(m.get("is_return") or 0.0),
                ann_turnover = float(m.get("is_turnover") or 0.0),
                reasoning    = result.explanation,
                status       = "candidate",
                **from_workflow_metrics(m, source="api/workflow"),   # 审计决定 2：均值与 IC-IR 分列
            ))
        except Exception:
            pass

        return resp_dict

    return await _sse_run_workflow(_worker, on_finish=_gp_lock.release)
