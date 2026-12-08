"""
order_manager.py — 确定性执行工作流（Phase 12.1 / 12.2 / 12.4）

PM 美元账本的最后一行目标权重 → moomoo 纸交易订单 → 成交对账回 PositionStore。
全程确定性代码，LLM 不参与。

一个交易日的执行周期（`run_cycle`）
-----------------------------------
1. 对账（= 崩溃恢复，同一条代码路径）：读券商订单与持仓，把新增成交落账，
   核对"上一可信快照 + 我方订单新增成交"是否等于券商持仓。
2. 全平熔断已开启 → 只继续全平，不调仓。
3. 对账不干净（持仓对不上 / 有找不到的在途单 / 读数不稳定）→ **不交易**，等人确认。
4. 数据新鲜度：决策日必须是"最近一个已收盘的交易日"，且当前时刻在其收盘之后。
5. 资金切片：只动用 paper_aum 这么多钱（账户里多出来的闲置）。切片权益 = paper_aum +
   账户自建立基准以来的盈亏；股数、风控上限、日亏熔断、净值全部按切片算。
   账户建立基准时的资产 < paper_aum → 不交易（不能分配比账户实有更多的钱）。
6. 撤掉更早决策日仍在途的我方调仓单。
7. 目标权重 → 股数订单 → 幂等去重 → 下单前风控门 → 先写意图、再下单。

收盘后下单、DAY 有效、次日开盘成交 —— 与模拟账本"决策日收盘价成交"的差，
正是 12.3 保真度报告要量的东西。

并发：同一进程内用一把锁串行化（调度器与人工 API 可能同时触发）。多进程部署不在本期范围。
"""

from __future__ import annotations

import json
import logging
from contextlib import contextmanager
import math
import re
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Callable, Dict, List, Mapping, Optional

import pandas as pd

from app.core.execution.broker_gateway import (
    DUST_QTY, AccountSnapshot, BrokerError, BrokerGateway, BrokerPosition, OrderQuery,
    OrderRequest, is_open_status,
)
from app.core.execution.order_builder import (
    PURPOSE_FLATTEN, PURPOSE_REBALANCE, build_flatten_orders, build_rebalance_orders,
    is_own_client_id,
)
from app.core.execution.pretrade_gate import (
    GateContext, OpenOrder, PreTradeLimits, check, increases_risk,
)
from app.db.execution_store import (
    ST_PENDING, ST_SUBMITTED, ExecutionStore, close_snapshot_eligible,
)

logger = logging.getLogger(__name__)


def _finite_or_none(value: float) -> Optional[float]:
    return value if math.isfinite(value) else None


#: moomoo 纸交易账本在 PositionStore 里的 book id。
#: 0 = 内部模拟组合账本（PORTFOLIO_BOOK_ID），正数 = 各 alpha 影子账本，负数不会冲突。
LIVE_BOOK_ID = -1

_LOCK = threading.RLock()
_CID_RE = re.compile(r"^qa([RF])(-?\d+)-(\d{8})(\d{6})?-(.+)-([BS])$")
_STABLE_READ_ATTEMPTS = 3
#: 撤单后等待券商确认终态：轮询次数 × 间隔秒。moomoo 的撤单是**异步**的 —— 请求被受理
#: 不等于订单已结束，期间原单仍可能成交（审计 F04）。等不到就本轮不下新单。
_CANCEL_WAIT_POLLS = 10
_CANCEL_WAIT_S = 1.0


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def parse_client_id(cid: str) -> Optional[dict]:
    m = _CID_RE.match(str(cid or ""))
    if not m:
        return None
    tag, book, ymd, _hms, ticker, side = m.groups()
    return {"purpose": PURPOSE_FLATTEN if tag == "F" else PURPOSE_REBALANCE,
            "book_id": int(book), "decision_date": datetime.strptime(ymd, "%Y%m%d").date(),
            "ticker": ticker, "side": "BUY" if side == "B" else "SELL"}


def _date_of(ts: str, default: date) -> date:
    """券商时间串（交易所本地时间 'YYYY-MM-DD HH:MM:SS.fff'）的日期部分；解析不了用 default。"""
    t = pd.to_datetime(str(ts)[:10], errors="coerce", format="%Y-%m-%d")
    return default if pd.isna(t) else t.date()


# ---------------------------------------------------------------------------
# 交易日历：决策日是否"最近一个已收盘的交易日"
# ---------------------------------------------------------------------------

def market_today(now: datetime) -> date:
    """美东日期（交易日按交易所所在地计）。"""
    return pd.Timestamp(now).tz_convert("America/New_York").date()


def last_closed_session(now: datetime) -> date:
    """收盘时刻 ≤ now 的最近一个交易日（与摄取共用 market_calendar 的同一定义）。"""
    from app.core.data_engine import market_calendar
    return market_calendar.last_closed_session(now).date()


def freshness_problem(decision_date: date, now: datetime) -> str:
    """返回空串 = 可以按这个决策日下单；否则返回拒绝原因。"""
    from app.core.data_engine.market_calendar import session_close_utc
    close = session_close_utc(decision_date)
    if close is None:
        return "not_a_trading_day"
    if now < close:
        return "session_not_closed"
    if decision_date != last_closed_session(now):
        return "stale_decision_date"
    return ""


# ---------------------------------------------------------------------------
# 报告
# ---------------------------------------------------------------------------

class ReconcileConflict(RuntimeError):
    """当前券商读数无法建立人工确认基线。"""


@dataclass
class ReconcileReport:
    market_date:   str
    status:        str                       # baseline|clean|discrepancy|unresolved|unstable|accepted
    account:       dict
    positions:     Dict[str, dict]
    history_ok:    bool                      # 无默认值："订单查全了"必须由查询结果给出
    discrepancies: List[dict] = field(default_factory=list)
    unresolved:    List[dict] = field(default_factory=list)
    #: 下单调用报错、当天在券商侧还查不到的单：不重试、不阻断，次日再判定
    awaiting_confirmation: List[dict] = field(default_factory=list)
    fills:         List[dict] = field(default_factory=list)
    adopted:       List[str] = field(default_factory=list)
    day_return:    Optional[float] = None
    return_basis:  Optional[dict] = None
    # 供本周期后续步骤复用（不进 to_dict）
    account_obj:   Optional[AccountSnapshot] = None
    position_objs: Dict[str, BrokerPosition] = field(default_factory=dict)

    @property
    def blocking(self) -> bool:
        return self.status in ("discrepancy", "unresolved", "unstable")

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("account_obj", None)
        d.pop("position_objs", None)
        return d


@dataclass
class ExecutionReport:
    mode:            str = "moomoo_paper"
    decision_date:   str = ""
    blocked:         str = ""
    gateway:         Optional[dict] = None
    reconcile:       Optional[dict] = None
    n_planned:       int = 0
    n_duplicate:     int = 0
    n_gate_rejected: int = 0
    n_submitted:     int = 0
    n_submit_errors: int = 0
    orders:          List[dict] = field(default_factory=list)
    gate:            Optional[dict] = None
    build:           Optional[dict] = None
    cancelled_stale: List[str] = field(default_factory=list)
    risk_cleanup:    Optional[dict] = None
    flatten:         Optional[dict] = None
    quote_error:     str = ""                  # F09：独立报价取不到时的原因（新开仓因此被拦）
    permit:          Optional[dict] = None     # 本轮核对的运行许可（审计 R3）
    #: 资金利用（外部审查 2026-10-18 F14）：买入力不预支未成交卖单的现金 —— 保守，但会让"先卖后买"
    #: 跨两个交易日。这里记下实际用了多少，事后能看出钱有没有闲着
    capital:         Optional[dict] = None

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# OrderManager
# ---------------------------------------------------------------------------

class OrderManager:
    def __init__(
        self,
        gateway: BrokerGateway,
        store: Optional[ExecutionStore] = None,
        position_store=None,
        *,
        limits: PreTradeLimits,
        paper_aum: float,
        limit_band_bps: float,
        flatten_band_bps: float,
        book_id: int = LIVE_BOOK_ID,
        clock: Optional[Callable[[], datetime]] = None,
        sleep: Optional[Callable[[float], None]] = None,
        cancel_wait_polls: int = _CANCEL_WAIT_POLLS,
        cancel_wait_s: float = _CANCEL_WAIT_S,
        permit_check: Optional[Callable] = None,
    ) -> None:
        if not (math.isfinite(paper_aum) and paper_aum > 0):
            raise ValueError(f"paper_aum 必须为正：{paper_aum!r}")
        self._sleep = sleep or time.sleep
        self.cancel_wait_polls = int(cancel_wait_polls)
        self.cancel_wait_s = float(cancel_wait_s)
        self.gw = gateway
        self.store = store or ExecutionStore()
        if position_store is None:
            from app.db.position_store import PositionStore
            position_store = PositionStore()
        self.pstore = position_store
        self.limits = limits
        self.paper_aum = float(paper_aum)
        self.limit_band_bps = float(limit_band_bps)
        self.flatten_band_bps = float(flatten_band_bps)
        self.book_id = int(book_id)
        self._clock = clock or _utcnow
        #: 运行许可（2026-10-25 审计 R3）：每轮下调仓单之前调用，返回 run_permit.PermitDecision。
        #: `from_settings`（生产路径）一律装上；直接构造（单元测试）不装 = 不核对
        self.permit_check = permit_check

    #: 等另一个进程放开这个账户最多这么久（撤单确认轮询要几十秒）；等不到 → 本轮不动这个账户
    ACCOUNT_LOCK_TIMEOUT_S = 180.0

    @contextmanager
    def _account_lock(self):
        """
        账户级互斥（外部审查 2026-10-18 F08）：进程内 RLock + 操作系统文件锁。
        调度器、`python -m app.tasks.forward run-now`、API 手动触发、恢复任务是不同进程，
        进程内的锁挡不住它们同时对一个账户撤单 / 下单。锁文件放在执行库同目录的 `.locks/` 下。
        拿不到 → BrokerError（各调用方对券商不可用本来就是 fail-safe：不下新单）。
        """
        from app.db.process_lock import ProcessLockTimeout, process_lock
        with _LOCK:  # 进程内线程互斥（RLock，可重入）
            try:
                with process_lock(self._account_lock_path(), timeout_s=self.ACCOUNT_LOCK_TIMEOUT_S):
                    self._check_account_binding()
                    yield
            except ProcessLockTimeout as exc:
                raise BrokerError(f"另一个进程正在操作这个账户（{exc}）—— 本轮不动它") from exc

    @contextmanager
    def try_account_lock(self):
        """
        不等待的账户锁（盘中巡检用）：拿到 → True；另一个线程 / 进程正在操作这个账户 → False（本拍什么都不做）。
        与 `_account_lock` 是同一把锁（同一个进程内 RLock + 同一个账户锁文件）。
        """
        from app.db.process_lock import ProcessLockTimeout, process_lock
        if not _LOCK.acquire(blocking=False):
            yield False
            return
        try:
            cm = process_lock(self._account_lock_path(), timeout_s=0.0)
            try:
                cm.__enter__()
            except ProcessLockTimeout:
                logger.info("[order_manager] 账户锁被另一个进程占用（不等待）")
                yield False
                return
            try:
                self._check_account_binding()
                yield True
            finally:
                cm.__exit__(None, None, None)
        finally:
            _LOCK.release()

    def _account_key(self) -> str:
        """
        券商账户身份 = 券商 / 证券公司 / 环境 / 解析出的账户 id（复审 2026-10-19 §5.3）。
        拿不到账户 id → 不交易：锁和对账都要知道是哪个账户。
        """
        d = self.gw.describe() or {}
        acc = d.get("acc_id")
        if not acc:
            raise BrokerError(f"券商账户身份不明（{d}）—— 不知道是哪个账户，不加锁、不交易")
        return f"{d.get('broker', '?')}-{d.get('security_firm', '')}-{d.get('trd_env', '')}-{acc}"

    def _account_lock_path(self):
        """锁按**券商账户**建在整台机器共用的目录里 —— 不同执行库目录的两套部署操作同一账户也互斥。"""
        from app.db.process_lock import lock_path_for
        return lock_path_for("account", self._account_key(), _account_lock_dir())

    def _check_account_binding(self) -> None:
        """
        执行库第一次用时绑定账户；之后解析出另一个账户（如 moomoo_trd_acc_id=0 自动取到了别的模拟账户）
        → 拒绝：这份执行库里的基准、在途单、持仓都属于原来那个账户。
        """
        key = self._account_key()
        bound = self.store.get_state("bound_account")
        if bound is None:
            self.store.set_state("bound_account", key)
            self.store.add_event("account_bound", "system", key)
            return
        if bound != key:
            raise BrokerError(f"账户身份变了：执行库绑定的是 {bound}，这次连到的是 {key} —— 不交易。"
                              f"确认无误要换账户，请用新的执行库")

    @classmethod
    def from_settings(cls, gateway: BrokerGateway, store: Optional[ExecutionStore] = None,
                      position_store=None, clock=None) -> "OrderManager":
        from app.config import settings
        from app.core.execution.run_permit import settings_check
        return cls(
            gateway, store, position_store,
            limits=PreTradeLimits.from_settings(settings),
            paper_aum=float(settings.paper_aum),
            limit_band_bps=float(settings.exec_limit_band_bps),
            flatten_band_bps=float(settings.exec_flatten_band_bps),
            clock=clock,
            permit_check=settings_check(settings),
        )

    # ------------------------------------------------------------------
    # 资金切片
    # ------------------------------------------------------------------

    def _baseline_assets(self) -> Optional[float]:
        raw = self.store.get_state("baseline_total_assets")
        return None if raw is None else float(raw)

    def slice_equity(self, total_assets: float) -> Optional[float]:
        """
        划给本系统的资金现在值多少 = paper_aum + 账户自建立基准以来的盈亏。
        账户专供本系统（见 config.execution_mode），所以账户的全部盈亏都归这块切片。
        还没有基准（账户从未出现过正资产）→ None。

        为什么不直接用账户总资产：纸账户有 $1,000,000、计划只用 $10,000 时，按账户算会把
        单票 10% 下成 $100,000；而 $10k 切片亏 5% 只是账户的 0.05%，日亏熔断永远不触发。
        """
        base = self._baseline_assets()
        return None if base is None else self.paper_aum + (float(total_assets) - base)

    # ------------------------------------------------------------------
    # 对账 / 恢复
    # ------------------------------------------------------------------

    def reconcile(self) -> ReconcileReport:
        with self._account_lock():
            return self._reconcile(accept=False)

    def accept_discrepancies(self, actor: str, reason: str) -> ReconcileReport:
        """
        人工确认：以券商当前状态为准重新建立可信基准。
        找不到的在途单按"未到达券商"/"券商侧已不存在"结案。审计日志里记下是谁、为什么。
        """
        if not actor or not reason:
            raise ValueError("接受对账差异必须写明操作人与原因")
        with self._account_lock():
            rep = self._reconcile(accept=True)
            self.store.add_event("reconcile_accepted", actor, reason,
                                 {"discrepancies": rep.discrepancies, "unresolved": rep.unresolved})
            return rep

    def _stable_read(self, since: date):
        """订单 → 持仓 → 账户 → 订单；两次订单的累计成交一致才算读到一致的状态。"""
        sig = lambda q: sorted((o.broker_order_id, o.dealt_qty) for o in q.orders)  # noqa: E731
        for _ in range(_STABLE_READ_ATTEMPTS):
            q1 = self.gw.orders(since)
            pos = self.gw.positions()
            acct = self.gw.account()
            q2 = self.gw.orders(since)
            if sig(q1) == sig(q2):
                return q2, pos, acct, True
        logger.warning("[exec] 连续 %d 次读到的成交在变化（盘中成交中），本轮对账不作判定",
                       _STABLE_READ_ATTEMPTS)
        return q2, pos, acct, False

    def _query_since(self, today: date) -> date:
        ds = [r.decision_date for r in self.store.open_orders(self.book_id)]
        snap = self.store.latest_snapshot()
        if snap is not None:
            ds.append(snap.market_date)
        start = min(ds) if ds else today
        return start - timedelta(days=7)

    def _reconcile(self, accept: bool) -> ReconcileReport:
        from app.core.data_engine.market_calendar import last_trading_day
        now = self._clock()
        market_date = last_trading_day(market_today(now)).date()
        q, pos, acct, stable = self._stable_read(self._query_since(market_date))
        if accept and not stable:
            # 盘中成交进行中时把券商状态立成基准，基准本身就和成交记录对不上
            raise ReconcileConflict("券商读数不稳定（盘中成交进行中），不能作为新基准 —— 请稍后再接受")

        # remark 只是券商侧的备注，**不保证唯一**（官方文档没有任何去重承诺）。同一 remark
        # 出现在两张券商订单上 = 重复下单已经发生：不能用 dict 静默覆盖成一张，必须阻断等人看。
        own: Dict[str, object] = {}
        dupes: Dict[str, set] = {}
        for o in q.orders:
            if not is_own_client_id(o.client_id):
                continue
            prev = own.get(o.client_id)
            if prev is not None and prev.broker_order_id != o.broker_order_id:
                dupes.setdefault(o.client_id, {prev.broker_order_id}).add(o.broker_order_id)
                continue
            own[o.client_id] = o
        unresolved: List[dict] = [
            {"client_id": cid, "reason": "duplicate_remark", "broker_order_ids": sorted(ids)}
            for cid, ids in sorted(dupes.items())]
        if accept and dupes:
            raise ReconcileConflict(f"券商订单备注重复，请先核对订单：{sorted(dupes)}")
        awaiting: List[dict] = []

        # 1) 本地在途单：在券商侧找得到 → 交给第 2 步落账；找不到 → 判定
        for row in self.store.open_orders(self.book_id):
            if row.client_id in own:
                continue
            if accept:
                if row.status == ST_PENDING:
                    self.store.mark_not_submitted(row.client_id, "人工接受：券商侧找不到")
                else:
                    self.store.apply_broker_state(row.client_id, _missing_order(row), market_date)
                continue
            if row.status == ST_PENDING:
                # 【审计 F03】"发出过没有"以前靠 last_err_msg 推断：只有下单**报错**才非空。
                # 进程死在"券商已收单 → 本地 mark_submitted"之间时它同样为空，于是被判成
                # "从未发出"、同日重下 —— 而刚收的单完全可能还没出现在订单列表里。
                # 现在下单调用之前先落 submit_attempted_at：只有它为空才能确定没发出去。
                attempted = row.submit_attempted_at is not None or bool(row.last_err_msg)
                if not attempted and q.history_ok:
                    # 写了意图、但下单调用从未发出（崩在下单之前）→ 券商不可能收到
                    self.store.mark_not_submitted(row.client_id, "券商侧不存在该 remark，确认未提交")
                    continue
                if attempted and row.decision_date >= market_date:
                    # 发出过（或报错 / 超时）的当天：券商可能已收单只是还没出现在列表里。
                    # 判成"未提交"会触发同日重试 → 可能挂出两张同 remark 的单。
                    # 保持待确认：不重试（PENDING 不可重试），并计入风控的在途包络。
                    awaiting.append({"client_id": row.client_id, "ticker": row.ticker,
                                     "error": row.last_err_msg or "submit_attempted"})
                    continue
                if attempted and q.history_ok:
                    # 之后的交易日、历史订单里仍查不到 → 确认券商没收到
                    self.store.mark_not_submitted(
                        row.client_id, f"下单报错且之后的交易日券商侧仍不存在：{row.last_err_msg}")
                    continue
            unresolved.append({"client_id": row.client_id, "status": row.status,
                               "ticker": row.ticker, "history_ok": q.history_ok})

        # 2) 我方订单的成交增量落账（本地没有的 → 补登）
        fills, adopted = [], []
        for cid, bo in own.items():
            if cid in dupes:
                continue
            if self.store.get(cid) is None:
                meta = parse_client_id(cid) or {}
                self.store.adopt_broker_order(
                    bo, meta.get("book_id", self.book_id),
                    meta.get("decision_date", market_date),
                    meta.get("purpose", PURPOSE_REBALANCE), ref_price=0.0)
                adopted.append(cid)
                logger.warning("[exec] 券商侧有我方订单 %s 但本地无记录 → 已补登", cid)
            inc = self.store.apply_broker_state(cid, bo, _date_of(bo.updated_time, market_date))
            if inc is not None:
                fills.append({"client_id": cid, "ticker": inc.ticker, "qty": inc.qty,
                              "price": inc.price, "ref_price": inc.ref_price,
                              "fill_date": str(inc.fill_date)})

        # 3) 账本推算 vs 券商持仓
        broker_qty = {tk: p.qty for tk, p in pos.items()}
        trusted = self.store.latest_snapshot(trusted_only=True)
        discrepancies: List[dict] = []
        if trusted is None:
            status = "baseline"
        else:
            expected = self._expected_positions(trusted)
            for tk in sorted(set(expected) | set(broker_qty)):
                e, b = expected.get(tk, 0.0), broker_qty.get(tk, 0.0)
                if abs(e - b) > DUST_QTY:
                    discrepancies.append({"ticker": tk, "expected": e, "broker": b})
            # 第 18 条：股数比例像拆股 / 合股 → 标出来，方便人对账（差异照样阻断下单，直到人接受）
            from app.core.data_engine.corporate_actions import annotate_discrepancies
            discrepancies = annotate_discrepancies(discrepancies)
            status = "discrepancy" if discrepancies else "clean"
        if unresolved:
            status = "unresolved"
        if not stable:
            status = "unstable"
        if accept:
            status = "accepted"

        positions = {tk: {"qty": p.qty, "price": p.nominal_price, "market_val": p.market_val}
                     for tk, p in pos.items()}
        current_snapshot = self.store.add_snapshot(
            market_date=market_date, account=acct, positions=positions,
            discrepancies=discrepancies + unresolved, status=status,
            note="" if q.history_ok else f"history_unavailable: {q.history_error}", taken_at=now)
        if (self.store.get_state("baseline_total_assets") is None
                and status in ("baseline", "clean", "accepted") and acct.total_assets > 0):
            # 净值基线 = 第一次在可信对账里看到的**正**资产（空账户之后才入金也能建立基线；
            # 记成 0 的话之后所有净值都是 x/0）。一旦建立就不再改 —— 接受差异也不重置。
            self.store.set_state("baseline_total_assets", repr(float(acct.total_assets)))

        # 日收益按**切片**算（上一可信快照 → 现在），不是按整个账户
        prev = self.store.trusted_before(market_date)
        slice_now = self.slice_equity(acct.total_assets)
        slice_prev = (self.slice_equity(prev.total_assets)
                      if close_snapshot_eligible(prev, market_date, now) else None)
        day_ret = (slice_now / slice_prev - 1.0
                   if slice_now is not None and slice_prev is not None and slice_prev > 0 else None)
        if day_ret is not None and not math.isfinite(day_ret):
            day_ret = None

        if status in ("baseline", "clean", "accepted"):
            self._record_book(market_date, acct, pos, day_ret=day_ret, previous_equity=slice_prev,
                              history_ok=q.history_ok)
        if status in ("discrepancy", "unresolved", "unstable"):
            logger.error("[exec] 对账状态=%s → 本轮不下单 | 差异=%s | 未解决=%s",
                         status, discrepancies, unresolved)

        return ReconcileReport(
            market_date=str(market_date), status=status,
            account={"total_assets": acct.total_assets, "cash": acct.cash,
                     "power": acct.power, "market_val": acct.market_val,
                     "currency": acct.currency,
                     "paper_aum": self.paper_aum, "slice_equity": slice_now},
            positions=positions, discrepancies=discrepancies, unresolved=unresolved,
            awaiting_confirmation=awaiting,
            fills=fills, adopted=adopted, day_return=day_ret, history_ok=q.history_ok,
            return_basis={"current_snapshot_id": current_snapshot.id,
                          "current_market_date": str(current_snapshot.market_date),
                          "current_taken_at": current_snapshot.taken_at.isoformat(),
                          "previous_snapshot_id": prev.id if prev is not None else None,
                          "previous_market_date": str(prev.market_date) if prev is not None else None,
                          "previous_taken_at": prev.taken_at.isoformat() if prev is not None else None},
            account_obj=acct, position_objs=pos)

    def _expected_positions(self, trusted) -> Dict[str, float]:
        """
        可信快照的持仓 + 该快照之后入账的我方成交增量（含成交撤销的负增量）。
        同一轮对账"先入账成交、后写快照"，且读数稳定性已确认，所以快照之前入账的成交
        都已体现在快照持仓里 —— 按快照 id 切分不会重复也不会遗漏。
        """
        expected = {tk: float(d["qty"]) for tk, d in json.loads(trusted.positions_json).items()}
        for f in self.store.fills_after_snapshot(trusted.id, self.book_id):
            expected[f.ticker] = expected.get(f.ticker, 0.0) + float(f.qty)
        return expected                     # 零股噪声由调用方按 DUST_QTY 比较时吸收

    def _record_book(self, market_date: date, acct: AccountSnapshot,
                     pos: Dict[str, BrokerPosition], *, day_ret: Optional[float],
                     previous_equity: Optional[float], history_ok: bool) -> None:
        """把券商真相写进 PositionStore 的 LIVE_BOOK_ID 账本（与模拟账本同表、可并排比较）。"""
        from app.db.position_store import DailyPnL
        seq = self.slice_equity(acct.total_assets)     # None：账户还没出现过正资产
        if seq is not None and not math.isfinite(seq):
            seq = None
        ta = seq if seq is not None and seq > 0 else 0.0
        equity = _finite_or_none(seq / self.paper_aum) if seq is not None else None
        net_ret = day_ret
        weights = {tk: _finite_or_none(p.market_val / ta) if ta > 0 else None for tk, p in pos.items()}

        agg: Dict[str, dict] = {}
        complete_cost = history_ok
        for f in self.store.fills(book_id=self.book_id):
            if f.fill_date != market_date:
                continue
            a = agg.setdefault(f.ticker, {"qty": 0.0, "notional": 0.0, "shortfall": 0.0,
                                          "cost_missing": False, "has_buy": False, "has_sell": False})
            a["qty"] += f.qty
            a["notional"] += f.qty * f.price
            a["has_buy"] = a["has_buy"] or f.qty > 0
            a["has_sell"] = a["has_sell"] or f.qty < 0
            if f.ref_price is not None and math.isfinite(f.ref_price) and f.ref_price > 0:
                a["shortfall"] += f.qty * (f.price - f.ref_price)
            else:
                complete_cost = False
                a["cost_missing"] = True
        shortfall = sum(a["shortfall"] for a in agg.values())
        cost_bps = (shortfall / previous_equity * 1e4
                    if complete_cost and net_ret is not None and previous_equity is not None and previous_equity > 0 else None)
        if cost_bps is not None:
            cost_bps = _finite_or_none(cost_bps)
        fills = [{
            "ticker": tk, "target_weight": None, "filled_weight": weights.get(tk, 0.0) if ta > 0 else None,
            "fill_price": (_finite_or_none(a["notional"] / a["qty"])
                           if abs(a["qty"]) > DUST_QTY and not (a["has_buy"] and a["has_sell"]) else None),
            "cost_usd": None if a["cost_missing"] else _finite_or_none(a["shortfall"]), "reject_reason": "",
            "traded_weight": _finite_or_none(a["notional"] / ta) if ta > 0 else None, "unfilled_weight": None,
        } for tk, a in sorted(agg.items())]
        self.pstore.record_day(
            self.book_id, market_date, weights, fills,
            DailyPnL(alpha_id=self.book_id, date=str(market_date),
                     gross_ret=None, net_ret=net_ret,
                     cost_bps=cost_bps, equity=equity))

    # ------------------------------------------------------------------
    # 调仓
    # ------------------------------------------------------------------

    def run_cycle(self, target_weights: pd.Series, ref_prices: pd.Series,
                  adv_usd: pd.Series, decision_date: date, *,
                  sectors: Optional[Mapping[str, object]] = None,
                  no_trade_band: float = 0.0, quarantined=()) -> ExecutionReport:
        """
        sectors       : 标的 → 行业（下单层行业上限用；缺失则只按单票约束）。
        no_trade_band : 相对**券商实际持仓**的无交易带（权重单位），见 build_rebalance_orders。
        quarantined   : 疑似未知公司行动、隔离中的标的（用户决定第 18 条）：盘前风控门拒绝它们的加风险单。
        """
        with self._account_lock():
            return self._run_cycle(target_weights, ref_prices, adv_usd, decision_date,
                                   dict(sectors or {}), float(no_trade_band), frozenset(quarantined or ()))

    def _await_terminal(self, broker_ids: List[str]) -> List[str]:
        """
        撤单之后轮询券商，直到这些订单都进入终态。返回仍未确认的 id（空 = 全部确认）。
        订单列表里**查不到**的也算未确认 —— 不知道 ≠ 已结束。
        """
        pending = {str(b) for b in broker_ids if b}
        if not pending:
            return []
        since = market_today(self._clock()) - timedelta(days=7)
        for i in range(max(1, self.cancel_wait_polls)):
            st = {o.broker_order_id: o.status for o in self.gw.orders(since).orders}
            pending = {b for b in pending if b not in st or is_open_status(st[b])}
            if not pending:
                return []
            if i < self.cancel_wait_polls - 1:
                self._sleep(self.cancel_wait_s)
        logger.error("[exec] %d 张撤单在 %d 次轮询后仍未进入终态：%s",
                     len(pending), self.cancel_wait_polls, sorted(pending))
        return sorted(pending)

    def _open_order_envelope(self) -> List[OpenOrder]:
        """本地仍在途（含下单结果未知的 PENDING）的我方订单 → 风控门的最坏情况包络。"""
        return [OpenOrder(ticker=r.ticker, side=r.side,
                          remaining_qty=max(float(r.qty) - float(r.dealt_qty or 0.0), 0.0),
                          limit_price=float(r.limit_price))
                for r in self.store.open_orders(self.book_id)]

    def maintain(self, reason: str) -> ExecutionReport:
        """
        不调仓的日子（没有可交易信号、策略门硬拦截）也要做的事：对账（成交照样会发生、
        账本照样要更新），以及熔断开启时**续做全平** —— 全平不能依赖当天有没有策略信号。
        """
        from app.core.data_engine.market_calendar import CalendarUnavailable
        with self._account_lock():
            rep = ExecutionReport(blocked=f"maintenance_only: {reason}")
            rep.gateway = self.gw.describe()
            try:
                rec = self._reconcile(accept=False)
            except (BrokerError, CalendarUnavailable) as exc:
                logger.error("[exec] 维护对账失败: %s", exc)
                rep.blocked = f"reconcile_failed: {exc}"
                return rep
            rep.reconcile = rec.to_dict()
            if self.store.kill_switch().get("engaged"):
                rep.flatten = self._ensure_flatten(rec)
            return rep

    def _handle_depleted_slice(self, rec: ReconcileReport, rep: ExecutionReport) -> ExecutionReport:
        """切片耗尽后清理本 book 的调仓单；保留全平单，确认终态并补记撤单期间的成交。"""
        from app.core.data_engine.market_calendar import CalendarUnavailable
        cleanup = {"requested": [], "unconfirmed": [], "errors": [], "unknown_submission": []}
        rep.risk_cleanup = cleanup
        if rec.blocking:
            cleanup["errors"].append({"stage": "initial_reconcile", "error": rec.status})
        broker_ids = []
        for row in self.store.open_orders(self.book_id):
            if row.purpose == PURPOSE_FLATTEN:
                continue
            if row.status != ST_SUBMITTED or not row.broker_order_id:
                cleanup["unknown_submission"].append(row.client_id)
                continue
            try:
                self.gw.cancel(row.broker_order_id)
                cleanup["requested"].append(row.client_id)
                broker_ids.append(row.broker_order_id)
            except BrokerError as exc:
                logger.error("[exec] 切片耗尽后撤单失败 %s: %s", row.client_id, exc)
                cleanup["errors"].append({"client_id": row.client_id, "error": str(exc)})
        if broker_ids:
            try:
                cleanup["unconfirmed"] = self._await_terminal(broker_ids)
                rec = self._reconcile(accept=False)
                rep.reconcile = rec.to_dict()
                if rec.blocking:
                    cleanup["errors"].append({"stage": "reconcile", "error": rec.status})
            except (BrokerError, CalendarUnavailable) as exc:
                logger.error("[exec] 切片耗尽后的撤单确认或对账失败: %s", exc)
                cleanup["errors"].append({"stage": "confirmation_or_reconcile", "error": str(exc)})
        if self.store.kill_switch().get("engaged"):
            rep.flatten = self._ensure_flatten(rec)
            rep.blocked = "kill_switch_engaged"
            return rep
        rep.blocked = ("slice_depleted_cleanup_incomplete" if any(cleanup[k] for k in
                       ("unconfirmed", "errors", "unknown_submission")) else "slice_depleted")
        return rep

    def _run_cycle(self, target_weights, ref_prices, adv_usd, decision_date,
                   sectors=None, no_trade_band: float = 0.0, quarantined: frozenset = frozenset()) -> ExecutionReport:
        from app.core.data_engine.market_calendar import CalendarUnavailable
        rep = ExecutionReport(decision_date=str(decision_date))
        rep.gateway = self.gw.describe()
        try:
            rec = self._reconcile(accept=False)
        except (BrokerError, CalendarUnavailable) as exc:
            logger.error("[exec] 对账失败 → 本轮不下单: %s", exc)
            rep.blocked = f"reconcile_failed: {exc}"
            return rep
        rep.reconcile = rec.to_dict()

        if self.store.kill_switch().get("engaged"):
            rep.flatten = self._ensure_flatten(rec)
            rep.blocked = "kill_switch_engaged"
            return rep
        equity_now = self.slice_equity(rec.account_obj.total_assets)
        if equity_now is not None and equity_now <= 0:
            return self._handle_depleted_slice(rec, rep)
        if rec.blocking:
            rep.blocked = f"reconcile_{rec.status}"
            return rep

        try:
            why = freshness_problem(decision_date, self._clock())
        except CalendarUnavailable as exc:
            logger.error("[exec] 交易日历不可用 → 本轮不下单: %s", exc)
            why = "calendar_unavailable"
        if why:
            logger.warning("[exec] 决策日 %s 不可下单：%s", decision_date, why)
            rep.blocked = why
            return rep

        # 2026-10-25 审计 R3：新增风险之前核对运行许可（每轮重新核对）；不通过 → 不发调仓单。
        # 上面的对账 / 熔断续平照常（维护不需要许可）
        if self.permit_check is not None:
            dec = self.permit_check(self)
            rep.permit = dec.to_dict()
            if not dec.allowed:
                logger.error("[exec] 运行许可不通过 → 本轮不发调仓单：%s", "; ".join(dec.reasons))
                rep.blocked = "run_permit: " + "; ".join(dec.reasons)
                return rep

        acct = rec.account_obj
        base = self._baseline_assets()
        if base is None or base < self.paper_aum:
            logger.error("[exec] 账户建立基准时的资产 %s < paper_aum %.2f → 不交易"
                         "（不能分配比账户实有更多的钱；把 PAPER_AUM 调到不超过账户资产）",
                         base, self.paper_aum)
            rep.blocked = "account_smaller_than_paper_aum"
            return rep
        # 撤掉与本次调仓冲突的在途单：更早决策日的调仓单、**任何**残留的全平单
        # （熔断解除后，没成交完的全平卖单若不撤，会和新的调仓买单对冲打架），
        # 以及日亏熔断时一切仍在途的**加风险**单（审计 F05：只拒新单不撤旧单，旧单照样成交）。
        daily_halt = (rec.day_return is not None
                      and rec.day_return <= -self.limits.max_daily_loss)
        baseline_unavailable = (rec.day_return is None and
                                (rec.return_basis or {}).get("previous_snapshot_id") is not None)
        daily_halt = daily_halt or baseline_unavailable  # 两种情况都先撤掉在途加风险单
        cur_qty = {tk: p.qty for tk, p in rec.position_objs.items()}
        cancelled_ids: List[str] = []
        for row in self.store.open_orders(self.book_id):
            if not (row.status == ST_SUBMITTED and row.broker_order_id):
                continue
            remaining = float(row.qty) - float(row.dealt_qty or 0.0)
            signed = remaining if row.side == "BUY" else -remaining
            if (row.purpose == PURPOSE_FLATTEN or row.decision_date < decision_date
                    or (daily_halt and increases_risk(cur_qty.get(row.ticker, 0.0), signed))):
                try:
                    self.gw.cancel(row.broker_order_id)
                    rep.cancelled_stale.append(row.client_id)
                    cancelled_ids.append(row.broker_order_id)
                except BrokerError as exc:
                    logger.error("[exec] 撤销过期单 %s 失败 → 本轮不下新单: %s", row.client_id, exc)
                    rep.blocked = "stale_cancel_failed"
                    return rep

        # 【审计 F04】撤单请求被受理 ≠ 订单已结束：等券商确认终态，再**重新对账**
        # （撤单期间可能有新成交），用撤单之后的持仓 / 资金建单。等不到就不下新单。
        if cancelled_ids:
            left = self._await_terminal(cancelled_ids)
            if left:
                rep.blocked = "cancel_unconfirmed"
                return rep
            try:
                rec = self._reconcile(accept=False)
            except (BrokerError, CalendarUnavailable) as exc:
                logger.error("[exec] 撤单确认后的重新对账失败 → 本轮不下新单: %s", exc)
                rep.blocked = f"reconcile_failed: {exc}"
                return rep
            rep.reconcile = rec.to_dict()
            if rec.blocking:
                rep.blocked = f"reconcile_{rec.status}"
                return rep
            acct = rec.account_obj
            equity_now = self.slice_equity(acct.total_assets)
            if equity_now is None:
                rep.blocked = "slice_equity_unavailable"
                return rep
            if equity_now <= 0:
                return self._handle_depleted_slice(rec, rep)

        # 复审 2026-10-19 N01：撤单 / 等终态期间可能有人开了熔断 —— 建单之前再读一次
        if self.store.kill_switch().get("engaged"):
            rep.flatten = self._ensure_flatten(rec)
            rep.blocked = "kill_switch_engaged"
            return rep

        pos = rec.position_objs
        equity = self.slice_equity(acct.total_assets)
        # 切片不加杠杆：能花的钱 = 切片权益 − 已持仓市值，且不超过券商给的买入力
        power = min(acct.power, equity - sum(abs(p.market_val) for p in pos.values()))
        build = build_rebalance_orders(
            target_weights, {tk: p.qty for tk, p in pos.items()}, ref_prices,
            equity, decision_date, book_id=self.book_id,
            band_bps=self.limit_band_bps, allow_short=self.limits.allow_short,
            no_trade_band=no_trade_band, name_cap=self.limits.max_name_weight,
            gross_cap=self.limits.max_gross)
        rep.build = {"skipped": build.skipped, "notes": build.notes, "target_qty": build.target_qty,
                     "max_rounding_drift": max((abs(v) for v in build.rounding.values()), default=0.0)}
        fresh = [o for o in build.orders if not self.store.is_final_for_day(o.client_id)]
        rep.n_planned = len(build.orders)
        rep.n_duplicate = len(build.orders) - len(fresh)

        quotes = self._independent_quotes([o.ticker for o in fresh], rep)
        dec = check(fresh, GateContext(
            equity=equity, buying_power=power,
            current_qty={tk: p.qty for tk, p in pos.items()},
            broker_prices={tk: p.nominal_price for tk, p in pos.items()},
            adv_usd=adv_usd, day_return=rec.day_return, kill_switch=False,
            open_orders=self._open_order_envelope(), sectors=sectors or {},
            quotes=quotes, now=self._clock(), quarantined=quarantined,
            daily_loss_unavailable=(rec.day_return is None and
                                    (rec.return_basis or {}).get("previous_snapshot_id") is not None)), self.limits)
        cap = (rep.permit or {}).get("max_order_notional")
        if cap:
            # 人工联调许可的单笔金额上限（审计 R3："明确、限额的许可"）：减仓 / 全平不受它限制
            over = [o for o in dec.approved if o.purpose != PURPOSE_FLATTEN
                    and increases_risk(float(pos[o.ticker].qty) if o.ticker in pos else 0.0, o.signed_qty)
                    and o.qty * o.limit_price > float(cap)]
            dec.approved = [o for o in dec.approved if o not in over]
            dec.rejected += [(o, "permit_notional_limit") for o in over]
        rep.gate = dec.to_dict()
        for o, reason in dec.rejected:
            self.store.record_gate_rejection(o, self.book_id, decision_date, reason)
        rep.n_gate_rejected = len(dec.rejected)
        if dec.rejected:
            logger.warning("[exec] 下单前风控拦下 %d 张：%s", len(dec.rejected),
                           [(o.ticker, r) for o, r in dec.rejected])

        invested = float(sum(abs(p.market_val) for p in pos.values()))
        buys = float(sum(o.qty * o.limit_price for o in dec.approved if o.side == "BUY"))
        sells = float(sum(o.qty * o.limit_price for o in dec.approved if o.side == "SELL"))
        rep.capital = {"slice_equity": round(float(equity), 2), "buying_power": round(float(power), 2),
                       "invested": round(invested, 2), "planned_buy": round(buys, 2),
                       "planned_sell": round(sells, 2),
                       "remaining_cash": round(float(power) - buys, 2),
                       "utilization_after_buys": (round((invested + buys) / equity, 4) if equity > 0 else None)}
        self._record_plan(decision_date, build, dec, rep)
        for i, o in enumerate(dec.approved):
            # 复审 2026-10-19 N01：熔断可能在这一批发送途中被开启（API / 另一个进程先落库、不等账户锁）。
            # 每一张调仓单发出之前读**最新**的持久化状态；开了就停下余下的单，转去撤单 + 全平。
            if o.purpose != PURPOSE_FLATTEN and self.store.kill_switch().get("engaged"):
                left = dec.approved[i:]
                logger.error("[exec] 发送途中熔断已开启 → 余下 %d 张调仓单不发，撤单并全平", len(left))
                for rest in left:
                    rep.orders.append({"client_id": rest.client_id, "ticker": rest.ticker,
                                       "side": rest.side, "qty": rest.qty,
                                       "result": "skipped_kill_switch"})
                rep.blocked = "kill_switch_engaged_mid_batch"
                try:
                    rep.flatten = self._ensure_flatten(self._reconcile(accept=False))
                except (BrokerError, CalendarUnavailable) as exc:
                    logger.error("[exec] 熔断后的对账失败（下个周期续做全平）: %s", exc)
                    rep.flatten = {"status": "error", "error": str(exc)}
                break
            rep.orders.append(self._submit(o, decision_date, rep))
        logger.info("[exec] %s | 计划 %d | 重复 %d | 风控拒 %d | 已下 %d | 下单异常 %d",
                    decision_date, rep.n_planned, rep.n_duplicate, rep.n_gate_rejected,
                    rep.n_submitted, rep.n_submit_errors)
        return rep

    def _record_plan(self, decision_date, build, dec, rep: ExecutionReport) -> None:
        """
        这一轮的调仓计划落库（exec_events `cycle_plan`；2026-10-30 用户决定：满仓买入力要留可审计的记录；2026-11-11 起资金不足按比例缩量）：
        计划单、资金占用、被拒原因、资金不足缩了量的买单（原数量 → 实发数量）、剩余现金；
        以及**上一个决策日因资金不足被拒或缩量的买单，这一轮怎么重新决策的**。
        被拒 / 没买够的部分不会自动重发 —— 下一轮按当时的目标、持仓与资金重新算；记下的是决策，不是成交，也不承诺次日能成交。
        """
        row = lambda o, why=None: {"ticker": o.ticker, "side": o.side, "qty": o.qty,                   # noqa: E731
                                   "limit": o.limit_price, "notional": round(o.qty * o.limit_price, 2),
                                   **({"reason": why} if why else {})}
        approved = [row(o) for o in dec.approved]
        rejected = [row(o, why) for o, why in dec.rejected]
        resized = [{**row(o), "planned_qty": q, "reason": "insufficient_buying_power"} for o, q in dec.resized]
        planned = {(o.ticker, o.side) for o in build.orders}
        prev = next((json.loads(e.payload or "{}") for e in self.store.events_of("cycle_plan", 30)
                     if json.loads(e.payload or "{}").get("decision_date", "") < str(decision_date)), None)
        redecided = []
        short = [{**r, "qty": r["planned_qty"] - r["qty"]} for r in (prev or {}).get("resized", [])]
        for r in (prev or {}).get("rejected", []) + short:
            if r.get("reason") != "insufficient_buying_power":
                continue
            key = (r["ticker"], r["side"])
            now = (next((("approved", a["qty"]) for a in approved if (a["ticker"], a["side"]) == key), None)
                   or next(((f"rejected:{x['reason']}", x["qty"]) for x in rejected if (x["ticker"], x["side"]) == key),
                           None)
                   or (("already_final_today", None) if key in planned else ("not_planned", None)))
            redecided.append({"ticker": r["ticker"], "side": r["side"], "rejected_qty": r["qty"],
                              "rejected_on": prev["decision_date"], "this_cycle": now[0], "qty_now": now[1]})
        self.store.add_event("cycle_plan", actor="order_manager", reason=str(decision_date), payload={
            "decision_date": str(decision_date), "capital": rep.capital, "approved": approved, "rejected": rejected,
            "resized": resized, "skipped": build.skipped, "n_duplicate": rep.n_duplicate, "previous_rejections": redecided})

    def _independent_quotes(self, tickers: List[str], rep: ExecutionReport) -> dict:
        """待交易标的的独立报价（F09）。取不到 → 空表：减仓照常，新开仓在下单门被拦下。"""
        if not tickers:
            return {}
        try:
            return self.gw.quotes(tickers)
        except BrokerError as exc:
            logger.error("[exec] 取独立报价失败 → 本轮只放行减仓 / 已有持仓的单: %s", exc)
            rep.quote_error = str(exc)
            return {}

    def _submit(self, o, decision_date, rep: ExecutionReport) -> dict:
        info = {"client_id": o.client_id, "ticker": o.ticker, "side": o.side, "qty": o.qty,
                "limit_price": o.limit_price, "ref_price": o.ref_price, "purpose": o.purpose}
        if not self.store.add_intent(o, self.book_id, decision_date):
            rep.n_duplicate += 1
            info["result"] = "duplicate"
            return info
        self.store.mark_attempting(o.client_id)          # 审计 F03：发出之前先落"尝试过"
        try:
            oid = self.gw.place(OrderRequest(client_id=o.client_id, ticker=o.ticker, side=o.side,
                                             qty=o.qty, limit_price=o.limit_price))
        except (BrokerError, ValueError) as exc:
            # 保持 PENDING_SUBMIT：调用失败不等于券商没收到（超时），下次对账按 remark 确认
            self.store.note_submit_error(o.client_id, str(exc))
            rep.n_submit_errors += 1
            logger.error("[exec] 下单 %s 异常（保持待确认）: %s", o.client_id, exc)
            info["result"] = f"submit_error: {exc}"
            return info
        self.store.mark_submitted(o.client_id, oid)
        rep.n_submitted += 1
        info["result"] = "submitted"
        info["broker_order_id"] = oid
        return info

    # ------------------------------------------------------------------
    # 一键全平（kill switch）
    # ------------------------------------------------------------------

    def engage_kill_switch(self, actor: str, reason: str, persist_state: bool = True) -> dict:
        """
        开启全平熔断：状态**先**落库（之后任何调仓周期都只会继续全平），再撤单、再全平。
        券商调用失败时熔断状态保持开启 —— 下一个周期会继续尝试全平。
        `persist_state=False`：调用方已在连券商**之前**落好了状态（API 端点就是这么做的，
        因为连券商本身可能失败），这里不再重复写状态与事件。
        """
        if not actor or not reason:
            raise ValueError("全平必须写明操作人与原因")
        # 状态在**拿账户锁之前**落库（F08）：另一个进程正在跑调仓时，开熔断不能排队等它 ——
        # 它下一步读到熔断就只会全平；这里拿不到锁就把撤单 / 全平留给下一个周期。
        if persist_state:
            st = self.store.set_kill_switch(True, actor, reason)
            self.store.add_event("kill_switch_engaged", actor, reason)
        else:
            st = self.store.kill_switch()
            if not st.get("engaged"):
                raise RuntimeError("persist_state=False 但熔断状态并未开启 —— 拒绝在未落库时全平")
        out = {"state": st}
        try:
            with self._account_lock():
                out["cancelled"] = self._cancel_all_open()
                out["flatten"] = self._flatten_after_cancel(out["cancelled"])
        except BrokerError as exc:
            logger.error("[exec] 全平执行中券商调用失败 / 账户被占用（熔断保持开启，下周期续做）: %s", exc)
            out["error"] = str(exc)
        return out

    def reset_kill_switch(self, actor: str, reason: str) -> dict:
        if not actor or not reason:
            raise ValueError("解除全平熔断必须写明操作人与原因")
        with self._account_lock():
            st = self.store.set_kill_switch(False, actor, reason)
            self.store.add_event("kill_switch_reset", actor, reason)
            return {"state": st}

    def _cancel_all_open(self) -> List[str]:
        """撤销账户里**所有**在途单（模拟账户专供本系统，全平时不区分来源）。"""
        q: OrderQuery = self.gw.orders(market_today(self._clock()) - timedelta(days=7))
        done = []
        for o in q.orders:
            if is_open_status(o.status):
                self.gw.cancel(o.broker_order_id)
                done.append(o.broker_order_id)
        return done

    def _place_flatten(self, positions: Dict[str, BrokerPosition]) -> dict:
        now = self._clock()
        stamp = now.strftime("%Y%m%d%H%M%S")
        build = build_flatten_orders(positions, stamp, book_id=self.book_id,
                                     band_bps=self.flatten_band_bps)
        acct = self.gw.account()
        dec = check(build.orders, GateContext(
            equity=self.slice_equity(acct.total_assets) or acct.total_assets,
            buying_power=acct.power,
            current_qty={tk: p.qty for tk, p in positions.items()},
            broker_prices={tk: p.nominal_price for tk, p in positions.items()},
            adv_usd={}, kill_switch=True), self.limits)
        rep = ExecutionReport(decision_date=str(market_today(now)))
        decision = market_today(now)
        for o, reason in dec.rejected:
            self.store.record_gate_rejection(o, self.book_id, decision, reason)
        orders = [self._submit(o, decision, rep) for o in dec.approved]
        self.store.add_event("flatten_submitted", "system", "",
                             {"n": rep.n_submitted, "errors": rep.n_submit_errors,
                              "skipped": build.skipped,
                              "rejected": [(o.ticker, r) for o, r in dec.rejected]})
        return {"orders": orders, "skipped": build.skipped, "gate": dec.to_dict(),
                "n_submitted": rep.n_submitted, "n_submit_errors": rep.n_submit_errors}

    def _ensure_flatten(self, rec: ReconcileReport) -> dict:
        """熔断开启时的每周期动作：还有持仓、且没有在途全平单 → 再下一轮全平单。"""
        pending = [r for r in self.store.open_orders(self.book_id) if r.purpose == PURPOSE_FLATTEN]
        if pending:
            return {"status": "waiting", "open_flatten_orders": [r.client_id for r in pending]}
        try:
            cancelled = self._cancel_all_open()
            res = self._flatten_after_cancel(cancelled)      # 撤单确认后按真实持仓判断是否已平
            return {"status": "resubmitted", **res} if "orders" in res else res
        except BrokerError as exc:
            logger.error("[exec] 续做全平失败: %s", exc)
            return {"status": "error", "error": str(exc)}

    def _flatten_after_cancel(self, cancelled: List[str]) -> dict:
        """
        【审计 F04】撤单受理后**等终态**，再重新读持仓、按撤单之后的真实持仓下全平单。
        以前撤完立刻按撤单前的持仓全平：原买单若在撤单生效前成交，就会重新开仓且没人平。
        等不到确认 → 本轮不下全平单（熔断保持开启，下个周期续做）。
        """
        left = self._await_terminal(cancelled)
        if left:
            return {"status": "waiting_cancel", "unconfirmed": left}
        positions = self.gw.positions()
        if not positions:
            return {"status": "flat"}
        return self._place_flatten(positions)


def _account_lock_dir():
    import os
    import tempfile
    from pathlib import Path
    from app.config import settings
    configured = str(getattr(settings, "account_lock_dir", "") or "")
    if configured:
        return Path(configured)
    if os.name == "nt" and os.environ.get("PROGRAMDATA"):
        return Path(os.environ["PROGRAMDATA"]) / "QuantAgent"
    return Path(tempfile.gettempdir()) / "quant_agent"


def _missing_order(row):
    """人工接受时，把券商侧找不到的已提交单按"已撤、零成交"结案（成交量保持本地已知值）。"""
    from app.core.execution.broker_gateway import BrokerOrder
    return BrokerOrder(
        broker_order_id=row.broker_order_id or "", client_id=row.client_id, ticker=row.ticker,
        side=row.side, qty=float(row.qty), price=float(row.limit_price),
        status="CANCELLED_ALL" if not row.dealt_qty else "CANCELLED_PART",
        dealt_qty=float(row.dealt_qty or 0.0), dealt_avg_price=float(row.dealt_avg_price or 0.0),
        create_time="", updated_time="", last_err_msg="accepted_missing_at_broker")


# ---------------------------------------------------------------------------
# 只读状态（不连券商）与启动恢复
# ---------------------------------------------------------------------------

def execution_status(store: Optional[ExecutionStore] = None) -> dict:
    from app.config import settings
    from app.core.execution.intraday_watchdog import blocking_reasons
    from app.core.execution.run_permit import current
    store = store or ExecutionStore()
    snap = store.latest_snapshot()
    permit = current(store) or {}
    return {
        "mode": settings.execution_mode,
        "permit": {k: permit.get(k) for k in ("mode", "expires_at", "corrupt")},
        "watchdog": {"enabled": settings.intraday_watchdog_enabled,
                     "reasons": blocking_reasons(store, interval_s=settings.intraday_watchdog_interval_s)},
        "kill_switch": store.kill_switch(),
        "last_snapshot": None if snap is None else {
            "taken_at": snap.taken_at.isoformat(timespec="seconds"),
            "market_date": str(snap.market_date), "status": snap.status,
            "total_assets": snap.total_assets, "cash": snap.cash, "power": snap.power,
            "positions": json.loads(snap.positions_json),
            "discrepancies": json.loads(snap.discrepancies_json), "note": snap.note},
        "open_orders": [_order_dict(r) for r in store.open_orders()],
        "recent_orders": [_order_dict(r) for r in store.orders(limit=50)],
        "recent_fills": [{"client_id": f.client_id, "ticker": f.ticker, "side": f.side,
                          "qty": f.qty, "price": f.price, "ref_price": f.ref_price,
                          "decision_date": str(f.decision_date), "fill_date": str(f.fill_date)}
                         for f in store.fills()[-50:]],
        "events": [{"at": e.at.isoformat(timespec="seconds"), "kind": e.kind,
                    "actor": e.actor, "reason": e.reason} for e in store.events(20)],
    }


def _order_dict(r) -> dict:
    return {"client_id": r.client_id, "decision_date": str(r.decision_date),
            "purpose": r.purpose, "ticker": r.ticker, "side": r.side, "qty": r.qty,
            "limit_price": r.limit_price, "ref_price": r.ref_price, "status": r.status,
            "broker_status": r.broker_status, "broker_order_id": r.broker_order_id,
            "dealt_qty": r.dealt_qty, "dealt_avg_price": r.dealt_avg_price,
            "reject_reason": r.reject_reason, "last_err_msg": r.last_err_msg}


def recover_on_startup(gateway_factory: Optional[Callable[[], BrokerGateway]] = None) -> dict:
    """
    Phase 12.4：服务启动时对账一次 —— 补记停机期间的成交、找回崩溃前写了意图的订单、
    用券商持仓重建 LIVE_BOOK_ID 账本。失败只记录，不阻止服务启动（之后的交易周期
    会先对账，对不上就不交易）。
    """
    from app.core.execution.broker_gateway import make_gateway_from_settings
    store = ExecutionStore()
    try:
        gw = (gateway_factory or make_gateway_from_settings)()
    except BrokerError as exc:
        logger.error("[exec] 启动恢复：连不上券商（交易周期会继续 fail-closed）: %s", exc)
        store.add_event("startup_recovery_failed", "system", str(exc))
        return {"ok": False, "error": str(exc)}
    try:
        rep = OrderManager.from_settings(gw, store=store).reconcile()
        store.add_event("startup_recovery", "system", rep.status,
                        {"fills": len(rep.fills), "adopted": rep.adopted,
                         "unresolved": rep.unresolved, "discrepancies": rep.discrepancies})
        logger.info("[exec] 启动恢复完成：状态=%s 补记成交=%d 补登订单=%d",
                    rep.status, len(rep.fills), len(rep.adopted))
        return {"ok": True, "report": rep.to_dict()}
    except Exception as exc:
        logger.error("[exec] 启动恢复失败: %s", exc)
        store.add_event("startup_recovery_failed", "system", str(exc))
        return {"ok": False, "error": str(exc)}
    finally:
        gw.close()
