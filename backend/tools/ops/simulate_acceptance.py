"""
simulate_acceptance.py — 专用 SIMULATE 账户的人工监督验收：动作脚本 + 证据记录（2026-10-22 用户决定 D10）

用户原话："同意人工监督、专用 SIMULATE 账户验收。先准备脚本和证据模板，连接账户、订单和时间由我安排。
覆盖提交成交、DAY 跨 session、部分成交撤单、未知订单、重启去重、熔断续平、输入异常和恢复。"

每个场景怎么做、看什么、什么算过，见 `docs/SIMULATE_ACCEPTANCE.md`（证据模板）；`plan` 打印同一份清单。

    python tools/ops/simulate_acceptance.py --account <acc_id> --exec-db <验收专用执行库> --actor <你> plan
    … snapshot   --scenario <场景> [--note …]
    … cycle      --scenario <场景> --ticker <票> --weight <预演权重> [--ref-skew 0.3] [--crash-after-submit] [--confirm]
    … reconcile  --scenario <场景>
    … maintain   --scenario <场景> --confirm
    … kill-switch engage|reset --scenario <场景> --reason "…" --confirm
    … external-order --scenario unknown_order --ticker <票> --side BUY --qty 1 --limit <预演限价> [--confirm]
    … cancel     --scenario <场景> --broker-order-id <id> --confirm
    … accept     --scenario <场景> --reason "…" --confirm        （人工接受对账差异：以券商当前状态为新基准）
    … verify     --scenario <场景>

安全约束（不满足就拒绝）：
    · 网关必须是 SIMULATE（真钱环境在网关层就拒绝，`LiveTradingRefused`），且解析出的账户 id 必须等于 `--account`
      —— 专用账户要写明，不能靠 `MOOMOO_TRD_ACC_ID=0` 自动取第一个
    · 执行库要单独给（`--exec-db`）：验收不混进正式前向的执行库，也就不计入策略证据
    · 任何会下单 / 撤单 / 动熔断的动作都要 `--confirm`；不带就只打印要做什么
    · 单笔上限：`--max-qty`（缺省 5 股）、`--max-notional`（缺省 2000 美元）；目标权重 × 切片权益也受这个上限
    · 下单（cycle 与 external-order）要验收执行库里有有效的**人工联调许可**（`python -m app.tasks.run_permit issue
      --mode supervised --exec-db <验收执行库> …`；审计 R3）—— 没有、过期、账户 / 代码 / 价格源变了都不下单
证据：每一步追加一行到 `<exec-db 所在目录>/simulate_acceptance.jsonl`（时间、场景、步骤、账户、代码版本、执行合同、
券商与执行库的状态），`verify` 只读这份文件判定，结果也追加进去。判定"过"只说明这一次的记录满足条件，不代替你看券商端的成交回报。
判定逻辑在 `app/core/execution/acceptance_evidence.py`：无人值守许可的签发 / 每轮核对、Go/No-Go 用的是同一份判定。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import logging
import uuid
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Iterable, Optional

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.core.execution.acceptance_evidence import (  # noqa: E402,F401  判定挪进产品代码：许可与 Go/No-Go 共用
    ANOMALY_REASONS,
    CHECKS,
    SCENARIOS,
    _scenario_orders,
    _check_day_order,
    _check_input_anomaly,
    _check_kill_switch,
    _check_partial_cancel,
    _check_restart_dedup,
    _check_unknown_order,
    contract_of_settings,
    read_evidence,
)

from app.core.execution.broker_gateway import ReadLimited  # noqa: E402
from app.core.execution.opend_quota import WINDOW, throttled  # noqa: E402
from app.core.execution.order_manager import OrderManager  # noqa: E402

EVIDENCE_NAME = "simulate_acceptance.jsonl"
EXTERNAL_PREFIX = "acceptance-external-"

class AcceptanceRefused(RuntimeError):
    """不满足验收的安全约束。"""


def _hard_exit() -> None:
    os._exit(70)


class _FieldGateway:
    """仅在验收委托传输时使用 qtR / qtF。证据快照保留券商原始备注。"""

    def __init__(self, gateway):
        self.gateway = gateway

    def __getattr__(self, name):
        return getattr(self.gateway, name)

    def place(self, req):
        from app.core.execution.order_builder import is_own_client_id
        if not is_own_client_id(req.client_id):
            raise AcceptanceRefused("验收调仓与全平须使用系统委托号")
        return self.gateway.place(replace(req, client_id="qt" + req.client_id[2:]))

    def orders(self, since):
        from app.core.execution.order_builder import is_own_client_id
        query = self.gateway.orders(since)
        orders = []
        for order in query.orders:
            cid = order.client_id or ""
            if cid.startswith(("qtR", "qtF")):
                order = replace(order, client_id="qa" + cid[2:])
            elif is_own_client_id(cid):
                # 保留正式委托的状态和成交，验收账本按外部委托处理。
                order = replace(order, client_id="deployment:" + cid)
            orders.append(order)
        return replace(query, orders=orders)


class _FieldOrderManager(OrderManager):
    """在订单意图落库前复核实际委托，熔断全平沿用生产路径。"""

    def _submit(self, o, decision_date, rep):
        from app.core.execution.order_builder import PURPOSE_REBALANCE
        if o.purpose == PURPOSE_REBALANCE:
            self.session.check_size(o.qty, o.limit_price)
            self.session.require_supervised(o.qty * o.limit_price)
        return super()._submit(o, decision_date, rep)


def _observe(read, *, before_wait=None):
    """限频只重取只读快照。交易动作、撤单和对账留在调用方。"""
    try:
        return read()
    except ReadLimited as exc:
        logging.warning("[acceptance] %s，%.0f 秒后重取", exc, WINDOW)
        if before_wait is not None:
            before_wait(exc)
        time.sleep(WINDOW)
        return read()


class AcceptanceSession:
    def __init__(self, gateway, store, *, account: int, evidence_file: Path, actor: str = "",
                 now: Optional[Callable[[], datetime]] = None, max_qty: int = 5, max_notional: float = 2000.0,
                 om_factory: Optional[Callable] = None, crash: Callable[[], None] = _hard_exit,
                 pid: Optional[int] = None, settings=None) -> None:
        self.gw, self.store = gateway, store
        #: 每条证据记下此刻生效的执行合同（规格的 execution / submission）：无人值守许可要求它与运行中策略的规格一致
        self.contract = contract_of_settings(settings)
        #: 写进每条证据：重启 / 崩溃恢复的场景要证明后一步真的发生在另一个进程里
        self.pid = os.getpid() if pid is None else int(pid)
        self.evidence_file = Path(evidence_file)
        self.actor = actor
        self.now = now or (lambda: datetime.now(timezone.utc))
        self.max_qty, self.max_notional = int(max_qty), float(max_notional)
        if self.max_qty < 1 or not math.isfinite(self.max_notional) or self.max_notional <= 0:
            raise AcceptanceRefused("验收限额须为正数")
        self._manager = None
        self._om_factory = om_factory
        self._crash = crash
        desc = gateway.describe()
        if str(desc.get("trd_env")) != "SIMULATE":
            raise AcceptanceRefused(f"网关环境是 {desc.get('trd_env')}，不是 SIMULATE")
        try:
            _observe(gateway.account)             # 解析账户 id（moomoo_trd_acc_id=0 时在这里才确定）
        except Exception as exc:
            raise AcceptanceRefused(f"连不上券商账户：{exc}") from exc
        self.env = gateway.describe()
        if int(self.env.get("acc_id") or 0) != int(account):
            raise AcceptanceRefused(f"连到的账户是 {self.env.get('acc_id')}，不是写明的专用账户 {account}")

    # ------------------------------------------------------------------ 证据
    def _record(self, scenario: str, step: str, data: dict) -> dict:
        from app.core.data_engine.input_identity import code_version
        if scenario not in SCENARIOS:
            raise AcceptanceRefused(f"未知场景 {scenario}；可选：{sorted(SCENARIOS)}")
        row = {"at": self.now().isoformat(), "scenario": scenario, "step": step, "actor": self.actor,
               "pid": self.pid, "account": self.env, "code_version": code_version(), "contract": self.contract,
               "data": data}
        self.evidence_file.parent.mkdir(parents=True, exist_ok=True)
        with self.evidence_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        return row

    def _capture(self, scenario, step, data):
        data = {**data, "action_at": self.now().isoformat()}

        def save_receipt(exc):
            self.store.add_event("capture_wait", actor=self.actor, reason=str(exc), payload={
                "scenario": scenario, "step": step, "contract": self.contract, "receipt": data})

        try:
            state = _observe(self._state, before_wait=save_receipt)
        except Exception as exc:
            # 保留动作回执和委托归属，缺失的持仓与委托回报禁止按空仓处理。
            self._record(scenario, step, {**data, "capture_error": f"{type(exc).__name__}: {exc}"})
            raise AcceptanceRefused(f"{step} 已执行，取证中断。先查委托与对账，禁止重放动作：{exc}") from exc
        return self._record(scenario, step, {**data, **state})

    def _state(self) -> dict:
        from app.core.execution.order_manager import market_today
        acct = self.gw.account()
        pos = self.gw.positions()
        q = self.gw.orders(market_today(self.now()) - timedelta(days=7))
        if not q.history_ok and (throttled(q.history_error) or "本机查询额度用尽" in str(q.history_error)):
            raise ReadLimited(q.history_error)
        return {
            "account": {"total_assets": acct.total_assets, "cash": getattr(acct, "cash", None)},
            "positions": {tk: {"qty": p.qty, "nominal_price": p.nominal_price} for tk, p in pos.items()},
            "history_ok": q.history_ok,
            "broker_orders": [{"broker_order_id": o.broker_order_id, "client_id": o.client_id, "ticker": o.ticker,
                               "side": o.side, "qty": o.qty, "price": o.price, "status": o.status,
                               "dealt_qty": o.dealt_qty, "create_time": o.create_time,
                               "updated_time": o.updated_time} for o in q.orders],
            "store_orders": [self._order_row(r) for r in self.store.orders()],
            "kill_switch": self.store.kill_switch(),
        }

    @staticmethod
    def _order_row(r) -> dict:
        return {"client_id": r.client_id, "decision_date": str(r.decision_date), "ticker": r.ticker, "side": r.side,
                "qty": r.qty, "status": r.status, "broker_order_id": r.broker_order_id,
                "broker_status": r.broker_status, "dealt_qty": r.dealt_qty}

    def _om(self):
        if self._om_factory is not None:
            return self._om_factory(self.gw, self.store, self.now)
        if self._manager is None:
            from app.db.position_store import PositionStore
            positions = PositionStore(db_url=str(self.store._engine.url))
            self._manager = _FieldOrderManager.from_settings(
                _FieldGateway(self.gw), self.store, position_store=positions, clock=self.now)
            self._manager.session = self
        return self._manager

    def close(self):
        if self._manager is not None:
            self._manager.pstore._engine.dispose()
            self._manager = None

    def check_size(self, qty, limit):
        if type(qty) is not int or not 0 < qty <= self.max_qty:
            raise AcceptanceRefused(f"数量 {qty} 超出 1–{self.max_qty}")
        if not math.isfinite(limit) or limit <= 0:
            raise AcceptanceRefused("限价须为有限正数")
        if qty * limit > self.max_notional:
            raise AcceptanceRefused(f"金额 {qty * limit:,.2f} 超过单笔上限 {self.max_notional:,.2f}")

    def require_supervised(self, notional):
        from app.core.execution.run_permit import evaluate
        dec = evaluate(self.store, account=int(self.env["acc_id"]), now=self.now())
        if not dec.allowed or dec.mode != "supervised":
            raise AcceptanceRefused("需要有效的人工联调运行许可：" + "；".join(dec.reasons))
        if notional > dec.max_order_notional:
            raise AcceptanceRefused("委托金额超过人工联调许可上限")

    def _need(self, confirm: bool, what: str) -> bool:
        if not confirm:
            print(f"（预演，没有执行）{what} —— 确认无误后加 --confirm")
        return confirm

    # ------------------------------------------------------------------ 动作
    def snapshot(self, scenario: str, note: str = "") -> dict:
        return self._record(scenario, "snapshot", {"note": note, **_observe(self._state)})

    def reconcile(self, scenario: str) -> dict:
        rep = self._om().reconcile()
        return self._capture(scenario, "reconcile", {"report": rep.to_dict()})

    def cycle(self, scenario: str, ticker: str, weight: float, *, confirm: bool = False, ref_skew: float = 0.0,
              crash_after_submit: bool = False) -> Optional[dict]:
        import pandas as pd

        from app.core.execution.order_manager import last_closed_session
        om = self._om()
        acct = _observe(self.gw.account)
        equity = om.slice_equity(acct.total_assets) or om.paper_aum
        if not math.isfinite(weight) or not math.isfinite(ref_skew) or ref_skew <= -1:
            raise AcceptanceRefused("目标权重和参考价偏移须为有效数值")
        if abs(weight) * equity > self.max_notional:
            raise AcceptanceRefused(f"目标 {weight:.2%} × 切片权益 {equity:,.0f} = {abs(weight) * equity:,.0f} 美元，"
                                    f"超过单笔上限 {self.max_notional:,.0f}")
        pos = _observe(self.gw.positions).get(ticker)
        quote = self.gw.quotes([ticker]).get(ticker)
        if quote is None:
            raise AcceptanceRefused(f"{ticker} 取不到独立报价")
        ref = float(quote.price) * (1.0 + float(ref_skew))
        decision = last_closed_session(self.now())
        what = f"按 {decision} 决策、目标 {ticker} {weight:.2%}、参考价 {ref:.2f}（报价 {quote.price:.2f}）跑一次调仓周期"
        from app.core.execution.order_builder import build_rebalance_orders
        plan = build_rebalance_orders(pd.Series({ticker: weight}), {ticker: pos.qty if pos else 0},
                                      pd.Series({ticker: ref}), equity, decision, book_id=om.book_id,
                                      band_bps=om.limit_band_bps, allow_short=om.limits.allow_short)
        for order in plan.orders:
            self.check_size(order.qty, order.limit_price)
            what += f"，{order.side} {order.qty} 股，限价 {order.limit_price}"
        if not plan.orders:
            what += "，整股委托 0 张"
        if not self._need(confirm, what):
            return None
        if scenario == "day_order_across_sessions":
            from app.core.data_engine.market_calendar import next_trading_day, session_open_utc
            if self.now() >= session_open_utc(next_trading_day(decision)):
                raise AcceptanceRefused("DAY 跨时段提交窗口已结束，请等待下一决策日")
        before = {r.client_id for r in self.store.orders()}
        crashed = {"after": None}
        if crash_after_submit:
            real_place = om.gw.place

            def place_then_crash(req):
                oid = real_place(req)
                crashed["after"] = {"client_id": req.client_id, "broker_order_id": oid}
                self._record(scenario, "crash", {"decision_date": str(decision), "submitted": [crashed["after"]]})
                self._crash()
                return oid
            om.gw.place = place_then_crash
        try:
            rep = om.run_cycle(pd.Series({ticker: float(weight)}), pd.Series({ticker: ref}),
                               pd.Series({ticker: 1e12}), decision)
        finally:
            if crash_after_submit:
                om.gw.place = real_place
        new = [self._order_row(r) for r in self.store.orders() if r.client_id not in before]
        return self._capture(scenario, "cycle", {
            "decision_date": str(decision), "ticker": ticker, "weight": weight, "ref_price": ref,
            "quote": float(quote.price), "ref_skew": ref_skew, "report": rep.to_dict(),
            "new_orders": new, "submitted": [o for o in new if o["broker_order_id"]]})

    def maintain(self, scenario: str, *, confirm: bool = False) -> Optional[dict]:
        if not self._need(confirm, "对账，熔断开着时续做全平"):
            return None
        before = {r.client_id for r in self.store.orders()}
        rep = self._om().maintain("simulate_acceptance")
        new = [self._order_row(r) for r in self.store.orders() if r.client_id not in before]
        return self._capture(scenario, "maintain", {"report": rep.to_dict(), "new_orders": new,
                                                    "submitted": [o for o in new if o["broker_order_id"]]})

    def kill_switch(self, scenario: str, engage: bool, reason: str, *, confirm: bool = False) -> Optional[dict]:
        if not self.actor:
            raise AcceptanceRefused("动熔断要写明 --actor")
        if not self._need(confirm, f"{'开' if engage else '关'}熔断：{reason}"):
            return None
        om = self._om()
        out = (om.engage_kill_switch(self.actor, reason) if engage else om.reset_kill_switch(self.actor, reason))
        return self._capture(scenario, "kill_switch_engage" if engage else "kill_switch_reset",
                            {"result": out})

    def external_order(self, scenario: str, ticker: str, side: str, qty: int, limit: float, *,
                       confirm: bool = False) -> Optional[dict]:
        from app.core.execution.broker_gateway import OrderRequest
        self.check_size(qty, limit)
        if side.upper() not in ("BUY", "SELL"):
            raise AcceptanceRefused("委托方向须为 BUY 或 SELL")
        req = OrderRequest(client_id=EXTERNAL_PREFIX + uuid.uuid4().hex[:12], ticker=ticker, side=side.upper(),
                           qty=int(qty), limit_price=float(limit))
        if not self._need(confirm, f"直接向券商下一张不是本系统格式的单：{req}"):
            return None
        with self._om()._account_lock():
            self.require_supervised(qty * limit)
            if self.store.kill_switch().get("engaged"):
                raise AcceptanceRefused("熔断期间暂停外部验收单")
            oid = self.gw.place(req)
        return self._capture(scenario, "external_order", {"request": req.__dict__, "broker_order_id": oid})

    def accept(self, scenario: str, reason: str, *, confirm: bool = False) -> Optional[dict]:
        """人工接受对账差异（作用于验收专用执行库；API 的同名接口用的是缺省执行库）。"""
        if not self.actor or not str(reason).strip():
            raise AcceptanceRefused("接受对账差异要写明 --actor 与 --reason")
        if not self._need(confirm, f"以券商当前状态为新的可信基准：{reason}"):
            return None
        rep = self._om().accept_discrepancies(self.actor, reason)
        return self._capture(scenario, "accept", {"report": rep.to_dict(), "reason": reason})

    def cancel(self, scenario: str, broker_order_id: str, *, confirm: bool = False) -> Optional[dict]:
        if not self._need(confirm, f"撤单 {broker_order_id}"):
            return None
        with self._om()._account_lock():
            rows = [r for r in read_evidence(self.evidence_file) if r["scenario"] == scenario
                    and r["account"]["acc_id"] == self.env["acc_id"] and r["contract"] == self.contract]
            if str(broker_order_id) not in _scenario_orders(rows):
                raise AcceptanceRefused("撤单须对应本场景、同一账户及执行合同的委托号")
            self.gw.cancel(str(broker_order_id))
        return self._capture(scenario, "cancel", {"broker_order_id": str(broker_order_id)})

    def verify(self, scenario: str) -> dict:
        rows = [r for r in read_evidence(self.evidence_file) if r["scenario"] == scenario and r["step"] != "verdict"]
        if any(r["data"].get("capture_error") for r in rows):
            raise AcceptanceRefused("动作回执含取证中断记录，须独立复验")
        checks = CHECKS[scenario](rows)
        ok = bool(checks) and all(c["ok"] for c in checks)
        return self._record(scenario, "verdict", {"passed": ok, "checks": checks, "n_records": len(rows)})


def print_plan() -> None:
    for key, s in SCENARIOS.items():
        print(f"\n[{key}] {s['title']}")
        for st in s["steps"]:
            print(f"  - {st}")
        print("  判定：" + "；".join(s["pass"]))


def main(argv: Optional[Iterable[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="专用 SIMULATE 账户的人工监督验收")
    ap.add_argument("--account", type=int, required=True, help="专用 SIMULATE 账户 id（必须写明）")
    ap.add_argument("--exec-db", required=True, help="验收专用的执行库路径（不混进正式前向的执行库）")
    ap.add_argument("--actor", default="")
    ap.add_argument("--max-qty", type=int, default=5)
    ap.add_argument("--max-notional", type=float, default=2000.0)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    for name in ("snapshot", "reconcile", "maintain", "verify", "cycle", "kill-switch", "external-order", "cancel",
                 "accept"):
        p = sub.add_parser(name)
        p.add_argument("--scenario", required=True, choices=sorted(SCENARIOS))
        p.add_argument("--confirm", action="store_true")
        if name == "snapshot":
            p.add_argument("--note", default="")
        if name == "cycle":
            p.add_argument("--ticker", required=True)
            p.add_argument("--weight", type=float, required=True)
            p.add_argument("--ref-skew", type=float, default=0.0)
            p.add_argument("--crash-after-submit", action="store_true")
        if name == "kill-switch":
            p.add_argument("action", choices=["engage", "reset"])
        if name in ("kill-switch", "accept"):
            p.add_argument("--reason", required=True)
        if name == "external-order":
            p.add_argument("--ticker", required=True)
            p.add_argument("--side", required=True, choices=["BUY", "SELL"])
            p.add_argument("--qty", type=int, required=True)
            p.add_argument("--limit", type=float, required=True)
        if name == "cancel":
            p.add_argument("--broker-order-id", required=True)
    a = ap.parse_args(list(argv) if argv is not None else None)
    if a.cmd == "plan":
        print_plan()
        return 0
    from app.core.execution.broker_gateway import make_gateway_from_settings
    from app.db.execution_store import ExecutionStore
    db = Path(a.exec_db).expanduser().resolve()
    from app.config import settings
    from app.tasks.backup import _sqlite_path_from_url
    for url in (settings.database_url, settings.scheduler_db_url):
        protected = _sqlite_path_from_url(url)
        if protected and (db == protected or (db.exists() and protected.exists() and db.samefile(protected))):
            print("拒绝：验收执行库须独立于正式主库及调度库")
            return 2
    if a.account <= 0 or a.account != int(settings.moomoo_trd_acc_id):
        print("拒绝：请在部署配置和命令中指定同一专用模拟账户")
        return 2
    if a.cmd in ("cycle", "external-order") and a.confirm and settings.execution_mode != "moomoo_paper":
        print("拒绝：验收下单须在当前进程设置 EXECUTION_MODE=moomoo_paper")
        return 2
    store = ExecutionStore(db_url=f"sqlite:///{db.as_posix()}")
    s = gw = None
    try:
        gw = make_gateway_from_settings()
        s = AcceptanceSession(gw, store, account=a.account, evidence_file=db.parent / EVIDENCE_NAME, actor=a.actor,
                              max_qty=a.max_qty, max_notional=a.max_notional)
        out = {
            "snapshot": lambda: s.snapshot(a.scenario, a.note),
            "reconcile": lambda: s.reconcile(a.scenario),
            "maintain": lambda: s.maintain(a.scenario, confirm=a.confirm),
            "verify": lambda: s.verify(a.scenario),
            "cycle": lambda: s.cycle(a.scenario, a.ticker, a.weight, confirm=a.confirm, ref_skew=a.ref_skew,
                                     crash_after_submit=a.crash_after_submit),
            "kill-switch": lambda: s.kill_switch(a.scenario, a.action == "engage", a.reason, confirm=a.confirm),
            "external-order": lambda: s.external_order(a.scenario, a.ticker, a.side, a.qty, a.limit, confirm=a.confirm),
            "cancel": lambda: s.cancel(a.scenario, a.broker_order_id, confirm=a.confirm),
            "accept": lambda: s.accept(a.scenario, a.reason, confirm=a.confirm),
        }[a.cmd]()
    except AcceptanceRefused as exc:
        print(f"拒绝：{exc}")
        return 2
    finally:
        if s is not None:
            s.close()
        close = getattr(gw, "close", None)
        if close:
            close()
        store._engine.dispose()                           # noqa: SLF001
    if out is not None:
        print(json.dumps({k: out[k] for k in ("at", "scenario", "step")} | {"data": out["data"] if a.cmd == "verify"
                                                                            else "（已记入证据文件）"},
                         ensure_ascii=False, indent=1, default=str))
        if a.cmd == "verify":
            return 0 if out["data"]["passed"] else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
