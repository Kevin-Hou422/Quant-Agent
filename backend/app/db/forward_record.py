"""
forward_record.py — 正式前向的启动记录与每日记录（复审 2026-10-19 §7.3）

复审原话：
  "完成前两阶段、重新提案并批准后，记录唯一启动时间、规格哈希、代码版本、数据身份和环境版本。
   联调和历史回放不得补记成正式天数。"
  "每天至少记录：信号/目标生成与存档时间、预期与实际 session、目标权重/股数、实际成交、未成交原因、
   持仓现金、成本、净收益、基准超额、回撤、gross/net、资金利用率、对账状态及异常。"

此前这些散在五处（诊断 JSON、执行库订单 / 成交 / 快照、组合账本、信号存档），没有一条"这一天"的记录，
也分不出哪天算正式前向。现在：

  · `ForwardRecordStore.start(strategy_id, spec_hash, actor, reason, ...)` —— **人**启动正式前向
    （D13：重新提案并批准之后）。同一策略 + 规格只能启动一次（唯一启动时间）。
  · 每日循环每轮写一条 `ForwardDay`（策略 × 决策日，同日重跑覆盖）：`build_daily_record` 组装字段；
    `formal` 只有在 ① 有启动记录、② 决策日不早于启动、③ 本轮在决策日收盘后到下一交易日开盘前运行
    （不是事后补跑 / 回放）、④ 执行层真的在线并且没被阻断 时为真，否则写明原因。
  · 某项算不出来 → 值为 None，并在 `missing` 里写明为什么（不把"没算"写成 0）。

2026-10-22 用户核验 C4："决策和信号应不可变；后续成交、费用、更正采用追加事件或完整修订链，不能无痕替换。
启动资格必须比较完整 UTC 时间戳，不能只比较日期；启动前已经发生的收益不得计入正式成绩。"

  · 一天的**决策**（第一条带目标的记录）写进 `forward_days` 后不再替换；同一决策日再跑（重跑、补跑、更正）
    整份追加进 `forward_day_events`（kind = revision；决策之前那些没有目标的尝试 = attempt）—— `history()` 看完整链；
  · 正式资格按**完整 UTC 时间戳**：决策时刻（targets_generated_at）必须晚于启动时刻；
  · 当天实现的收益属于**前一个决策**（`outcome.of_decision`）；只有前一个决策本身是正式的，这笔收益才进
    `formal_performance()` —— 启动前的决策产生的收益不算正式成绩；
  · 策略状态不允许正式天数（工程联调等，见 strategy_states）→ 不正式。

基准（D16）：等权宇宙，规则预先固定在 `app/core/benchmark.py`（股票池在正式前向启动时冻结、每日再平衡、
收盘到收盘窗口；b2 对缺价使用最后可信价格并在恢复时结清，对公司行动隔离或非有限值暂停发布）。
相对满仓基准的差额不叫 alpha，另给按净敞口折算的差额；
SPY 第二基准后排。
"""

from __future__ import annotations

import json
import logging
import os
import platform
import sys
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sqlalchemy import Column, Date, DateTime, Integer, String, Text, UniqueConstraint, create_engine, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import DeclarativeBase, sessionmaker

logger = logging.getLogger(__name__)

from app.core.benchmark import BENCHMARK_NAME as BENCHMARK  # noqa: E402  —— 旧名字保留给读方
ENV_PACKAGES = ("numpy", "pandas", "scipy", "sqlalchemy", "fastapi", "moomoo-api", "pydantic")


class _Base(DeclarativeBase):
    pass


class ForwardRun(_Base):
    """正式前向的启动记录（每份策略 + 规格一条）。"""
    __tablename__ = "forward_runs"
    id:           int      = Column(Integer, primary_key=True, autoincrement=True)
    strategy_id:  int      = Column(Integer, nullable=False)
    spec_hash:    str      = Column(String(64), nullable=False)
    started_at:   datetime = Column(DateTime, nullable=False)
    actor:        str      = Column(String(64), nullable=False)
    reason:       str      = Column(Text, nullable=False)
    code_version: str      = Column(String(40), nullable=False)
    data_identity: str     = Column(Text, nullable=False, default="{}")
    environment:  str      = Column(Text, nullable=False, default="{}")
    #: D16：启动时冻结的基准成分（benchmark.freeze_universe 的 JSON）
    benchmark:    str      = Column(Text, nullable=True)
    __table_args__ = (UniqueConstraint("strategy_id", "spec_hash", name="uq_forward_run"),)


class ForwardDay(_Base):
    """某策略某决策日的记录（同日重跑覆盖；payload 是 build_daily_record 的完整结果）。"""
    __tablename__ = "forward_days"
    id:            int      = Column(Integer, primary_key=True, autoincrement=True)
    strategy_id:   int      = Column(Integer, nullable=False, index=True)
    spec_hash:     str      = Column(String(64), nullable=False, default="")
    decision_date: object   = Column(Date, nullable=False, index=True)
    formal:        int      = Column(Integer, nullable=False, default=0)
    formal_reason: str      = Column(String(128), nullable=False, default="")
    recorded_at:   datetime = Column(DateTime, nullable=False)
    payload:       str      = Column(Text, nullable=False, default="{}")
    __table_args__ = (UniqueConstraint("strategy_id", "decision_date", name="uq_forward_day"),)


class ForwardDayEvent(_Base):
    """决策日的修订链（追加，不改）：同日重跑 / 补跑 / 更正的完整内容。"""
    __tablename__ = "forward_day_events"
    id:            int      = Column(Integer, primary_key=True, autoincrement=True)
    strategy_id:   int      = Column(Integer, nullable=False, index=True)
    decision_date: object   = Column(Date, nullable=False, index=True)
    kind:          str      = Column(String(16), nullable=False)        # revision / attempt
    recorded_at:   datetime = Column(DateTime, nullable=False)
    payload:       str      = Column(Text, nullable=False, default="{}")


#: 决策部分：一经写入不再替换（后续信息走修订链）
DECISION_FIELDS = ("decision_date", "strategy_id", "spec_hash", "clock_version", "code_version", "data_identity",
                   "signal_archived_at", "targets_generated_at", "expected_session", "target_weights",
                   "target_shares")

PERFORMANCE_FIELDS = ("net_return", "excess_return", "costs", "drawdown")
OUTCOME_EVIDENCE_FIELDS = ("fills", "actual_sessions", "cash", "positions", "total_assets", "unfilled", "anomalies",
                           "benchmark", "exposure", "return_basis")
PERFORMANCE_KEYS = {
    "net_return": {"broker", "paper"},
    "excess_return": {"label", "broker_vs_full_benchmark", "paper_vs_full_benchmark",
                      "paper_exposure_matched", "broker_exposure_matched"},
    "costs": {"paper_cost_bps", "broker_slippage_bps", "broker_fees"},
    "drawdown": {"paper", "broker"},
}


def environment_version() -> Dict[str, Any]:
    from importlib import metadata
    pkgs = {}
    for name in ENV_PACKAGES:
        try:
            pkgs[name] = metadata.version(name)
        except Exception as exc:
            logger.warning("[forward] 取不到 %s 的版本（启动记录里记为 None）: %s", name, exc)
            pkgs[name] = None
    return {"python": sys.version.split()[0], "platform": platform.platform(), "packages": pkgs}


class ForwardRecordStore:
    def __init__(self, db_url: Optional[str] = None, *, read_engine=None) -> None:
        if read_engine is not None:
            self._engine = read_engine
            self._Session = sessionmaker(bind=read_engine)
            return
        if db_url is None:
            db_url = os.getenv("DATABASE_URL", "")
            if not db_url:
                from app.config import settings
                db_url = settings.database_url
        connect_args = {"check_same_thread": False} if db_url.startswith("sqlite") else {}
        self._engine = create_engine(db_url, connect_args=connect_args, echo=False)
        from ._sqlite_utils import harden_sqlite_engine
        harden_sqlite_engine(self._engine)
        _Base.metadata.create_all(self._engine)
        from app.db.trial_ledger import _add_missing_columns
        _add_missing_columns(self._engine, {"forward_runs": {"benchmark": "TEXT"}})
        self._Session = sessionmaker(bind=self._engine, expire_on_commit=False)

    # ------------------------------------------------------------------ 启动（人做）
    def start(self, strategy_id: int, spec_hash: str, actor: str, reason: str,
              data_identity: Optional[dict] = None, started_at: Optional[datetime] = None,
              strategy_status: Optional[str] = None,
              benchmark_universe: Optional[List[str]] = None) -> ForwardRun:
        """
        启动正式前向。同一策略 + 规格第二次启动 → ValueError（启动时间唯一，不能重置后"重新开始"）。
        策略的**当前状态**必须允许正式天数（paper_running / verified_active；2026-10-22 C6）—— 以库里的状态为准，
        给了 strategy_status 也要与库里一致。
        benchmark_universe：等权宇宙基准的成分，**在这一刻冻结**（D16："预先固定股票池时点"）；不给 → ValueError。
        """
        if not actor or not reason:
            raise ValueError("启动正式前向必须写明操作人与原因")
        if not benchmark_universe:
            raise ValueError("启动正式前向必须同时冻结基准成分（D16：预先固定股票池时点）")
        from app.core.benchmark import freeze_universe
        frozen_bench = freeze_universe(benchmark_universe)
        if not spec_hash:
            raise ValueError("没有规格哈希的策略不能启动正式前向")
        from app.core.lifecycle.strategy_states import label, permissions
        status = self._status_of(strategy_id)
        if status is None:
            status = strategy_status
        elif strategy_status is not None and strategy_status != status:
            raise ValueError(f"策略 #{strategy_id} 的状态是 {status}，不是 {strategy_status}")
        if not permissions(status or "")["formal_days"]:
            raise ValueError(f"策略 #{strategy_id} 的状态是 {label(status or '?')}，不能启动正式前向")
        from app.core.data_engine.input_identity import code_version
        row = ForwardRun(strategy_id=int(strategy_id), spec_hash=str(spec_hash),
                         started_at=_naive_utc(started_at or datetime.now(timezone.utc)),
                         actor=str(actor)[:64], reason=str(reason), code_version=code_version(),
                         data_identity=json.dumps(data_identity or {}, ensure_ascii=False, default=str),
                         environment=json.dumps(environment_version(), ensure_ascii=False),
                         benchmark=json.dumps(frozen_bench, ensure_ascii=False))
        with self._Session() as s:
            s.add(row)
            try:
                s.commit()
            except IntegrityError as exc:
                s.rollback()
                raise ValueError(f"策略 #{strategy_id}（规格 {spec_hash[:12]}）已经启动过正式前向") from exc
            return row

    def _status_of(self, strategy_id: int) -> Optional[str]:
        try:
            from app.db.strategy_store import StrategyStore
            rec = StrategyStore(db_url=self._engine.url.render_as_string(hide_password=False)).get(int(strategy_id))
        except Exception as exc:
            logger.warning("[forward] 读不到策略 #%s 的状态: %s", strategy_id, exc)
            return None
        return None if rec is None else str(rec.status)

    def run_for(self, strategy_id: int, spec_hash: str) -> Optional[ForwardRun]:
        with self._Session() as s:
            return s.scalars(select(ForwardRun).where(ForwardRun.strategy_id == int(strategy_id),
                                                      ForwardRun.spec_hash == str(spec_hash))).first()

    # ------------------------------------------------------------------ 每日
    def record_day(self, record: Dict[str, Any]) -> str:
        """
        写一天的记录。返回 "decision"（成为这一天的决策）/ "revision"（追加进修订链）。
        已有带目标的决策 → 新内容只追加（kind=revision），决策本身不动（不论新的是否正式）；
        已有的只是没有目标的尝试（被拦 / 没调仓）而这次有目标 → 旧的尝试移进修订链（kind=attempt），这次成为决策。
        """
        day = pd.Timestamp(record["decision_date"]).date()
        sid = int(record["strategy_id"])
        now = _naive_utc(datetime.now(timezone.utc))
        blob = json.dumps(record, ensure_ascii=False, default=str, sort_keys=True)
        with self._Session() as s:
            row = s.scalars(select(ForwardDay).where(ForwardDay.strategy_id == sid,
                                                     ForwardDay.decision_date == day)).first()
            if row is not None:
                base = json.loads(row.payload)
                if _has_decision(base) or not _has_decision(record):
                    s.add(ForwardDayEvent(strategy_id=sid, decision_date=day, kind="revision",
                                          recorded_at=now, payload=blob))
                    s.commit()
                    if _has_decision(base) and record.get("decision") != base.get("decision"):
                        logger.info("[forward] 策略 #%s %s 的决策已定；本轮内容追加进修订链（%s）",
                                    sid, day, record.get("formal_reason"))
                    return "revision"
                s.add(ForwardDayEvent(strategy_id=sid, decision_date=day, kind="attempt",
                                      recorded_at=_naive_utc(row.recorded_at), payload=row.payload))
            else:
                row = ForwardDay(strategy_id=sid, decision_date=day)
                s.add(row)
            row.spec_hash = str(record.get("spec_hash") or "")
            row.formal = int(bool(record.get("formal")))
            row.formal_reason = str(record.get("formal_reason") or "")[:128]
            row.recorded_at = now
            row.payload = blob
            s.commit()
            return "decision"

    def days(self, strategy_id: Optional[int] = None, formal_only: bool = False) -> List[Dict[str, Any]]:
        """每个决策日的**决策记录**（不含修订；修订条数在 `revisions`）。"""
        with self._Session() as s:
            q = select(ForwardDay).order_by(ForwardDay.decision_date)
            if strategy_id is not None:
                q = q.where(ForwardDay.strategy_id == int(strategy_id))
            if formal_only:
                q = q.where(ForwardDay.formal == 1)
            rows = list(s.scalars(q).all())
            counts: Dict[tuple, int] = {}
            for e in s.scalars(select(ForwardDayEvent)).all():
                k = (e.strategy_id, e.decision_date)
                counts[k] = counts.get(k, 0) + 1
        return [dict(json.loads(r.payload), revisions=counts.get((r.strategy_id, r.decision_date), 0))
                for r in rows]

    def history(self, strategy_id: int, decision_date) -> List[Dict[str, Any]]:
        """一个决策日的完整链：[决策] + 修订 / 尝试（按记录时间）。"""
        day = pd.Timestamp(decision_date).date()
        with self._Session() as s:
            row = s.scalars(select(ForwardDay).where(ForwardDay.strategy_id == int(strategy_id),
                                                     ForwardDay.decision_date == day)).first()
            evs = list(s.scalars(select(ForwardDayEvent).where(
                ForwardDayEvent.strategy_id == int(strategy_id), ForwardDayEvent.decision_date == day)
                .order_by(ForwardDayEvent.id)).all())
        out = [] if row is None else [{"kind": "decision", "recorded_at": str(row.recorded_at),
                                       "payload": json.loads(row.payload)}]
        return out + [{"kind": e.kind, "event_id": e.id, "recorded_at": str(e.recorded_at), "payload": json.loads(e.payload)}
                      for e in evs]

    def previous_decision(self, strategy_id: int, decision_date) -> Optional[Dict[str, Any]]:
        """严格早于 decision_date 的最近一个决策记录（当天收益属于它）。"""
        day = pd.Timestamp(decision_date).date()
        with self._Session() as s:
            row = s.scalars(select(ForwardDay).where(ForwardDay.strategy_id == int(strategy_id),
                                                     ForwardDay.decision_date < day)
                            .order_by(ForwardDay.decision_date.desc()).limit(1)).first()
        return None if row is None else json.loads(row.payload)

    def confirm_outcome_revision(self, strategy_id: int, decision_date, event_id: int, *, actor: str, reason: str) -> int:
        """确认一条已对账的结果修订；保留原决策、修订及确认人和理由。"""
        if not str(actor or "").strip() or not str(reason or "").strip():
            raise ValueError("确认结果修订须填写操作人与理由")
        if self._engine.dialect.name != "sqlite":
            raise ValueError("结果修订确认需要 SQLite 的写入锁")
        sid = int(strategy_id)
        day = pd.Timestamp(decision_date).date()
        with self._Session() as s:
            s.connection().exec_driver_sql("BEGIN IMMEDIATE")
            base_row = s.scalars(select(ForwardDay).where(ForwardDay.strategy_id == sid,
                                                          ForwardDay.decision_date == day)).first()
            event = s.get(ForwardDayEvent, int(event_id))
            if base_row is None or event is None or event.kind != "revision" or event.strategy_id != sid or event.decision_date != day:
                raise ValueError("找不到该策略和日期的结果修订")
            latest = s.scalars(select(ForwardDayEvent).where(ForwardDayEvent.strategy_id == sid,
                                                            ForwardDayEvent.decision_date == day,
                                                            ForwardDayEvent.kind == "revision")
                               .order_by(ForwardDayEvent.id.desc()).limit(1)).first()
            if latest is None or latest.id != event.id:
                raise ValueError("已有更新的修订，请重新核对最新结果")
            base = json.loads(base_row.payload)
            revision = json.loads(event.payload)
            previous = self.previous_decision(sid, day)
            if not _eligible_outcome(base, previous):
                raise ValueError("原记录没有可确认的正式收益归属")
            if revision.get("spec_hash") != base.get("spec_hash") or revision.get("outcome") != base.get("outcome"):
                raise ValueError("修订的规格或收益归属与原记录不一致")
            if revision.get("reconcile_status") not in ("clean", "baseline", "accepted"):
                raise ValueError("结果修订需要已对账的账户快照")
            if any(k not in revision for k in PERFORMANCE_FIELDS):
                raise ValueError("结果修订缺少业绩字段")
            snapshot = {k: revision[k] for k in PERFORMANCE_FIELDS}
            for field, required in PERFORMANCE_KEYS.items():
                section = snapshot[field]
                if not isinstance(section, dict) or not required.issubset(section):
                    raise ValueError(f"结果修订的 {field} 字段不完整")
                for key, value in section.items():
                    if field == "excess_return" and key == "label":
                        if not isinstance(value, str):
                            raise ValueError("结果修订的基准说明不完整")
                    elif value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value)):
                        raise ValueError(f"结果修订的 {field}.{key} 不是有限数值")
            payload = {"source_event_id": event.id, "actor": str(actor).strip(), "reason": str(reason).strip(),
                       "spec_hash": base.get("spec_hash"), "outcome": base.get("outcome"), "performance": snapshot,
                       "reconcile_status": revision["reconcile_status"],
                       "evidence": {k: revision.get(k) for k in OUTCOME_EVIDENCE_FIELDS}}
            blob = json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=False)
            confirmation = ForwardDayEvent(strategy_id=sid, decision_date=day, kind="outcome_confirm",
                                           recorded_at=_naive_utc(datetime.now(timezone.utc)), payload=blob)
            s.add(confirmation)
            s.commit()
            return confirmation.id

    def formal_performance(self, strategy_id: int) -> List[Dict[str, Any]]:
        """
        正式成绩：只收"前一个决策是正式的"那些天的实现收益（启动前的决策产生的收益不算）。
        每条 = {decision_date: 产生收益的决策日, outcome_date: 收益实现日, net_return, excess_return, …}
        """
        out = []
        rows = self.days(strategy_id)
        previous = None
        for r in rows:
            o = r.get("outcome") or {}
            if _eligible_outcome(r, previous):
                values = {k: r.get(k) for k in PERFORMANCE_FIELDS}
                evidence = {k: r.get(k) for k in OUTCOME_EVIDENCE_FIELDS}
                reconcile_status = r.get("reconcile_status")
                pending = []
                confirmation = None
                for event in self.history(strategy_id, r["decision_date"])[1:]:
                    revision = event["payload"]
                    if event["kind"] == "revision":
                        changed = (revision.get("spec_hash") != r.get("spec_hash") or revision.get("outcome") != o
                                   or revision.get("reconcile_status") != reconcile_status
                                   or any(revision.get(k) != evidence[k] for k in OUTCOME_EVIDENCE_FIELDS)
                                   or any(revision.get(k) != values[k] for k in PERFORMANCE_FIELDS))
                        if changed:
                            pending.append(event["event_id"])
                    elif event["kind"] == "outcome_confirm":
                        values = revision["performance"]
                        evidence = {k: revision["evidence"].get(k) for k in OUTCOME_EVIDENCE_FIELDS}
                        reconcile_status = revision["reconcile_status"]
                        confirmation = {k: revision[k] for k in ("source_event_id", "actor", "reason")}
                        pending = []
                net = values.get("net_return")
                broker_return = net.get("broker") if isinstance(net, dict) else None
                costs = values.get("costs")
                fees = costs.get("broker_fees") if isinstance(costs, dict) else None
                valid_broker_return = _valid_performance_number(broker_return)
                valid_fees = _valid_performance_number(fees)
                valid_snapshot = _valid_performance_snapshot(values)
                status = ("pending_review" if pending else "unreconciled" if reconcile_status not in
                          ("clean", "baseline", "accepted") else "incomplete" if not valid_broker_return or not valid_fees or not valid_snapshot
                          else "confirmed" if confirmation else "original")
                # c2 的日结必须对应前一决策指定的下一交易日。跨日缺口保留记录，等待复核。
                expected = previous.get("expected_session")
                basis = evidence.get("return_basis") or {}
                dated = (isinstance(basis, dict) and basis.get("previous_market_date") == previous["decision_date"]
                         and basis.get("current_market_date") == r["decision_date"] == expected)
                mismatch = bool(expected and not dated)
                if mismatch and status in ("original", "confirmed"):
                    status = "incomplete"
                # 模拟账户的切片观察值与费用齐全的正式净收益分列。修订待核、异常值均留空。
                observed = (broker_return if status == "incomplete" and dated and fees is None
                            and valid_broker_return and valid_snapshot and r.get("formal") is True else None)
                execution = previous.get("execution_summary") or {"status": "unknown", "reason": "历史记录缺少执行摘要"}
                execution_revisions = [e["event_id"] for e in self.history(strategy_id, previous["decision_date"])[1:]
                                       if e["kind"] == "revision" and
                                       e["payload"].get("execution_summary") != previous.get("execution_summary")]
                out.append({"decision_date": o.get("of_decision"), "outcome_date": r["decision_date"],
                            **({k: None for k in PERFORMANCE_FIELDS} if status in ("pending_review", "unreconciled", "incomplete") else values),
                            "performance_status": status,
                            "observed_slice_change": observed,
                            "performance_missing": (["return_basis.session"] if mismatch else []) +
                                                   (["net_return.broker"] if not valid_broker_return else []) +
                                                   (["costs.broker_fees"] if not valid_fees else []) +
                                                   (["invalid_performance_fields"] if not valid_snapshot else []),
                            "decision_execution": {"initial": execution, "changed_revision_ids": execution_revisions},
                            "settlement_evidence": evidence,
                            "comparison_status": "requires_review",
                            "pending_revision_ids": pending, "confirmation": confirmation})
            previous = r
        return out


# ---------------------------------------------------------------------------
# 组装
# ---------------------------------------------------------------------------

#: 每条每日记录必须有的键（复审 §7.3 的原话逐项对应；值可以是 None，但要在 missing 里说明）
REQUIRED_FIELDS = (
    "signal_archived_at", "targets_generated_at",            # 信号 / 目标生成与存档时间
    "expected_session", "actual_sessions",                   # 预期与实际 session
    "target_weights", "target_shares",                       # 目标权重 / 股数
    "fills",                                                 # 实际成交
    "unfilled",                                              # 未成交原因
    "cash", "positions",                                     # 持仓现金
    "costs",                                                 # 成本
    "net_return",                                            # 净收益
    "benchmark", "excess_return",                            # 基准超额
    "drawdown",                                              # 回撤
    "exposure",                                              # gross / net
    "capital_utilization",                                   # 资金利用率
    "reconcile_status", "anomalies",                         # 对账状态及异常
)


def build_daily_record(result: Dict[str, Any], *, strategy_id: int, spec_hash: str, decision_date,
                       now: datetime, dataset: Dict[str, pd.DataFrame], paper_history: List[Any],
                       exec_store=None, identity: Optional[dict] = None,
                       forward_run: Optional[ForwardRun] = None, strategy_status: Optional[str] = None,
                       paper_positions: Optional[Dict[str, float]] = None,
                       previous: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """把一轮 run_portfolio 的结果 + 执行库 + 组合账本组装成 §7.3 的每日记录。"""
    from app.core.data_engine.input_identity import code_version
    from app.core.data_engine.market_calendar import session_close_utc, session_open_utc, trading_days

    missing: Dict[str, str] = {}
    day = pd.Timestamp(decision_date).normalize()
    ex = result.get("execution") or {}
    rec = (ex.get("reconcile") or {}) if isinstance(ex, dict) else {}
    now_n = _naive_utc(now)

    from app.core.data_engine.input_identity import clock_version
    out: Dict[str, Any] = {"decision_date": str(day.date()), "strategy_id": int(strategy_id),
                           "spec_hash": spec_hash, "code_version": code_version(), "data_identity": identity,
                           "clock_version": clock_version()}
    out["execution_summary"] = _execution_summary(ex)

    # ---- 信号 / 目标生成与存档时间
    out["targets_generated_at"] = now_n.isoformat()
    out["signal_archived_at"] = result.get("signal_archived_at")
    if out["signal_archived_at"] is None:
        missing["signal_archived_at"] = "本轮没有存档组合信号（提前返回或存档失败）"

    # ---- 预期与实际 session：盘后决策 → 下一交易日的常规盘
    nxt = [d for d in trading_days(day + timedelta(days=1), day + timedelta(days=10)) if d > day]
    out["expected_session"] = str(pd.Timestamp(nxt[0]).date()) if nxt else None
    if not nxt:
        missing["expected_session"] = "日历给不出下一交易日"
    fills = [dict(f) for f in (rec.get("fills") or [])]           # 本轮对账回来的成交（qty 有符号）
    for f in fills:
        if exec_store is not None and f.get("client_id") and "decision_date" not in f:
            try:
                o = exec_store.get(f["client_id"])
                f["decision_date"] = str(o.decision_date) if o is not None else None
            except Exception as exc:
                logger.warning("[forward] 成交 %s 的决策日读不到: %s", f.get("client_id"), exc)
                missing["fills.decision_date"] = f"执行库读不到订单：{exc}"
    out["fills"] = fills
    out["actual_sessions"] = sorted({str(f.get("fill_date")) for f in fills if f.get("fill_date")})

    # ---- 目标权重 / 股数
    out["target_weights"] = result.get("execution_target")
    orders = [o for o in (ex.get("orders") or [])] if isinstance(ex, dict) else []
    build = (ex.get("build") or {}) if isinstance(ex, dict) else {}
    targets = build.get("target_qty") if isinstance(build, dict) else None
    # 这是按决策日价格/权益换算、无交易带与资金缩量之前的目标持仓，不是实际成交或订单增量。
    out["target_shares"] = dict(targets) if isinstance(targets, dict) else None
    out["order_deltas"] = [{"ticker": str(o["ticker"]),
                            "qty": (float(o.get("qty", 0)) if str(o.get("side", "")).upper().startswith("B")
                                    else -float(o.get("qty", 0))),
                            "result": o.get("result")}
                           for o in orders if o.get("ticker")]
    if out["target_shares"] is None:
        missing["target_shares"] = "执行报告未提供目标持仓股数；不能用订单增减量推断"
    elif any(q is None for q in out["target_shares"].values()):
        missing["target_shares"] = "部分标的缺少参考价，目标持仓股数未知"

    # ---- 未成交原因：本轮被拒 / 被带跳过 / 发送失败；之前决策日的单到终态仍没成交完
    unfilled: List[Dict[str, Any]] = []
    for r in ((ex.get("gate") or {}).get("rejected") or []) if isinstance(ex, dict) else []:
        unfilled.append({"ticker": r.get("ticker"), "decision_date": str(day.date()),
                         "qty": r.get("qty"), "reason": f"gate:{r.get('reason')}"})
    for r in ((ex.get("build") or {}).get("skipped") or []) if isinstance(ex, dict) else []:
        unfilled.append({"ticker": r.get("ticker"), "decision_date": str(day.date()),
                         "qty": r.get("qty"), "reason": f"build:{r.get('reason')}"})
    for o in orders:
        if str(o.get("result", "")).startswith(("submit_error", "skipped")):
            unfilled.append({"ticker": o.get("ticker"), "decision_date": str(day.date()),
                             "qty": o.get("qty"), "reason": f"order:{o.get('result')}"})
    if exec_store is not None:
        try:
            for o in exec_store.orders(since=(day - timedelta(days=10)).date()):
                if o.decision_date >= day.date():
                    continue
                if o.status in ("CANCELLED", "FAILED", "PARTIAL") and float(o.dealt_qty or 0) < float(o.qty):
                    unfilled.append({"ticker": o.ticker, "decision_date": str(o.decision_date),
                                     "qty": int(o.qty) - int(float(o.dealt_qty or 0)),
                                     "reason": f"broker:{o.status}:{o.reject_reason or o.broker_status}"})
        except Exception as exc:
            logger.warning("[forward] 之前决策日的订单读不到（未成交原因不完整）: %s", exc)
            missing["unfilled"] = f"执行库读不到之前的订单：{exc}"
    out["unfilled"] = unfilled

    # ---- 持仓现金
    acct = rec.get("account") or {}
    out["cash"] = _f(acct.get("cash"))
    out["total_assets"] = _f(acct.get("total_assets"))
    out["positions"] = rec.get("positions")
    if not acct:
        missing["cash"] = missing["positions"] = f"本轮没有券商账户快照（{ex.get('blocked') or ex.get('mode') or '执行层未运行'}）"

    # ---- 组合账本（模拟）当天
    paper = None
    for h in paper_history or []:
        if pd.Timestamp(h.date).normalize() == day:
            paper = h
    eq = [_f(h.equity) for h in paper_history or [] if pd.Timestamp(h.date).normalize() <= day]

    # ---- 成本：模拟账本的成本 + 券商成交相对参考价的滑点（券商佣金接口没给 → 显式缺失）
    slip_num = slip_den = 0.0
    for f in fills:
        px, ref, q = _f(f.get("price")), _f(f.get("ref_price")), _f(f.get("qty"))
        if px and ref and q:
            slip_num += (px - ref) * q          # 买（q>0）贵了 / 卖（q<0）便宜了 都是正成本
            slip_den += abs(q) * ref
    out["costs"] = {"paper_cost_bps": _f(getattr(paper, "cost_bps", None)),
                    "broker_slippage_bps": (slip_num / slip_den * 1e4) if slip_den > 0 else None,
                    "broker_fees": None}
    missing["costs.broker_fees"] = "券商成交回报里没有逐笔佣金 / 费用字段"
    if paper is None:
        missing["costs.paper_cost_bps"] = "组合账本没有这一天"

    # ---- 净收益 / 基准超额
    broker_ret = _f(rec.get("day_return"))
    paper_ret = _f(getattr(paper, "net_ret", None))
    out["net_return"] = {"broker": broker_ret, "paper": paper_ret}
    out["return_basis"] = rec.get("return_basis")
    # D16：等权宇宙，规则预先固定（app/core/benchmark.py）—— 成分取正式前向启动时冻结的名单；
    # 缺价成分保留分母并在恢复时结清；公司行动隔离或非有限值时暂停发布。
    from app.core.benchmark import BENCHMARK_NAME, EXCESS_LABEL, ew_universe_return
    frozen_universe = None
    if forward_run is not None and getattr(forward_run, "benchmark", None):
        try:
            frozen_universe = list(json.loads(forward_run.benchmark)["tickers"])
        except Exception as exc:
            logger.error("[forward] 启动记录里的基准成分读不出来: %s", exc)
            missing["benchmark.universe"] = f"启动记录里的基准成分读不出来：{exc}"
    elif forward_run is not None:
        missing["benchmark.universe"] = "正式前向启动时没有冻结基准成分（D16 之前启动的）"
    try:
        out["benchmark"] = ew_universe_return(dataset["close"], day, frozen_universe,
                                              quarantined=result.get("ca_quarantined") or ())
    except Exception as exc:
        logger.warning("[forward] 基准收益算不出: %s", exc)
        missing["benchmark"] = f"基准收益算不出：{exc}"
        out["benchmark"] = {"name": BENCHMARK_NAME, "return": None}
    bench = out["benchmark"].get("return")
    if bench is None and "benchmark" not in missing:
        missing["benchmark"] = out["benchmark"].get("why_none", "基准收益算不出")
    # 当日收益按当日成交后收盘敞口折算。下一交易日目标另列。
    paper_net = None
    if paper is not None and paper_positions is not None:
        weights = [_f(w) for w in paper_positions.values()]
        if None not in weights:
            paper_net = float(sum(weights))

    def _diff(ret):
        return (ret - bench) if ret is not None and bench is not None else None

    def _matched(ret, net):
        return (ret - net * bench) if ret is not None and bench is not None and net is not None else None
    out["excess_return"] = {"label": EXCESS_LABEL,
                            "broker_vs_full_benchmark": _diff(broker_ret),
                            "paper_vs_full_benchmark": _diff(paper_ret),
                            "paper_exposure_matched": _matched(paper_ret, paper_net),
                            "broker_exposure_matched": None}
    if broker_ret is None:
        missing["net_return.broker"] = "券商侧没有可比的前一可信快照（首日 / 对账未通过）"

    # 账户内闲置资金独立于策略。固定现金差额 = 账户资产 − 切片权益。
    ta = out["total_assets"]
    sleeve = _f(acct.get("slice_equity"))
    snapshot_id = (rec.get("return_basis") or {}).get("current_snapshot_id")
    broker_dd = None
    if (exec_store is not None and snapshot_id and ta is not None and sleeve is not None
            and rec.get("status") in ("baseline", "clean", "accepted")):
        try:
            peak = _f(exec_store.trusted_peak_assets(snapshot_id, day.date()))
            if peak is not None and peak >= ta:
                peak_slice = sleeve + (peak - ta)
                if peak_slice > 0:
                    broker_dd = sleeve / peak_slice - 1.0
        except Exception as exc:
            logger.warning("[forward] 读取切片峰值失败: %s", exc)
    if broker_dd is None:
        missing["drawdown.broker"] = "缺少本次可信快照或切片峰值"
    paper_dd = None
    if paper is not None and None not in eq and max(eq) > 0:
        paper_dd = float(paper.equity) / max(eq) - 1.0
    out["drawdown"] = {"paper": paper_dd, "broker": broker_dd}

    tw = result.get("execution_target") or {}
    mv = [_f(p.get("market_val")) for p in (out["positions"] or {}).values()]
    valued = (sleeve is not None and sleeve > 0 and out["positions"] is not None and None not in mv)
    out["exposure"] = {
        "target_gross": float(sum(abs(v) for v in tw.values())) if tw else None,
        "target_net": float(sum(tw.values())) if tw else None,
        "slice_equity": sleeve, "paper_net": paper_net,
        "actual_gross": (sum(abs(v) for v in mv) / sleeve) if valued else None,
        "actual_net": (sum(mv) / sleeve) if valued else None,
    }
    # D16：券商侧按**实际**净敞口折算（快照算得出时）
    out["excess_return"]["broker_exposure_matched"] = (
        broker_ret - out["exposure"]["actual_net"] * bench
        if broker_ret is not None and bench is not None and out["exposure"]["actual_net"] is not None else None)

    # ---- 资金利用率 / 对账 / 异常
    out["capital_utilization"] = ex.get("capital") if isinstance(ex, dict) else None
    if out["capital_utilization"] is None:
        missing["capital_utilization"] = "执行层未运行到资金分配"
    out["reconcile_status"] = rec.get("status")
    anomalies = []
    for k in ("blocked", "quote_error"):
        if isinstance(ex, dict) and ex.get(k):
            anomalies.append({"kind": k, "detail": ex.get(k)})
    if result.get("reason"):
        anomalies.append({"kind": "portfolio_reason", "detail": result.get("reason")})
    for k in ("discrepancies", "unresolved", "awaiting_confirmation"):
        for item in rec.get(k) or []:
            anomalies.append({"kind": k, "detail": item})
    for v in result.get("post_band_violations") or []:
        anomalies.append({"kind": "post_band_violation", "detail": v})
    for tk, since in (result.get("ca_flags") or {}).items():
        anomalies.append({"kind": "corporate_action_quarantine", "detail": {"ticker": tk, "since": since}})
    out["anomalies"] = anomalies

    # ---- 正式与否（2026-10-22 C4 / C6：状态权限 + 完整 UTC 时间戳）
    from app.core.lifecycle.strategy_states import permissions
    formal, why = True, "formal"
    close_t, open_next = session_close_utc(day), (session_open_utc(nxt[0]) if nxt else None)
    if strategy_status is not None and not permissions(strategy_status)["formal_days"]:
        formal, why = False, ("integration" if strategy_status == "integration" else "state_not_formal")
    elif forward_run is None:
        formal, why = False, "no_formal_start"
    elif now_n <= _naive_utc(forward_run.started_at):
        formal, why = False, "decided_before_formal_start"          # 比完整时间戳，不只比日期
    elif close_t is None or open_next is None or not (_naive_utc(close_t) <= now_n < _naive_utc(open_next)):
        formal, why = False, "not_run_in_decision_window"           # 事后补跑 / 回放 / 盘中
    elif not isinstance(ex, dict) or ex.get("blocked") or not ex.get("mode") or not rec:
        formal, why = False, "execution_not_live"
    elif ex.get("mode") == "off":
        formal, why = False, "execution_not_live"
    elif not spec_hash:
        formal, why = False, "no_spec_hash"
    out["formal"], out["formal_reason"] = formal, why
    out["missing"] = missing
    # 决策部分（不可变）与结果归属
    out["decision"] = {k: out.get(k) for k in DECISION_FIELDS}
    out["outcome"] = {"of_decision": (previous or {}).get("decision_date"),
                      "counts": bool((previous or {}).get("formal"))}
    return out


def _has_decision(rec: Dict[str, Any]) -> bool:
    """这条记录里有没有真正的决策（目标权重非空）。"""
    tw = (rec.get("decision") or {}).get("target_weights") or rec.get("target_weights")
    return bool(tw)


def _execution_summary(ex: Any) -> Dict[str, Any]:
    """保留本轮提交结论；券商成交以之后的对账记录为准。"""
    if not isinstance(ex, dict) or not ex.get("mode") or ex.get("mode") == "off":
        return {"status": "unknown", "reason": "执行报告不可用或执行层关闭"}
    if ex.get("blocked"):
        return {"status": "blocked", "reason": str(ex["blocked"])}
    keys = ("n_planned", "n_duplicate", "n_gate_rejected", "n_submitted", "n_submit_errors")
    if any(type(ex.get(k)) is not int or ex[k] < 0 for k in keys):
        return {"status": "unknown", "reason": "执行报告的订单计数不完整"}
    counts = {k: ex[k] for k in keys}
    if ex["n_submit_errors"]:
        return {"status": "submission_unknown", "counts": counts, "reason": "下单异常，须对账确认"}
    if sum(counts[k] for k in keys[1:]) != counts["n_planned"]:
        return {"status": "unknown", "counts": counts, "reason": "执行报告的订单计数不一致"}
    from app.core.alerting.events import execution_outcome
    verdict = execution_outcome(ex)
    return {"status": verdict["status"], "kind": verdict["kind"], "counts": counts,
            "detail": verdict["detail"], "scope": "submission_only"}


def _valid_performance_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and bool(np.isfinite(value))


def _valid_performance_snapshot(values: Dict[str, Any]) -> bool:
    for field, required in PERFORMANCE_KEYS.items():
        section = values.get(field)
        if not isinstance(section, dict) or not required.issubset(section):
            return False
        for key, value in section.items():
            if field == "excess_return" and key == "label":
                if not isinstance(value, str):
                    return False
            elif value is not None and not _valid_performance_number(value):
                return False
    return True


def _eligible_outcome(record: Dict[str, Any], previous: Optional[Dict[str, Any]]) -> bool:
    """收益归属须与上一条正式决策及规格一致。"""
    outcome = record.get("outcome") or {}
    return bool(previous and previous.get("formal") is True and _has_decision(previous)
                and outcome.get("counts") is True and outcome.get("of_decision") == previous.get("decision_date")
                and record.get("spec_hash") and record.get("spec_hash") == previous.get("spec_hash"))


def _f(v) -> Optional[float]:
    """有限数 → float；None / 非数 / NaN / inf → None（"没有"不当成 0）。"""
    if v is None or isinstance(v, bool) or not np.isscalar(v):
        return None
    x = pd.to_numeric(v, errors="coerce")
    return float(x) if pd.notna(x) and np.isfinite(x) else None


def _naive_utc(t) -> datetime:
    t = pd.Timestamp(t)
    if t.tzinfo is not None:
        t = t.tz_convert("UTC").tz_localize(None)
    return t.to_pydatetime()
