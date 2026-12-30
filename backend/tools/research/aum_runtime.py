"""正式资金对照。使用主策略已归档的输入时点，研究作业无券商依赖。"""
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import zlib

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from app.core.data_engine import input_identity as identity, market_calendar as cal
from app.core.data_engine.dataset_registry import registry_spec
from app.core.data_engine.pit_store import PITStore
from app.core.portfolio_manager.strategy_contract import StrategyContract
from app.db.experiment import check_record
from app.db.forward_record import ForwardDay, ForwardRun
from app.db.strategy_store import StrategyConfigRecord
from tools.research import aum_ledger as ledger, aum_registration as reg
from tools.research.aum_replay import checked_panel
from tools.research.shadow_cohort import DATASET, FIELDS


class Gap(ValueError):
    """本次交易日已经越过允许归档的时段。"""


def decision(main, sid, day, code, at):
    engine = create_engine("sqlite://", creator=lambda: reg.read_db(main))
    try:
        with Session(engine) as session:
            session.connection().exec_driver_sql("BEGIN")
            rec = session.get(StrategyConfigRecord, sid)
            if rec is None or rec.status not in ("paper_running", "verified_active"):
                raise ValueError("资金观察要求已启动的正式策略")
            h = check_record(session, rec)
            started = session.scalar(select(ForwardRun.started_at).where(
                ForwardRun.strategy_id == sid, ForwardRun.spec_hash == h))
            if not started or started.replace(tzinfo=timezone.utc) >= at:
                raise ValueError("正式启动记录或时间异常")
            source = StrategyContract.from_record(rec)
            detail = session.scalar(select(ForwardDay.payload).where(
                ForwardDay.strategy_id == sid, ForwardDay.spec_hash == h,
                ForwardDay.decision_date == day, ForwardDay.formal == 1))
            if not detail:
                return source, None
            record = json.loads(detail)
            data = record["data_identity"]
            if not (record["decision_date"] == str(day) and record["spec_hash"] == h
                    and record["strategy_id"] == sid and record["formal"] is True
                    and record["code_version"] == code and data["source_verified"] is True
                    and data["price_source"] == "moomoo" and data["last_day"] == str(day)
                    and data["clock_version"] == source.spec["clock"]
                    and data["universe_digest"] == source.spec["universe"]["tickers_digest"]
                    and data["data_digest"]):
                raise ValueError("正式决策与资金观察的输入身份有差异")
            recorded = datetime.fromisoformat(record["targets_generated_at"])
            if recorded.tzinfo is None:
                recorded = recorded.replace(tzinfo=timezone.utc)
            if not cal.session_close_utc(day) <= recorded <= at or recorded <= started.replace(tzinfo=timezone.utc):
                raise ValueError("正式决策时刻异常")
            data["decision_at"] = recorded.isoformat()
            return source, data
    finally:
        engine.dispose()


@dataclass
class Observation:
    main: Path
    strategy_id: int
    data: dict
    deadline: datetime

    def bind(self, meta):
        meta["trial"] = reg.trial(meta)

    def check(self, db, meta, previous):
        if previous:
            reg.verify_trial(self.main, meta)
            blob = db.execute("SELECT payload FROM vintages WHERE day=?", (previous["day"],)).fetchone()
            if not blob:
                raise ValueError("最近冻结行情缺失")
            reg.verify_input(previous, blob[0])
        else:
            reg.register(self.main, meta)

    def freeze(self, db, meta, row, panel, *, first):
        # 首个窗口完整保留。相邻窗口的 252 日已由账本核对，后续只需新行。
        bars = {k: (v if first else v.tail(1)).to_dict(orient="split") for k, v in panel.items()}
        payload = zlib.compress(json.dumps(bars, default=str, allow_nan=False).encode())
        row["vintage"] = dict(as_of=self.data["as_of"], data_digest=self.data["data_digest"],
                              decision_at=self.data["decision_at"], declared=self.data.get("vintage"),
                              frozen_at=datetime.now(timezone.utc).isoformat(),
                              sha256=hashlib.sha256(payload).hexdigest())
        reg.verify_input(row, payload)
        db.execute("INSERT INTO vintages VALUES (?,?)", (row["day"], payload))

    def before_commit(self):
        if datetime.now(timezone.utc) >= self.deadline:
            raise Gap("计算跨过下一交易日开盘，回滚本日配对")


def run(cfg, main, archive, day, now, deadline):
    start, sid = cfg.aum_pair_start_session, cfg.aum_pair_strategy_id
    code = identity.code_version()
    if len(code) != 12 or any(ch not in "0123456789abcdef" for ch in code):
        raise ValueError("需固定干净的资金试验版本")
    source, data = decision(main, sid, day, code, now)
    if source.aum != cfg.paper_aum:
        raise ValueError("父规格与部署资金切片有差异")
    exists = archive.is_file()
    if not exists and (str(day) != start or reg.has_trial(main)):
        raise Gap("缺少首日或已登记的资金账本，请核对联合快照")
    version = dict(code=code, source="moomoo", dataset=DATASET, clock=source.spec["clock"])
    halt = cfg.risk_halt_on_drawdown
    if exists:
        with closing(reg.read_db(archive)) as db:
            meta = json.loads(db.execute("SELECT body FROM protocol").fetchone()[0])
            ready = db.execute("SELECT 1 FROM ledger LIMIT 1").fetchone()
        if (meta["version"] != version or meta["start"] != start or meta["parent_spec"] != source.hash
                or meta["strategy_id"] != sid or meta["halt_on_drawdown"] != halt):
            raise ValueError("策略、代码、风控或起点与已登记协议有差异")
        if ready:
            _, rows, _ = reg.read_pair(main, archive)
            last = rows[-1]
            if last["day"] == str(day):
                v = last["vintage"]
                if (not data or v["data_digest"] != data["data_digest"]
                        or v["decision_at"] != data["decision_at"] or v["declared"] != data.get("vintage")):
                    raise ValueError("主策略当日归档发生修订，保留原配对记录")
                return "verified"
            if last["next"] != str(day):
                raise Gap(f"账本等待 {last['next']}，当前交易日 {day}")
        elif str(day) != start:
            raise Gap("首个配对记录缺失")
    if now >= deadline:
        raise Gap("次一交易日已开盘，缺少本日决策")
    if not data:
        return "waiting_data"
    store = PITStore(cfg.pit_store_dir)
    if store.read_meta(DATASET).get("price_source") != "moomoo":
        raise ValueError("PIT 行情来源异常")
    # 无新日线的补跑路径只携带面板摘要。取决策时已写入的最后一个版本，逐值复核原摘要。
    decision_at = datetime.fromisoformat(data["decision_at"])
    candidates = [v for v in store.available_as_of(DATASET)
                  if cal.session_close_utc(day) <= v <= decision_at]
    if not candidates:
        raise ValueError("决策时刻缺少收盘后的行情版本")
    asof = datetime.fromisoformat(data["vintage"]) if data.get("vintage") else candidates[-1]
    if asof not in candidates:
        raise ValueError("正式行情版本与决策时间或 PIT 有差异")
    data["as_of"] = asof.isoformat()
    pit = store.load_pit(name=DATASET, as_of=asof, fields=[*FIELDS, "sector"])
    panel = checked_panel(pit, sorted(registry_spec(DATASET).universe), str(day), source)
    if identity.identify(pit).data_digest != data["data_digest"]:
        raise ValueError("PIT 行情摘要与正式决策有差异")
    ledger.advance(main.parent, source, panel, start=start, version=version, halt_on_drawdown=halt,
                   create=not exists, observation=Observation(main, sid, data, deadline))
    return "completed"


def configuration(cfg):
    from app.tasks.shadow import configuration as checked_paths
    # 两种研究各自配置起点，复用相同的路径、数据源与备份约束。
    main, _, start = checked_paths(cfg.model_copy(update={"shadow_start_session": cfg.aum_pair_start_session}))
    archive = main.with_name(ledger.FILENAME)
    if (cfg.paper_aum not in ledger.CAPITAL.values() or cfg.aum_pair_strategy_id <= 0
            or archive.is_symlink() or archive.resolve() == Path(cfg.pit_store_dir).resolve()
            or archive.exists() and (not archive.is_file() or archive.stat().st_nlink != 1)):
        raise ValueError("资金观察要求独立账本、正策略编号及 10,000 或 1,000,000 美元主切片")
    return main, archive, start


def due(cfg, now):
    from app.tasks.scheduler import DAILY_TRADING_AT, DAILY_TRADING_RETRY_AT
    from datetime import time
    from zoneinfo import ZoneInfo

    day = cal.last_closed_session(now).date()
    tz = ZoneInfo(cfg.scheduler_timezone)
    opening = datetime.combine(day, time(*DAILY_TRADING_AT), tzinfo=tz)
    retry = datetime.combine(day, time(*DAILY_TRADING_RETRY_AT), tzinfo=tz)
    deadline = cal.session_open_utc(cal.next_trading_day(day))
    return day, opening, retry, deadline


def dashboard(cfg):
    from app.core.execution.golive import sqlite_path
    main = sqlite_path(cfg.database_url, Path.cwd())
    active = bool(cfg.aum_pair_start_session)
    if not main:
        if active:
            raise ValueError("主库路径异常")
        return {"status": "disabled"}
    archive = main.with_name(ledger.FILENAME)
    if not archive.exists():
        if main.exists() and reg.has_trial(main):
            raise ValueError("已登记的资金账本缺失")
        if not active:
            return {"status": "disabled"}
        _, _, start = configuration(cfg)
        now = datetime.now(timezone.utc)
        day, _, retry, _ = due(cfg, now)
        missing = day > start or (day == start and now >= retry)
        return dict(status="gap" if missing else "pending", start=str(start))
    data = reg.summary(main, archive)
    if not active:
        return dict(status="paused", **data)
    _, _, start = configuration(cfg)
    now = datetime.now(timezone.utc)
    day, _, retry, _ = due(cfg, now)
    if (data["start"] != str(start) or data["strategy_id"] != cfg.aum_pair_strategy_id
            or data["parent_aum"] != cfg.paper_aum):
        raise ValueError("配对协议与配置有差异")
    missing = data["next"] < str(day) or (data["last"] < str(day) and now >= retry)
    return dict(status="gap" if missing else "current", **data)
