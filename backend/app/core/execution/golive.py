"""
golive.py — 前向交易上线预检（Phase 12 收尾）

回答一个问题：**此刻把系统交给调度器，明天收盘后它能不能真的在 moomoo 纸交易账户上
下单、成交、对账？** 每一项都是一个独立检查，失败的给出原因与修法；任何一项阻塞性
检查不过 → `ready=False`，`python -m app.tasks.forward run-now` 拒绝执行。

另有一条**启动保险**（`assert_live_storage_safe`）：前向交易开启时，活库 / 调度库 /
PIT 目录若**解析后**落在云同步目录里就拒绝启动。只看配置字符串是不够的 —— 默认值
`sqlite:///./alphas.db` 本身不含 "onedrive"，但从仓库目录启动时它解析到的正是 OneDrive。
"""

from __future__ import annotations

import logging
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, List, Optional

logger = logging.getLogger(__name__)

#: 云同步客户端的目录特征（小写比较）。WAL 模式的 SQLite 三件套被分别异步上传会撕裂。
CLOUD_SYNC_MARKERS = ("onedrive", "dropbox", "google drive", "googledrive", "icloud")

_SQLITE_PREFIX = "sqlite:///"


# ---------------------------------------------------------------------------
# 存储位置
# ---------------------------------------------------------------------------

def sqlite_path(url: str, cwd: Path) -> Optional[Path]:
    """SQLite URL 解析成绝对路径；非 SQLite / 内存库返回 None。相对路径按 cwd 解析（与 SQLAlchemy 一致）。"""
    if not str(url).startswith(_SQLITE_PREFIX):
        return None
    raw = str(url)[len(_SQLITE_PREFIX):]
    if raw in ("", ":memory:"):
        return None
    return _absolute(raw, cwd)


def _absolute(raw: str, cwd: Path) -> Path:
    p = Path(raw)
    return (p if p.is_absolute() else Path(cwd) / p).resolve()


def in_cloud_sync(path: Path) -> bool:
    low = str(path).replace("\\", "/").lower()
    return any(m in low for m in CLOUD_SYNC_MARKERS)


def live_storage_problems(settings, cwd: Optional[Path] = None) -> List[str]:
    """返回落在云同步目录里的活数据位置（空列表 = 安全）。"""
    cwd = Path(cwd or os.getcwd())
    out: List[str] = []
    for attr in ("database_url", "scheduler_db_url"):
        p = sqlite_path(str(getattr(settings, attr)), cwd)
        if p is not None and in_cloud_sync(p):
            out.append(f"{attr} → {p}")
    pit = _absolute(str(settings.pit_store_dir), cwd)
    if in_cloud_sync(pit):
        out.append(f"pit_store_dir → {pit}")
    return out


def forward_trading_enabled(settings) -> bool:
    """会产生不可再生的前向数据（真实下单 / 前向 PIT / 每日账本）的配置。"""
    return str(settings.execution_mode) != "off" or bool(settings.enable_paper_trading)


def assert_live_storage_safe(settings, cwd: Optional[Path] = None) -> None:
    """前向交易开启且活数据落在云同步目录 → 拒绝启动。研究/开发模式不拦。"""
    if not forward_trading_enabled(settings):
        return
    problems = live_storage_problems(settings, cwd)
    if problems:
        raise RuntimeError(
            "拒绝启动前向交易：以下活数据位于云同步目录（同步进程会撕裂 SQLite WAL 三件套，"
            "前向数据丢了买不回来）：" + "；".join(problems) +
            "。请在 .env 里把 DATABASE_URL / SCHEDULER_DB_URL / PIT_STORE_DIR 设为本地非同步盘的"
            "绝对路径（见 backend/.env.forward.example）。")


# ---------------------------------------------------------------------------
# 预检
# ---------------------------------------------------------------------------

#: 检查分两层（审计 F13：以前一个 ready 同时冒充"连得上"与"明天会交易"）：
#:   connect —— OpenD / 模拟账户 / 资金 / 熔断 / 对账：券商这一侧能不能用
#:   trade   —— 配置 / 调度 / 存储 / 日历 / 数据集 / 策略 / 数据源：明天收盘后会不会真的下单
LAYER_CONNECT, LAYER_TRADE = "connect", "trade"


@dataclass
class Check:
    name:     str
    ok:       bool
    detail:   str
    blocking: bool
    layer:    str


@dataclass
class PreflightReport:
    checked_at: str
    checks:     List[Check] = field(default_factory=list)
    gateway:    Optional[dict] = None
    account:    Optional[dict] = None
    reconcile:  Optional[dict] = None

    @property
    def connected(self) -> bool:
        """券商这一侧可用（不代表会交易）。"""
        return all(c.ok for c in self.checks if c.blocking and c.layer == LAYER_CONNECT)

    @property
    def ready(self) -> bool:
        """两层都过 = 可以交给调度器。"""
        return all(c.ok for c in self.checks if c.blocking)

    def add(self, name: str, ok: bool, detail: str, blocking: bool = True,
            layer: str = LAYER_TRADE) -> bool:
        self.checks.append(Check(name, bool(ok), detail, blocking, layer))
        return bool(ok)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["ready"] = self.ready
        d["connected"] = self.connected
        return d


def _registered_jobs() -> List[str]:
    """按当前配置**实际构建**一次调度器（内存 jobstore，不启动），返回注册了哪些任务。"""
    from app.tasks.scheduler import create_scheduler
    return sorted(j.id for j in create_scheduler(db_url="sqlite://").get_jobs())


def _probe_data(settings, target) -> tuple:
    """
    向真实数据源取交易宇宙前 2 只、截至最近已收盘交易日的日线，确认**目标日那根 bar 拿得到**。
    这一项是 F01 那类问题（数据源区间语义 / 更新延迟）唯一能在上线前被看见的地方。
    """
    import dataclasses
    import pandas as pd
    from app.core.data_engine.dataset_registry import _fetch_raw, registry_spec
    spec = registry_spec(str(settings.paper_dataset))
    sub = dataclasses.replace(spec, universe=list(spec.universe[:2]))
    start = (pd.Timestamp(target) - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
    raw = _fetch_raw(sub, start, pd.Timestamp(target).strftime("%Y-%m-%d"))
    close = raw.get("close")
    if close is None or close.dropna(how="all").empty:
        return False, f"数据源对 {sub.universe} 返回空数据"
    last = pd.Timestamp(close.dropna(how="all").index.max()).normalize()
    if last < pd.Timestamp(target).normalize():
        return False, (f"数据源最新 bar {last.date()} 早于最近已收盘交易日 {pd.Timestamp(target).date()}"
                       f"（收盘后数据未更新，或区间语义不对）")
    return True, f"数据源已有 {pd.Timestamp(target).date()} 的 bar（抽查 {sub.universe}）"


def _active_strategy_problem(settings) -> tuple:
    """(ok, detail)：有一份 active 策略配置，且其成分都处于 PAPER/ACTIVE/DECAYING。"""
    import json
    from app.db.alpha_lifecycle import AlphaStatus, coerce_status
    from app.db.alpha_store import AlphaStore
    from app.db.strategy_store import StrategyStore
    active = StrategyStore(db_url=settings.database_url).latest_running()
    if active is None:
        return False, ("没有 active 策略配置 —— 券商执行只对账、不下单（基准库与未批准组合"
                       "只进模拟账本）。先提出并批准+激活一份策略配置")
    if getattr(settings, "aum_pair_start_session", "") and active.id != settings.aum_pair_strategy_id:
        return False, f"资金对照父策略 #{settings.aum_pair_strategy_id} 与运行策略 #{active.id} 有差异"
    factors = [str(f) for f in json.loads(active.factors or "[]")]
    store = AlphaStore(db_url=settings.database_url)
    bad = []
    for f in factors:
        rec = store.get_by_id(int(f)) if f.isdigit() else None
        try:
            st = coerce_status(rec.status) if rec is not None else None
        except ValueError:
            logger.warning("[golive] 因子 %s 状态 %r 无法解析 → 按不可交易处理", f, rec.status)
            st = None
        from app.db.experiment import experimental
        # latest_running 已核对该策略的实验准入谱系和唯一候选。
        if experimental(active) and st == AlphaStatus.CANDIDATE:
            continue
        if st not in (AlphaStatus.PAPER, AlphaStatus.ACTIVE, AlphaStatus.DECAYING):
            bad.append(f)
    if not factors or bad:
        return False, f"active 策略 #{active.id} 的成分 {factors} 中 {bad} 不在可交易状态"
    # 外部审查 2026-10-18 F07：每日循环只按批准时的可执行规格交易；规格缺失或运行时参数变了 → 不调仓
    from app.core.portfolio_manager.executable_spec import approved_spec, verify_against_runtime
    spec = approved_spec(active)
    if spec is None:
        return False, (f"active 策略 #{active.id} 没有可执行规格（2026-10-18 之前批准的配置）—— "
                       "每日循环不会按它调仓。请重新提案并审批")
    dsl = {f: (store.get_by_id(int(f)).dsl if f.isdigit() and store.get_by_id(int(f)) else None)
           for f in factors}
    diff = verify_against_runtime(spec, dsl, float(settings.paper_aum), settings=settings)
    if diff:
        return False, (f"active 策略 #{active.id} 批准后交易参数变了：{'; '.join(diff)} —— "
                       "每日循环不会按它调仓。改回去，或重新提案并审批")
    return True, (f"active 策略 #{active.id}（{len(factors)} 个成分，method={spec['method']}，"
                  f"规格 {json.loads(active.verdict or '{}').get('spec_hash', '')[:12]}）")


def _target_vol_problem(settings) -> tuple:
    """
    (ok, detail)：2026-10-22 用户决定 N05-c —— 首轮关闭目标波动。
    运行时 `RISK_TARGET_VOL_ANN` 必须为 0；运行中的策略规格里也不能还开着（那份要重新提案 —— 改 .env 不会
    悄悄改变已批准的策略：规格对不上，每日循环本来就不按它调仓）。
    """
    on = float(getattr(settings, "risk_target_vol_ann", 0.0) or 0.0)
    if on > 0:
        return False, (f"RISK_TARGET_VOL_ANN={on}：N05-c 决定首轮关闭目标波动 —— 在活 .env 里设为 0，"
                       "之后按新配置重新提案（新规格里 target_vol_ann = None）")
    from app.core.portfolio_manager.executable_spec import approved_spec
    from app.db.strategy_store import StrategyStore
    rec = StrategyStore(db_url=settings.database_url).latest_running()
    spec = approved_spec(rec) if rec is not None else None
    tv = ((spec or {}).get("risk_limits") or {}).get("target_vol_ann")
    if tv:
        return False, (f"运行中的策略 #{rec.id} 的规格里目标波动仍是 {tv}（批准于关闭之前）—— "
                       "每日循环不会按它调仓；请按新配置重新提案并审批")
    return True, "RISK_TARGET_VOL_ANN=0（N05-c：首轮关闭目标波动）" + (
        f"；运行中的策略 #{rec.id} 的规格同样关闭" if rec is not None else "")


#: 现役策略用到基本面字段时，宇宙里至少这么大比例的票要有**没过期**的本地事实
MIN_FUNDAMENTALS_READY = 0.5


def _strategy_fundamental_fields(settings) -> List[str]:
    """现役策略各成分的表达式引用到的基本面字段（没有 active 策略 → 空）。"""
    import json
    from app.core.alpha_engine.fields import fundamental_fields_used
    from app.db.alpha_store import AlphaStore
    from app.db.strategy_store import StrategyStore
    active = StrategyStore(db_url=settings.database_url).latest_running()
    if active is None:
        return []
    store, used = AlphaStore(db_url=settings.database_url), set()
    for f in [str(x) for x in json.loads(active.factors or "[]")]:
        rec = store.get_by_id(int(f)) if f.isdigit() else None
        if rec is not None and rec.dsl:
            used |= {x["name"] for x in fundamental_fields_used(rec.dsl)}
    return sorted(used)


def _fundamentals_problem(settings, needed: Optional[List[str]] = None, today=None) -> tuple:
    """
    (ok, detail, blocking)。只读配置与本地事实，**不向 SEC 发请求**。

    现役策略用到基本面字段时这一项是阻断的：开关没开 → 每日管线里这些因子会因"字段不存在"
    报错、当天不调仓；没配身份 → 事实不再更新，200 天后整列置空；本地事实覆盖不够 → 截面排名
    没有意义（`fund_rank` 会整行不出信号）。策略用不到基本面时只做提示，不阻断。
    """
    from app.core.data_engine.dataset_registry import registry_spec
    from app.core.data_engine.fundamentals.service import fundamentals_dir, store_status
    from app.core.data_engine.fundamentals.store import FundamentalsStore
    needed = _strategy_fundamental_fields(settings) if needed is None else list(needed)
    enabled = bool(getattr(settings, "enable_fundamentals", False))
    identity = "@" in str(getattr(settings, "edgar_user_agent", "") or "")
    if not needed:
        if not enabled:
            return True, "未开启（现役策略只用价格字段）", False
        return identity, ("已开启；现役策略用不到基本面字段" if identity else
                          "已开启但没配 EDGAR_USER_AGENT —— 只能用本地已有的事实，不会更新"), False
    if not enabled:
        return False, (f"现役策略用到基本面字段 {needed}，但 ENABLE_FUNDAMENTALS 关着 —— 每日管线里"
                       "这些因子会因字段不存在而报错，当天不调仓"), True
    if not identity:
        return False, (f"现役策略用到基本面字段 {needed}，但没配 EDGAR_USER_AGENT —— 事实不会更新，"
                       "过期后这些字段整列为空"), True
    universe = registry_spec(settings.paper_dataset).universe
    st = store_status(FundamentalsStore(fundamentals_dir(settings)), universe, today=today)
    fresh = st["n_with_facts"] - st["n_stale"]
    share = fresh / max(len(universe), 1)
    detail = (f"现役策略用到 {needed}；本地有未过期事实的标的 {fresh}/{len(universe)}"
              + (f"，{st['n_stale']} 只已过期" if st["n_stale"] else ""))
    if share < MIN_FUNDAMENTALS_READY:
        return False, detail + f" —— 不足 {MIN_FUNDAMENTALS_READY:.0%}，先加载一次数据集把事实同步下来", True
    return True, detail, True


def run_preflight(
    settings=None,
    *,
    gateway_factory: Optional[Callable] = None,
    probe: Optional[Callable[[str, int], bool]] = None,
    store=None,
    position_store=None,
    now: Optional[datetime] = None,
    cwd: Optional[Path] = None,
    data_probe: Optional[Callable] = None,
    jobs: Optional[Callable[[], List[str]]] = None,
    strategy_check: Optional[Callable] = None,
    fundamentals_check: Optional[Callable] = None,
    host_power: Optional[Callable[[], tuple]] = None,
) -> PreflightReport:
    """
    逐项检查，两层（见 LAYER_*）。连券商的检查会**真的对账一次**（与 `/execution/reconcile`
    同一条路径：补记成交、首次运行时建立可信基准快照），不会下单。数据源检查会真的取数。
    OpenD 不在时券商侧检查记为失败并跳过，其余检查照常做完 —— 一次看全所有问题。
    """
    from app.core.execution.broker_gateway import make_gateway_from_settings, opend_reachable
    if settings is None:
        from app.config import settings as _s
        settings = _s
    now = now or datetime.now(timezone.utc)
    probe = probe or opend_reachable
    rep = PreflightReport(checked_at=now.isoformat(timespec="seconds"))

    # ---- 交易层：配置 / 调度 / 存储 / 日历 / 数据集 / 策略 ----
    mode = str(settings.execution_mode)
    rep.add("execution_mode", mode == "moomoo_paper",
            f"EXECUTION_MODE={mode}" + ("" if mode == "moomoo_paper"
                                        else "（需设为 moomoo_paper 才会下单）"))
    sched_ok = bool(settings.enable_scheduler) and bool(settings.enable_paper_trading)
    rep.add("scheduler", sched_ok,
            f"ENABLE_SCHEDULER={bool(settings.enable_scheduler)} "
            f"ENABLE_PAPER_TRADING={bool(settings.enable_paper_trading)}"
            + ("" if sched_ok else "（两者都为 true，每日管线才会自动跑）"))
    try:
        ids = (jobs or _registered_jobs)()
        need = {"daily_trading", "daily_trading_retry"}
        if getattr(settings, "shadow_start_session", ""):
            need.update(("shadow_experiment", "daily_backup"))
        if getattr(settings, "aum_pair_start_session", ""):
            from tools.research.aum_runtime import configuration
            configuration(settings)
            need.update(("aum_pair", "daily_backup"))
        rep.add("scheduler_jobs", need <= set(ids),
                f"按当前配置构建的调度器任务：{ids}" + ("" if need <= set(ids)
                                                   else f"（缺 {sorted(need - set(ids))}）"))
    except Exception as exc:
        logger.warning("[golive] 构建调度器失败: %s", exc)
        rep.add("scheduler_jobs", False, f"按当前配置构建调度器失败：{exc}")
    problems = live_storage_problems(settings, cwd)
    rep.add("storage", not problems,
            "活库 / 调度库 / PIT 均不在云同步目录" if not problems else "；".join(problems))
    unwritable = storage_not_writable(settings, cwd)
    rep.add("storage_writable", not unwritable,
            "活库目录 / PIT 目录可写" if not unwritable else "；".join(unwritable))

    target = None
    try:
        from app.core.data_engine.market_calendar import last_closed_session
        target = last_closed_session(now)
        rep.add("calendar", True, f"最近一个已收盘交易日 {target.date()}")
    except Exception as exc:
        logger.warning("[golive] 交易日历不可用: %s", exc)
        rep.add("calendar", False, f"交易日历不可用（调度器会 fail-closed 不交易）：{exc}")

    try:
        from app.core.data_engine.dataset_registry import registry_spec
        spec = registry_spec(str(settings.paper_dataset))
        rep.add("dataset", spec.region == "US",
                f"PAPER_DATASET={spec.name}（{spec.region}，{len(spec.universe)} 只）"
                + ("" if spec.region == "US" else " —— 执行层只交易美股"))
    except Exception as exc:
        logger.warning("[golive] 数据集无效: %s", exc)
        rep.add("dataset", False, f"PAPER_DATASET={settings.paper_dataset} 无效：{exc}")
    src = str(getattr(settings, "price_source", "yahoo"))
    rep.add("price_source", src == "moomoo",
            f"PRICE_SOURCE={src}" + ("（研究与执行同源，TR.2）" if src == "moomoo" else
                                     " —— 研究用 yahoo、执行用 moomoo，不同源（TR.2 的决策是 moomoo）"),
            blocking=False)
    try:
        ok, detail = (strategy_check or _active_strategy_problem)(settings)
    except Exception as exc:
        logger.warning("[golive] 读取策略配置失败: %s", exc)
        ok, detail = False, f"读取策略配置失败：{exc}"
    rep.add("strategy", ok, detail)
    try:
        ok, detail = _target_vol_problem(settings)
    except Exception as exc:
        logger.warning("[golive] 目标波动检查失败: %s", exc)
        ok, detail = False, f"目标波动检查失败：{exc}"
    rep.add("target_vol_off", ok, detail)
    try:
        from app.core.alerting.dispatcher import AlertDispatcher, default_event_file
        ok, detail = AlertDispatcher(event_file=default_event_file(settings), now=lambda: now).unattended_readiness()
    except Exception as exc:
        logger.warning("[golive] 告警通道检查失败: %s", exc)
        ok, detail = False, f"告警通道检查失败：{exc}"
    rep.add("alert_channel", ok, detail)
    try:
        from app.tasks.backup import backup_health
        ok, detail, blocking = backup_health(getattr(settings, "backup_dir", None), now)
    except Exception as exc:
        logger.warning("[golive] 备份检查失败: %s", exc)
        ok, detail, blocking = False, f"备份检查失败：{exc}", True
    rep.add("backup", ok, detail, blocking=blocking)
    wd_on = bool(getattr(settings, "intraday_watchdog_enabled", False))
    wd_s = int(getattr(settings, "intraday_watchdog_interval_s", 60) or 0)
    wd_ok = wd_on and 10 <= wd_s <= 300
    rep.add("intraday_watchdog", wd_ok,
            f"盘中巡检已开启，每 {wd_s} 秒一拍" if wd_ok else
            (f"盘中巡检间隔 {wd_s} 秒不在 10–300 秒内" if wd_on else
             "盘中巡检没有开启（INTRADAY_WATCHDOG_ENABLED）—— 熔断只在收盘后检查，不能无人值守"))
    ok, detail = host_power_check(*(host_power() if host_power else _read_host_power()))
    rep.add("host_power", ok, detail)
    try:
        if fundamentals_check is not None:
            ok, detail, blocking = fundamentals_check(settings)
        else:
            ok, detail, blocking = _fundamentals_problem(settings, today=now)
    except Exception as exc:
        logger.warning("[golive] 基本面检查失败: %s", exc)
        ok, detail, blocking = False, f"基本面检查失败：{exc}", True
    rep.add("fundamentals", ok, detail, blocking=blocking)

    # ---- 券商层：OpenD / 账户 / 资金 / 熔断 / 对账 ----
    host, port = str(settings.moomoo_host), int(settings.moomoo_port)
    reachable = bool(probe(host, port))
    rep.add("opend", reachable, f"OpenD {host}:{port} 在监听" if reachable else
            f"OpenD {host}:{port} 未在监听 —— 启动 moomoo OpenD 并登录", layer=LAYER_CONNECT)
    if reachable:
        try:
            gw = (gateway_factory or make_gateway_from_settings)()
        except Exception as exc:
            logger.warning("[golive] 连不上纸交易账户: %s", exc)
            rep.add("broker_account", False, f"连不上纸交易账户：{exc}", layer=LAYER_CONNECT)
            gw = None
        if gw is not None:
            try:
                rep.gateway = gw.describe()
                rep.add("broker_account", True, f"模拟账户 acc_id={rep.gateway.get('acc_id')}",
                        layer=LAYER_CONNECT)
                from app.db.execution_store import ExecutionStore
                store = store or ExecutionStore(db_url=str(settings.database_url))
                _check_funds(rep, gw, settings, store)
                _check_kill_switch_and_reconcile(rep, gw, settings, store, position_store)
            finally:
                gw.close()

    # ---- 数据源：真的取一次（moomoo 行情需要 OpenD）----
    if target is None:
        rep.add("data_source", False, "交易日历不可用，无法确定目标日")
    elif src == "moomoo" and not reachable:
        rep.add("data_source", False, "PRICE_SOURCE=moomoo 但 OpenD 不在 —— 拿不到行情")
    else:
        try:
            ok, detail = (data_probe or _probe_data)(settings, target)
        except Exception as exc:
            logger.warning("[golive] 数据源探测失败: %s", exc)
            ok, detail = False, f"数据源取数失败：{exc}"
        rep.add("data_source", ok, detail)
    return rep


def _read_host_power() -> tuple:
    from app.core.host_power import power_settings, power_status
    return power_status(), power_settings()


def host_power_check(status: dict, power: dict) -> tuple:
    """
    这台机器在交易时段会不会睡着（2026-11-14）：机器睡着时调度器、盘中巡检、日亏熔断都不运行。
    没接电源 / 接电源时空闲会睡 / 接电源时合盖会睡 → 不通过（宁可不跑，不跑错）。
    不是 Windows → 不检查；读不到某一项 → 不通过并写明（证明不了不会睡）。
    """
    import os
    from app.core.host_power import power_problems
    if os.name != "nt":
        return True, "不是 Windows，不检查电源设置"
    unknown = [k for k, v in (("是否接电源", status.get("ac")), ("合盖动作", power.get("lid_action")),
                              ("空闲睡眠", power.get("standby_idle_s")),
                              ("空闲休眠", power.get("hibernate_idle_s"))) if v is None]
    problems = power_problems(status, power) + [f"读不到{k}" for k in unknown]
    if problems:
        return False, ("这台机器会在交易时段睡着：" + "；".join(problems)
                       + "（设置 → 系统 → 电源；合盖：powercfg /setacvalueindex SCHEME_CURRENT SUB_BUTTONS LIDACTION 0"
                       " 然后 powercfg /setactive SCHEME_CURRENT）")
    return True, f"接着电源（电量 {status.get('battery_pct')}%），空闲不睡眠，合盖不采取任何操作"


def storage_not_writable(settings, cwd: Optional[Path] = None) -> List[str]:
    """活库所在目录与 PIT 目录能否创建并写入（启动后才发现写不了，当天的前向数据就丢了）。"""
    import tempfile
    cwd = Path(cwd or os.getcwd())
    dirs = []
    p = sqlite_path(str(settings.database_url), cwd)
    if p is not None:
        dirs.append(("database_url", p.parent))
    dirs.append(("pit_store_dir", _absolute(str(settings.pit_store_dir), cwd)))
    out = []
    for name, d in dirs:
        try:
            d.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=d, prefix=".preflight_", delete=True):
                pass
        except OSError as exc:
            logger.warning("[golive] %s 目录不可写 %s: %s", name, d, exc)
            out.append(f"{name} 目录 {d} 不可写：{exc}")
    return out


def _check_funds(rep: PreflightReport, gw, settings, store) -> None:
    try:
        acct = gw.account()
    except Exception as exc:
        logger.warning("[golive] 读不到账户资金: %s", exc)
        rep.add("account_funds", False, f"读不到账户资金：{exc}", layer=LAYER_CONNECT)
        return
    rep.account = asdict(acct)
    aum = float(settings.paper_aum)
    if not acct.total_assets > 0:
        rep.add("account_funds", False, f"账户总资产 {acct.total_assets} ≤ 0", layer=LAYER_CONNECT)
        return
    # 资金切片：只动用 PAPER_AUM，账户里多出来的闲置。能不能划得出这笔钱，看的是**建立基准时**
    # 的账户资产（之后的盈亏不改变"当初划了多少"）；还没有基准时，这次对账就会用当前资产建立。
    raw = store.get_state("baseline_total_assets")
    base = float(raw) if raw is not None else float(acct.total_assets)
    ok = base >= aum
    rep.add("account_funds", ok,
            f"账户总资产 ${acct.total_assets:,.2f}，划给本系统 PAPER_AUM ${aum:,.2f}"
            f"（基准资产 ${base:,.2f}，其余闲置）" + ("" if ok else
            f" —— PAPER_AUM 超过了账户实有资金，把它调到不超过 {base:.0f}"), layer=LAYER_CONNECT)


def _check_kill_switch_and_reconcile(rep: PreflightReport, gw, settings, store,
                                     position_store) -> None:
    from app.core.execution.order_manager import OrderManager
    from app.core.execution.pretrade_gate import PreTradeLimits
    ks = store.kill_switch()
    rep.add("kill_switch", not ks.get("engaged"),
            "未开启" if not ks.get("engaged") else
            f"已开启（{ks.get('actor')}：{ks.get('reason')}）—— 解除前只会继续全平", layer=LAYER_CONNECT)
    try:
        rec = OrderManager(
            gw, store, position_store,
            limits=PreTradeLimits.from_settings(settings),
            paper_aum=float(settings.paper_aum),
            limit_band_bps=float(settings.exec_limit_band_bps),
            flatten_band_bps=float(settings.exec_flatten_band_bps),
        ).reconcile()
    except Exception as exc:
        logger.warning("[golive] 对账失败: %s", exc)
        rep.add("reconcile", False, f"对账失败：{exc}", layer=LAYER_CONNECT)
        return
    rep.reconcile = rec.to_dict()
    rep.add("reconcile", not rec.blocking,
            f"对账状态 {rec.status}" + ("" if not rec.blocking else
                                       " —— 在「执行监控」面板核对后接受，或排查差异"), layer=LAYER_CONNECT)
