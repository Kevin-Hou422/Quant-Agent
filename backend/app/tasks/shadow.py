"""影子实验调度。只读已摄取 PIT，独立于交易作业与账户执行。"""
from datetime import date, datetime, time, timezone
import logging
from pathlib import Path

from app.core.alerting.dispatcher import emit_safely
from app.core.alerting.events import AlertEvent
from app.core.data_engine import market_calendar as cal
from app.core.execution.golive import in_cloud_sync, sqlite_path
from tools.research import shadow_cohort as cohort
from tools.research.shadow_registration import ARCHIVE, verify_trial
from tools.research.shadow_report import read_archive, report

logger = logging.getLogger(__name__)


def configuration(cfg):
    start = date.fromisoformat(cfg.shadow_start_session)
    if start.isoformat() != cfg.shadow_start_session or not cal.is_trading_day(start):
        raise ValueError("SHADOW_START_SESSION 须为纽约交易日 YYYY-MM-DD")
    if (cfg.paper_dataset != cohort.DATASET or cfg.price_source != "moomoo"
            or not cfg.enable_paper_trading or not cfg.enable_backup):
        raise ValueError("影子实验要求 us_broad_large、moomoo、每日摄取及备份")
    main = sqlite_path(cfg.database_url, Path.cwd())
    scheduler = sqlite_path(cfg.scheduler_db_url, Path.cwd())
    if not main or not main.is_file() or not scheduler:
        raise ValueError("影子实验需要部署主库和 SQLite 调度库")
    archive = main.with_name(ARCHIVE)
    pit = Path(cfg.pit_store_dir).resolve()
    if (main.suffix != ".db" or scheduler.suffix != ".db" or main.name.lower() == scheduler.name.lower()
            or len({main, scheduler, archive.resolve()}) != 3 or in_cloud_sync(archive.resolve())
            or pit in archive.resolve().parents or archive.is_symlink()):
        raise ValueError("影子归档需要独立的本地数据库路径")
    return main, archive, start


def _alert(kind, session, detail):
    logger.error("[shadow] %s %s %s", session, kind, detail)
    emit_safely(AlertEvent(kind=kind, severity="critical", title=f"影子实验 {session} 取证异常",
                           detail=detail, dedup_key=f"{kind}:{session}"))


def _verify(main, archive, session, now, start):
    _, spec = read_archive(archive)
    if spec["first_decision"] != start.isoformat():
        raise ValueError("配置起点与归档起点有差异")
    verify_trial(main, spec)
    summary = report(archive, session, now)
    for field, kind in (("missing_decisions", "shadow_decision_gap"), ("due_without_label", "shadow_label_gap")):
        missing = summary[field]
        if missing:
            _alert(kind, session, f"{field} 共 {len(missing)} 日，最近日期 {missing[-5:]}")
    return summary, spec


# 成功后同日跳过重复轮询。重启、日切、PIT 修订或归档变动触发复核。
_verified = None


def shadow_experiment_job():
    from app.config import settings
    from app.tasks.scheduler import DAILY_TRADING_AT, DAILY_TRADING_RETRY_AT
    from zoneinfo import ZoneInfo

    global _verified
    if not settings.shadow_start_session:
        return "disabled"
    now = datetime.now(timezone.utc)
    session = str(now.date())
    try:
        main, archive, start = configuration(settings)
        current = cal.last_closed_session(now)
        session = str(current.date())
        tz = ZoneInfo(settings.scheduler_timezone)
        if current.date() < start or now < datetime.combine(current.date(), time(*DAILY_TRADING_AT), tzinfo=tz):
            return "pending"
        deadline = cal.session_open_utc(cal.next_trading_day(current))
        pit = Path(settings.pit_store_dir)
        meta = pit / cohort.DATASET / "meta.json"

        def token():
            files = sorted(meta.parent.glob("year=*/data.parquet"))
            return (archive, session, start, archive.stat().st_mtime_ns, meta.stat().st_mtime_ns,
                    [(p, p.stat().st_mtime_ns) for p in files])

        if _verified and archive.exists() and meta.exists() and _verified[0] == token():
            verify_trial(main, _verified[1])
            return "verified"
        if now >= deadline:
            if not archive.is_file():
                _alert("shadow_decision_gap", session, "已过下一交易日开盘，缺少归档")
                return "missed"
            summary, spec = _verify(main, archive, session, now, start)
            if session in summary["missing_decisions"]:
                return "missed"
        else:
            # 晚到的日线留给正常重试，超过重试时间后告警，开盘前继续尝试。
            latest = cohort.PITStore(pit).latest_timestamp(cohort.DATASET)
            if latest is None or latest < current:
                if now < datetime.combine(current.date(), time(*DAILY_TRADING_RETRY_AT), tzinfo=tz):
                    return "waiting_data"
                raise ValueError("PIT 仍未覆盖决策日")
            actual = cohort.run(pit, main.parent, main=main, start=start.isoformat())
            if actual != session:
                raise ValueError("执行期间交易日变化")
            summary, spec = _verify(main, archive, session, datetime.now(timezone.utc), start)
        _verified = (token(), spec)
        logger.info("[shadow] %s 决策 %d，共同样本 %d", session, summary["decisions"], summary["n"])
        return "completed"
    except Exception as exc:
        logger.exception("[shadow] %s 影子作业异常", session)
        _alert("shadow_failed", session, f"{type(exc).__name__}: {exc}")
        return "failed"
