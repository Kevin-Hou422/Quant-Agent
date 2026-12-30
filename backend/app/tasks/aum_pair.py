"""资金规模观察作业。与券商作业分离，由调度器独立重试。"""
from datetime import datetime, timezone
import logging

from app.config import settings
from app.core.alerting.dispatcher import emit_safely
from app.core.alerting.events import AlertEvent
from tools.research import aum_runtime as runtime

logger = logging.getLogger(__name__)


def aum_pair_job():
    if not settings.aum_pair_start_session:
        return "disabled"
    now = datetime.now(timezone.utc)
    day = now.date()
    try:
        main, archive, start = runtime.configuration(settings)
        day, opening, retry, deadline = runtime.due(settings, now)
        if day < start or now < opening:
            return "pending"
        result = runtime.run(settings, main, archive, day, now, deadline)
        if result == "waiting_data" and now >= retry:
            raise runtime.Gap("重试时刻已到，等待对应的正式决策和行情")
        return result
    except Exception as exc:
        kind = "aum_pair_gap" if isinstance(exc, runtime.Gap) else "aum_pair_failed"
        logger.exception("[aum_pair] %s 配对观察异常", day)
        emit_safely(AlertEvent(kind=kind, severity="critical", title=f"资金规模对照 {day} 取证异常",
                               detail=f"{type(exc).__name__}: {exc}", dedup_key=f"{kind}:{day}"))
        return "failed"
