"""在独立副本上回放两种资金规模。入口只读取已审批的策略快照和 Test 起点之前的行情。"""
import argparse
from datetime import date
import hashlib
import json
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.config import settings
from app.core.data_engine import market_calendar as cal
from app.core.data_engine.dataset_registry import registry_spec
from app.core.data_engine.input_identity import identify
from app.core.data_engine.pit_store import PITStore
from app.core.portfolio_manager.strategy_contract import StrategyContract
from app.db.experiment import check_record
from app.db.strategy_store import StrategyConfigRecord
from app.db.trial_ledger import FrozenBoundary
from tools.research import aum_ledger, shadow_cohort
from tools.research.shadow_cohort import DATASET, FIELDS, checked_window


def approved(snapshot, strategy_id):
    """使用独立的已恢复快照，避免 Store 构造期间建表或补列。"""
    path = Path(snapshot).resolve(strict=True)
    if not path.is_file() or any(Path(str(path) + ext).exists() for ext in ("-wal", "-journal")):
        raise ValueError("请指定独立恢复的单文件策略快照")
    engine = create_engine("sqlite://", creator=lambda: sqlite3.connect(
        path.as_uri() + "?mode=ro&immutable=1", uri=True))
    try:
        with Session(engine) as session:
            rec = session.get(StrategyConfigRecord, strategy_id)
            if rec is None or rec.status not in {"approved", "integration", "paper_running"}:
                raise ValueError("需要已批准的首轮实验策略")
            check_record(session, rec)
            return StrategyContract.from_record(rec), session.get(FrozenBoundary, DATASET).test_start
    finally:
        engine.dispose()


def checked_panel(data, tickers, day, source):
    window, _ = checked_window(data, tickers, cal.session_close_utc(day))
    close = window["close"]
    sector = data["sector"].reindex_like(close)
    if not np.isfinite(sector.to_numpy(dtype=float)).all():
        raise ValueError("行业记录缺失")
    window["sector"] = sector
    identity = identify(window, price_source="moomoo")
    universe = source.spec["universe"]
    if (identity.universe_digest != universe["tickers_digest"] or identity.universe_n != universe["n"]
            or identity.last_day != day or identity.clock_version != source.spec["clock"]):
        raise ValueError("行情、时钟与批准范围存在差异")
    return window


def replay(*, snapshot, pit, folder, strategy_id, start, end, resume=None):
    source, boundary = approved(snapshot, strategy_id)
    first = start if resume is None else resume
    for d in (start, first, end):
        if date.fromisoformat(d).isoformat() != d or not cal.is_trading_day(d):
            raise ValueError("指定日期须为纽约交易日")
    if not start <= first <= end < boundary:
        raise ValueError("回放日期须连续且早于冻结 Test 起点")
    root = Path(pit).resolve(strict=True)
    out = Path(folder).resolve()
    if out.is_relative_to(root) or out.is_relative_to(Path(snapshot).resolve().parent):
        raise ValueError("账本目录须独立于快照及 PIT")
    store = PITStore(root)
    if store.read_meta(DATASET).get("price_source") != "moomoo":
        raise ValueError("首轮使用 moomoo PIT")
    names = sorted(registry_spec(DATASET).universe)
    warmup = str((pd.Timestamp(first) - pd.Timedelta(days=450)).date())
    data = store.load_pit(name=DATASET, start=warmup, end=end, fields=[*FIELDS, "sector"])
    if set(data) != {*FIELDS, "sector"}:
        raise ValueError("行情字段或行业缺失")
    code = hashlib.sha256()
    for file in (Path(__file__), Path(aum_ledger.__file__), Path(shadow_cohort.__file__)):
        code.update(file.read_bytes())
    version = dict(base=identify(data).code_version, tools=code.hexdigest(), test_start=boundary)
    for d in cal.trading_days(first, end):
        day = str(d.date())
        window = checked_panel(data, names, day, source)
        result = aum_ledger.advance(out, source, window, start=start, version=version,
                                    halt_on_drawdown=settings.risk_halt_on_drawdown,
                                    create=(resume is None and day == start))
    return dict(scope="replay", day=result["day"], start=start, next=result["next"],
                parent_spec=source.hash, books={
                    k: dict(value=b["state"]["value"], cash=b["state"]["cash"],
                            positions=len(b["state"]["shares"]), orders=len(b["plan"]["orders"]))
                    for k, b in result["books"].items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("snapshot", "pit", "folder", "start", "end"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--strategy-id", type=int, default=1)
    parser.add_argument("--resume", help="续跑从账本末日或下一交易日开始")
    print(json.dumps(replay(**vars(parser.parse_args())), ensure_ascii=False, indent=2))
