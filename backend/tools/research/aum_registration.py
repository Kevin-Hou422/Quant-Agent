"""资金配对试验登记、只读汇总及联合快照校验。主库只增加一项资金假设。"""
from contextlib import closing
from datetime import datetime
import hashlib
import json
import math
import sqlite3

from app.core.data_engine import market_calendar as cal
from app.db.trial_ledger import TrialLedger
from tools.research.aum_ledger import CAPITAL, FILENAME, _tail
from tools.research.shadow_cohort import digest

SOURCE = "aum_pair"
KIND = "aum-pair-forward-v1"


def read_db(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError("配对试验要求独立的本地文件")
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def has_trial(main):
    with closing(read_db(main)) as db:
        return bool(db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='trial_runs'").fetchone()
                    and db.execute("SELECT 1 FROM trial_runs WHERE source=?", (SOURCE,)).fetchone())


def trial(meta):
    # 与执行组同规模的账本沿用父规格，另一规模新增一项资金假设。
    return dict(source=SOURCE, n=1, run_id=digest([SOURCE, {k: v for k, v in meta.items() if k != "trial"}]))


def parent_aum(meta):
    matches = [book["aum"] for book in meta["books"].values() if book["fingerprint"] == meta["parent_spec"]]
    if len(matches) != 1:
        raise ValueError("配对账本须唯一对应父规格")
    return matches[0]


def verify_trial(main, meta):
    parent_aum(meta)
    expected = trial(meta)
    if (meta["kind"] != KIND or meta.get("trial") != expected
            or {k: v["aum"] for k, v in meta["books"].items()} != CAPITAL):
        raise ValueError("资金协议、登记键或初始资金有差异")
    with closing(read_db(main)) as db:
        runs = db.execute("SELECT run_id,n FROM trial_runs WHERE source=?", (SOURCE,)).fetchall()
        total = db.execute("SELECT total FROM trial_ledger WHERE id=1").fetchone()
        run = db.execute("SELECT 1 FROM forward_runs WHERE strategy_id=? AND spec_hash=?",
                         (meta["strategy_id"], meta["parent_spec"])).fetchone()
        if (runs != [(expected["run_id"], 1)] or not total or not run
                or total[0] < db.execute("SELECT SUM(n) FROM trial_runs").fetchone()[0]):
            raise ValueError("主库缺少对应的资金试验登记、试验次数或正式启动记录")
    return expected


def register(main, meta):
    if not has_trial(main):
        ledger = TrialLedger(db_url=f"sqlite:///{main.resolve().as_posix()}")
        try:
            ledger.add(**trial(meta))
        finally:
            ledger._engine.dispose()
    verify_trial(main, meta)


def verify_input(row, blob):
    vintage = row["vintage"]
    asof = datetime.fromisoformat(vintage["as_of"])
    frozen = datetime.fromisoformat(vintage["frozen_at"])
    decision = datetime.fromisoformat(vintage["decision_at"])
    if not (cal.session_close_utc(row["day"]) <= asof <= decision <= frozen < cal.session_open_utc(row["next"])
            and vintage["sha256"] == hashlib.sha256(blob).hexdigest()):
        raise ValueError("冻结行情摘要或时段异常")


def read_pair(main, archive):
    with closing(read_db(archive)) as db:
        db.execute("BEGIN")
        meta = json.loads(db.execute("SELECT body FROM protocol").fetchone()[0])
        verify_trial(main, meta)
        latest, tip = _tail(db, meta)
        if not latest:
            raise ValueError("资金配对首日记录缺失")
        rows = []
        day = meta["start"]
        for body, blob in db.execute("SELECT body,payload FROM ledger LEFT JOIN vintages USING(day) ORDER BY day"):
            row = json.loads(body)
            if (not blob or row["day"] != day or row["next"] != str(cal.next_trading_day(day).date())
                    or set(row["books"]) != set(CAPITAL)):
                raise ValueError("配对日期、行情或两组记录缺失")
            verify_input(row, blob)
            for key, book in row["books"].items():
                state, plan = book["state"], book["plan"]
                value = state["cash"] + math.fsum(q * plan["close"][t] for t, q in state["shares"].items())
                prev = rows[-1]["books"][key]["state"] if rows else dict(cash=CAPITAL[key], value=CAPITAL[key])
                paid = math.fsum(f["qty"] * (f["price"] or 0.) for f in state["fills"])
                if (plan["decision"] != day or plan["session"] != row["next"]
                        or not all(abs(x) < 1e-5 for x in (
                            value - state["value"], value - prev["value"] * (1 + state["net_ret"]),
                            state["cash"] - prev["cash"] + paid + state["fees"],
                            state["fees"] - math.fsum(f["cost"] for f in state["fills"])))):
                    raise ValueError("配对账本的现金、持股、收益或费用核对失败")
            day = row["next"]
            rows.append(row)
        if db.execute("SELECT COUNT(*) FROM vintages").fetchone()[0] != len(rows):
            raise ValueError("冻结行情与决策日数量有差异")
    return meta, rows, tip


def binding(main, archive):
    meta, rows, tip = read_pair(main, archive)
    return dict(main=main.name, **meta["trial"], parent_spec=meta["parent_spec"], first=meta["start"],
                last=rows[-1]["day"], decisions=len(rows), settled=len(rows)-1, tip=tip)


def summary(main, archive):
    meta, rows, tip = read_pair(main, archive)
    curve, benchmark = [], 1.
    output = {}
    for key, amount in CAPITAL.items():
        books = [r["books"][key] for r in rows]
        last = books[-1]
        states = [b["state"] for b in books[1:]]
        mean = lambda values: math.fsum(values) / len(states) if states else None
        flows = [math.fsum(abs(f["qty"]) * (f["price"] or 0.) for f in s["fills"]) for s in states]
        value = last["state"]["value"]
        output[key] = dict(initial=amount, value=value, cash=last["state"]["cash"],
                           net=value / amount - 1 if states else None,
                           invested=mean(1 - s["cash"] / s["value"] for s in states),
                           holdings=mean(len(s["shares"]) for s in states),
                           turnover=math.fsum(v / b["state"]["value"] for v, b in zip(flows, books)),
                           fees=math.fsum(s["fees"] for s in states),
                           orders=sum(len(b["plan"]["orders"]) for b in books[:-1]),
                           filled=sum(f["qty"] != 0 for s in states for f in s["fills"]),
                           pending=len(last["plan"]["orders"]),
                           drawdown=min((s["value"]/s["peak"] - 1 for s in states), default=None))
    for i, r in enumerate(rows):
        if i:
            prev = rows[i-1]["books"]["control"]["plan"]["close"]
            close = r["books"]["control"]["plan"]["close"]
            benchmark *= math.fsum(close[t]/v for t, v in prev.items()) / len(prev)
        curve.append(dict(day=r["day"], benchmark=benchmark-1,
                          **{k: r["books"][k]["state"]["value"]/a - 1 for k, a in CAPITAL.items()}))
    return dict(parent_aum=parent_aum(meta), strategy_id=meta["strategy_id"], start=meta["start"], last=rows[-1]["day"], next=rows[-1]["next"], days=len(rows)-1,
                as_of=rows[-1]["vintage"]["as_of"], spec_hash=meta["parent_spec"], trial=meta["trial"]["run_id"],
                code=meta["version"]["code"], tip=tip, books=output, curve=curve)
