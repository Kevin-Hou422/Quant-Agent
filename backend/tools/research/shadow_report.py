"""只读核验影子归档，按交易日历配对汇总全部信号。"""
import argparse
from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from app.core.data_engine.dataset_registry import registry_spec
from tools.research.shadow_cohort import ARMS, DATASET, VERSION, cal, dates, digest


def read_archive(path):
    rows = {}
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        for kind, day, body, sha in db.execute("SELECT kind,day,body,sha FROM records"):
            row = json.loads(body)
            if digest(row) != sha or (kind, day) in rows:
                raise ValueError("归档摘要或唯一键异常")
            rows[kind, day] = row
    spec = rows.get(("manifest", VERSION), {})
    if (spec.get("version") != VERSION or spec.get("arms") != list(ARMS)
            or spec.get("source") != "moomoo" or spec.get("clock") != "c2"
            or spec.get("tickers") != sorted(registry_spec(DATASET).universe)):
        raise ValueError("归档协议或股票池异常")
    return rows, spec


def instant(text):
    value = datetime.fromisoformat(text)
    if value.utcoffset() is None:
        raise ValueError("时间缺少时区")
    return value


def verify_prediction(spec, day, prediction):
    t = pd.Timestamp(day)
    d1, d2 = dates(t)
    if (prediction["decision"] != day or prediction["entry"] != str(d1.date())
            or prediction["exit"] != str(d2.date()) or prediction["code_version"] != spec["code_version"]
            or not 0.7 <= prediction["health"] <= 1
            or not cal.session_close_utc(t) <= instant(prediction["pit_asof"])
            <= instant(prediction["asof"]) < cal.session_open_utc(d1)):
        raise ValueError(f"{day} 信号归档条件异常")
    scores = pd.DataFrame(prediction["ranks"]).sort_index()
    if (set(scores) != set(ARMS) or list(scores.index) != spec["tickers"]
            or not np.isfinite(scores.values).all() or (scores.nunique() < 2).any()
            or not np.allclose(scores, scores.rank(pct=True), atol=1e-12, rtol=0)):
        raise ValueError(f"{day} 归档排序异常")
    return d2, scores


def verify_outcome(prediction, result, scores, exit_day):
    if (result["prediction_sha"] != digest(prediction) or set(result["arms"]) != set(ARMS)
            or not cal.session_close_utc(exit_day) <= instant(result["asof"])
            < cal.session_open_utc(cal.next_trading_day(exit_day))):
        raise ValueError("标签与决策的归属异常")
    label = result["label"]
    names = list(scores.index)
    prices = np.asarray(label["open"], dtype=float)
    if (digest(label) != result["label_input"] or label["tickers"] != names
            or label["entry"] != prediction["entry"] or label["exit"] != prediction["exit"]
            or prices.shape != (2, len(names)) or not np.isfinite(prices).all() or (prices <= 0).any()
            or sorted(result["returns"]) != names):
        raise ValueError("标签开盘价输入异常")
    changes = (prices[1] - prices[0]) / prices[0]
    if not np.allclose(changes, [result["returns"][s] for s in names], rtol=0, atol=1e-12):
        raise ValueError("标签收益复算差异")
    for arm in ARMS:
        values = scores[arm].to_numpy()
        top = values >= sorted(values, reverse=True)[(len(names) - 1) // 5]
        stat = result["arms"][arm]
        check = [float(spearmanr(values, prices[1] / prices[0] - 1).statistic), changes[top].mean() - changes.mean()]
        if stat["n"] != top.sum() or not np.allclose(
                check, [stat["rank_ic"], stat["top_minus_ew"]], rtol=0, atol=1e-12):
            raise ValueError(f"{prediction['decision']} {arm} 截面结果复算差异")
    return result["arms"]


def report(path, through, now):
    rows, spec = read_archive(path)
    start = spec["first_decision"]
    if (through < start or pd.Timestamp(through) > cal.last_closed_session(now)
            or not cal.is_trading_day(through) or not cal.is_trading_day(start)):
        raise ValueError("报告截止日应为起点至最近收盘日之间的交易日")
    days = [str(d.date()) for d in cal.trading_days(start, through)]
    missing, pending, gaps, paired = [], [], [], {}
    for day in days:
        pred = rows.get(("prediction", day))
        actual = rows.get(("outcome", day))
        gap = rows.get(("gap", day))
        if pred is None:
            if actual or gap or day == start:
                raise ValueError(f"{day} 决策记录缺失")
            missing.append(day)
            continue
        if ("missed_decision", day) in rows or (actual and gap):
            raise ValueError(f"{day} 记录冲突")
        exit_day, scores = verify_prediction(spec, day, pred)
        if instant(pred["asof"]) > now:
            raise ValueError("信号归档时间晚于核对时间")
        if pred["exit"] > through:
            pending.append(day)
        elif actual is None:
            if gap and (gap["prediction_sha"] != digest(pred) or gap["expected"] != pred["exit"]):
                raise ValueError("缺口与决策归属异常")
            gaps.append(day)
        else:
            if instant(actual["asof"]) > now:
                raise ValueError("标签归档时间晚于核对时间")
            paired[day] = verify_outcome(pred, actual, scores, exit_day)
    metrics = {}
    for arm in ARMS:
        daily = [stats[arm] for stats in paired.values()]
        metrics[arm] = {
            "mean_rank_ic": float(np.mean([v["rank_ic"] for v in daily])) if daily else None,
            "mean_top_minus_ew": float(np.mean([v["top_minus_ew"] for v in daily])) if daily else None,
            "mean_ic_minus_control": float(np.mean([
                stats[arm]["rank_ic"] - stats["control"]["rank_ic"] for stats in paired.values()
            ])) if daily else None,
        }
    return dict(manifest_sha=digest(spec), version=spec["code_version"], start=start, through=through,
                expected=len(days), decisions=len(days)-len(missing), missing_decisions=missing,
                immature=pending, due_without_label=gaps, paired_days=list(paired), n=len(paired), metrics=metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--through", required=True, type=lambda s: datetime.strptime(s, "%Y-%m-%d").date().isoformat())
    args = parser.parse_args()
    summary = report(args.archive, args.through, datetime.now(timezone.utc))
    print(json.dumps(summary, indent=2, allow_nan=False))
    if summary["missing_decisions"] or summary["due_without_label"]:
        raise SystemExit(2)
