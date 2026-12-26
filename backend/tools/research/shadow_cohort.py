"""C2 影子研究。独立于执行库和策略审批。输入为通过健康检查的 moomoo PIT。"""
import argparse
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

from app.core.data_engine import market_calendar as cal
from app.core.data_engine.input_identity import clock_version, identify
from app.core.data_engine.pit_store import PITStore

DATASET = "us_broad_large"
WINDOW = 253
ARMS = ("momentum_252", "low_volume_20", "momentum_skip_21", "high_252", "reversal_5",
        "low_beta_126", "residual_momentum", "low_residual_vol", "quiet_momentum", "control")
CONTROL_SEED = "quant-agent-shadow-v1"
VERSION = "shadow-v1"
FIELDS = ("close", "volume", "open", "high", "low")


def digest(v):
    return hashlib.sha256(json.dumps(v, sort_keys=True, allow_nan=False,
                                     separators=(",", ":")).encode()).hexdigest()


def validated(data, index, tickers, fields):
    names = sorted(tickers)
    if len(names) < 10 or len(set(names)) != len(names):
        raise ValueError("股票池至少 10 个独立标的")
    panel = {}
    for field in fields:
        frame = data[field]
        if not frame.index.is_unique or not frame.index.is_monotonic_increasing or sorted(frame) != names:
            raise ValueError("交易日或股票池异常")
        values = frame.reindex(index=index, columns=names).astype(float)
        if not np.isfinite(values.to_numpy()).all() or (values <= 0).any().any():
            raise ValueError("缺价、停牌或无效值，整组标记待核")
        panel[field] = values
    return panel


def scores(panel):
    c, v = panel["close"], panel["volume"]
    if len(c) != WINDOW:
        raise ValueError("需要 253 个完整交易日")
    r = c.pct_change(fill_method=None).iloc[1:]
    m = r.mean(axis=1)
    x = m.tail(126)
    if x.var() < 1e-14:
        raise ValueError("市场方差不足")
    tail = r.tail(126)
    beta = tail.sub(tail.mean()).mul(x-x.mean(), axis=0).sum() / ((x-x.mean())**2).sum()
    residual = tail - pd.DataFrame(np.outer(x, beta), index=tail.index, columns=c.columns)
    mom = np.log(c.iloc[-1]) - np.log(c.iloc[0])
    low_volume = -v.tail(20).mean()
    relative_volume = v.tail(20).mean() / v.tail(126).mean()
    random_order = pd.Series({s: int(digest([CONTROL_SEED, str(c.index[-1].date()), s])[:12], 16)
                              for s in c.columns})
    factors = pd.DataFrame(dict(
        momentum_252=mom, low_volume_20=low_volume,
        momentum_skip_21=c.iloc[-22] / c.iloc[0] - 1,
        high_252=c.iloc[-1] / c.tail(252).max(),
        reversal_5=1 - c.iloc[-1] / c.iloc[-6],
        low_beta_126=-beta, residual_momentum=residual.iloc[:-21].sum(),
        low_residual_vol=-residual.std(),
        quiet_momentum=mom.rank(pct=True) - relative_volume.rank(pct=True),
        control=random_order,
    ))
    if tuple(factors) != ARMS or not np.isfinite(factors.to_numpy()).all() or (factors.nunique() < 2).any():
        raise ValueError("存在无效或恒定的观察组")
    return factors.rank(pct=True, method="average")


def dates(t):
    d1 = cal.next_trading_day(t)
    return d1, cal.next_trading_day(d1)


def freeze(data, tickers, now):
    t = cal.last_closed_session(now)
    d1, d2 = dates(t)
    deadline = cal.session_open_utc(d1)
    if clock_version() != "c2" or not deadline or not (cal.session_close_utc(t) <= now < deadline):
        raise ValueError("超出 C2 信号归档时段")
    idx = cal.trading_days(t - pd.Timedelta(days=450), t)[-WINDOW:]
    p = validated(data, idx, tickers, ("close", "volume"))
    return dict(decision=str(t.date()), entry=str(d1.date()), exit=str(d2.date()),
                asof=now.isoformat(), input=identify(p, price_source="moomoo").data_digest,
                ranks=scores(p).to_dict())


def settle(data, prediction, now):
    t = pd.Timestamp(prediction["decision"])
    d1, d2 = dates(t)
    if (str(d1.date()), str(d2.date())) != (prediction["entry"], prediction["exit"]):
        raise ValueError("交易日历已修订")
    if not cal.session_close_utc(t) <= datetime.fromisoformat(prediction["asof"]) < cal.session_open_utc(d1):
        raise ValueError("归档时间异常")
    if not cal.session_close_utc(d2) <= now < cal.session_open_utc(cal.next_trading_day(d2)):
        raise ValueError("超出日线标签归档时段")
    ranks = pd.DataFrame(prediction["ranks"]).sort_index()
    if set(ranks) != set(ARMS) or not np.isfinite(ranks.to_numpy()).all():
        raise ValueError("影子信号缺失")
    p = validated(data, pd.DatetimeIndex([d1, d2]), ranks.index, ["open"])
    ret = p["open"].iloc[1] / p["open"].iloc[0] - 1
    if not np.isfinite(ret).all() or ret.nunique() < 2:
        raise ValueError("收益截面异常")
    out = {}
    for arm in ARMS:
        values = ranks[arm]
        # 前五分位，临界同分者全部入选。输出真实组大小。
        top = values >= values.nlargest(int(np.ceil(len(values)/5))).min()
        out[arm] = dict(rank_ic=values.rank().corr(ret.rank()), n=int(top.sum()),
                        top_minus_ew=ret[top].mean() - ret.mean())
    label = dict(open=p["open"].to_numpy().tolist(), tickers=list(ret.index),
                 entry=str(d1.date()), exit=str(d2.date()))
    return dict(asof=now.isoformat(), prediction_sha=digest(prediction), arms=out,
                label=label, label_input=digest(label), returns=ret.to_dict())


def save(db, kind, day, row):
    db.execute("INSERT INTO records VALUES(?,?,?,?)",
               (kind, day, json.dumps(row, allow_nan=False, sort_keys=True), digest(row)))


def checked_window(panel, tickers, now):
    """按研究截止时点重验同一 253 日窗口，避免把后续日线传入检查器。"""
    from types import SimpleNamespace
    from app.core.data_engine.dataset_registry import check_dataset_health

    day = cal.last_closed_session(now)
    idx = cal.trading_days(day - pd.Timedelta(days=450), day)[-WINDOW:]
    window = validated(panel, idx, tickers, FIELDS)
    ceiling = np.maximum(window["open"], window["close"])
    floor = np.minimum(window["open"], window["close"])
    if (window["high"] < ceiling * (1 - 1e-9)).any().any() or (window["low"] > floor * (1 + 1e-9)).any().any():
        raise ValueError("观察窗口 OHLC 异常")
    dataset = SimpleNamespace(name=DATASET, universe=tickers, data=window)
    health = check_dataset_health(dataset, min_score=0.7, warn_only=False)
    if health is None or health.hard_failures or not 0.7 <= float(health.overall_score) <= 1:
        raise ValueError("观察窗口健康检查失败")
    return window, float(health.overall_score)


def run(pit, folder, *, main, start):
    from tools.research.shadow_registration import has_trial, register, verify_trial
    from app.core.data_engine.dataset_registry import registry_spec
    now = datetime.now(timezone.utc)
    if json.loads((pit / DATASET / "meta.json").read_text("utf8")).get("price_source") != "moomoo":
        raise ValueError("PIT 来源须为 moomoo")
    tickers = sorted(registry_spec(DATASET).universe)
    visible = PITStore(pit).load_pit(name=DATASET, as_of=now, fields=list(FIELDS))
    panel, health = checked_window(visible, tickers, now)
    pred = freeze(panel, tickers, now)
    identity = identify(panel, price_source="moomoo")
    pred.update(health=health, checked_input=identity.data_digest, pit_asof=now.isoformat())
    if len(tickers) != 95 or identity.universe_digest != '2fbbd5feaaf525a1':
        raise ValueError("股票池与首轮审批范围有差异")
    if identity.code_version.endswith("+dirty") or identity.code_version in ("", "unknown", "unavailable"):
        raise ValueError("先固定影子实验版本")
    manifest = dict(version=VERSION, source="moomoo", tickers=tickers, arms=list(ARMS),
                    clock=clock_version(), code_version=identity.code_version,
                    implementation=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    archive = folder / "shadow.sqlite"
    if not main.is_file():
        raise ValueError("登记需要已有的主库")
    if (folder.resolve() != main.resolve().parent or archive.is_symlink()
            or (archive.exists() and archive.samefile(main))):
        raise ValueError("影子归档须为主库同目录的独立文件")
    if (not archive.is_file() or not archive.stat().st_size) and has_trial(main):
        raise ValueError("主库已有试验记录，影子归档缺失，请恢复联合快照")
    with closing(sqlite3.connect(archive)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS records(kind TEXT, day TEXT, body TEXT, sha TEXT, PRIMARY KEY(kind,day))")
        db.execute("BEGIN IMMEDIATE")
        rows = {}
        for kind, day, body, sha in db.execute("SELECT * FROM records"):
            item = json.loads(body)
            if digest(item) != sha:
                raise ValueError("归档摘要异常")
            rows[kind, day] = item
        manifest["first_decision"] = start
        if not rows:
            # 标记与首次决策同事务提交。清空记录的已用库与首次提交中断分开处理。
            if db.execute("PRAGMA user_version").fetchone()[0] != 0:
                raise ValueError("已启用的影子归档记录缺失，请恢复联合快照")
            if start != pred["decision"]:
                raise ValueError("影子首日与计划起点不同，请核查归档和起点")
            # 主库先登记。提交归档前中断，原时段重试沿用同一主键。
            manifest["first_input"] = pred["checked_input"]
            manifest["trial"] = register(main, manifest)
            db.execute("PRAGMA user_version = 1")
            save(db, "manifest", VERSION, manifest)
        else:
            manifest["first_input"] = rows.get(("prediction", start), {}).get("checked_input")
            manifest["trial"] = rows.get(("manifest", VERSION), {}).get("trial")
            if rows.get(("manifest", VERSION)) != manifest or ("prediction", start) not in rows:
                raise ValueError("协议已变更或首日缺失，请核查登记")
            verify_trial(main, manifest)
        day = pred["decision"]
        pred["code_version"] = identity.code_version
        prior = sorted(d for k, d in rows if k == "prediction")
        if prior and day < prior[-1]:
            raise ValueError("主机时间早于最近归档日")
        if prior and day > prior[-1]:
            for missed in cal.trading_days(prior[-1], day)[1:-1]:
                save(db, "missed_decision", str(missed.date()), dict(detected=day, reason="missed_signal_window"))
        if ("prediction", day) not in rows:
            pred["asof"] = datetime.now(timezone.utc).isoformat()
            if datetime.fromisoformat(pred["asof"]) >= cal.session_open_utc(pd.Timestamp(pred["entry"])):
                raise ValueError("已过信号归档截止时刻")
            save(db,"prediction",day,pred)
        elif rows["prediction", day]["checked_input"] != pred["checked_input"]:
            raise ValueError("当日数据已修订，原信号保留")
    # 成熟标签单独提交，历史缺价留待复核，新决策独立归档。
    with closing(sqlite3.connect(archive)) as db:
        for (kind, d), frozen in rows.items():
            if kind != "prediction" or ("outcome", d) in rows or ("gap", d) in rows or frozen["exit"] > day:
                continue
            with db:
                db.execute("BEGIN IMMEDIATE")
                if db.execute("SELECT 1 FROM records WHERE day=? AND kind IN ('outcome','gap')", (d,)).fetchone():
                    continue
                if frozen["exit"] < day:
                    save(db, "gap", d, dict(reason="missed_label_window", expected=frozen["exit"],
                                            detected=day, prediction_sha=digest(frozen)))
                else:
                    save(db, "outcome", d, settle(panel, frozen, datetime.now(timezone.utc)))
    return day


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pit", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--ledger", required=True, type=Path, help="试验登记主库")
    parser.add_argument("--start", required=True, help="冻结首个决策日 YYYY-MM-DD")
    args = parser.parse_args()
    if args.out.resolve() != args.ledger.resolve().parent:
        parser.error("影子库与试验登记主库须在同一独立数据目录，纳入产品备份")
    print(run(args.pit, args.out, main=args.ledger, start=args.start))
