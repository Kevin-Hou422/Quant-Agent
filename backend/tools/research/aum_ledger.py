"""资金规模配对试验。共用信号，两份内部账本各自冻结、次日撮合，整日一次提交。"""
from dataclasses import asdict
import json
import math
from pathlib import Path
import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd

from app.core.backtest_engine.transaction_cost import CostParams, LiquidityConstraint
from app.core.data_engine import market_calendar as cal
from app.core.execution.order_intent import freeze_rebalance
from app.core.execution.paper_broker import PaperBroker
from app.core.portfolio_manager.executable_spec import band_then_reproject, spec_hash
from app.core.portfolio_manager.horizon import apply_no_trade_band
from app.core.portfolio_manager.risk_gate import PortfolioRiskGate
from app.core.portfolio_manager.strategy_contract import StrategyContract
from app.core.trading_context.context import grounded_cost_params
from tools.research.shadow_cohort import WINDOW, digest

CAPITAL = {"control": 10_000, "million": 1_000_000}
FILENAME = "aum_pair.sqlite"


def _require(ok, message):
    if not ok:
        raise ValueError(message)


class _Day:
    """PaperBroker 的单日存储接口。把结果暂存在内存，由双账本事务统一落库。"""

    def __init__(self, previous):
        self.previous = previous
        self.result = None

    def state_before(self, alpha_id, date):
        return self.previous["equity"], self.previous["weights"]

    def record_day(self, alpha_id, date, positions, fills, pnl, *, sim_orders):
        self.result = (positions, fills, pnl, sim_orders)


def _settle(old, bars, contract):
    """只读昨日冻结输入与今日 OHLC。按成交股数与价格独立重建现金、股份和净值。"""
    capital = contract.aum
    start = dict(cash=capital, shares={}, weights={}, equity=1., value=capital,
                 peak=capital, fills=[], fees=0., net_ret=0.)
    if old is None:
        return start
    prev = old["state"]
    plan = old["plan"]
    store = _Day(prev)
    broker = PaperBroker(store=store, cost_params=CostParams(**plan["cost"]),
                         initial_capital=capital, whole_shares=True,
                         max_net=contract.limits().max_net, limit_band_bps=plan["band_bps"])
    close = bars["close"].iloc[-1]
    day = close.name.date()
    _require(str(day) == plan["session"], "撮合日与冻结订单的有效日有差异")
    broker.step(1, day, pd.Series(plan["target"]), close, pd.Series(plan["close"]),
                pd.Series(plan["adv"]), pd.Series(plan["vol"]),
                open_t=bars["open"].iloc[-1], high_t=bars["high"].iloc[-1], low_t=bars["low"].iloc[-1],
                decision_date=pd.Timestamp(plan["decision"]).date())
    weights, fills, pnl, orders = store.result
    planned = plan["orders"]
    _require({x["ticker"]: x["signed_qty"] for x in orders} ==
             {k: v["qty"] for k, v in planned.items()}, "模拟委托与冻结股数有差异")
    by_name = {x["ticker"]: x for x in fills}
    shares = dict(prev["shares"])
    fees = math.fsum(f["cost_usd"] for f in fills)
    cash = prev["cash"] - fees
    trades = []
    for order in orders:
        tk, q = order["ticker"], order["filled_qty"]
        intent = planned[tk]
        _require(abs(q - round(q)) < 1e-6 and abs(q) <= abs(intent["qty"]) + 1e-6
                 and q * intent["qty"] >= 0, "成交方向或股数异常")
        qty = round(q)
        row = by_name.get(tk, {})
        px = row["fill_price"] if qty else None
        if qty:
            _require((px - intent["limit"]) * qty <= 1e-6, "成交超出冻结限价")
            cash -= qty * px
            shares[tk] = shares.get(tk, 0) + qty
        trades.append(dict(ticker=tk, qty=qty, price=px, cost=row.get("cost_usd", 0.),
                           reason=row.get("reject_reason", "")))
    shares = {k: v for k, v in shares.items() if v}
    value = pnl.equity * capital
    marked = math.fsum(q * close[k] for k, q in shares.items())
    _require(value > 0 and cash >= -1e-6 and fees >= 0 and abs(value - cash - marked) < 1e-5,
             "现金余额或净值核对失败")
    for tk in set(shares) | set(weights):
        _require(shares.get(tk, 0) >= 0 and
                 abs(shares.get(tk, 0) * close[tk] - weights.get(tk, 0.) * value) < 1e-5,
                 "持股与收盘权重核对失败")
    return dict(cash=cash, shares=shares, weights=weights, equity=pnl.equity, value=value,
                peak=max(prev["peak"], value), fills=trades, fees=fees, net_ret=pnl.net_ret)


def _book(contract, old, panel, signals, halt_on_drawdown):
    state = _settle(old, panel, contract)
    close = panel["close"]
    today = close.index[-1]
    limits = contract.limits()
    gate = PortfolioRiskGate(limits)
    hit, dd = gate.should_halt(pd.Series([state["peak"], state["value"]]))
    halt = bool(hit and halt_on_drawdown)
    cost = grounded_cost_params(panel, aum=contract.aum)
    # 只取带前权重。滚动窗口会丢失带宽记忆，沿用昨日冻结的带后、重投影前权重。
    gated = contract.targets(signals, panel, cost_params=cost).gated.iloc[-1]
    prior = old["plan"]["band_memory"] if old else dict.fromkeys(close.columns, 0.)
    history = pd.DataFrame([prior, gated.to_dict()], columns=close.columns)
    _require(np.isfinite(history.to_numpy()).all(), "目标股票池与行情有差异")
    band = 0. if halt else contract.band
    if halt:
        history.iloc[-1] = 0.
    sectors = panel["sector"].iloc[-1]
    memory = apply_no_trade_band(history, band).iloc[-1]
    target = band_then_reproject(history, band, limits, sectors).iloc[-1]
    _require(np.isfinite(target).all() and (target >= 0).all()
             and not gate.check(target.to_frame().T, sectors=sectors), "组合目标或风险上限异常")
    bps = contract.spec["execution"]["limit_band_bps"]
    session = cal.next_trading_day(today).date()
    raw = freeze_rebalance(target, state["shares"], close.iloc[-1], state["value"], today,
                           band_bps=bps, session=session, buying_power=max(0., state["cash"]))
    orders = {x.ticker: dict(qty=int(x.signed_qty), limit=x.limit_price) for x in raw.intents}
    adv = LiquidityConstraint(cost).compute_adv(panel["volume"], close).iloc[-1]
    vol = close.pct_change().rolling(20, min_periods=2).std().iloc[-1]
    plan = dict(decision=str(today.date()), session=str(session), band_bps=bps,
                cost=asdict(cost), close=close.iloc[-1].to_dict(), adv=adv.to_dict(), vol=vol.to_dict(),
                band_memory=memory.to_dict(), target=target.to_dict(), orders=orders,
                rejected=raw.rejected, resized=raw.resized, halt=halt, drawdown=dd)
    return dict(state=state, plan=plan)


def _window_hash(panel):
    # 含行业和股票顺序，逐日比较相邻窗口的重叠区。历史复权变动须另起回放。
    return digest({k: [list(v.columns), list(map(str, v.index.date)),
                       pd.util.hash_pandas_object(v, index=True).tolist()] for k, v in panel.items()})


def _connect(folder, create, *, shared_folder=False):
    folder = Path(folder)
    path = folder / FILENAME
    if create:
        if not shared_folder:
            folder.mkdir(parents=True, exist_ok=False)
        path.touch(exist_ok=False)
    _require(not path.is_symlink() and path.is_file() and path.stat().st_nlink == 1,
             "资金账本须为独立文件")
    return sqlite3.connect(path.resolve().as_uri() + "?mode=rw", uri=True, timeout=10)


def _tail(db, metadata):
    head = digest(metadata)
    stored = db.execute("SELECT body FROM protocol").fetchall()
    _require(len(stored) == 1 and digest(json.loads(stored[0][0])) == head, "资金试验协议变化")
    previous = None
    for day, body, stamp in db.execute("SELECT day, body, stamp FROM ledger ORDER BY day"):
        row = json.loads(body)
        _require(day == row["day"] and row["parent"] == head and digest(row) == stamp,
                 "账本摘要或日期链异常")
        previous, head = row, stamp
    _require(db.execute("SELECT tip FROM protocol").fetchone()[0] == head, "账本末日缺失")
    return previous, head


def advance(folder, source, panel, *, start, version, halt_on_drawdown, create=False, observation=None):
    """追加一个已检查的收盘窗口。首次创建须显式指定，续跑只接受同日同输入或下一交易日。"""
    _require(spec_hash(source.spec) == source.hash, "源策略指纹有变化")
    _require(source.aum in CAPITAL.values() and source.spec["clock"] == "c2"
             and source.limits().long_only and not source.limits().target_vol_ann,
             "首轮采用一万或一百万美元只做多规格")
    contracts = {name: StrategyContract(dict(source.spec, aum=float(amount)))
                 for name, amount in CAPITAL.items()}
    meta = dict(kind="aum-pair-replay-v1", start=start, parent_spec=source.hash,
                books={name: dict(aum=c.aum, fingerprint=c.hash) for name, c in contracts.items()},
                version=version, halt_on_drawdown=halt_on_drawdown)
    today = panel["close"].index[-1]
    day = str(today.date())
    _require(len(panel["close"]) == WINDOW and cal.is_trading_day(today), "预热窗口或交易日异常")
    _require(not create or day == start, "首日须与协议一致")
    fingerprint = _window_hash(panel)
    if observation:
        meta.update(kind="aum-pair-forward-v1", strategy_id=observation.strategy_id)
        observation.bind(meta)
    with closing(_connect(folder, create, shared_folder=bool(observation))) as db, db:
        db.execute("BEGIN IMMEDIATE")
        if create:
            db.execute("CREATE TABLE protocol(body TEXT NOT NULL, tip TEXT NOT NULL)")
            db.execute("INSERT INTO protocol VALUES (?,?)", (json.dumps(meta), digest(meta)))
            db.execute("CREATE TABLE ledger(day TEXT PRIMARY KEY, body TEXT NOT NULL, stamp TEXT NOT NULL)")
            # 首日计算异常也能按同一协议续跑；两个资金组的日记录仍在同一事务内。
            if observation:
                db.execute("CREATE TABLE vintages(day TEXT PRIMARY KEY, payload BLOB NOT NULL)")
            db.commit()
            db.execute("BEGIN IMMEDIATE")
        previous, parent = _tail(db, meta)
        if observation:
            observation.check(db, meta, previous)
        if previous and previous["day"] == day:
            _require(fingerprint == previous["input"], "同日输入已修订")
            return previous
        expected = previous["next"] if previous else start
        _require(day == expected, f"须按交易日连续记账，下一日为 {expected}")
        if previous:
            _require(previous["overlap"] == _window_hash({k: v.iloc[:-1] for k, v in panel.items()}),
                     "历史行情或行业修订，须核对后另起回放")
        signals = source.signals(panel)
        _require(len(signals) == 1, "首轮仅支持单因子")
        last = next(iter(signals.values())).iloc[-1]
        _require(np.isfinite(last).all() and last.nunique() > 1, "动量信号异常")
        books = {}
        for name, contract in contracts.items():
            prior = previous["books"][name] if previous else None
            books[name] = _book(contract, prior, panel, signals, halt_on_drawdown)
        row = dict(day=day, next=str(cal.next_trading_day(today).date()), parent=parent,
                   input=fingerprint, overlap=_window_hash({k: v.iloc[1:] for k, v in panel.items()}),
                   signal=last.to_dict(), books=books)
        if observation:
            observation.freeze(db, meta, row, panel, first=previous is None)
        stamp = digest(row)
        db.execute("INSERT INTO ledger VALUES (?,?,?)", (day, json.dumps(row, allow_nan=False), stamp))
        db.execute("UPDATE protocol SET tip=?", (stamp,))
        if observation:
            observation.before_commit()
        return row
