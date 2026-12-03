"""整股 DAY 限价单的逐单成交敏感性及券商回报对照。在 backend 下以 python -m tools.research.fill_sensitivity 运行。"""
import argparse
import json
import math
from datetime import date
from pathlib import Path

import numpy as np

from app.core.execution.order_intent import limit_fill_array


def number(row, key):
    value = row[key]
    if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{key} 须为有限正数")
    return value


def shares(row, key, maximum):
    value = row[key]
    if type(value) is not int or not 0 <= value <= maximum:
        raise ValueError(f"{key} 须为 0 至 {maximum} 的整股数")
    return value


def compare(row, slip_bps):
    side = row["side"]
    if side not in ("BUY", "SELL"):
        raise ValueError("side 须为 BUY 或 SELL")
    sign = 1 if side == "BUY" else -1
    qty = number(row, "qty")
    if type(qty) is not int:
        raise ValueError("qty 须为正整股数")
    model_qty = shares(row, "model_qty", qty)
    limit, opening, high, low, close = (
        number(row, key) for key in ("limit", "open", "high", "low", "close")
    )
    if not low <= min(opening, close) <= max(opening, close) <= high:
        raise ValueError("开盘、收盘须在当日最低与最高价之间")
    model_px = float(limit_fill_array(np.array([sign * qty]), limit, opening, high, low)[0])
    if model_qty and not math.isfinite(model_px):
        raise ValueError("模型记录有成交，日线与限价无法重现成交")
    # 每种情景独立从同一张冻结委托出发，以当日收盘价计美元成交贡献。
    def outcome(n, px):
        return {"shares": n, "avg_price": px if n else None,
                "pnl_to_close_usd": sign * n * (close - px) if n else 0.0}

    baseline = outcome(model_qty, model_px)
    adverse = model_px * (1 + sign * slip_bps / 10000)
    adverse = min(adverse, limit, high) if sign > 0 else max(adverse, limit, low)
    scenarios = {"model": baseline, "half_fill": outcome(model_qty // 2, model_px),
                 "no_fill": outcome(0, None), "adverse_price": outcome(model_qty, adverse)}
    broker = None
    if row.get("broker_qty") is not None:
        actual = shares(row, "broker_qty", qty)
        px = number(row, "broker_avg") if actual else None
        if actual and sign * (px - limit) > 0:
            raise ValueError("券商成交均价超出委托限价，请核对回报与价格口径")
        broker = outcome(actual, px)
    if not row.get("broker_qty") and row.get("broker_avg") is not None:
        raise ValueError("券商成交均价须与已知正成交量配对")
    return {"order_id": row["order_id"], "ticker": row["ticker"], "session": row["session"],
            "side": side, "qty": qty, "scenarios": scenarios, "broker": broker,
            "broker_minus_model_shares": broker["shares"] - model_qty if broker else None,
            "broker_minus_model_pnl_usd": (broker["pnl_to_close_usd"] - baseline["pnl_to_close_usd"]
                                           if broker else None)}


def report(rows, slip_bps=10):
    if not math.isfinite(slip_bps) or not 0 <= slip_bps <= 10000:
        raise ValueError("滑点须为 0 至 10000 bp")
    if not isinstance(rows, list) or not rows:
        raise ValueError("输入须为非空订单列表")
    orders = []
    ids = set()
    for i, row in enumerate(rows, 1):
        try:
            if not isinstance(row, dict):
                raise ValueError("订单须为对象")
            for key in ("order_id", "ticker", "session"):
                if not isinstance(row.get(key), str) or not row[key].strip():
                    raise ValueError(f"缺少 {key}")
            date.fromisoformat(row["session"])
            if row["order_id"] in ids:
                raise ValueError("委托号重复")
            ids.add(row["order_id"])
            orders.append(compare(row, slip_bps))
        except (ValueError, KeyError, OverflowError) as exc:
            raise ValueError(f"第 {i} 张订单：{exc}") from exc
    paired = [o for o in orders if o["broker"] is not None]
    return {"slippage_bps": slip_bps, "orders": orders, "broker_compared": len(paired),
            "broker_unknown": len(orders) - len(paired),
            "paired_broker_minus_model_pnl_usd": (math.fsum(o["broker_minus_model_pnl_usd"] for o in paired)
                                                  if paired else None),
            "scenario_pnl_to_close_usd": {
                name: math.fsum(o["scenarios"][name]["pnl_to_close_usd"] for o in orders)
                for name in orders[0]["scenarios"]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("orders", type=Path)
    parser.add_argument("--slippage-bps", type=float, default=10)
    args = parser.parse_args()
    try:
        rows = json.loads(args.orders.read_text(encoding="utf-8-sig"))
        print(json.dumps(report(rows, args.slippage_bps), ensure_ascii=False, indent=2, allow_nan=False))
    except (OSError, ValueError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
