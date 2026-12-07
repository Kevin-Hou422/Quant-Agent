"""用独立手算核对收盘贡献、整股和券商回报范围。"""
import json
from pathlib import Path

import pytest

from tools.research.fill_sensitivity import report


@pytest.fixture
def rows():
    path = Path(__file__).resolve().parents[2] / "docs/examples/fill_sensitivity.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_three_orders_and_partial_broker_coverage(rows):
    result = report(rows, 100)
    assert result["scenario_pnl_to_close_usd"] == pytest.approx(
        {"model": 35, "half_fill": 14, "no_fill": 0, "adverse_price": 25.07})
    assert result["broker_compared"] == 2 and result["broker_unknown"] == 1
    assert result["paired_broker_minus_model_pnl_usd"] == -26.5
    assert [o["broker_minus_model_shares"] for o in result["orders"]] == [-4, -3, None]
    assert result["orders"][2]["scenarios"]["adverse_price"]["avg_price"] == 100


def test_no_touch_and_no_confirmed_broker_data(rows):
    row = dict(rows[2], limit=97, model_qty=0)
    result = report([row])
    assert result["paired_broker_minus_model_pnl_usd"] is None
    assert all(s["shares"] == 0 and s["avg_price"] is None
               for s in result["orders"][0]["scenarios"].values())


@pytest.mark.parametrize("change", [
    {"model_qty": 11}, {"broker_qty": 11}, {"broker_qty": 0},
    {"broker_qty": None}, {"broker_avg": 101}, {"model_qty": True},
    {"open": float("nan")}, {"high": 98}, {"limit": 97},
])
def test_inconsistent_input_identifies_the_order(rows, change):
    with pytest.raises(ValueError, match="第 1 张"):
        report([dict(rows[0], **change)])


def test_repeated_order_is_not_double_counted(rows):
    with pytest.raises(ValueError, match="委托号重复"):
        report([rows[0], rows[0]])


def test_minimum_fee_and_turnover_apply_per_filled_order(rows):
    result = report(rows, minimum_fee_usd=1, turnover_fee_bps=20)
    summary = result["cost_summary"]
    # 693、306、200 美元的三张成交单。后两张触发最低单费。
    assert summary["scenarios"]["model"] == pytest.approx({
        "estimated_fee_usd": 3.386, "minimum_extra_usd": .988,
        "estimated_net_pnl_to_close_usd": 31.614})
    assert summary["scenarios"]["half_fill"]["estimated_fee_usd"] == 3
    assert summary["scenarios"]["no_fill"]["estimated_fee_usd"] == 0
    assert summary["known_broker_fees_usd"] is None
    assert summary["all_orders_broker_net_pnl_to_close_usd"] is None


def test_broker_amount_requires_coverage_even_for_confirmed_zero_fills(rows):
    rows = rows[:2]
    rows[0].update(broker_fee_usd=1.25, broker_fee_source="example/statement-a")
    partial = report(rows)["cost_summary"]
    assert partial["known_broker_fees_usd"] == 1.25
    assert partial["broker_fee_unknown_orders"] == 1
    assert partial["all_orders_broker_net_pnl_to_close_usd"] is None
    rows[1].update(broker_fee_usd=0, broker_fee_source="example/statement-b")
    complete = report(rows)["cost_summary"]
    assert complete["broker_fee_known_orders"] == 2
    assert complete["all_orders_broker_net_pnl_to_close_usd"] == 9.25
    assert complete["scenarios"] == {}


@pytest.mark.parametrize("fee,source", [(True, "ref"), (float("nan"), "ref"), (0, ""), (None, "ref")])
def test_invalid_fee_evidence(rows, fee, source):
    rows[0].update(broker_fee_usd=fee, broker_fee_source=source)
    with pytest.raises(ValueError, match="第 1 张"):
        report(rows)


def test_fees_cannot_be_attached_to_an_unknown_broker_outcome(rows):
    rows[-1].update(broker_fee_usd=0, broker_fee_source="ref")
    with pytest.raises(ValueError, match="第 3 张"):
        report(rows)


@pytest.mark.parametrize("minimum,bps", [(1, None), (None, 5), (-1, 0), (0, float("inf"))])
def test_invalid_estimate_parameters(rows, minimum, bps):
    with pytest.raises(ValueError, match="费用情景"):
        report(rows, minimum_fee_usd=minimum, turnover_fee_bps=bps)
