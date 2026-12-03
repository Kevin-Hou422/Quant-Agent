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
