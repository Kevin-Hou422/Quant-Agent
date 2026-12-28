from concurrent.futures import ThreadPoolExecutor
from datetime import date
from types import SimpleNamespace

import pytest

from app.core.execution import broker_gateway as bg
from app.core.execution import opend_quota as quota
from tests.unit.execution.moomoo_fake import FakeTradeContext, make_gateway


def test_shared_read_window(tmp_path, monkeypatch):
    now = [100.0]
    monkeypatch.setattr(quota, "time", SimpleNamespace(time=lambda: now[0]))
    base = tmp_path / "unused" / "shared"
    gate = quota.ReadBudget(base, 1)
    assert [gate.reserve("funds") for _ in range(9)] == [0] * 9
    now[0] += 30
    assert quota.ReadBudget(base, 1).reserve("funds") == 1
    assert gate.reserve("positions") == 0
    assert quota.ReadBudget(base, 2).reserve("funds") == 0
    now[0] += 1
    assert gate.reserve("funds") == 0


def test_atomic_reservations(tmp_path):
    def read(_):
        return quota.ReadBudget(tmp_path, 3).reserve("funds")
    with ThreadPoolExecutor(max_workers=4) as pool:
        delays = list(pool.map(read, range(15)))
    assert delays.count(0) == 9
    assert sum(d > 0 for d in delays) == 6


def test_vendor_cooldown_never_replays(tmp_path, monkeypatch):
    ctx = FakeTradeContext()
    g = make_gateway(ctx)
    g._budget = quota.ReadBudget(tmp_path, 2)
    ctx.fail["accinfo_query"] = "获取账户资金数据频率太高，每30秒最多10次"
    with pytest.raises(bg.ReadLimited, match="券商限频"):
        g.account()
    ctx.fail.clear()
    with pytest.raises(bg.ReadLimited, match="本机"):
        g.account()
    assert g.positions() == {}
    ctx.fail["position_list_query"] = "connection closed"
    with pytest.raises(bg.BrokerError, match="connection closed") as err:
        g.positions()
    assert type(err.value) is bg.BrokerError
    assert g._budget.reserve("position_list_query") == 0
    assert quota.throttled("Too many requests")
    assert not quota.throttled("account unavailable")


def test_gateway_wiring_and_history(tmp_path, monkeypatch):
    from app.core.execution import order_manager
    ctx = FakeTradeContext()
    assert bg.MoomooGateway(context_factory=lambda: ctx)._budget is None
    monkeypatch.setattr(bg.MoomooGateway, "_default_context", lambda self: ctx)
    monkeypatch.setattr(order_manager, "_account_lock_dir", lambda: tmp_path)
    g = bg.MoomooGateway()
    assert g._budget.account == g.describe()["acc_id"]
    for _ in range(9):
        g._budget.reserve("history_order_list_query")
    result = g.orders(date(2025, 3, 3))
    assert result.history_ok is False and "本机" in result.history_error
    assert g.account().cash > 0
    with pytest.raises(bg.BrokerError, match="查询或额度登记失败"):
        g._budget.file = tmp_path
        g.account()
