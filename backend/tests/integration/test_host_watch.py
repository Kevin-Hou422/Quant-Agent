"""主机巡检的时间、资源、通知和同步进程边界。测试仅使用合成采样。"""
import importlib.util
import json
from datetime import datetime
from pathlib import Path

import pytest

source = Path(__file__).resolve().parents[3] / "scripts/host_watch.py"
spec = importlib.util.spec_from_file_location("host_watch", source)
watch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(watch)
G = watch.GIB
OK = dict(ac=True, power=dict(standby_idle_s=0, hibernate_idle_s=0, lid_action=0),
          private=G, physical=6*G, commit=20*G, disk=16*G, identity="one", clients=1, opend=True)
HIGH = dict(OK, private=4*G)


@pytest.mark.parametrize("change,issue", [
    (dict(physical=G), "low_physical"), (dict(commit=7*G), "low_commit"),
    (dict(disk=9*G), "low_disk"), (dict(power={}), "power"), (dict(ac=False), "power"),
    (dict(opend=False), "opend_unreachable"), (dict(clients=0), "sync_missing"),
    (dict(private=8*G), "sync_memory_critical")
])
def test_pressure(change, issue):
    flags, restart = watch.evaluate(dict(OK, **change), {}, 9000, True)
    assert issue in flags and not restart


@pytest.mark.parametrize("seconds,change,manage", [
    (100, {}, True), (721, {}, True), (-30, {}, True), (300, {"identity": "two"}, True),
    (300, {"clients": 2}, True), (300, {}, False), (300, {"private": G}, True)
])
def test_no_action_on_ambiguous_sample(seconds, change, manage):
    flags, restart = watch.evaluate(dict(HIGH, **change), dict(HIGH, at=9000), 9000+seconds, manage)
    assert not restart
    assert ("sampling_gap" in flags) == (seconds < 0 or seconds > 720)


def test_one_attempt_and_cooldown(tmp_path):
    notices, attempts = [], []
    def tick(t):
        return watch.run(tmp_path, 11111, True, clock=lambda: t, collect=lambda _: HIGH,
                         restart=attempts.append, notify=lambda *args: notices.append(args))
    assert tick(9000)["delivery"] == "handed_to_os"
    assert not attempts
    assert tick(9300)["action"] == "restarted"
    assert "action" not in tick(9600)
    assert len(notices) == 1 and attempts == ["one"]
    assert len(next(tmp_path.glob("*.jsonl")).read_text().splitlines()) == 3


def test_failure_persists_before_retry(tmp_path):
    attempts = []
    def fail(*args):
        attempts.append(args)
        raise OSError
    def tick(t):
        return watch.run(tmp_path, None, True, clock=lambda: t, collect=lambda _: HIGH,
                         restart=fail, notify=fail)
    assert tick(9000)["delivery"] == "failed"
    assert "restart_failed" in tick(9300)["flags"]
    assert tick(9600)["delivery"] == "failed"
    assert len([a for a in attempts if a == ("one",)]) == 1


def test_bad_state_and_collector(tmp_path):
    (tmp_path / "current.json").write_text("{")
    def collect(_):
        raise TimeoutError
    result = watch.run(tmp_path, None, True, clock=lambda: 9000, collect=collect,
                       restart=pytest.fail, notify=lambda *_: None)
    assert result["flags"] == ["state_error", "sample_error"]


def test_receipt_time_and_missing_file(tmp_path):
    plan = tmp_path / "windows.json"
    item = dict(name="backup", root=str(tmp_path), files=["snap-*.json"],
                start="2027-01-04T20:15:00+08:00", due="2027-01-04T20:25:00+08:00",
                end="2027-01-04T21:00:00+08:00")
    plan.write_text(json.dumps([item]))
    t = datetime.fromisoformat(item["due"]).timestamp()
    assert watch.window_flags(plan, t-1) == []
    assert watch.window_flags(plan, t) == ["missing_backup"]
    for value in ("{}", "{", '{"at":"2027-01-04T12:14:59Z"}', '{"at":"2027-01-04T12:26:00Z"}'):
        (tmp_path / "snap-1.json").write_text(value)
        assert watch.window_flags(plan, t) == ["missing_backup"]
    (tmp_path / "snap-1.json").write_text('{"at":"2027-01-04T12:15:00+00:00"}')
    assert watch.window_flags(plan, t) == []
    plan.write_text(json.dumps([dict(item, start="2027-01-04T20:15:00")]))
    with pytest.raises(ValueError):
        watch.window_flags(plan, t)
