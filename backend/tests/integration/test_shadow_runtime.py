"""影子实验仅用隔离 SQLite、PIT、假时钟和本地通知接收器。"""
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from app.config import settings
from app.core.alerting.dispatcher import AlertDispatcher, emit_safely
from app.core.data_engine import input_identity
from app.core.data_engine.dataset_registry import registry_spec
from app.db.trial_ledger import TrialLedger
from app.tasks import backup, scheduler, shadow
from app.tasks.snapshot_manifest import read_manifest
from tools.ops.recovery_drill import run_snapshot_drill
from tools.research import shadow_cohort as sc
from tools.research.shadow_registration import verify_pair


def utc(day, hour=21, minute=37):
    return datetime(2025, 3, day, hour, minute, tzinfo=timezone.utc)


@pytest.fixture
def env(tmp_path, monkeypatch):
    root = tmp_path / "live"
    root.mkdir()
    main, sch, pit = root / "main.db", root / "schedule.db", root / "pit"
    for key, value in dict(
        shadow_start_session="2025-03-07", paper_dataset=sc.DATASET, price_source="moomoo",
        scheduler_db_url="sqlite:///" + sch.as_posix(), database_url="sqlite:///" + main.as_posix(),
        scheduler_timezone="UTC", pit_store_dir=str(pit), backup_dir=str(tmp_path / "backup"),
        enable_backup=True, enable_paper_trading=True,
    ).items():
        monkeypatch.setattr(settings, key, value)
    ledger = TrialLedger(settings.database_url)
    ledger.add(39)
    ledger._engine.dispose()
    with closing(sqlite3.connect(sch)) as db:
        db.execute("CREATE TABLE fixture(id integer)")
    class Clock(datetime):
        at = utc(7)

        @classmethod
        def now(cls, tz=None):
            return cls.at

    delivered = []
    channel = AlertDispatcher(tmp_path / "alerts.jsonl", notifier=lambda *args: delivered.append(args),
                              now=Clock.now, retry_attempts=1)
    monkeypatch.setattr(shadow, "emit_safely", lambda event: emit_safely(event, channel))
    monkeypatch.setattr(shadow, "_verified", None)
    monkeypatch.setattr(shadow, "datetime", Clock)
    monkeypatch.setattr(sc, "datetime", Clock)
    monkeypatch.setattr(input_identity, "code_version", lambda: "a123456789ab")

    def ingest(end=12):
        names = sorted(registry_spec(sc.DATASET).universe)
        days = sc.cal.trading_days("2023-12-01", f"2025-03-{end:02d}")
        rng = np.random.default_rng(7)
        prices = {f: pd.DataFrame(rng.uniform(94, 105, (len(days), len(names))), index=days, columns=names)
                  for f in ("open", "close", "volume")}
        prices.update(high=np.maximum(prices["close"], prices["open"]) + 1,
                      low=np.minimum(prices["close"], prices["open"]) - 1)
        store = sc.PITStore(pit)
        store.append(prices, utc(7, 21, 10), name=sc.DATASET)
        store.write_meta({"price_source": "moomoo"}, name=sc.DATASET)

    return SimpleNamespace(root=root, main=main, archive=root / "shadow.sqlite", pit=pit, sch=sch,
                           clock=Clock, ingest=ingest, delivered=delivered, channel=channel)


def test_configuration_and_restart(env, monkeypatch):
    assert shadow.configuration(settings)[:2] == (env.main, env.archive)
    for key, value in [
        ("shadow_start_session", "2025-03-08"), ("shadow_start_session", "20250307"),
        ("paper_dataset", "us_tech_large"), ("price_source", "yahoo"),
        ("enable_paper_trading", False), ("enable_backup", False),
        ("database_url", "sqlite://"), ("scheduler_db_url", "sqlite://"),
        ("database_url", "sqlite:///" + (env.root / "missing.db").as_posix()),
        ("pit_store_dir", str(env.root)), ("scheduler_db_url", settings.database_url),
    ]:
        with monkeypatch.context() as sub:
            sub.setattr(settings, key, value)
            with pytest.raises(ValueError):
                shadow.configuration(settings)
    for _ in range(2):
        sched = scheduler.create_scheduler(settings.scheduler_db_url)
        sched.start(paused=True)
        try:
            job = sched.get_job("shadow_experiment")
            assert job.func is shadow.shadow_experiment_job
            assert job.max_instances == 1 and job.coalesce and job.misfire_grace_time == 300
            assert job.trigger.get_next_fire_time(None, utc(7, 21, 30)) == utc(7)
        finally:
            sched.shutdown()
    monkeypatch.setattr(settings, "shadow_start_session", "")
    assert shadow.shadow_experiment_job() == "disabled"
    assert scheduler.create_scheduler(settings.scheduler_db_url).get_job("shadow_experiment") is None


def test_daily_schedule_health_cutoffs_and_alerts(env, monkeypatch):
    job = shadow.shadow_experiment_job
    env.clock.at = utc(6, 23)
    assert job() == "pending"
    env.clock.at = utc(7, 21, 29)
    assert job() == "pending"
    env.clock.at = utc(7, 21, 30)
    assert job() == "waiting_data"
    env.clock.at = utc(7, 22, 45)
    assert job() == job() == "failed"
    assert len(env.delivered) == 1 and env.channel.history()[0]["kind"] == "shadow_failed"
    assert not env.archive.exists()
    env.ingest(7)
    env.clock.at = utc(7, 22, 51)
    assert job() == "completed"
    assert job() == "verified"
    assert env.archive.is_file()
    assert env.channel.history()[-1]["status"] == "suppressed"
    env.clock.at = utc(10, 13, 30)
    monkeypatch.setattr(shadow, "_verified", None)
    with monkeypatch.context() as sub:
        sub.setattr(sc, "run", lambda *a, **k: pytest.fail("开盘后只读"))
        assert job() == "completed"
    env.clock.at = utc(10, 23)
    assert job() == "failed"
    assert "PIT" in env.channel.history()[-1]["detail"]
    env.clock.at = utc(11, 13, 30)
    assert job() == "missed"
    assert env.channel.history()[-1]["kind"] == "shadow_decision_gap"


def test_entry_missing_and_wrong_session(env, monkeypatch):
    env.clock.at = utc(10, 13, 30)
    assert shadow.shadow_experiment_job() == "missed"
    assert env.channel.history()[-1]["kind"] == "shadow_decision_gap"
    env.ingest()
    env.clock.at = utc(10)
    assert shadow.shadow_experiment_job() == "failed"
    assert "起点" in env.channel.history()[-1]["detail"]
    monkeypatch.setattr(sc, "run", lambda *a, **k: "2025-03-07")
    assert shadow.shadow_experiment_job() == "failed"
    assert "交易日变化" in env.channel.history()[-1]["detail"]


def test_trial_retry_and_label_gap(env, monkeypatch):
    env.ingest()
    job = shadow.shadow_experiment_job
    # 试验已入账，首个决策尚未提交时中断
    save = sc.save
    def interrupted(db, kind, day, row):
        if kind == "prediction":
            raise RuntimeError("interrupted")
        save(db, kind, day, row)
    with monkeypatch.context() as sub:
        sub.setattr(sc, "save", interrupted)
        assert job() == "failed"
    assert job() == "completed"
    env.clock.at = utc(12)
    assert job() == "completed"
    assert {event["kind"] for event in env.channel.history()} == {
        "shadow_decision_gap", "shadow_label_gap", "shadow_failed"}
    binding = verify_pair(env.main, env.archive)
    assert binding["due"] == ["2025-03-07"] and binding["paired"] == 0
    ledger = TrialLedger(settings.database_url)
    assert ledger.total() == 48
    assert [(r.run_id, r.n) for r in ledger.runs("shadow_cohort")] == [(binding["run_id"], 9)]
    ledger._engine.dispose()
    assert binding["registered_total"] == 48
    with closing(sqlite3.connect(env.main)) as db, db:
        db.execute("UPDATE trial_ledger SET total=39")
    assert job() == "failed"
    assert "累计值" in env.channel.history()[-1]["detail"]
    with closing(sqlite3.connect(env.main)) as db, db:
        db.execute("UPDATE trial_ledger SET total=49")
    assert job() == "verified"
    with closing(sqlite3.connect(env.main)) as db, db:
        db.execute("UPDATE trial_runs SET n=10 WHERE source='shadow_cohort'")
    assert job() == "failed"
    assert "试验记录" in env.channel.history()[-1]["detail"]
    assert not backup.run_daily_backup().ok


def test_scheduled_full_recovery_with_tamper_detection(env, tmp_path, monkeypatch):
    env.ingest()
    for day in [7, 10, 11]:
        env.clock.at = utc(day)
        assert shadow.shadow_experiment_job() == "completed"
    assert not env.delivered
    assert verify_pair(env.main, env.archive)["paired"] == 1
    monkeypatch.setattr(settings, "shadow_start_session", "")
    bk = backup.run_daily_backup()
    assert bk.ok, bk.errors
    snap = Path(bk.snapshot_dir)
    man = read_manifest(snap)
    assert man["cross_item_consistent"] is True
    assert man["quiet_window"]["before"]["shadow"]["sha256"]
    assert set(man["items"]) == {"main.db", "schedule.db", "shadow.sqlite", "pit_store.zip"}
    assert man["shadow"]["decisions"] == 3 and man["shadow"]["n"] == 9
    assert backup.backup_health()[0]
    with monkeypatch.context() as mismatch:
        mismatch.setattr(settings, "shadow_start_session", "2025-03-10")
        assert backup.backup_health()[::2] == (False, True)
    restored = tmp_path / "restored"
    result = run_snapshot_drill(snap, restored)
    assert result["ok"] and result["shadow"] == man["shadow"]
    assert result["shadow"]["paired"] == 1
    assert result["databases"]["shadow.sqlite"]["tables_checked"] == 1
    pit_archive = snap / "pit_store.zip"
    zipped = pit_archive.read_bytes()
    pit_archive.write_bytes(zipped + b"modified")
    assert backup.backup_health()[::2] == (False, True)
    pit_archive.write_bytes(zipped)
    assert backup.backup_health()[0]
    with closing(sqlite3.connect(snap / "shadow.sqlite")) as db, db:
        db.execute("DELETE FROM records WHERE kind='outcome'")
    assert not run_snapshot_drill(snap, tmp_path / "tampered")["ok"]
    assert backup.backup_health()[::2] == (False, True)
    (snap / "shadow.sqlite").unlink()
    assert not run_snapshot_drill(snap, tmp_path / "absent")["ok"]


def test_archive_backup_requires_all_sources_and_preserves_prior(env, tmp_path, monkeypatch):
    env.ingest()
    assert shadow.shadow_experiment_job() == "completed"
    good = backup.run_daily_backup(keep=1)
    assert good.ok
    for key, value in [("pit_store_dir", str(tmp_path / "missing")),
                       ("scheduler_db_url", "sqlite:///" + (tmp_path / "missing.db").as_posix()),
                       ("scheduler_db_url", "sqlite://")]:
        with monkeypatch.context() as sub:
            sub.setattr(settings, key, value)
            assert not backup.run_daily_backup(keep=1).ok
    env.archive.unlink()
    monkeypatch.setattr(settings, "shadow_start_session", "")
    failed = backup.run_daily_backup(keep=1)
    assert not failed.ok and "shadow" in str(failed.errors)
    assert not backup.backup_health()[0]
    assert Path(good.snapshot_dir).is_dir()


def test_start_day_archive_required_and_live_changes_detected(env, monkeypatch):
    with monkeypatch.context() as sub:
        sub.setattr(backup, "datetime", env.clock)
        assert not backup.run_daily_backup().ok
    env.ingest()
    assert shadow.shadow_experiment_job() == "completed"
    original = backup.snapshot_sqlite
    def concurrent(path, dest):
        size = original(path, dest)
        if path == env.archive:
            with closing(sqlite3.connect(path)) as db, db:
                db.execute("CREATE TABLE written(id INTEGER)")
        return size
    monkeypatch.setattr(backup, "snapshot_sqlite", concurrent)
    result = backup.run_daily_backup()
    assert result.ok, result.errors
    assert read_manifest(Path(result.snapshot_dir))["quiet_window"]["changed_during_backup"] == ["shadow"]


def test_disabled_backup_and_failed_main_stay_distinct(env):
    settings.shadow_start_session = ""
    assert backup.run_daily_backup().ok
    failed = backup.run_daily_backup(database_url="postgresql://invalid")
    assert failed.errors == ["main_db: 不存在或非 sqlite"]


def test_shutdown_wakeup_does_not_rescan_a_stopped_store(env, monkeypatch):
    from apscheduler.schedulers.background import BackgroundScheduler
    seen = []
    monkeypatch.setattr(BackgroundScheduler, "_process_jobs", lambda self: seen.append("scanned"))
    sched = scheduler.create_scheduler(settings.scheduler_db_url)
    sched.start(paused=True)
    sched._process_jobs()
    assert seen == ["scanned"]
    sched.shutdown()
    sched._process_jobs()
    assert seen == ["scanned"]


def test_production_restart_retires_disabled_shadow_job(env, monkeypatch):
    from apscheduler.schedulers.background import BackgroundScheduler
    from app.core import host_power
    from unittest.mock import MagicMock
    monkeypatch.setattr(BackgroundScheduler, "resume", lambda self: None)
    monkeypatch.setattr(host_power, "KeepAwake", MagicMock())
    monkeypatch.setattr(host_power, "SuspendWatch", MagicMock())
    monkeypatch.setattr(scheduler, "_scheduler", None)
    monkeypatch.setattr(scheduler, "_host_guards", [])
    for start, present in (("2025-03-07", True), ("", False)):
        settings.shadow_start_session = start
        try:
            s = scheduler.start_scheduler(settings.scheduler_db_url)
            assert (s.get_job("shadow_experiment") is not None) is present
        finally:
            scheduler.shutdown_scheduler()


@pytest.mark.parametrize("version", ["other", "a123456789ab"])
def test_cannot_reregister_a_lost_archive(env, monkeypatch, version):
    env.ingest()
    assert shadow.shadow_experiment_job() == "completed"
    env.archive.unlink()
    monkeypatch.setattr(input_identity, "code_version", lambda: version)
    assert shadow.shadow_experiment_job() == "failed"
    assert "试验记录" in env.channel.history()[-1]["detail"]
    assert not env.archive.exists()
    with closing(sqlite3.connect(env.main)) as db:
        assert db.execute("SELECT total FROM trial_ledger").fetchone()[0] == 48


def test_erased_archive_is_not_an_interrupted_registration(env):
    env.ingest()
    assert shadow.shadow_experiment_job() == "completed"
    with closing(sqlite3.connect(env.archive)) as db, db:
        db.execute("DELETE FROM records")
    shadow._verified = None
    assert shadow.shadow_experiment_job() == "failed"
    assert "记录缺失" in env.channel.history()[-1]["detail"]


def test_interrupted_trial_pins_original_input(env, monkeypatch):
    from dataclasses import replace
    env.ingest()
    with monkeypatch.context() as sub:
        def stop(*args):
            raise RuntimeError("interrupt after ledger")
        sub.setattr(sc, "save", stop)
        assert shadow.shadow_experiment_job() == "failed"
    identify = sc.identify
    with monkeypatch.context() as sub:
        sub.setattr(sc, "identify", lambda *a, **k: replace(identify(*a, **k), data_digest="changed"))
        assert shadow.shadow_experiment_job() == "failed"
        assert "试验记录" in env.channel.history()[-1]["detail"]
    assert shadow.shadow_experiment_job() == "completed"
    assert verify_pair(env.main, env.archive)["registered_total"] == 48
