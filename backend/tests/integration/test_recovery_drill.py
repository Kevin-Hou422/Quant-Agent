"""
隔离恢复演练（2026-10-22 用户决定第 21 条）。

用户原话："做隔离恢复演练、告警接口和文档核对……合成恢复通过不等于活库恢复已验证；直接修正文档原结论，避免追加矛盾脚注。"

    · 恢复只能落到一个空的、隔离的目录：活库、活 PIT 目录不能是目标，已有内容的目录不覆盖
    · 恢复后核对：完整性检查、表一致、逐表行数与源一致、PIT 文件逐字节一致
    · 演练报告写明范围：合成数据的演练通过 ≠ 活库恢复已验证
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest


def _drill(tmp_path):
    from tools.ops.recovery_drill import run_synthetic_drill
    return run_synthetic_drill(tmp_path / "drill")


class TestSyntheticDrill:

    def test_backup_restore_and_verify_round_trip(self, tmp_path):
        rep = _drill(tmp_path)
        assert rep["ok"] is True, rep
        v = rep["verification"]
        assert v["integrity"] == {"main": "ok"} and v["missing_tables"] == [] and v["row_count_mismatches"] == {}
        assert v["tables_checked"] >= 5 and v["pit_files_checked"] >= 1 and v["pit_mismatches"] == []

    def test_the_report_says_a_synthetic_pass_is_not_a_verified_live_restore(self, tmp_path):
        rep = _drill(tmp_path)
        assert rep["scope"] == "synthetic" and rep["live_restore_verified"] is False
        assert "不等于活库恢复已验证" in rep["note"]

    def test_the_drill_never_touches_the_configured_live_paths(self, tmp_path, monkeypatch):
        from contextlib import closing
        from app.config import settings
        # 会话共用库的连接可在其他用例结束后才触发 WAL 检查点。为本次演练单设受保护的部署目录。
        live = tmp_path / "deployment"
        live.mkdir()
        for key, filename in [("database_url", "alphas.db"), ("scheduler_db_url", "scheduler.db")]:
            path = live / filename
            with closing(sqlite3.connect(path)) as conn:
                conn.execute("CREATE TABLE protected(id INTEGER PRIMARY KEY)")
            url = "sqlite:///" + path.as_posix()
            monkeypatch.setattr(settings, key, url)
            monkeypatch.setenv(key.upper(), url)
        pit = live / "pit"
        pit.mkdir()
        (pit / "fixture").write_bytes(b"deployment")
        monkeypatch.setattr(settings, "pit_store_dir", str(pit))
        monkeypatch.setattr(settings, "backup_dir", str(live / "backups"))
        monkeypatch.setattr(settings, "shadow_start_session", "2020-01-02")
        monkeypatch.setattr(settings, "aum_pair_start_session", "2020-01-02")

        def protected_files():
            return {p.relative_to(live): (p.stat().st_mtime_ns, p.read_bytes())
                    for p in live.rglob("*") if p.is_file()}

        before = protected_files()
        rep = _drill(tmp_path)
        assert rep["ok"] and all(Path(p).is_relative_to(tmp_path / "drill") for p in rep["paths"].values())
        assert protected_files() == before


class TestRestoreSafety:

    def test_restoring_onto_the_live_database_or_pit_is_refused(self, tmp_path, monkeypatch):
        from app.config import settings
        from app.tasks.restore import RestoreRefused, restore_snapshot
        rep = _drill(tmp_path)
        snap = Path(rep["paths"]["snapshot"])
        live_dir = tmp_path / "live"
        live_dir.mkdir()
        monkeypatch.setattr(settings, "database_url", f"sqlite:///{(live_dir / 'alphas.db').as_posix()}")
        with pytest.raises(RestoreRefused, match="活"):
            restore_snapshot(snap, live_dir)
        monkeypatch.setattr(settings, "pit_store_dir", str(tmp_path / "live_pit"))
        with pytest.raises(RestoreRefused, match="活"):
            restore_snapshot(snap, tmp_path / "live_pit" / "x")

    def test_a_non_empty_target_is_not_overwritten(self, tmp_path):
        from app.tasks.restore import RestoreRefused, restore_snapshot
        rep = _drill(tmp_path)
        target = tmp_path / "busy"
        target.mkdir()
        (target / "keep.txt").write_text("x")
        with pytest.raises(RestoreRefused, match="不是空的"):
            restore_snapshot(Path(rep["paths"]["snapshot"]), target)
        assert (target / "keep.txt").read_text() == "x"

    def test_verification_catches_lost_rows_and_damaged_pit_files(self, tmp_path):
        from app.tasks.restore import verify_restore
        rep = _drill(tmp_path)
        restored = Path(rep["paths"]["restored"])
        db = next(restored.glob("*.db"))
        con = sqlite3.connect(db)
        table = con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='alpha_records'").fetchone()[0]
        con.execute(f"DELETE FROM {table} WHERE id = (SELECT max(id) FROM {table})")
        con.commit(); con.close()
        pit_file = next((restored / "pit_store").rglob("*.parquet"))
        pit_file.write_bytes(pit_file.read_bytes()[:-8])
        v = verify_restore(Path(rep["paths"]["source_db"]), db, Path(rep["paths"]["source_pit"]), restored / "pit_store")
        assert v["ok"] is False
        assert "alpha_records" in v["row_count_mismatches"]
        assert v["pit_mismatches"] == [str(pit_file.relative_to(restored / "pit_store")).replace("\\", "/")]


def test_verifying_against_a_wal_mode_source_leaves_no_files_next_to_it(tmp_path):
    """源库可能是活库：比对时不能在它旁边建 -wal / -shm（普通 mode=ro 打开 WAL 库就会建）。"""
    from app.tasks.restore import verify_restore
    rep = _drill(tmp_path)
    src = Path(rep["paths"]["source_db"])
    con = sqlite3.connect(src)
    con.execute("PRAGMA journal_mode=WAL")
    con.close()
    before = sorted(p.name for p in src.parent.iterdir())
    verify_restore(src, next(Path(rep["paths"]["restored"]).glob("*.db")))
    assert sorted(p.name for p in src.parent.iterdir()) == before


class TestRestoreTargets:

    def test_an_existing_empty_directory_is_a_valid_target(self, tmp_path):
        from app.tasks.restore import restore_snapshot
        rep = _drill(tmp_path)
        target = tmp_path / "empty"
        target.mkdir()
        out = restore_snapshot(Path(rep["paths"]["snapshot"]), target)
        assert out["ok"] is True and out["pit_dir"] == str(target / "pit_store")

    def test_a_nested_new_directory_is_created(self, tmp_path):
        from app.tasks.restore import restore_snapshot
        rep = _drill(tmp_path)
        target = tmp_path / "a" / "b" / "c"
        assert restore_snapshot(Path(rep["paths"]["snapshot"]), target)["ok"] is True

    def test_a_file_as_target_is_refused(self, tmp_path):
        from app.tasks.restore import RestoreRefused, restore_snapshot
        rep = _drill(tmp_path)
        f = tmp_path / "file.txt"
        f.write_text("x")
        with pytest.raises(RestoreRefused, match="不是空的"):
            restore_snapshot(Path(rep["paths"]["snapshot"]), f)

    def test_a_missing_table_alone_fails_the_check(self, tmp_path):
        from app.tasks.restore import verify_restore
        rep = _drill(tmp_path)
        restored = next(Path(rep["paths"]["restored"]).glob("*.db"))
        con = sqlite3.connect(restored)
        con.execute("DROP TABLE alpha_decisions")
        con.commit()
        con.close()
        v = verify_restore(Path(rep["paths"]["source_db"]), restored)
        assert v["missing_tables"] == ["alpha_decisions"] and v["row_count_mismatches"] == {} and v["ok"] is False


def test_the_cli_prints_readable_paths(tmp_path, capsys):
    from app.tasks.restore import main
    rep = _drill(tmp_path)
    target = tmp_path / "恢复演练"
    assert main([rep["paths"]["snapshot"], str(target)]) == 0
    assert "恢复演练" in capsys.readouterr().out


class TestRealSnapshotDrill:
    """
    复审 21cd90b："准备一份可复跑清单，覆盖……备份成功及恢复后的完整性、关键表内容和业务不变量；订单认领、在途订单、成交、
    熔断状态、正式证据和冻结边界。"真实快照模式：恢复到隔离目录，对照快照文件本身与它的清单。
    """

    def _snapshot(self, tmp_path):
        from tools.ops.recovery_drill import run_synthetic_drill
        rep = run_synthetic_drill(tmp_path / "make")
        return Path(rep["paths"]["snapshot"])

    def test_a_clean_snapshot_restores_and_reports_the_facts_to_reconcile(self, tmp_path):
        from tools.ops.recovery_drill import run_snapshot_drill
        rep = run_snapshot_drill(self._snapshot(tmp_path), tmp_path / "work")
        assert rep["ok"] is True and rep["scope"] == "real_snapshot" and rep["cross_item_consistent"] is True
        facts = rep["databases"]["alphas.db"]["facts_after_restore"]
        assert {"kill_switch", "orders_in_flight"} <= set(facts)
        assert rep["pit_files_checked"] > 0 and rep["pit_mismatches"] == []

    def test_a_damaged_snapshot_file_fails_the_drill(self, tmp_path):
        import sqlite3

        from tools.ops.recovery_drill import run_snapshot_drill
        snap = self._snapshot(tmp_path)
        man = json.loads((snap / "manifest.json").read_text(encoding="utf-8"))
        name = next(k for k in man["items"]["pit_store.zip"]["files"])
        man["items"]["pit_store.zip"]["files"][name] = "0" * 64                    # 清单与 PIT 包对不上
        (snap / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
        rep = run_snapshot_drill(snap, tmp_path / "work")
        assert rep["ok"] is False and rep["pit_mismatches"] == [name]
        con = sqlite3.connect(snap / "alphas.db")
        assert con.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        con.close()

    def test_the_command_line_takes_a_snapshot(self, tmp_path, capsys):
        from tools.ops.recovery_drill import main
        snap = self._snapshot(tmp_path)
        assert main(["--from-snapshot", str(snap), "--work", str(tmp_path / "work")]) == 0
        assert '"scope": "real_snapshot"' in capsys.readouterr().out

    @pytest.mark.parametrize("problem", ["changed", "failed", "quiet", "missing_db", "replaced_db", "extra_db"])
    def test_unverified_manifest_cannot_pass_the_drill(self, tmp_path, problem):
        from tools.ops.recovery_drill import run_snapshot_drill
        snap = self._snapshot(tmp_path)
        path = snap / "manifest.json"
        man = json.loads(path.read_text(encoding="utf-8"))
        if problem == "changed":
            man["cross_item_consistent"] = False
        elif problem == "failed":
            man["ok"] = False
        elif problem == "quiet":
            man["quiet_window"]["changed_during_backup"] = ["main_db"]
        elif problem == "missing_db":
            man["items"]["scheduler.db"] = man["items"]["alphas.db"]
        elif problem == "extra_db":
            (snap / "extra.db").write_bytes((snap / "alphas.db").read_bytes())
        else:
            with sqlite3.connect(snap / "alphas.db") as con:
                con.execute("CREATE TABLE unexpected (id INTEGER)")
        path.write_text(json.dumps(man), encoding="utf-8")
        result = run_snapshot_drill(snap, tmp_path / "verify")
        assert result["ok"] is False and result["live_restore_verified"] is False
        assert result["problems"]
