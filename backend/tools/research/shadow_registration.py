"""固定观察组登记。每份协议只登记一次，随机对照单列。"""
from contextlib import closing
from pathlib import Path
import sqlite3

from app.db.trial_ledger import TrialLedger
from tools.research.shadow_cohort import ARMS, digest

SOURCE = "shadow_cohort"
ARCHIVE = "shadow.sqlite"


def registration(spec):
    """同一协议、版本、起点重试使用同一个 64 字符主键。"""
    cohort = {k: v for k, v in spec.items() if k != "trial"}
    arms = [a for a in ARMS if a != "control"]
    return dict(source=SOURCE, run_id=digest([SOURCE, cohort]), arms=arms, n=len(arms))


def _recorded_total(main: Path, trial: dict):
    with closing(sqlite3.connect(main.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        row = db.execute("SELECT source, n FROM trial_runs WHERE run_id=?", (trial["run_id"],)).fetchone()
        count = db.execute("SELECT total FROM trial_ledger WHERE id=1").fetchone()
        floor = db.execute("SELECT COALESCE(SUM(n),0) FROM trial_runs WHERE source=?", (SOURCE,)).fetchone()[0]
    if row != (SOURCE, trial["n"]) or not count or count[0] < floor:
        raise ValueError("主库试验记录与影子归档有差异")
    return count[0]


def verify_trial(main: Path, spec: dict):
    trial = registration(spec)
    total = (spec.get("trial") or {}).get("registered_total")
    if type(total) is not int or total < trial["n"] or spec["trial"] != dict(trial, registered_total=total):
        raise ValueError("影子协议缺少有效试验登记")
    if _recorded_total(main, trial) < total:
        raise ValueError("主库试验累计值低于首日登记回执")
    return spec["trial"]


def register(main: Path, spec: dict):
    if not main.is_file():
        raise ValueError("登记需要已有的主库")
    trial = registration(spec)
    if not has_trial(main):
        ledger = TrialLedger(db_url=f"sqlite:///{main.resolve().as_posix()}")
        try:
            ledger.add(trial["n"], run_id=trial["run_id"], source=SOURCE)
        finally:
            ledger._engine.dispose()
    # 已登记时，按原主键核对并恢复首个归档事务。
    return dict(trial, registered_total=_recorded_total(main, trial))


def has_trial(main):
    """只读冻结库。停用调度后继续保护已登记的观察组。"""
    with closing(sqlite3.connect(main.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='trial_runs'").fetchone():
            return False
        return bool(db.execute("SELECT 1 FROM trial_runs WHERE source=?", (SOURCE,)).fetchone())


def verify_pair(main, archive):
    """核对复制出的两个文件，验证归档可用性和最后一个决策日以前的所有成熟结果。"""
    from datetime import datetime, timezone
    from tools.research.shadow_report import read_archive, report

    rows, spec = read_archive(archive)
    trial = verify_trial(main, spec)
    days = sorted(d for k, d in rows if k == "prediction")
    if not days or days[0] != spec["first_decision"]:
        raise ValueError("首个影子决策异常")
    if spec["first_input"] != rows["prediction", days[0]]["checked_input"]:
        raise ValueError("首日行情摘要与登记记录有差异")
    if any(k in {"gap", "outcome"} and (("prediction", d) not in rows
           or rows["prediction", d]["exit"] > days[-1]) for k, d in rows):
        raise ValueError("影子标签缺少对应的成熟决策")
    summary = report(archive, days[-1], datetime.now(timezone.utc))
    return dict(run_id=trial["run_id"], n=trial["n"], registered_total=trial["registered_total"],
                main=main.name, first=days[0], last=days[-1],
                decisions=len(days), paired=summary["n"], missing=summary["missing_decisions"],
                due=summary["due_without_label"], manifest_sha=summary["manifest_sha"])


def check_recovered(directory, databases, manifest):
    """恢复前后的研究证据应一致，缺项时返回可记录的具体原因。"""
    from app.tasks.snapshot_manifest import file_state

    items = manifest.get("items", {})
    expected = items.get(ARCHIVE, {})
    binding = manifest.get("shadow")
    actual = directory / ARCHIVE
    mains = [directory / name for name in databases if name != ARCHIVE and has_trial(directory / name)]
    if not (expected or binding or actual.exists() or mains):
        return None
    if not binding or not actual.is_file() or len(mains) != 1:
        raise ValueError("联合恢复缺少影子归档、清单或试验登记")
    if manifest.get("ok") is not True or manifest.get("errors"):
        raise ValueError("影子快照含备份错误")
    if len(databases) != 3 or set(databases) | {"pit_store.zip"} != set(items):
        raise ValueError("影子快照缺少联合恢复项")
    from app.tasks.restore import _file_digests
    expected_pit = items["pit_store.zip"]
    if (directory / "pit_store").is_dir():
        if _file_digests(directory / "pit_store") != expected_pit["files"]:
            raise ValueError("恢复后的 PIT 内容与影子快照清单有差异")
    elif file_state(directory / "pit_store.zip")["sha256"] != expected_pit["sha256"]:
        raise ValueError("影子快照 PIT 归档摘要异常")
    for name in databases:
        f = directory / name
        if file_state(f)["sha256"] != items[f.name]["description"]["sha256"]:
            raise ValueError(f"{f.name} 与影子备份清单的摘要不符")
    if binding != verify_pair(mains[0], actual):
        raise ValueError("恢复后的试验与备份配对记录不符")
    return binding


def check_receipt(root, receipt, start, at):
    """预检读取备份回执时核对实体，兼容登记前的历史备份。"""
    from app.tasks.snapshot_manifest import read_manifest

    if ARCHIVE not in (receipt.get("items") or []) and not (start and at.date().isoformat() > start):
        return
    directory = Path(receipt["snapshot_dir"]).resolve()
    if directory.parent != root.resolve() or not (directory / "pit_store.zip").is_file():
        raise ValueError("影子联合快照路径或 PIT 归档缺失")
    manifest = read_manifest(directory) or {}
    databases = [p.name for p in directory.glob("*.db")] + [ARCHIVE]
    binding = check_recovered(directory, databases, manifest)
    if not binding or (start and binding["first"] != start):
        raise ValueError("影子快照与配置起点有差异")
