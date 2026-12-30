"""研究归档与主库、调度库、PIT 联合恢复。"""
from pathlib import Path

from tools.research import aum_registration as pair, shadow_registration as shadow

ARCHIVES = (shadow.ARCHIVE, pair.FILENAME)


def configured_start(settings, main, field):
    """部署起点属于对应主库。另行指定的演练源按自己的登记及归档取快照。"""
    from app.tasks.backup import _sqlite_path_from_url
    configured = _sqlite_path_from_url(getattr(settings, "database_url", ""))
    if configured and main.resolve() == configured.resolve():
        return getattr(settings, field, "")
    return ""


def backup_pair(main, scheduler, snap, manifest, result, start):
    from datetime import datetime, timezone
    from app.tasks.backup import snapshot_sqlite, _manifest_item
    from app.core.data_engine.market_calendar import last_closed_session

    frozen = snap / main.name
    path = main.with_name(pair.FILENAME)
    due = start and str(last_closed_session(datetime.now(timezone.utc)).date()) >= start
    if not (path.exists() or pair.has_trial(frozen) or due):
        return
    if not scheduler or scheduler.name not in result.items or "pit_store.zip" not in result.items:
        raise ValueError("资金试验联合快照要求调度库及 PIT")
    if path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError("资金试验账本缺失或路径异常")
    dest = snap / path.name
    result.bytes_written += snapshot_sqlite(path, dest)
    result.items.append(path.name)
    manifest["items"][path.name] = _manifest_item(path, dest)
    evidence = pair.binding(frozen, dest)
    if start and start != evidence["first"]:
        raise ValueError("资金试验起点与备份有差异")
    manifest["aum_pair"] = evidence


def check_recovered(directory, databases, manifest):
    from app.tasks.snapshot_manifest import file_state
    from app.tasks.restore import _file_digests

    items = manifest.get("items", {})
    bindings = {}
    primary = [directory / name for name in databases if name.endswith(".db")]
    for key, archive, registered, verify in (
        ("shadow", shadow.ARCHIVE, shadow.has_trial, shadow.verify_pair),
        ("aum_pair", pair.FILENAME, pair.has_trial, pair.binding),
    ):
        actual = directory / archive
        mains = [p for p in primary if registered(p)]
        if not (archive in items or key in manifest or actual.exists() or mains):
            continue
        if (not actual.is_file() or actual.is_symlink() or len(mains) != 1 or archive not in databases
                or not manifest.get(key) or manifest[key] != verify(mains[0], actual)):
            raise ValueError(f"{key} 联合恢复缺少对应的归档、清单或主库登记")
        bindings[key] = manifest[key]
    if not bindings:
        return {}
    if manifest.get("ok") is not True or manifest.get("errors"):
        raise ValueError("研究快照含备份错误")
    if (len(primary) != 2 or len(databases) != 2 + len(bindings)
            or set(databases) | {"pit_store.zip"} != set(items)):
        raise ValueError("研究快照缺少联合恢复项")
    expected_pit = items["pit_store.zip"]
    if (directory / "pit_store").is_dir():
        if _file_digests(directory / "pit_store") != expected_pit["files"]:
            raise ValueError("恢复后的 PIT 与研究快照清单有差异")
    elif file_state(directory / "pit_store.zip")["sha256"] != expected_pit["sha256"]:
        raise ValueError("研究快照 PIT 归档摘要异常")
    for name in databases:
        if file_state(directory / name)["sha256"] != items[name]["description"]["sha256"]:
            raise ValueError(f"{name} 与研究快照清单的摘要有差异")
    return bindings


def check_receipt(root, receipt, settings, at):
    from app.tasks.snapshot_manifest import read_manifest

    starts = dict(shadow=getattr(settings, "shadow_start_session", ""),
                  aum_pair=getattr(settings, "aum_pair_start_session", ""))
    due = {key for key, start in starts.items() if start and at.date().isoformat() > start}
    if not (set(ARCHIVES).intersection(receipt.get("items") or []) or due):
        return
    directory = Path(receipt["snapshot_dir"]).resolve()
    if directory.parent != root.resolve() or not (directory / "pit_store.zip").is_file():
        raise ValueError("研究联合快照路径或 PIT 归档缺失")
    manifest = read_manifest(directory) or {}
    databases = [p.name for p in directory.glob("*.db")] + [a for a in ARCHIVES if (directory / a).is_file()]
    bindings = check_recovered(directory, databases, manifest)
    if (not bindings or not due.issubset(bindings)
            or set(receipt["items"]) != set(manifest["items"])
            or any(starts[k] and v["first"] != starts[k] for k, v in bindings.items())):
        raise ValueError("研究快照与归档起点或回执有差异")
