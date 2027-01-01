"""Windows 主机巡检。与调度器分进程。仅采集主机状态，按显式开关请求 OneDrive 正常重启。"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import time
from datetime import datetime, timezone

GIB = 1024**3
GAP = 12 * 60  # 五分钟一拍，容许一次短暂延迟
COOLDOWN = 3600
SCRIPT = Path(__file__).resolve().parent

# PowerShell 只返回本会话的客户端身份及内存计数。进程参数、账户与文件名留在本机。
_COUNTERS = r"""
$ErrorActionPreference='Stop'
$m=Get-CimInstance Win32_OperatingSystem
$session=(Get-Process -Id $PID).SessionId
$p=@(Get-Process -Name OneDrive -ErrorAction SilentlyContinue | Where-Object SessionId -eq $session)
$o=$p | Sort-Object PrivateMemorySize64 -Descending | Select-Object -First 1
[pscustomobject]@{
  physical=[long]$m.FreePhysicalMemory*1024
  commit=[long]$m.FreeVirtualMemory*1024
  disk=[IO.DriveInfo]::new($env:SystemDrive).AvailableFreeSpace
  clients=$p.Count
  helpers=@(Get-Process -Name OneDrive.Sync.Service -ErrorAction SilentlyContinue | Where-Object SessionId -eq $session).Count
  private=if($o){$o.PrivateMemorySize64}else{0}
  identity=if($o){"$($o.Id)-$($o.StartTime.ToFileTimeUtc())"}else{''}
} | ConvertTo-Json -Compress
"""

# 仅请求当前用户、同一个已签名客户端正常退出。独立于用户上次打开的文件或窗口。
_RESTART = r"""
$ErrorActionPreference='Stop'
$session=(Get-Process -Id $PID).SessionId
function Get-SyncClient {
    Get-Process -Name OneDrive -ErrorAction SilentlyContinue | Where-Object SessionId -eq $session
}
$p=@(Get-SyncClient)
if($p.Count -ne 1){throw 'ambiguous sync process'}
$o=$p[0]
$exe=Join-Path $env:ProgramFiles 'Microsoft OneDrive\OneDrive.exe'
if($o.Path -ne $exe -or "$($o.Id)-$($o.StartTime.ToFileTimeUtc())" -ne $env:QA_WATCH_TARGET -or
   $o.PrivateMemorySize64 -lt 4GB){throw 'sync process changed'}
$s=Get-AuthenticodeSignature -LiteralPath $exe
if($s.Status -ne 'Valid' -or $s.SignerCertificate.Subject -notmatch '^CN=Microsoft Corporation,'){throw 'signature'}
Start-Process -FilePath $exe -ArgumentList '/shutdown' -WindowStyle Hidden
if(-not $o.WaitForExit(90000)){throw 'shutdown timeout'}
Start-Sleep -Seconds 3
if(-not (Get-SyncClient)){Start-Process -FilePath $exe -ArgumentList '/background' -WindowStyle Hidden}
Start-Sleep -Seconds 10
if(-not (Get-SyncClient | Where-Object Path -eq $exe)){throw 'start failed'}
"""


def powershell(script, seconds, target=""):
    exe = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    return subprocess.run([str(exe), "-NoProfile", "-NonInteractive", "-Command", script],
                          env=dict(os.environ, QA_WATCH_TARGET=target), timeout=seconds,
                          capture_output=True, check=True, creationflags=subprocess.CREATE_NO_WINDOW).stdout


def helper(name):
    # 安装时复制产品的电源与桌面通知模块，运行时只依赖标准库。
    file = SCRIPT / (name + ".py")
    if not file.exists():
        base = SCRIPT.parent / "backend/app/core"
        file = (base if name == "host_power" else base / "alerting") / file.name
    spec = importlib.util.spec_from_file_location(name, file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sample(port):
    data = json.loads(powershell(_COUNTERS, 30))
    power = helper("host_power")
    data["ac"] = power.power_status()["ac"]
    data["power"] = power.power_settings()
    if port:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=2):
                data["opend"] = True
        except OSError:
            data["opend"] = False
    return data


def evaluate(data, prev, now, manage, expect_off=False):
    if manage and expect_off:
        raise ValueError("conflicting OneDrive modes")
    flags = []
    gap = now - prev.get("at", now)
    if gap < 0 or gap > GAP:
        flags.append("sampling_gap")
    if data["ac"] is not True or any(data["power"].get(k) != 0 for k in ("standby_idle_s", "hibernate_idle_s", "lid_action")):
        flags.append("power")
    for key, floor in (("physical", 3 * GIB), ("commit", 8 * GIB), ("disk", 10 * GIB)):
        if data[key] < floor:
            flags.append("low_" + key)
    if data.get("opend") is False:
        flags.append("opend_unreachable")
    if manage and not data["clients"]:
        flags.append("sync_missing")
    if expect_off and (data["clients"] or data["helpers"]):
        flags.append("sync_running")
    high = data["private"] >= 4 * GIB
    if high:
        flags.append("sync_memory")
        if data["private"] >= 8 * GIB:
            flags.append("sync_memory_critical")
    # 两次独立采样同一进程持续超限才处理。重启期间即使脚本中断也保留冷却时间。
    restart = (manage and high and data["clients"] == 1 and bool(data["identity"])
               and 180 <= gap <= GAP and prev.get("identity") == data["identity"]
               and prev.get("private", 0) >= 4 * GIB
               and now - prev.get("last_attempt", -COOLDOWN) >= COOLDOWN)
    return flags, restart


def save(root, state):
    tmp = root / "current.tmp"
    tmp.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    tmp.replace(root / "current.json")


def window_flags(path, now):
    """按带时区的计划逐个查回执。提醒只核对是否落盘，业务验收另按原始记录判定。"""
    flags = []
    for item in json.loads(path.read_text(encoding="utf-8-sig")):
        start, due, end = [datetime.fromisoformat(item[k]) for k in ("start", "due", "end")]
        cutoff = datetime.fromisoformat(item["cutoff"]) if "cutoff" in item else end
        if not all(t.tzinfo for t in (start, due, end, cutoff)) or not (start < due <= cutoff <= end and due < end):
            raise ValueError("invalid window")
        if not due.timestamp() <= now < end.timestamp():
            continue
        directory = Path(item["root"])
        patterns = item["files"]
        if not isinstance(patterns, list) or not patterns:
            raise ValueError("empty file list")
        # 一轮采样的多个文件须来自同一个结果目录，避免跨重试拼成完整回执。
        batches = None
        for pattern in patterns:
            found = set()
            for match in directory.glob(pattern):
                try:
                    record = json.loads(match.read_text(encoding="utf-8-sig"))
                    stamp = datetime.fromisoformat(record["at"])
                    if (stamp.tzinfo and start.timestamp() <= stamp.timestamp() <= now
                            and stamp.timestamp() < cutoff.timestamp()):
                        found.add(match.parent)
                except (OSError, KeyError, TypeError, ValueError):
                    continue
            batches = found if batches is None else batches.intersection(found)
        if not batches:
            flags.append("missing_" + item["name"])
    return flags


def run(root, port, manage, clock=time.time, collect=sample, restart=None, notify=None, windows=None, *, expect_off=False):
    if manage and expect_off:
        raise ValueError("conflicting OneDrive modes")
    root.mkdir(parents=True, exist_ok=True)
    current = root / "current.json"
    now = int(clock())
    prev = {}
    faults = []
    if current.exists():
        try:
            prev = json.loads(current.read_text(encoding="utf-8"))
            if (not isinstance(prev, dict) or not isinstance(prev.get("at"), int)
                    or not all(isinstance(prev.get(k, 0), int) for k in ("notified", "last_attempt", "private"))
                    or not isinstance(prev.get("flags", []), list)
                    or not all(isinstance(k, str) for k in prev.get("flags", []))):
                raise ValueError
        except (ValueError, OSError):
            prev = {}
            faults.append("state_error")
    mode = "off" if expect_off else "managed" if manage else "observe"
    state = dict(at=now, sync_mode=mode, last_attempt=prev.get("last_attempt", 0), notified=prev.get("notified", 0))
    try:
        state.update(collect(port))
        flags, act = evaluate(state, prev, now, manage, expect_off)
        faults.extend(flags)
    except Exception as exc:
        faults.append("sample_error")
        state["error"] = type(exc).__name__
        act = False
    if windows is not None:
        try:
            faults.extend(window_flags(windows, now))
        except (ValueError, KeyError, TypeError, OSError, NotImplementedError):
            faults.append("window_config_error")
    if act:
        state.update(last_attempt=now, action="restart_requested")
        save(root, state)
        try:
            if restart is None:
                powershell(_RESTART, 140, state["identity"])
            else:
                restart(state["identity"])
            state["action"] = "restarted"
        except Exception as exc:
            state["error"] = type(exc).__name__
            # 仅保存固定错误类型，避开原始 PowerShell 输出中的本机路径。
            if isinstance(exc, subprocess.CalledProcessError):
                stderr = exc.stderr or b""
                if isinstance(stderr, bytes):
                    stderr = stderr.decode("ascii", errors="ignore")
                for reason in ("shutdown timeout", "start failed", "sync process changed", "signature"):
                    if reason in stderr:
                        state["error"] = reason.replace(" ", "_")
                        break
            faults.append("restart_failed")
    state["flags"] = faults
    if faults and (set(faults) - set(prev.get("flags", [])) or not state["notified"] or now - state["notified"] >= COOLDOWN):
        try:
            show = notify or helper("desktop_notifier").notify
            show("Quant Agent 主机巡检", "、".join(faults) + "。请核对主机日志与下一交易窗口。")
            state.update(delivery="handed_to_os", notified=now)
        except Exception:
            state.update(delivery="failed", notified=0)
    save(root, state)
    day = datetime.fromtimestamp(now, timezone.utc).date()
    with (root / f"{day}.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps(state, ensure_ascii=False) + "\n")
    return state


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--opend-port", type=int)
    parser.add_argument("--windows", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--manage-onedrive", action="store_true")
    modes.add_argument("--expect-onedrive-off", action="store_true")
    args = parser.parse_args()
    result = run(args.logs, args.opend_port, args.manage_onedrive, windows=args.windows,
                 expect_off=args.expect_onedrive_off)
    print(json.dumps(result))
    raise SystemExit(1 if result["flags"] else 0)
