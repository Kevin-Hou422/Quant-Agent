"""Exercise the task command line using the same interpreter as Task Scheduler."""
import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.mark.skipif(os.name != "nt", reason="Windows Task Scheduler uses powershell.exe")
def test_logon_task_replays_the_registered_configuration(tmp_path):
    exe = shutil.which("powershell.exe")
    launcher = tmp_path / "startup copy.ps1"
    source = Path(__file__).resolve().parents[3] / "scripts/start_forward.ps1"
    shutil.copyfile(source, launcher)
    # Capture the action and stop before task registration, preflight or service startup.
    capture = r"""
$ErrorActionPreference = 'Stop'
function New-ScheduledTaskAction($Execute,$Argument) {
    [IO.File]::WriteAllText((Join-Path $pwd 'args.txt'), $Argument)
    throw 'captured'
}
try {
    & '.\startup copy.ps1' -RegisterLogonTask -DataDir '.\数据 files' -OpenDExe '.\broker app.exe' -OpenDPort 19001 -ApiPort 18001 -LoginWaitSeconds 17
} catch {
    if ($_.Exception.Message -ne 'captured') { throw }
}
"""
    harness = tmp_path / "capture.ps1"
    harness.write_text(capture, encoding="utf-8-sig")
    subprocess.run([exe, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(harness)],
                   cwd=tmp_path, check=True, timeout=30)
    arguments = (tmp_path / "args.txt").read_text(encoding="utf-8-sig")
    probe = """
param($DataDir,$OpenDExe,[int]$OpenDPort,[int]$ApiPort,[int]$LoginWaitSeconds)
[IO.File]::WriteAllText((Join-Path $PSScriptRoot 'result.json'), ($PSBoundParameters | ConvertTo-Json))
"""
    launcher.write_text(probe, encoding="utf-8-sig")
    subprocess.run(subprocess.list2cmdline([exe]) + " " + arguments, cwd=tmp_path.parent,
                   check=True, timeout=30)
    assert json.loads((tmp_path / "result.json").read_text(encoding="utf-8-sig")) == {
        "DataDir": str(tmp_path / "数据 files"), "OpenDExe": str(tmp_path / "broker app.exe"),
        "OpenDPort": 19001, "ApiPort": 18001, "LoginWaitSeconds": 17,
    }


@pytest.mark.skipif(os.name != "nt", reason="Windows deployment uses powershell.exe")
def test_show_python_resolves_checkout_override_and_rejects_missing_target(tmp_path):
    repo = Path(__file__).resolve().parents[3]
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    launcher = scripts / "start_forward.ps1"
    shutil.copyfile(repo / "scripts" / launcher.name, launcher)
    default = tmp_path / "venv/Scripts/python.exe"
    default.parent.mkdir(parents=True)
    default.touch()
    args = [shutil.which("powershell.exe"), "-NoProfile", "-ExecutionPolicy", "Bypass",
            "-File", str(launcher), "-ShowPython"]

    def run():
        return subprocess.run(args, cwd=tmp_path, capture_output=True, timeout=30)

    def reported_path():
        result = run()
        assert result.returncode == 0, result.stderr
        return os.fsdecode(result.stdout.strip())

    # PowerShell's console encoding varies by host. Compare only the ASCII path suffix.
    assert reported_path().endswith(str(Path("venv/Scripts/python.exe")))
    selected = tmp_path / "deployment env/python.exe"
    selected.parent.mkdir()
    selected.touch()
    pointer = tmp_path / "venv/forward-python.txt"
    pointer.write_text(str(selected), encoding="utf-8")
    assert reported_path().endswith(str(Path("deployment env/python.exe")))
    both = subprocess.run([*args, "-RegisterLogonTask"], capture_output=True, timeout=30)
    assert both.returncode == 0 and both.stdout == run().stdout
    selected.unlink()
    assert run().returncode != 0
    pointer.write_text("relative/python.exe", encoding="utf-8")
    assert run().returncode != 0
