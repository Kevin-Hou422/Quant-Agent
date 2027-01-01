# Run once from the deployment checkout. Task Scheduler uses the local, hash-checked copy.
[CmdletBinding(DefaultParameterSetName="Observe")]
param(
    [Parameter(Mandatory=$true)][string]$Python,
    [string]$Directory = "$env:LOCALAPPDATA\QuantAgentHost",
    [ValidateRange(0,65535)][int]$OpenDPort = 0,
    [string]$WindowsFile,
    [Parameter(ParameterSetName="Managed")][switch]$ManageOneDrive,
    [Parameter(ParameterSetName="Paused")][switch]$ExpectOneDriveOff
)
$ErrorActionPreference = 'Stop'
$Python = (Resolve-Path -LiteralPath $Python).ProviderPath
$Directory = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Directory)
if ($Directory -match '(?i)\\OneDrive[^\\]*(\\|$)' -or $Directory.StartsWith('\\')) {
    throw 'Choose a local directory outside OneDrive.'
}
$task = 'QuantAgentHostWatch'
if (Get-ScheduledTask -TaskName $task -ErrorAction SilentlyContinue) {
    throw 'Task already installed. Check its action before replacing it.'
}
$files = @(
    "$PSScriptRoot\host_watch.py",
    "$PSScriptRoot\..\backend\app\core\host_power.py",
    "$PSScriptRoot\..\backend\app\core\alerting\desktop_notifier.py"
)
if ($WindowsFile) {
    $null = Get-Content -LiteralPath $WindowsFile -Raw -Encoding UTF8 | ConvertFrom-Json
    $files += $WindowsFile
}
if (Test-Path -LiteralPath $Directory) { throw "Choose a new directory for the installed files: $Directory" }
$null = New-Item -ItemType Directory -Path $Directory
$checks = @()
foreach ($file in $files) {
    $name = if ($file -eq $WindowsFile) { 'windows.json' } else { Split-Path -Leaf $file }
    $target = Join-Path $Directory $name
    Copy-Item -LiteralPath $file -Destination $target
    $hash = (Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash
    if ((Get-FileHash -LiteralPath $target).Hash -ne $hash) { throw "Copy mismatch: $name" }
    $checks += "if((Get-FileHash -LiteralPath '$name').Hash -ne '$hash'){exit 9}"
}
$argsList = @('-I','-B','-X','utf8','host_watch.py','--logs','logs')
if ($OpenDPort) { $argsList += @('--opend-port',"$OpenDPort") }
if ($ManageOneDrive) { $argsList += '--manage-onedrive' }
if ($ExpectOneDriveOff) { $argsList += '--expect-onedrive-off' }
if ($WindowsFile) { $argsList += @('--windows','windows.json') }
$exe = $Python.Replace("'","''")
$command = '$ErrorActionPreference = ''Stop'';' + ($checks -join ';') + "; & '$exe' " + ($argsList -join ' ') + ';exit $LASTEXITCODE'
$action = New-ScheduledTaskAction -Execute "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe" -WorkingDirectory $Directory -Argument ('-NoProfile -NonInteractive -WindowStyle Hidden -Command "' + $command + '"')
$who = [Security.Principal.WindowsIdentity]::GetCurrent().Name
$principal = New-ScheduledTaskPrincipal -UserId $who -LogonType Interactive -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Minutes 4) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
$timer = New-ScheduledTaskTrigger -Once -At (Get-Date).AddSeconds(25) -RepetitionInterval (New-TimeSpan -Minutes 5)
$login = New-ScheduledTaskTrigger -AtLogOn -User $who
Register-ScheduledTask -TaskName $task -Action $action -Trigger @($timer,$login) -Principal $principal -Settings $settings -Description 'Quant Agent host health and receipt monitoring. No trading permissions.'
