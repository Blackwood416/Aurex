param(
    [switch]$RunTests,
    [switch]$RunBench,
    [switch]$Clean,
    [string]$Preset = "win-jit",
    [string]$BuildDir = "",
    [string]$OneApiRoot = "",
    [int]$Jobs = 0,
    [string[]]$Targets = @()
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$CliScript = Join-Path $Root "scripts\aurex.py"

if (-not (Test-Path $CliScript)) {
    throw "Aurex CLI not found at $CliScript"
}

if (-not $OneApiRoot) {
    if ($env:ONEAPI_ROOT) {
        $OneApiRoot = $env:ONEAPI_ROOT
    } elseif (Test-Path "C:\Program Files (x86)\Intel\oneAPI\setvars.bat") {
        $OneApiRoot = "C:\Program Files (x86)\Intel\oneAPI"
    }
}

$PythonExe = $null
$PythonPrefix = @()
foreach ($candidate in @("python3", "python", "py")) {
    $cmd = Get-Command $candidate -ErrorAction SilentlyContinue
    if ($cmd) {
        $PythonExe = $cmd.Source
        if ($candidate -eq "py") {
            $PythonPrefix = @("-3")
        }
        break
    }
}
if (-not $PythonExe) {
    throw "Python 3 not found in PATH. Install Python 3 to run build.ps1 / scripts/aurex.py."
}

function Invoke-AurexCli {
    param([string[]]$SubArgs)
    $allArgs = @() + $PythonPrefix + @($CliScript) + $SubArgs
    & $PythonExe @allArgs
    if ($LASTEXITCODE -ne 0) {
        throw "scripts/aurex.py $($SubArgs[0]) failed with exit code $LASTEXITCODE"
    }
}

$CommonArgs = @("--preset", $Preset)
if ($BuildDir) {
    $CommonArgs += @("--build-dir", $BuildDir)
}
if ($OneApiRoot) {
    $CommonArgs += @("--oneapi-root", $OneApiRoot)
}

$BuildArgs = @("build") + $CommonArgs
if ($Clean) {
    $BuildArgs += "--clean"
}
if ($Jobs -gt 0) {
    $BuildArgs += @("--jobs", "$Jobs")
}
if ($Targets -and $Targets.Count -gt 0) {
    $BuildArgs += @("--targets") + $Targets
}

Invoke-AurexCli -SubArgs $BuildArgs

if ($RunTests) {
    Invoke-AurexCli -SubArgs (@("test") + $CommonArgs)
}

if ($RunBench) {
    Invoke-AurexCli -SubArgs (@("bench") + $CommonArgs)
}
