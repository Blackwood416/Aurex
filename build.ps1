param(
    [switch]$RunTests,
    [switch]$RunBench,
    [switch]$Clean,
    [string]$OneApiRoot = $env:ONEAPI_ROOT,
    [string]$Preset = "win-jit"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path

$BuildDir = Join-Path $Root "build"
$PresetsPath = Join-Path $Root "CMakePresets.json"
if (Test-Path $PresetsPath) {
    $PresetsJson = Get-Content -Path $PresetsPath -Raw | ConvertFrom-Json
    $PresetConfig = $PresetsJson.configurePresets | Where-Object { $_.name -eq $Preset } | Select-Object -First 1
    if ($PresetConfig -and $PresetConfig.binaryDir) {
        $ResolvedBinaryDir = $PresetConfig.binaryDir.Replace('${sourceDir}', $Root)
        $BuildDir = [System.IO.Path]::GetFullPath($ResolvedBinaryDir)
    }
}

if ($Clean -and (Test-Path $BuildDir)) {
    Remove-Item -Recurse -Force $BuildDir
}

if (-not [string]::IsNullOrWhiteSpace($OneApiRoot)) {
    $Setvars = Join-Path $OneApiRoot "setvars.bat"
} else {
    $Setvars = "C:\Program Files (x86)\Intel\oneAPI\setvars.bat"
}

if (-not (Test-Path $Setvars)) {
    throw "oneAPI setvars.bat not found at $Setvars. Pass -OneApiRoot <dir> or set the ONEAPI_ROOT environment variable."
}

Push-Location $Root
try {
    $BuildCmd = "call `"$Setvars`" --force >nul 2>&1 && cmake --preset `"$Preset`" && cmake --build --preset `"$Preset`""
    cmd.exe /c $BuildCmd
    if ($LASTEXITCODE -ne 0) {
        throw "Aurex build failed with exit code $LASTEXITCODE"
    }

    if ($RunTests) {
        $TestCmd = "call `"$Setvars`" --force >nul 2>&1 && ctest --preset `"$Preset`""
        cmd.exe /c $TestCmd
        if ($LASTEXITCODE -ne 0) {
            throw "Aurex tests failed with exit code $LASTEXITCODE"
        }
    }

    if ($RunBench) {
        $BenchCmd = "call `"$Setvars`" --force >nul 2>&1 && `"$BuildDir\bench_aurex_mvp.exe`" && `"$BuildDir\bench_aurex_v02.exe`""
        cmd.exe /c $BenchCmd
        if ($LASTEXITCODE -ne 0) {
            throw "Aurex benchmarks failed with exit code $LASTEXITCODE"
        }
    }
} finally {
    Pop-Location
}
