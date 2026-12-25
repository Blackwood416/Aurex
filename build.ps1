param(
    [switch]$RunTests,
    [switch]$RunBench,
    [switch]$Clean
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$BuildDir = Join-Path $Root "build"

if ($Clean -and (Test-Path $BuildDir)) {
    Remove-Item -Recurse -Force $BuildDir
}

$Setvars = "C:\Program Files (x86)\Intel\oneAPI\setvars.bat"
if (-not (Test-Path $Setvars)) {
    throw "oneAPI setvars.bat not found at $Setvars"
}

$OneLine = "call `"$Setvars`" --force >nul 2>&1 && cmake -S `"$Root`" -B `"$BuildDir`" -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build `"$BuildDir`""
cmd.exe /c $OneLine
if ($LASTEXITCODE -ne 0) {
    throw "Aurex build failed with exit code $LASTEXITCODE"
}

if ($RunTests) {
    $TestCmd = "call `"$Setvars`" --force >nul 2>&1 && `"$BuildDir\test_aurex_mvp.exe`" && `"$BuildDir\test_aurex_v02.exe`" && `"$BuildDir\test_gemm_ext.exe`" && `"$BuildDir\test_norm_tensor.exe`" && `"$BuildDir\test_conv_pool.exe`" && `"$BuildDir\test_fp16.exe`" && `"$BuildDir\test_moe_quant.exe`" && `"$BuildDir\test_mlx_quant.exe`" && `"$BuildDir\test_mxfp4.exe`" && `"$BuildDir\test_tier3_eltwise.exe`""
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
