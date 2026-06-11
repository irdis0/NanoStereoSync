# NanoStereoSync 一键合成脚本
# 用法：把 left.MP4 / right.MP4 放入 samples 文件夹后运行本脚本

param(
    [string]$Left = "",
    [string]$Right = "",
    [string]$Output = ""
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $Root

if (-not $Left)  { $Left  = Join-Path $Root "samples\left.MP4" }
if (-not $Right) { $Right = Join-Path $Root "samples\right.MP4" }
if (-not $Output) { $Output = Join-Path $Root "samples\output_sbs.mp4" }

if (-not (Test-Path $Left)) {
    Write-Host "错误：找不到左眼视频: $Left" -ForegroundColor Red
    Write-Host "请将 left.MP4 放入 samples 文件夹，或用参数指定路径。" -ForegroundColor Yellow
    exit 1
}
if (-not (Test-Path $Right)) {
    Write-Host "错误：找不到右眼视频: $Right" -ForegroundColor Red
    Write-Host "请将 right.MP4 放入 samples 文件夹，或用参数指定路径。" -ForegroundColor Yellow
    exit 1
}

Write-Host "=== 分析同步 ===" -ForegroundColor Cyan
python -m nanostereo_sync $Left $Right --mode analyze
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`n=== 开始合成 SBS ===" -ForegroundColor Cyan
python -m nanostereo_sync $Left $Right --mode render -o $Output --height 1080 --codec hevc_nvenc
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`n完成！输出: $Output" -ForegroundColor Green
