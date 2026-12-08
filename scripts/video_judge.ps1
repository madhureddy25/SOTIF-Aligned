# Native-video VLM judge (journal #23): does a small video model, watching the whole clip, agree with the human
# reviewer better than the old still-frame judge - and could it work as a second-stage filter on flagged windows?
#
# Uses the 233 blindly human-reviewed clips (runs\nexar_heldout_v6_drop\review_clips). No training, no held-out
# clips touched. The judge never sees telemetry or which arm a clip came from.
#
#   Step 0: pip install -e ".[video]"  (transformers; your CUDA torch is kept)
#   Step 1 (~15-25 min, ~4.5 GB download once): Qwen3-VL-2B, bf16, whole clip at 4 frames/s
#   Step 2 (~20-30 min, ~8 GB download once; skip with -Skip4B): Qwen3-VL-4B in 4-bit (needs bitsandbytes)
#   Step 3: score human vs old still-frame judge vs video judges (kappa, arms, second-stage filter)
# Resumable: each judge writes its own CSV and continues from it.
#
#   cd D:\work\sotif-miner
#   conda activate sotif
#   Set-ExecutionPolicy -Scope Process Bypass
#   & D:\work\SOTIF-Aligned\scripts\video_judge.ps1
param(
    [string]$Run = "runs\nexar_heldout_v6_drop",
    [double]$Fps = 4,
    [int]$MaxFrames = 32,
    [switch]$Skip4B
)
$ErrorActionPreference = "Stop"
if (-not (Get-Command sotif-miner -ErrorAction SilentlyContinue)) {
    throw "sotif-miner not found: run 'conda activate sotif' in this window, then start the script with & (see the header)"
}
if (-not (Test-Path "$Run\review_clips")) { throw "not found: $Run\review_clips (run from D:\work\sotif-miner)" }
$Repo = Split-Path $PSScriptRoot -Parent
function Run($what) { if ($LASTEXITCODE -ne 0) { throw "$what failed (exit $LASTEXITCODE)" } }

$human = Join-Path $Repo "results\review\review_answers_Reddy.csv"
$old = "$Run\review_judge.csv"
if (-not (Test-Path $old)) { $old = Join-Path $Repo "results\review\review_judge.csv" }
$key = "$Run\review_key.json"
if (-not (Test-Path $key)) { Copy-Item (Join-Path $Repo "results\review\review_key.json") $key }

Write-Host "`n=== Step 0: install the video extra ===" -ForegroundColor Cyan
pip install -q -e "$Repo[video]"
Run "pip install"
python -c "import torch; assert torch.cuda.is_available(), 'torch has no CUDA'; print('GPU:', torch.cuda.get_device_name(0))"
Run "CUDA check"

Write-Host "`n=== Step 1: Qwen3-VL-2B watches each clip (bf16) ===" -ForegroundColor Cyan
$v2 = "$Run\review_judge_video_2b.csv"
sotif-miner review-judge --run $Run --video-model Qwen/Qwen3-VL-2B-Instruct --fps $Fps --max-frames $MaxFrames --out $v2
Run "video judge 2B"
$answers = @("--answers", $human, "--answers", $old, "--answers", $v2)

if (-not $Skip4B) {
    Write-Host "`n=== Step 2: Qwen3-VL-4B watches each clip (4-bit) ===" -ForegroundColor Cyan
    $v4 = "$Run\review_judge_video_4b.csv"
    try {
        pip install -q "bitsandbytes>=0.45"
        Run "pip install bitsandbytes"
        sotif-miner review-judge --run $Run --video-model Qwen/Qwen3-VL-4B-Instruct --fps $Fps --max-frames $MaxFrames --load-4bit --out $v4
        Run "video judge 4B"
    } catch {
        Write-Host "4B step failed ($_); scoring what finished." -ForegroundColor Yellow
    }
    if (Test-Path $v4) { $answers += @("--answers", $v4) }
}

Write-Host "`n=== Step 3: human vs old still-frame judge vs video judges ===" -ForegroundColor Cyan
sotif-miner review-score --run $Run @answers --out-json runs\review_scores_video.json
Run "review-score"
Write-Host "`nAll done. Send me the output above (from Step 1's last 'judged' line to the end)." -ForegroundColor Green
