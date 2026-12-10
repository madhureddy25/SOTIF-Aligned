# Warm-up check (journal #27): do the learned models fire at clip starts, and what changes once they cannot?
#
# Journal #26 found that the models trained on 5 s cuts flag 100% of clips at every threshold: the learned score
# was never masked inside the 2 s warm-up, where the model was never trained. The code now scores warm-up steps
# 0. This script measures where false windows start before the fix, then re-scores everything with it.
#
#   1. Where do false windows start (before the fix)? v8 on the 200 held-out clips, and s5 on 5 s cuts.
#   2. v8 with the warm-up mask on the held-out clips (same model, same features): recall, false windows/min.
#   3. Re-train s5 / s5z on the 5 s training cuts so their thresholds are chosen without warm-up windows.
#   4. Every model, masked, on 5 s Nexar cuts, full Nexar clips and the Car Crash Dataset.
#
# Rules (set before the run; also in RUN_ON_WINDOWS.md, "Warm-up check"):
#   W1: warm-up firing is confirmed if >= 90% of s5's false windows on 5 s cuts start in the first 2 s
#   W2: v8 has a start-up effect if its false-window rate on held-out negatives is >= 2x higher at 2-10 s than
#       after 10 s (z-scores whose 10 s baseline is still short)
#   W3: the mask is kept if, on the held-out clips, v8's false windows/min drop and recall drops by <= 0.02
#
# About 30-45 min (CPU, training on the GPU). Resumable.
#
#   cd D:\work\sotif-miner
#   conda activate sotif
#   Set-ExecutionPolicy -Scope Process Bypass
#   & D:\work\SOTIF-Aligned\scripts\warmup_check.ps1
param(
    [string]$NexarRoot = "D:\data\nexar",
    [string]$CcdRoot = "D:\data\ccd",
    [string]$Config = "configs\nexar.yaml",
    [string]$V8 = "runs\nexar_v8\stage1_model_drop_xgb.joblib",
    [string]$HeldoutV8 = "runs\nexar_heldout_v8",          # held-out clips as scored for the reported numbers
    [string]$Ccd = "runs\ccd",
    [int]$Boot = 1000
)
$ErrorActionPreference = "Stop"
if (-not (Get-Command sotif-miner -ErrorAction SilentlyContinue)) {
    throw "sotif-miner not found: run 'cd D:\work\sotif-miner' and 'conda activate sotif' in this window first"
}
function Run($what) { if ($LASTEXITCODE -ne 0) { throw "$what failed (exit $LASTEXITCODE)" } }
foreach ($p in @($Config, $V8, "$HeldoutV8\clips", "runs\ctx_train_5\clips", "runs\ctx_heldout_5\clips",
                 "runs\ctx_heldout_full\clips", "runs\ctx_heldout_5_s5\clips", "$Ccd\clips")) {
    if (-not (Test-Path $p)) { throw "not found: $p (run context_check.ps1 first, from D:\work\sotif-miner)" }
}
function Score($run, $model, $out) {
    if (-not (Test-Path "$out\clips")) {
        sotif-miner rescore --run $run --model $model --config $Config --out $out | Out-Null
        Run "rescore $out"
    }
}
function Eval($run, [string[]]$extra) {
    if (Test-Path "$run\metrics.json") { Write-Host "  $run already scored"; return }
    sotif-miner nexar-eval --run $run --bootstrap $Boot @extra | Out-Null
    Run "nexar-eval $run"
    Write-Host "  scored $run"
}

Write-Host "`n=== 1. Where false windows start, before the fix ===" -ForegroundColor Cyan
sotif-miner window-onsets --run $HeldoutV8 --root $NexarRoot --edges "2,10,20"
Run "onsets v8"
sotif-miner window-onsets --run runs\ctx_heldout_5_s5 --root $NexarRoot --edges "2"
Run "onsets s5"

Write-Host "`n=== 2. v8 with the warm-up mask, 200 held-out clips ===" -ForegroundColor Cyan
Score $HeldoutV8 $V8 "runs\nexar_heldout_v8m"
Eval "runs\nexar_heldout_v8m" @("--root", $NexarRoot)
sotif-miner window-onsets --run runs\nexar_heldout_v8m --root $NexarRoot --edges "2,10,20"
Run "onsets v8m"

Write-Host "`n=== 3. Re-train the 5 s models (thresholds chosen without warm-up windows) ===" -ForegroundColor Cyan
$s5 = "runs\ctx_train_5\stage1_model_drop_xgb_m.joblib"
$s5z = "runs\ctx_train_5\stage1_model_drop_zonly_xgb_m.joblib"
if (-not (Test-Path $s5)) {
    sotif-miner train-stage1 --run runs\ctx_train_5 --root $NexarRoot --config $Config --drop markers --gbm xgboost --tag drop_xgb_m
    Run "train s5"
}
if (-not (Test-Path $s5z)) {
    sotif-miner train-stage1 --run runs\ctx_train_5 --root $NexarRoot --config $Config --drop markers --gbm xgboost --no-raw --tag drop_zonly_xgb_m
    Run "train s5z"
}

Write-Host "`n=== 4. Every model, masked ===" -ForegroundColor Cyan
foreach ($m in @(@("v8m", $V8), @("s5m", $s5), @("s5zm", $s5z))) {
    foreach ($k in @("5", "full")) {
        Score "runs\ctx_heldout_$k" $m[1] "runs\ctx_heldout_${k}_$($m[0])"
        Eval "runs\ctx_heldout_${k}_$($m[0])" @("--root", $NexarRoot)
    }
    Score $Ccd $m[1] "runs\ccd_$($m[0])"
    Eval "runs\ccd_$($m[0])" @("--dataset", "ccd", "--root", $CcdRoot)
}
sotif-miner window-onsets --run runs\ctx_heldout_full_s5zm --root $NexarRoot --edges "2,10,20"
Run "onsets s5zm"

Write-Host "`n=== Results ===" -ForegroundColor Cyan
sotif-miner metrics-table --out-json runs\warmup_check.json `
    "held-out, v8 (reported)=$HeldoutV8" "held-out, v8 masked=runs\nexar_heldout_v8m" `
    "Nexar full, v8 masked=runs\ctx_heldout_full_v8m" "Nexar full, s5 masked=runs\ctx_heldout_full_s5m" `
    "Nexar full, s5z masked=runs\ctx_heldout_full_s5zm" `
    "Nexar 5 s, v8 masked=runs\ctx_heldout_5_v8m" "Nexar 5 s, s5 masked=runs\ctx_heldout_5_s5m" `
    "Nexar 5 s, s5z masked=runs\ctx_heldout_5_s5zm" `
    "CCD, v8 masked=runs\ccd_v8m" "CCD, s5 masked=runs\ccd_s5m" "CCD, s5z masked=runs\ccd_s5zm"
Run "metrics-table"
Write-Host "`nAll done. Send me everything from '=== 1.' to the end." -ForegroundColor Green
