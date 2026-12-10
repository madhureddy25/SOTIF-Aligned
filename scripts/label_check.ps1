# Label check (journal #28): re-measure the 5 s models and the clip-length curve with clean warm-up labels.
#
# Journal #27 found the root cause of the warm-up firing: the training labels let the event band override the
# warm-up, so on 5 s cuts (events ~3 s in) warm-up steps appeared only as positives and the 5 s models learned
# "start of clip = event". The labels now always exclude the warm-up. This script:
#   1. re-scores the step AUC of every context-check run with the fixed labels (no re-scoring of the clips),
#      adding the AUC against negative clips only, to test why v8 dips on 10-20 s cuts;
#   2. re-trains s5 / s5z on the 5 s training cuts with the fixed labels (held-out clips are not in them);
#   3. scores both on 5 s Nexar cuts, full Nexar clips and the Car Crash Dataset.
#
# Rules (set before the run; also in RUN_ON_WINDOWS.md, "Label check"):
#   L1: the 10-20 s dip is a labelling effect (steps before a Nexar event counted as normal driving although the
#       hazard is already building) if v8's AUC against negative clips only is >= 0.85 on the 20 s and 10 s cuts
#   L2: a 5 s model is the better choice for new footage if it beats v8 on CCD by >= 0.05 step AUC while staying
#       within 0.02 of v8 on full Nexar clips
#
# About 30-45 min, resumable. Needs context_check.ps1 and warmup_check.ps1 to have run.
#
#   cd D:\work\sotif-miner
#   conda activate sotif
#   Set-ExecutionPolicy -Scope Process Bypass
#   & D:\work\SOTIF-Aligned\scripts\label_check.ps1
param(
    [string]$NexarRoot = "D:\data\nexar",
    [string]$CcdRoot = "D:\data\ccd",
    [string]$Config = "configs\nexar.yaml",
    [string]$V8 = "runs\nexar_v8\stage1_model_drop_xgb.joblib",
    [string]$Ccd = "runs\ccd",
    [int]$Boot = 1000
)
$ErrorActionPreference = "Stop"
if (-not (Get-Command sotif-miner -ErrorAction SilentlyContinue)) {
    throw "sotif-miner not found: run 'cd D:\work\sotif-miner' and 'conda activate sotif' in this window first"
}
function Run($what) { if ($LASTEXITCODE -ne 0) { throw "$what failed (exit $LASTEXITCODE)" } }
foreach ($p in @($Config, $V8, "runs\ctx_train_5\clips", "runs\ctx_heldout_5\clips", "runs\ctx_heldout_full\clips",
                 "runs\nexar_heldout_v8m\clips", "runs\ctx_heldout_20_v8\clips", "$Ccd\clips")) {
    if (-not (Test-Path $p)) { throw "not found: $p (run context_check.ps1 and warmup_check.ps1 first)" }
}
function Score($run, $model, $out) {
    if (-not (Test-Path "$out\clips")) {
        sotif-miner rescore --run $run --model $model --config $Config --out $out | Out-Null
        Run "rescore $out"
    }
}
function Eval($run, [string[]]$extra) {   # always re-evaluates: the labels changed
    if (Test-Path "$run\metrics.json") {
        $m = Get-Content "$run\metrics.json" -Raw | ConvertFrom-Json
        if ($null -ne $m.step_auc_negative_clips) { Write-Host "  $run already scored"; return }
    }
    sotif-miner nexar-eval --run $run --bootstrap $Boot @extra | Out-Null
    Run "nexar-eval $run"
    Write-Host "  scored $run"
}

Write-Host "`n=== 1. Step AUC with the fixed labels (v8 on every cut length) ===" -ForegroundColor Cyan
foreach ($k in @("full", "20", "10", "5")) { Eval "runs\ctx_heldout_${k}_v8" @("--root", $NexarRoot) }
foreach ($r in @("runs\nexar_heldout_v8m", "runs\ctx_heldout_full_v8m", "runs\ctx_heldout_5_v8m")) { Eval $r @("--root", $NexarRoot) }
Eval "runs\ccd_v8m" @("--dataset", "ccd", "--root", $CcdRoot)

Write-Host "`n=== 2. Re-train the 5 s models with the fixed labels ===" -ForegroundColor Cyan
$s5 = "runs\ctx_train_5\stage1_model_drop_xgb_l.joblib"
$s5z = "runs\ctx_train_5\stage1_model_drop_zonly_xgb_l.joblib"
if (-not (Test-Path $s5)) {
    sotif-miner train-stage1 --run runs\ctx_train_5 --root $NexarRoot --config $Config --drop markers --gbm xgboost --tag drop_xgb_l
    Run "train s5"
}
if (-not (Test-Path $s5z)) {
    sotif-miner train-stage1 --run runs\ctx_train_5 --root $NexarRoot --config $Config --drop markers --gbm xgboost --no-raw --tag drop_zonly_xgb_l
    Run "train s5z"
}

Write-Host "`n=== 3. The re-trained models on Nexar and the Car Crash Dataset ===" -ForegroundColor Cyan
foreach ($m in @(@("s5l", $s5), @("s5zl", $s5z))) {
    foreach ($k in @("5", "full")) {
        Score "runs\ctx_heldout_$k" $m[1] "runs\ctx_heldout_${k}_$($m[0])"
        Eval "runs\ctx_heldout_${k}_$($m[0])" @("--root", $NexarRoot)
    }
    Score $Ccd $m[1] "runs\ccd_$($m[0])"
    Eval "runs\ccd_$($m[0])" @("--dataset", "ccd", "--root", $CcdRoot)
}

Write-Host "`n=== Results ===" -ForegroundColor Cyan
sotif-miner metrics-table --out-json runs\label_check.json `
    "held-out, v8 masked=runs\nexar_heldout_v8m" `
    "Nexar full, v8=runs\ctx_heldout_full_v8" "Nexar 20 s, v8=runs\ctx_heldout_20_v8" `
    "Nexar 10 s, v8=runs\ctx_heldout_10_v8" "Nexar 5 s, v8=runs\ctx_heldout_5_v8" `
    "Nexar full, v8 masked=runs\ctx_heldout_full_v8m" "Nexar full, s5=runs\ctx_heldout_full_s5l" `
    "Nexar full, s5z=runs\ctx_heldout_full_s5zl" `
    "Nexar 5 s, v8 masked=runs\ctx_heldout_5_v8m" "Nexar 5 s, s5=runs\ctx_heldout_5_s5l" `
    "Nexar 5 s, s5z=runs\ctx_heldout_5_s5zl" `
    "CCD, v8 masked=runs\ccd_v8m" "CCD, s5=runs\ccd_s5l" "CCD, s5z=runs\ccd_s5zl"
Run "metrics-table"
Write-Host "`nAll done. Send me everything from '=== 2.' to the end." -ForegroundColor Green
