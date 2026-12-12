# Mixed-length check (journal #29): one Stage-1 model for long clips AND short / new footage.
#
# Journal #28 left two models: v8 (trained on full 40 s clips) keeps the fewest false windows on Nexar
# (1.95 / min at recall 0.93) but falls to step AUC 0.59 on the 5 s Car Crash Dataset (CCD) and to 0.55-0.61 on
# 10-20 s cuts; s5z (trained on 5 s cuts) reaches 0.73 on CCD but costs false windows on full clips (3.02 / min).
# This script trains ONE model on the training clips at every length - full, 20 s, 10 s and 5 s cuts of the same
# 1,300 clips (held-out clips excluded by --exclude; CV folds keep all cuts of a clip together) - in four
# variants: with / without absolute levels (z-only), and with / without length balancing (rows of short cuts
# repeated so each length contributes about equally). Each is scored on the 200 held-out clips at full, 20, 10 and
# 5 s, and on CCD.
#
# Rules (set before the run; also in RUN_ON_WINDOWS.md, "Mixed-length check"):
#   M1 (keeps v8 on long clips): full held-out clips, step AUC >= 0.950 and false windows <= 2.30 / min at
#      recall >= 0.90 (v8 masked: 0.960, 1.95 / min, 0.93; 2.30 = 1.95 + one CI half-width)
#   M2 (keeps the short-clip robustness): CCD step AUC >= 0.711 and 5 s Nexar cuts >= 0.945 (within 0.02 of the
#      best 5 s model: s5z 0.731 on CCD, s5 0.965 on 5 s cuts)
#   M3 (fixes the mid-length dip): 20 s and 10 s cuts step AUC >= 0.85 (v8: 0.55, 0.61)
#   Decision: a model passing M1 and M2 becomes the single default (highest CCD AUC among those that pass);
#   otherwise the v8 / s5z split stays.
#
# About 3-5 h on the laptop (the four CCD re-scores are most of it), resumable: re-run the same line and finished
# steps are skipped. Needs context_check.ps1, warmup_check.ps1 and label_check.ps1 to have run.
#
#   cd D:\work\sotif-miner
#   conda activate sotif
#   Set-ExecutionPolicy -Scope Process Bypass
#   & D:\work\SOTIF-Aligned\scripts\mixed_check.ps1
param(
    [string]$NexarRoot = "D:\data\nexar",
    [string]$CcdRoot = "D:\data\ccd",
    [string]$Config = "configs\nexar.yaml",
    [string]$TrainPerception = "runs\nexar_v4",           # cached perception of the training clips
    [string]$HeldoutPerception = "runs\nexar_heldout",    # cached perception of the 200 held-out clips
    [string]$Ccd = "runs\ccd",
    [int]$Boot = 1000
)
$ErrorActionPreference = "Stop"
if (-not (Get-Command sotif-miner -ErrorAction SilentlyContinue)) {
    throw "sotif-miner not found: run 'cd D:\work\sotif-miner' and 'conda activate sotif' in this window first"
}
function Run($what) { if ($LASTEXITCODE -ne 0) { throw "$what failed (exit $LASTEXITCODE)" } }
foreach ($p in @($Config, "$TrainPerception\perception", "$HeldoutPerception\perception", "$Ccd\clips",
                 "runs\ctx_train_5\clips", "runs\ctx_heldout_full\clips", "runs\ctx_heldout_20\clips",
                 "runs\ctx_heldout_10\clips", "runs\ctx_heldout_5\clips",
                 "runs\ctx_train_5\stage1_model_drop_xgb_l.joblib", "runs\ctx_train_5\stage1_model_drop_zonly_xgb_l.joblib")) {
    if (-not (Test-Path $p)) { throw "not found: $p (run context_check.ps1, warmup_check.ps1 and label_check.ps1 first)" }
}
function Cut($out, $len) {
    if (Test-Path "$out\crop.json") { Write-Host "  $out already cut"; return }
    sotif-miner crop --perception $TrainPerception --root $NexarRoot --out $out --length $len --config $Config --alert --exclude $HeldoutPerception
    Run "crop $out"
}
function Score($run, $model, $out) {
    if (-not (Test-Path "$out\clips")) {
        sotif-miner rescore --run $run --model $model --config $Config --out $out | Out-Null
        Run "rescore $out"
    }
}
function Eval($run, [string[]]$extra) {
    if (Test-Path "$run\metrics.json") {
        $m = Get-Content "$run\metrics.json" -Raw | ConvertFrom-Json
        if ($null -ne $m.step_auc_negative_clips) { Write-Host "  $run already scored"; return }
    }
    sotif-miner nexar-eval --run $run --bootstrap $Boot @extra | Out-Null
    Run "nexar-eval $run"
    Write-Host "  scored $run"
}

Write-Host "`n=== 1. Cut the TRAINING clips to full / 20 / 10 s (5 s cuts exist; held-out clips excluded) ===" -ForegroundColor Cyan
Cut "runs\ctx_train_full" 0
Cut "runs\ctx_train_20" 20
Cut "runs\ctx_train_10" 10

Write-Host "`n=== 2. Train one model on all four lengths, four variants ===" -ForegroundColor Cyan
$variants = [ordered]@{
    "mix"   = @()
    "mixz"  = @("--no-raw")
    "mixb"  = @("--balance-lengths")
    "mixbz" = @("--balance-lengths", "--no-raw")
}
$models = [ordered]@{}
foreach ($v in $variants.Keys) {
    $m = "runs\ctx_train_full\stage1_model_$v.joblib"
    if (-not (Test-Path $m)) {
        Write-Host "`n--- $v ---" -ForegroundColor Cyan
        sotif-miner train-stage1 --run runs\ctx_train_full --add-run runs\ctx_train_20 --add-run runs\ctx_train_10 `
            --add-run runs\ctx_train_5 --root $NexarRoot --config $Config --drop markers --gbm xgboost --tag $v @($variants[$v])
        Run "train $v"
    } else { Write-Host "  $m already trained" }
    $models[$v] = $m
}

Write-Host "`n=== 3. Score every model on the held-out clips (full / 20 / 10 / 5 s) and on CCD ===" -ForegroundColor Cyan
$models["s5"] = "runs\ctx_train_5\stage1_model_drop_xgb_l.joblib"         # 5 s models from #28: add the 20 / 10 s cuts
$models["s5z"] = "runs\ctx_train_5\stage1_model_drop_zonly_xgb_l.joblib"
foreach ($v in $models.Keys) {
    $lens = if ($v -like "s5*") { @("20", "10") } else { @("full", "20", "10", "5") }
    $sfx = if ($v -like "s5*") { "${v}l" } else { $v }
    foreach ($k in $lens) {
        Score "runs\ctx_heldout_$k" $models[$v] "runs\ctx_heldout_${k}_$sfx"
        Eval "runs\ctx_heldout_${k}_$sfx" @("--root", $NexarRoot)
    }
    if ($v -notlike "s5*") {
        Score $Ccd $models[$v] "runs\ccd_$v"
        Eval "runs\ccd_$v" @("--dataset", "ccd", "--root", $CcdRoot)
    }
}

Write-Host "`n=== Results ===" -ForegroundColor Cyan
$rows = @("Nexar full, v8 masked=runs\ctx_heldout_full_v8m", "Nexar 20 s, v8=runs\ctx_heldout_20_v8",
          "Nexar 10 s, v8=runs\ctx_heldout_10_v8", "Nexar 5 s, v8 masked=runs\ctx_heldout_5_v8m",
          "CCD, v8 masked=runs\ccd_v8m",
          "Nexar full, s5=runs\ctx_heldout_full_s5l", "Nexar 20 s, s5=runs\ctx_heldout_20_s5l",
          "Nexar 10 s, s5=runs\ctx_heldout_10_s5l", "Nexar 5 s, s5=runs\ctx_heldout_5_s5l", "CCD, s5=runs\ccd_s5l",
          "Nexar full, s5z=runs\ctx_heldout_full_s5zl", "Nexar 20 s, s5z=runs\ctx_heldout_20_s5zl",
          "Nexar 10 s, s5z=runs\ctx_heldout_10_s5zl", "Nexar 5 s, s5z=runs\ctx_heldout_5_s5zl", "CCD, s5z=runs\ccd_s5zl")
foreach ($v in $variants.Keys) {
    $rows += @("Nexar full, $v=runs\ctx_heldout_full_$v", "Nexar 20 s, $v=runs\ctx_heldout_20_$v",
               "Nexar 10 s, $v=runs\ctx_heldout_10_$v", "Nexar 5 s, $v=runs\ctx_heldout_5_$v", "CCD, $v=runs\ccd_$v")
}
sotif-miner metrics-table --out-json runs\mixed_check.json @rows
Run "metrics-table"
Write-Host "`nAll done. Send me everything from '=== 2.' to the end." -ForegroundColor Green
