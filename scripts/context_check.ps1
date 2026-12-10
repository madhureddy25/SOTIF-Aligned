# Context check (journal #26): why did the Nexar model drop from step AUC 0.93 to 0.60 on the Car Crash Dataset?
# Separates the three suspects with no new data and no detector re-run (everything comes from cached perception):
#
#   A. Clip length.  Cut the 200 Nexar held-out clips to 5, 10 and 20 s (positives end 0.4-2.0 s after the event,
#      as in the Car Crash Dataset) and score them with the current v8 model. Same footage, only less context.
#   B. A model built for 5 s.  Cut the Nexar TRAINING clips to 5 s (held-out clips excluded by --exclude) and train
#      two models on them: one with absolute feature levels (s5) and one with within-clip change only (s5z, no
#      camera-specific levels).
#   C. New footage.  Score the Car Crash Dataset with s5 and s5z and compare with the same models on 5 s Nexar cuts:
#      same clip length, so what is left is the change of footage.
#
# Rules (set before the run; also in RUN_ON_WINDOWS.md, "Context check"):
#   sanity : v8 on the full-length "cuts" must reproduce the known held-out step AUC (>= 0.90)
#   R1     : clip length is a main cause if v8 on 5 s Nexar cuts falls to <= 0.75
#   R2     : a 5 s model works on Nexar if s5 or s5z reaches >= 0.80 on 5 s Nexar cuts
#   R3     : the method transfers if that model's CCD step AUC is within 0.05 of its 5 s Nexar value
#   R4     : absolute levels are camera-specific if s5z beats s5 on CCD by >= 0.03 while losing <= 0.03 on Nexar
#
# Runs on the CPU except training (xgboost on the GPU); about 30-60 min. Resumable: finished steps are skipped.
#
#   cd D:\work\sotif-miner
#   conda activate sotif
#   Set-ExecutionPolicy -Scope Process Bypass
#   & D:\work\SOTIF-Aligned\scripts\context_check.ps1
param(
    [string]$NexarRoot = "D:\data\nexar",
    [string]$CcdRoot = "D:\data\ccd",
    [string]$Config = "configs\nexar.yaml",
    [string]$TrainPerception = "runs\nexar_v4",           # cached perception of the training clips
    [string]$HeldoutPerception = "runs\nexar_heldout",    # cached perception of the 200 held-out clips
    [string]$V8 = "runs\nexar_v8\stage1_model_drop_xgb.joblib",
    [string]$Ccd = "runs\ccd",                            # Car Crash Dataset features (from scale_check.ps1)
    [int]$Boot = 1000
)
$ErrorActionPreference = "Stop"
if (-not (Get-Command sotif-miner -ErrorAction SilentlyContinue)) {
    throw "sotif-miner not found: run 'cd D:\work\sotif-miner' and 'conda activate sotif' in this window first"
}
function Run($what) { if ($LASTEXITCODE -ne 0) { throw "$what failed (exit $LASTEXITCODE)" } }
foreach ($p in @($Config, "$TrainPerception\perception", "$HeldoutPerception\perception", $V8, "$Ccd\clips")) {
    if (-not (Test-Path $p)) { throw "not found: $p (run from D:\work\sotif-miner)" }
}

function Cut($perception, $out, $len, [string[]]$extra) {
    if (Test-Path "$out\crop.json") { Write-Host "  $out already cut"; return }
    sotif-miner crop --perception $perception --root $NexarRoot --out $out --length $len --config $Config @extra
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
        $groupAuc = $m.by_group.PSObject.Properties | Where-Object { $null -ne $_.Value.step_auc }
        if ($m.ci -and $groupAuc) { Write-Host "  $run already scored"; return }   # older evals lack per-group AUC
    }
    sotif-miner nexar-eval --run $run --bootstrap $Boot @extra | Out-Null
    Run "nexar-eval $run"
    Write-Host "  scored $run"
}

Write-Host "`n=== A. Nexar held-out clips cut to 5 / 10 / 20 s / full, scored by v8 ===" -ForegroundColor Cyan
$lengths = @{ "5" = 5; "10" = 10; "20" = 20; "full" = 0 }
foreach ($k in @("full", "20", "10", "5")) {
    Cut $HeldoutPerception "runs\ctx_heldout_$k" $lengths[$k] @("--no-alert")
    Score "runs\ctx_heldout_$k" $V8 "runs\ctx_heldout_${k}_v8"
    Eval "runs\ctx_heldout_${k}_v8" @("--root", $NexarRoot)
}
foreach ($k in @("full", "5")) { Eval "runs\ctx_heldout_$k" @("--root", $NexarRoot) }   # rule score, no model

Write-Host "`n=== B. Train on 5 s cuts of the TRAINING clips (held-out clips excluded) ===" -ForegroundColor Cyan
Cut $TrainPerception "runs\ctx_train_5" 5 @("--alert", "--exclude", $HeldoutPerception)
$s5 = "runs\ctx_train_5\stage1_model_drop_xgb.joblib"
$s5z = "runs\ctx_train_5\stage1_model_drop_zonly_xgb.joblib"
if (-not (Test-Path $s5)) {
    sotif-miner train-stage1 --run runs\ctx_train_5 --root $NexarRoot --config $Config --drop markers --gbm xgboost
    Run "train s5"
}
if (-not (Test-Path $s5z)) {
    sotif-miner train-stage1 --run runs\ctx_train_5 --root $NexarRoot --config $Config --drop markers --gbm xgboost --no-raw
    Run "train s5z"
}
foreach ($k in @("5", "full")) {
    foreach ($m in @(@("s5", $s5), @("s5z", $s5z))) {
        Score "runs\ctx_heldout_$k" $m[1] "runs\ctx_heldout_${k}_$($m[0])"
        Eval "runs\ctx_heldout_${k}_$($m[0])" @("--root", $NexarRoot)
    }
}

Write-Host "`n=== C. The same models on the Car Crash Dataset ===" -ForegroundColor Cyan
Score $Ccd $V8 "runs\ccd_v8"
foreach ($m in @(@("s5", $s5), @("s5z", $s5z))) { Score $Ccd $m[1] "runs\ccd_$($m[0])" }
foreach ($r in @($Ccd, "runs\ccd_v8", "runs\ccd_s5", "runs\ccd_s5z")) { Eval $r @("--dataset", "ccd", "--root", $CcdRoot) }

Write-Host "`n=== Results ===" -ForegroundColor Cyan
sotif-miner metrics-table --out-json runs\context_check.json `
    "Nexar full, rule score=runs\ctx_heldout_full" "Nexar full, v8=runs\ctx_heldout_full_v8" `
    "Nexar 20 s, v8=runs\ctx_heldout_20_v8" "Nexar 10 s, v8=runs\ctx_heldout_10_v8" `
    "Nexar 5 s, rule score=runs\ctx_heldout_5" "Nexar 5 s, v8=runs\ctx_heldout_5_v8" `
    "Nexar 5 s, s5=runs\ctx_heldout_5_s5" "Nexar 5 s, s5z=runs\ctx_heldout_5_s5z" `
    "Nexar full, s5=runs\ctx_heldout_full_s5" "Nexar full, s5z=runs\ctx_heldout_full_s5z" `
    "CCD, rule score=$Ccd" "CCD, v8=runs\ccd_v8" "CCD, s5=runs\ccd_s5" "CCD, s5z=runs\ccd_s5z"
Run "metrics-table"
Write-Host "`nAll done. Send me everything from '=== B.' (the training summary) to the end." -ForegroundColor Green
