# False-alarm fixes (journal #22): (3) an ego-braking-without-conflict cue and (2) hard-negative retraining.
#
# Step 1 (~40 min): the referee judges both on the 1,300 TRAINING clips only (paired bootstraps, same rules as
#   every cue): baseline -> + z.edge_close_vehicles (the working model) -> + z.brake_no_conflict -> hard negatives.
# Step 2 (~45-90 min, only if something new was kept): build that model, score the 200 untouched held-out clips
#   once, and compare paired with the current v8 model on the same clips (false windows/min is the target).
# Resumable by step: if runs\nexar_v9 or runs\nexar_heldout_v9 already exist they are reused.
#
#   cd D:\work\sotif-miner
#   conda activate sotif
#   Set-ExecutionPolicy -Scope Process Bypass
#   & D:\work\SOTIF-Aligned\scripts\false_alarm_fix.ps1
param(
    [string]$Root = "D:\data\nexar",
    [string]$Config = "configs\nexar.yaml",
    [string]$TrainRun = "runs\nexar_v8",              # current features (edge_close_vehicles kept)
    [string]$Perception = "runs\nexar_v4",            # cached perception of the training clips
    [string]$HeldoutPerception = "runs\nexar_heldout",
    [string]$HeldoutV8 = "runs\nexar_heldout_v8",      # held-out clips scored by the current v8 model
    [string]$State = "autoresearch\state_fa",
    [switch]$HeldoutOnly                               # skip step 1 (reuse its sweep_result.json)
)
$ErrorActionPreference = "Stop"
if (-not (Get-Command sotif-miner -ErrorAction SilentlyContinue)) {
    throw "sotif-miner not found: run 'conda activate sotif' in this window, then start the script with & (see the header)"
}
foreach ($p in @($TrainRun, $Perception, $HeldoutPerception, $HeldoutV8)) {
    if (-not (Test-Path $p)) { throw "not found: $p (run from D:\work\sotif-miner)" }
}
$Repo = Split-Path $PSScriptRoot -Parent
function Run($what) { if ($LASTEXITCODE -ne 0) { throw "$what failed (exit $LASTEXITCODE)" } }

# ---- step 1: the referee on training clips
if (-not $HeldoutOnly) {
    Write-Host "`n=== Step 1: referee on the training clips ===" -ForegroundColor Cyan
    sotif-miner autoresearch-sweep --run $TrainRun --perception $Perception --root $Root `
        --heldout $HeldoutPerception --gbm xgboost --state $State `
        --only "z.edge_close_vehicles,z.brake_no_conflict" --hard-negatives
    Run "sweep"
}
$res = Get-Content (Join-Path $State "sweep_result.json") -Raw | ConvertFrom-Json
$kept = @($res.kept)
$brake = $kept -contains "z.brake_no_conflict"
$hn = [bool]$res.hard_negatives
Write-Host "`nKept cues: $($kept -join ', ');  hard negatives: $hn" -ForegroundColor Yellow
if (-not $brake -and -not $hn) {
    git -C $Repo checkout -- src/sotif_miner/mining/experimental.py 2>$null
    Write-Host "`nNeither change passed the referee on training clips: no held-out check needed (held-out stays untouched)." -ForegroundColor Green
    Write-Host "All done. Send me the output above (the final table)." -ForegroundColor Green
    return
}

# ---- step 2: build the chosen model and score the held-out clips once
Write-Host "`n=== Step 2: held-out check (200 untouched clips) ===" -ForegroundColor Cyan
$train = $TrainRun
$held = $HeldoutV8
if ($brake) {   # the sweep wrote KEPT into experimental.py: re-feature with it
    $train = "runs\nexar_v9"
    $held = "runs\nexar_heldout_v9_feat"
    if (-not (Test-Path "$train\clips")) { sotif-miner refeature --run $Perception --config $Config --out $train; Run "refeature (train)" }
    if (-not (Test-Path "$held\clips")) { sotif-miner refeature --run $HeldoutPerception --config $Config --out $held; Run "refeature (held-out)" }
}
git -C $Repo checkout -- src/sotif_miner/mining/experimental.py 2>$null   # features are stored; keep the checkout clean

$args1 = @("--run", $train, "--root", $Root, "--drop", "markers", "--gbm", "xgboost")
if ($hn) { $args1 += "--hard-negatives" }
sotif-miner train-stage1 @args1
Run "train-stage1"
$model = "$train\stage1_model_drop_xgb$(if ($hn) { '_hn' }).joblib"
if (-not (Test-Path $model)) { throw "model not found: $model" }

$out = "runs\nexar_heldout_v9"
sotif-miner rescore --run $held --model $model --out $out
Run "rescore"
sotif-miner nexar-eval --run $out --root $Root --split train --bootstrap 2000 --metrics-kind held_out --out-metrics runs\heldout_v9_ci.json
Run "nexar-eval"
Write-Host "`n=== Paired: current v8 model -> new model, same 200 held-out clips ===" -ForegroundColor Cyan
sotif-miner eval-closed-loop --before $HeldoutV8 --after $out --root $Root --out-metrics runs\closed_loop_false_alarm_fix.json
Run "paired comparison"
Write-Host "`nAll done. Send me the output above (the sweep table, the held-out metrics and the paired table)." -ForegroundColor Green
