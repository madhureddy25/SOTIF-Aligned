# Phase 4, part 2, unattended: does the CODA-fine-tuned detector improve Nexar near-miss MINING?
# Re-mines Nexar with the fine-tuned RF-DETR, retrains Stage 1 on the new tracks (XGBoost, drop markers - the working
# recipe) and scores the same 200 held-out clips, next to the current model (runs\heldout_v8_xgb_ci.json).
# Resumable: finished clips and steps are skipped, so re-run after any stop.
#
#   cd D:\work\sotif-miner
#   conda activate sotif
#   Set-ExecutionPolicy -Scope Process Bypass
#   & D:\work\SOTIF-Aligned\scripts\phase4_nexar.ps1
#
# Order: the 200 held-out clips first (~2 h; a quick look with the CURRENT Stage-1 model, which was trained on the
# old detector's tracks - indicative only), then the 1,300 training clips (~12-16 h), then the fair comparison.
param(
    [string]$Root = "D:\data\nexar",
    [string]$Weights = "checkpoints\coda_small\checkpoint_best_total.pth",
    [string]$Size = "small",
    [string]$Config = "configs\nexar.yaml",
    [string]$Baseline = "runs\heldout_v8_xgb_ci.json",
    [string]$CurrentModel = "runs\nexar_v8\stage1_model_drop_xgb.joblib",
    [switch]$HeldoutOnly
)
$ErrorActionPreference = "Stop"
function Step($name, [scriptblock]$cmd) {
    Write-Host "`n=== $name ===" -ForegroundColor Cyan
    $t0 = Get-Date
    & $cmd
    if ($LASTEXITCODE -ne 0) { throw "step failed: $name (exit $LASTEXITCODE)" }
    Write-Host ("    {0} done in {1:N0} min" -f $name, ((Get-Date) - $t0).TotalMinutes)
}
function Table($a, $b, $la, $lb) {
    $A = Get-Content $a -Raw | ConvertFrom-Json; $B = Get-Content $b -Raw | ConvertFrom-Json
    Write-Host ("  {0,-30} {1,-26} {2,-26}" -f "metric", $la, $lb)
    foreach ($k in "recall", "early_recall_before_alert", "median_lead_time_s", "negative_windows_per_minute", "compression") {
        $fa = if ($A.$k) { "{0:N3} [{1:N2}, {2:N2}]" -f $A.$k.value, $A.$k.ci95[0], $A.$k.ci95[1] } else { "-" }
        $fb = if ($B.$k) { "{0:N3} [{1:N2}, {2:N2}]" -f $B.$k.value, $B.$k.ci95[0], $B.$k.ci95[1] } else { "-" }
        Write-Host ("  {0,-30} {1,-26} {2,-26}" -f $k, $fa, $fb)
    }
}
if (-not (Get-Command sotif-miner -ErrorAction SilentlyContinue)) {
    throw "sotif-miner not found: run 'conda activate sotif' in this window, then start the script with & (see the header)"
}
foreach ($p in @($Root, $Weights, $Config)) { if (-not (Test-Path $p)) { throw "not found: $p (run from D:\work\sotif-miner)" } }
$det = @("--detector-weights", (Resolve-Path $Weights).Path, "--detector-size", $Size)

# 1) held-out clips (100-199 per label), fine-tuned detector
Step "1/6 mine the 200 held-out clips with the fine-tuned detector" {
    sotif-miner nexar --root $Root --split train --config $Config --skip 100 --limit 100 --out runs\nexar_heldout_ft @det }
$n = (Get-ChildItem runs\nexar_heldout_ft\clips\*.json).Count
if ($n -ne 200) { throw "expected 200 held-out clips, found $n" }

# 2) quick look: current Stage-1 model on the new tracks (mismatched: trained on the old detector's tracks)
if ((Test-Path $CurrentModel) -and -not (Test-Path runs\heldout_ft_oldmodel_ci.json)) {
    Step "2/6 quick look: current Stage-1 model on fine-tuned tracks" {
        sotif-miner rescore --run runs\nexar_heldout_ft --model $CurrentModel --out runs\nexar_heldout_ft_oldmodel
        if ($LASTEXITCODE -eq 0) { sotif-miner nexar-eval --run runs\nexar_heldout_ft_oldmodel --root $Root --split train --bootstrap 2000 --metrics-kind held_out --out-metrics runs\heldout_ft_oldmodel_ci.json } }
}
if ((Test-Path $Baseline) -and (Test-Path runs\heldout_ft_oldmodel_ci.json)) {
    Write-Host "`nQuick look (indicative only):" -ForegroundColor Yellow
    Table $Baseline runs\heldout_ft_oldmodel_ci.json "current (v8)" "ft tracks, old model"
}
if ($HeldoutOnly) { Write-Host "`n-HeldoutOnly: stopping here." -ForegroundColor Green; return }

# 3) training clips: 0-99 per label + 200..end (never 100-199), fine-tuned detector
Step "3/6 mine training clips 0-99 per label" {
    sotif-miner nexar --root $Root --split train --config $Config --limit 100 --out runs\nexar_ft @det }
Step "4/6 mine training clips 200+ per label (long; resumable)" {
    sotif-miner nexar --root $Root --split train --config $Config --skip 200 --out runs\nexar_ft @det }
$held = Get-ChildItem runs\nexar_heldout_ft\clips\*.json | ForEach-Object { $_.Name }
$leak = Get-ChildItem runs\nexar_ft\clips\*.json | Where-Object { $held -contains $_.Name }
if ($leak) { throw "held-out clips found in runs\nexar_ft: $($leak.Count) - stop" }
Write-Host ("Training clips: {0} (held-out overlap: 0)" -f (Get-ChildItem runs\nexar_ft\clips\*.json).Count)

# 5) retrain Stage 1 on the fine-tuned tracks, same recipe as v8
Step "5/6 retrain Stage 1 (XGBoost, drop markers) on fine-tuned tracks" {
    sotif-miner train-stage1 --run runs\nexar_ft --root $Root --drop markers --gbm xgboost }

# 6) score the held-out clips once
Step "6/6 score the 200 held-out clips" {
    sotif-miner rescore --run runs\nexar_heldout_ft --model runs\nexar_ft\stage1_model_drop_xgb.joblib --out runs\nexar_heldout_ft_scored
    if ($LASTEXITCODE -eq 0) { sotif-miner nexar-eval --run runs\nexar_heldout_ft_scored --root $Root --split train --bootstrap 2000 --metrics-kind held_out --out-metrics runs\heldout_ft_ci.json } }
if (Test-Path $Baseline) {
    Write-Host "`nHeld-out 200 clips, same recipe, old detector vs CODA-fine-tuned detector:" -ForegroundColor Yellow
    Table $Baseline runs\heldout_ft_ci.json "current (v8, medium)" "fine-tuned small"
}
Write-Host "`nAll done. Send me the output above." -ForegroundColor Green
