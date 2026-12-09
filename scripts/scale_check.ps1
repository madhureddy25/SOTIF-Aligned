# Scale checks (journal #24): a second reviewer, an expert check of the SOTIF tags, and a second mining dataset.
#
#   Step 1 (seconds): pack the blind review for a second reviewer (the answer key is never packed).
#   Step 2 (~2 min):  sample 50 diagnosed near-miss events and build the blind SOTIF tag page for a safety expert.
#   Step 3 (~3-6 h, resumable; needs the Car Crash Dataset in $Ccd): mine its 1,500 crash + 3,000 normal clips with
#           the same perception, score them with the current Nexar-trained model (no retraining), and compare with
#           the same measures on the 200 Nexar held-out clips. Skipped with a message if the data is not there.
#
# Car Crash Dataset (Bao et al., ACM MM 2020): https://github.com/Cogito2012/CarCrashDataset -> Google Drive link.
# Download its "videos" folder in the browser and unzip under D:\data\ccd, so that D:\data\ccd\...\videos\
# holds Crash-1500\, Normal\ and Crash-1500.txt.
#
#   cd D:\work\sotif-miner
#   conda activate sotif
#   Set-ExecutionPolicy -Scope Process Bypass
#   & D:\work\SOTIF-Aligned\scripts\scale_check.ps1
param(
    [string]$Ccd = "D:\data\ccd",
    [string]$NexarRoot = "D:\data\nexar",
    [string]$Config = "configs\nexar.yaml",
    [string]$ReviewRun = "runs\nexar_heldout_v6_drop",
    [string]$Model = "runs\nexar_v8\stage1_model_drop_xgb.joblib",   # the working model (z.edge_close_vehicles)
    [string]$HeldoutV8 = "runs\nexar_heldout_v8",                     # Nexar held-out clips scored by that model
    [switch]$SkipCcd
)
$ErrorActionPreference = "Stop"
if (-not (Get-Command sotif-miner -ErrorAction SilentlyContinue)) {
    throw "sotif-miner not found: run 'conda activate sotif' in this window, then start the script with & (see the header)"
}
$Repo = Split-Path $PSScriptRoot -Parent
function Run($what) { if ($LASTEXITCODE -ne 0) { throw "$what failed (exit $LASTEXITCODE)" } }

Write-Host "`n=== Step 1: pack the blind review for a second reviewer ===" -ForegroundColor Cyan
sotif-miner review-pack --run $ReviewRun
Run "review-pack"

Write-Host "`n=== Step 2: expert check of the SOTIF tags (50 events, blind) ===" -ForegroundColor Cyan
if (-not (Test-Path "runs\expert_check\expert.html")) {
    sotif-miner expert-sheet --cards (Join-Path $Repo "results\diagnosis\near_miss_cards.jsonl") `
        --assignments (Join-Path $Repo "results\taxonomy\assignments.json") --out runs\expert_check --n 50
    Run "expert-sheet"
} else { Write-Host "runs\expert_check already built (kept: answers in progress stay valid)" }
Compress-Archive -Force -Path runs\expert_check\expert.html, runs\expert_check\expert_clips -DestinationPath runs\expert_check_pack.zip
Write-Host "Send to the expert: $((Resolve-Path runs\expert_check_pack.zip).Path) (unzip, open expert.html)" -ForegroundColor Yellow

if ($SkipCcd) { Write-Host "`nSkipped the second dataset (-SkipCcd)."; return }
Write-Host "`n=== Step 3: second dataset - Car Crash Dataset ===" -ForegroundColor Cyan
if (-not (Test-Path $Ccd) -or -not (Get-ChildItem $Ccd -Recurse -Filter "Crash-1500.txt" -ErrorAction SilentlyContinue)) {
    Write-Host "Car Crash Dataset not found under $Ccd - see the header for the download, then run this script again." -ForegroundColor Yellow
    Write-Host "Steps 1-2 are done. Send me the output above." -ForegroundColor Green
    return
}
foreach ($p in @($Model, $HeldoutV8, $Config)) { if (-not (Test-Path $p)) { throw "not found: $p (run from D:\work\sotif-miner)" } }
sotif-miner ccd-check --root $Ccd
Run "ccd-check"
sotif-miner ccd --root $Ccd --config $Config --out runs\ccd
Run "ccd mining"
sotif-miner rescore --run runs\ccd --model $Model --out runs\ccd_v8
Run "rescore"
Write-Host "`n--- Nexar-trained model on the Car Crash Dataset (no retraining) ---" -ForegroundColor Cyan
sotif-miner nexar-eval --dataset ccd --run runs\ccd_v8 --root $Ccd --bootstrap 2000 --out-metrics runs\ccd_v8_ci.json
Run "ccd eval"
Write-Host "`n--- Same model, same measures, on the 200 Nexar held-out clips ---" -ForegroundColor Cyan
sotif-miner nexar-eval --run $HeldoutV8 --root $NexarRoot --split train --bootstrap 2000 --out-metrics runs\heldout_v8_ci_auc.json
Run "nexar eval"
Write-Host "`nAll done. Send me the output above (from Step 1)." -ForegroundColor Green
