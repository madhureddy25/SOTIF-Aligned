# Phase 4, unattended: fine-tune RF-DETR on CODA2022 val (+ Nexar replay) and score it against the base model on the
# untouched CODA2022 test set. Every step is skipped when its output already exists, so re-running resumes.
#
#   cd D:\work\sotif-miner
#   conda activate sotif
#   Set-ExecutionPolicy -Scope Process Bypass
#   & D:\work\SOTIF-Aligned\scripts\phase4_coda.ps1
# (runs in the current window, so the sotif env stays active; a new `powershell -File` window loads your
#  profile, which can switch conda back to base)
#
# Outputs: datasets\coda_ft (training data), checkpoints\coda_<size> (fine-tuned weights),
#          runs\coda_eval\*.json (metrics) and runs\coda_eval\compare_<size>.json (the answer).
param(
    [string]$CodaVal = "D:\data\CODA2022-val",
    [string]$CodaTest = "D:\data\CODA2022-test",
    [string]$ReplayRun = "runs\nexar_v4",
    [string]$Heldout = "runs\nexar_heldout",
    [string]$Size = "small",
    [int]$Epochs = 15,
    [int]$BatchSize = 2,
    [int]$GradAccum = 8,
    [int]$ReplayFrames = 2000,
    [switch]$SkipMediumBaseline
)
$ErrorActionPreference = "Stop"
function Step($name, [scriptblock]$cmd) {
    Write-Host "`n=== $name ===" -ForegroundColor Cyan
    $t0 = Get-Date
    & $cmd
    if ($LASTEXITCODE -ne 0) { throw "step failed: $name (exit $LASTEXITCODE)" }
    Write-Host ("    {0} done in {1:N0} min" -f $name, ((Get-Date) - $t0).TotalMinutes)
}
if (-not (Get-Command sotif-miner -ErrorAction SilentlyContinue)) {
    throw "sotif-miner not found: run 'conda activate sotif' in this window, then start the script with & (see the header)"
}
foreach ($p in @($CodaVal, $CodaTest, $ReplayRun)) { if (-not (Test-Path $p)) { throw "not found: $p (run from D:\work\sotif-miner)" } }
New-Item -ItemType Directory -Force runs\coda_eval | Out-Null
$ds = "datasets\coda_ft"
$ck = "checkpoints\coda_$Size"
$ev = "runs\coda_eval"

if (-not (Test-Path "$ds\train\_annotations.coco.json")) {
    Step "1/5 build fine-tuning data" { sotif-miner coda-prepare --coda-val $CodaVal --out $ds --replay-run $ReplayRun --heldout $Heldout --replay-frames $ReplayFrames }
}
if (-not (Test-Path "$ev\base_$Size.json")) {
    Step "2/5 score base RF-DETR-$Size on CODA test" { sotif-miner coda-eval --coda-test $CodaTest --seen-from $CodaVal --size $Size --out "$ev\base_$Size.json" }
}
if (-not $SkipMediumBaseline -and $Size -ne "medium" -and -not (Test-Path "$ev\base_medium.json")) {
    Step "2b/5 score base RF-DETR-medium (the detector Stage 1 uses today)" { sotif-miner coda-eval --coda-test $CodaTest --seen-from $CodaVal --size medium --out "$ev\base_medium.json" }
}
function BestCkpt { Get-ChildItem $ck -Recurse -Filter "checkpoint_best_total.pth" -ErrorAction SilentlyContinue | Select-Object -First 1 }
$best = BestCkpt
if (-not $best) {
    python -c "import pytorch_lightning" 2>$null
    if ($LASTEXITCODE -ne 0) {
        throw "fine-tuning needs RF-DETR's training extras: see 'Fine-tuning dependencies' in RUN_ON_WINDOWS.md, then re-run this script (finished steps are skipped)"
    }
    Step "3/5 fine-tune RF-DETR-$Size ($Epochs epochs; hours)" { sotif-miner finetune --dataset $ds --out $ck --size $Size --epochs $Epochs --batch-size $BatchSize --grad-accum $GradAccum }
    $best = BestCkpt
    if (-not $best) { $best = Get-ChildItem $ck -Recurse -Filter *.pth | Where-Object { $_.Name -like "*best*" } | Select-Object -First 1 }
    if (-not $best) { throw "no checkpoint under $ck" }
}
Write-Host "Fine-tuned checkpoint: $($best.FullName)"
if (-not (Test-Path "$ev\ft_$Size.json")) {
    Step "4/5 score fine-tuned RF-DETR-$Size on CODA test" { sotif-miner coda-eval --coda-test $CodaTest --seen-from $CodaVal --size $Size --weights $best.FullName --out "$ev\ft_$Size.json" }
}
Step "5/5 compare base vs fine-tuned (paired bootstrap)" { sotif-miner coda-compare --coda-test $CodaTest --seen-from $CodaVal --base "$ev\base_$Size.json" --tuned "$ev\ft_$Size.json" --out "$ev\compare_$Size.json" }
if (Test-Path "$ev\base_medium.json") {
    Step "   reference: base medium vs fine-tuned $Size" { sotif-miner coda-compare --coda-test $CodaTest --seen-from $CodaVal --base "$ev\base_medium.json" --tuned "$ev\ft_$Size.json" --out "$ev\compare_medium_vs_ft_$Size.json" }
}
Write-Host "`nAll done. Send me the output above (or the files in $ev)." -ForegroundColor Green
