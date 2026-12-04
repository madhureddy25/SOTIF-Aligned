# Phase 4 control, unattended: was the Nexar change in journal #18 caused by FINE-TUNING or by the SMALLER MODEL?
# #18 compared v8 (base RF-DETR-medium) with the CODA-fine-tuned RF-DETR-small, so two things changed at once.
# This re-mines the same Nexar clips with the UN-TUNED RF-DETR-small (same steps as phase4_nexar.ps1: 200 held-out
# clips, 1,300 training clips, Stage 1 retrained with XGBoost + drop markers, held-out scored once), then runs two
# paired comparisons over the same 200 held-out clips:
#   fine-tuning effect:  base small  -> fine-tuned small   (same size, only the weights differ)
#   size effect:         base medium -> base small         (both un-tuned, only the size differs)
# ~18 h. Resumable: finished clips and steps are skipped, so re-run after any stop.
#
#   cd D:\work\sotif-miner
#   conda activate sotif
#   Set-ExecutionPolicy -Scope Process Bypass
#   & D:\work\SOTIF-Aligned\scripts\phase4_control.ps1
param(
    [string]$Root = "D:\data\nexar",
    [string]$Config = "configs\nexar.yaml",
    [string]$V8Run = "runs\nexar_heldout_v8",              # v8 (base medium) held-out run, scored
    [string]$FtRun = "runs\nexar_heldout_ft_scored",       # fine-tuned small held-out run, scored (phase4_nexar.ps1)
    [string]$Tag = "basesmall",
    [switch]$CompareOnly                                   # skip mining/training; only the two comparisons
)
$ErrorActionPreference = "Stop"
if (-not (Get-Command sotif-miner -ErrorAction SilentlyContinue)) {
    throw "sotif-miner not found: run 'conda activate sotif' in this window, then start the script with & (see the header)"
}
foreach ($p in @($V8Run, $FtRun)) { if (-not (Test-Path $p)) { throw "not found: $p (run from D:\work\sotif-miner)" } }

if (-not $CompareOnly) {
    & (Join-Path $PSScriptRoot "phase4_nexar.ps1") -Root $Root -Config $Config -Size small -BaseModel -Tag $Tag
}
$base = "runs\nexar_heldout_${Tag}_scored"
if (-not (Test-Path $base)) { throw "not found: $base (the base-small run did not finish)" }

function Paired($name, $before, $after, $out) {
    Write-Host "`n=== $name ===" -ForegroundColor Cyan
    sotif-miner eval-closed-loop --before $before --after $after --root $Root --out-metrics $out
    if ($LASTEXITCODE -ne 0) { throw "comparison failed: $name (exit $LASTEXITCODE)" }
}
Paired "Fine-tuning effect: base small -> fine-tuned small (same size)" $base $FtRun runs\closed_loop_finetune_effect.json
Paired "Size effect: base medium (v8) -> base small (both un-tuned)" $V8Run $base runs\closed_loop_size_effect.json
Write-Host "`nAll done. Send me the output above (both tables)." -ForegroundColor Green
