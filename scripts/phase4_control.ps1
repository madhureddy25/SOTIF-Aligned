# Phase 4 control: was the Nexar change in journal #18 caused by FINE-TUNING or by the SMALLER MODEL?
# #18 compared v8 (base RF-DETR-medium) with the CODA-fine-tuned RF-DETR-small, so two things changed at once.
#
# Default (~2 h): mine only the 200 held-out clips with the UN-TUNED RF-DETR-small and score them with the v8
# Stage-1 model, then two paired comparisons over the same 200 clips, all scored by that same v8 model, so only the
# detector differs:
#   fine-tuning effect:  base small  -> fine-tuned small   (same size, only the weights differ)
#   size effect:         base medium -> base small         (both un-tuned, only the size differs)
# Stage 1 is not retrained per detector. #18 showed the v8 model on the new tracks gave the same pattern as the
# retrained one, so this is a fair, cheaper control. -Full adds the 1,300 training clips and a retrain (~18 h).
# Resumable: finished clips and steps are skipped.
#
#   cd D:\work\sotif-miner
#   conda activate sotif
#   Set-ExecutionPolicy -Scope Process Bypass
#   & D:\work\SOTIF-Aligned\scripts\phase4_control.ps1
param(
    [string]$Root = "D:\data\nexar",
    [string]$Config = "configs\nexar.yaml",
    [string]$V8Run = "runs\nexar_heldout_v8",                 # base medium tracks, scored by the v8 model
    [string]$FtOld = "runs\nexar_heldout_ft_oldmodel",        # fine-tuned small tracks, scored by the v8 model
    [string]$FtRun = "runs\nexar_heldout_ft_scored",          # fine-tuned small tracks, retrained Stage 1 (-Full)
    [string]$CurrentModel = "runs\nexar_v8\stage1_model_drop_xgb.joblib",
    [string]$Tag = "basesmall",
    [switch]$Full,                                            # also mine the training clips and retrain (~18 h)
    [switch]$CompareOnly                                      # skip mining; only the comparisons
)
$ErrorActionPreference = "Stop"
if (-not (Get-Command sotif-miner -ErrorAction SilentlyContinue)) {
    throw "sotif-miner not found: run 'conda activate sotif' in this window, then start the script with & (see the header)"
}
$need = @($V8Run, $FtOld, $CurrentModel) + $(if ($Full) { @($FtRun) } else { @() })
foreach ($p in $need) { if (-not (Test-Path $p)) { throw "not found: $p (run from D:\work\sotif-miner)" } }

if (-not $CompareOnly) {
    & (Join-Path $PSScriptRoot "phase4_nexar.ps1") -Root $Root -Config $Config -Size small -BaseModel -Tag $Tag `
        -CurrentModel $CurrentModel -HeldoutOnly:(-not $Full)
}
$baseOld = "runs\nexar_heldout_${Tag}_oldmodel"
if (-not (Test-Path $baseOld)) { throw "not found: $baseOld (the base-small held-out run did not finish)" }

function Paired($name, $before, $after, $out) {
    Write-Host "`n=== $name ===" -ForegroundColor Cyan
    sotif-miner eval-closed-loop --before $before --after $after --root $Root --out-metrics $out
    if ($LASTEXITCODE -ne 0) { throw "comparison failed: $name (exit $LASTEXITCODE)" }
}
Write-Host "`nAll held-out runs below are scored by the same v8 Stage-1 model; only the detector differs." -ForegroundColor Yellow
Paired "Fine-tuning effect: base small -> fine-tuned small (same size)" $baseOld $FtOld runs\closed_loop_finetune_effect.json
Paired "Size effect: base medium (v8) -> base small (both un-tuned)" $V8Run $baseOld runs\closed_loop_size_effect.json
if ($Full) {
    $base = "runs\nexar_heldout_${Tag}_scored"
    Paired "Fine-tuning effect, Stage 1 retrained per detector" $base $FtRun runs\closed_loop_finetune_effect_retrained.json
}
Write-Host "`nAll done. Send me the output above (both tables)." -ForegroundColor Green
