# Benchmark check (journal #30): the official Nexar test set, published baselines, and an independent tag check.
#
# Answers three reviewer objections at once:
#   - no comparison with published methods: the Nexar test set (1,344 clips, ~10 s, each ending 0.5 / 1.0 / 1.5 s
#     before a collision or near-miss, or before a fake event) has published results for UString, DSTA, a FCW ADAS
#     system and BADAS-Open (BADAS paper, Table 3, all trained on Nexar's public 1,500 clips);
#   - the 200 held-out clips were reused for many choices: test-private has never been touched by this project, and
#     test-public was scored once in journal #4 with an old model and used for no decision since (mined again
#     here with today's detector);
#   - the SOTIF tags are unvalidated: the diagnosis cards' illumination / weather tags are compared with the Nexar
#     annotators' light / weather labels (independent labels; the kinematic and causal tags still need the expert).
#
# Protocol, fixed before any test clip is scored:
#   1. The clip score (last step / max over the last 2 s / max over the clip) is chosen per model on anticipation
#      cuts of the 200 HELD-OUT clips (10 s, ending 0.5 / 1.0 / 1.5 s before the event), by mAP. The model with the
#      highest held-out mAP is the PRIMARY model. Both choices are written to runs\benchmark_choice.json before
#      the test splits are scored.
#   2. Every model is then scored ONCE on test-private, test-public and both (1,344 clips), with its chosen clip
#      score. Models: rule score (no learning), v8, mix, mixz (journal #29) and mixc (mix, past-only context).
# Rules:
#   B1 (beats the published academic and industrial baselines): primary model, all 1,344 clips, pooled AP 95% CI
#      lower bound > 0.58 (FCW ADAS 0.58, DSTA 0.53, UString 0.48)
#   B2 (matches BADAS-Open, V-JEPA2 ViT-L trained end to end): pooled AP CI upper bound >= 0.86; otherwise the gap
#      is reported as it is
#   B3 (the held-out numbers were not inflated by reuse): primary model's pooled AUC on test-private >= its
#      held-out pooled AUC - 0.05
#   C1 (scene-condition tags agree with independent labels): kappa >= 0.6 on light; weather reported (kappa is
#      unstable when nearly every clip is "clear")
#
# Needs the Nexar test splits next to train: D:\data\nexar\test-public\{positive,negative}\ and
# D:\data\nexar\test-private\{positive,negative}\ (videos + metadata.csv), downloaded from the same Hugging Face
# dataset as the training clips. About 4-6 h (mining the 1,344 test clips is most of it), resumable: start it
# again after a stop and finished steps are skipped.
#
#   cd D:\work\sotif-miner
#   conda activate sotif
#   Set-ExecutionPolicy -Scope Process Bypass
#   & D:\work\SOTIF-Aligned\scripts\benchmark_check.ps1
param(
    [string]$NexarRoot = "D:\data\nexar",
    [string]$Config = "configs\nexar.yaml",
    [string]$HeldoutPerception = "runs\nexar_heldout",
    [string]$Cards = "runs\nexar_v6_diag",
    [int]$Boot = 1000
)
$ErrorActionPreference = "Stop"
if (-not (Get-Command sotif-miner -ErrorAction SilentlyContinue)) {
    throw "sotif-miner not found: run 'cd D:\work\sotif-miner' and 'conda activate sotif' in this window first"
}
function Run($what) { if ($LASTEXITCODE -ne 0) { throw "$what failed (exit $LASTEXITCODE)" } }
foreach ($sp in @("test-public", "test-private")) {
    foreach ($lab in @("positive", "negative")) {
        if (-not (Test-Path "$NexarRoot\$sp\$lab\metadata.csv")) {
            throw "not found: $NexarRoot\$sp\$lab\metadata.csv - download the Nexar $sp split (videos + metadata.csv) from the same Hugging Face dataset as train, into $NexarRoot\$sp"
        }
    }
}
$models = [ordered]@{
    "v8"   = "runs\nexar_v8\stage1_model_drop_xgb.joblib"
    "mix"  = "runs\ctx_train_full\stage1_model_mix.joblib"
    "mixz" = "runs\ctx_train_full\stage1_model_mixz.joblib"
    "mixc" = "runs\ctx_train_full\stage1_model_causal_mixc.joblib"
}
foreach ($p in @($Config, "$HeldoutPerception\perception", "$Cards\evidence", $models["v8"], $models["mix"], $models["mixz"],
                 "runs\ctx_train_20\clips", "runs\ctx_train_10\clips", "runs\ctx_train_5\clips")) {
    if (-not (Test-Path $p)) { throw "not found: $p (run mixed_check.ps1 first; run this from D:\work\sotif-miner)" }
}
function Score($run, $model, $out) {
    if (-not (Test-Path "$out\clips")) {
        sotif-miner rescore --run $run --model $model --config $Config --out $out | Out-Null
        Run "rescore $out"
    }
}
function Ant($json, [string[]]$runs, [string[]]$splits, [string[]]$extra) {
    $a = @(); foreach ($r in $runs) { $a += @("--run", $r) }
    foreach ($s in $splits) { $a += @("--split", $s) }
    sotif-miner anticipation-eval @a --root $NexarRoot --bootstrap $Boot --out-json $json @extra
    Run "anticipation-eval $json"
}

Write-Host "`n=== 1. Scene-condition tags vs the Nexar annotators (independent labels) ===" -ForegroundColor Cyan
sotif-miner condition-check --run $Cards --root $NexarRoot --bootstrap $Boot --out-json runs\condition_check.json
Run "condition-check"

Write-Host "`n=== 2. Past-only (causal) version of the mixed-length model ===" -ForegroundColor Cyan
if (-not (Test-Path $models["mixc"])) {
    sotif-miner train-stage1 --run runs\ctx_train_full --add-run runs\ctx_train_20 --add-run runs\ctx_train_10 `
        --add-run runs\ctx_train_5 --root $NexarRoot --config $Config --drop markers --gbm xgboost --causal --tag mixc
    Run "train mixc"
} else { Write-Host "  $($models['mixc']) already trained" }

Write-Host "`n=== 3. Choose each model's clip score on HELD-OUT anticipation cuts (before the test set) ===" -ForegroundColor Cyan
$ttes = @("0.5", "1.0", "1.5")
foreach ($t in $ttes) {
    $out = "runs\ant_heldout_$($t.Replace('.', ''))"
    if (-not (Test-Path "$out\crop.json")) {
        sotif-miner crop --perception $HeldoutPerception --root $NexarRoot --out $out --length 10 --before-event $t --no-alert --config $Config
        Run "crop $out"
    }
}
$cutRuns = $ttes | ForEach-Object { "runs\ant_heldout_$($_.Replace('.', ''))" }
$choice = [ordered]@{}
$all = [ordered]@{ "rule" = $null }
foreach ($k in $models.Keys) { $all[$k] = $models[$k] }
foreach ($m in $all.Keys) {
    $runs = if ($m -eq "rule") { $cutRuns } else {
        $cutRuns | ForEach-Object { $o = "${_}_$m"; Score $_ $all[$m] $o; $o }
    }
    Write-Host "`n--- held-out cuts, $m ---" -ForegroundColor Cyan
    $j = "runs\ant_heldout_$m.json"
    Ant $j $runs @("train") @()
    $r = Get-Content $j -Raw | ConvertFrom-Json
    $best = @("last", "max_last2", "max") | Sort-Object { -[double]$r.$_.map.value } | Select-Object -First 1
    $choice[$m] = [ordered]@{ agg = $best; heldout_map = [double]$r.$best.map.value; heldout_auc = [double]$r.$best.auc_pooled.value }
}
$learned = $choice.Keys | Where-Object { $_ -ne "rule" }
$primary = $learned | Sort-Object { -$choice[$_].heldout_map } | Select-Object -First 1
if (-not (Test-Path runs\benchmark_choice.json)) {
    @{ primary = $primary; models = $choice } | ConvertTo-Json -Depth 4 | Set-Content runs\benchmark_choice.json
    Write-Host "`nChoices fixed before the test set: primary model $primary; clip scores " -NoNewline
    Write-Host (($choice.Keys | ForEach-Object { "$_=$($choice[$_].agg)" }) -join ", ")
} else {
    $saved = Get-Content runs\benchmark_choice.json -Raw | ConvertFrom-Json
    $primary = $saved.primary
    foreach ($m in $choice.Keys) { $choice[$m].agg = $saved.models.$m.agg }
    Write-Host "`nChoices read from runs\benchmark_choice.json (fixed on an earlier run): primary $primary"
}

Write-Host "`n=== 4. Mine the Nexar test splits (test-private: never seen) ===" -ForegroundColor Cyan
foreach ($sp in @("test-public", "test-private")) {
    # mined fresh with today's detector (the journal #4 test-public run used an older setup)
    $out = "runs\nexar_" + $sp.Replace("-", "_")
    sotif-miner nexar --root $NexarRoot --split $sp --config $Config --out $out | ForEach-Object {
        if ($_ -match '^\[(\d+)/(\d+)\]') { if ([int]$matches[1] % 100 -eq 0 -or $matches[1] -eq $matches[2]) { "  $sp mined $($matches[1])/$($matches[2])" } }
        else { $_ }
    }
    Run "mine $sp"
}

Write-Host "`n=== 5. Score every model ONCE on the test set ===" -ForegroundColor Cyan
$res = [ordered]@{}
foreach ($m in $all.Keys) {
    $pub, $priv = "runs\nexar_test_public", "runs\nexar_test_private"
    if ($m -ne "rule") {
        Score $pub $all[$m] "${pub}_$m"; Score $priv $all[$m] "${priv}_$m"
        $pub, $priv = "${pub}_$m", "${priv}_$m"
    }
    $agg = $choice[$m].agg
    Write-Host "`n--- $m (clip score: $agg) ---" -ForegroundColor Cyan
    Write-Host "test-private (never seen):"
    Ant "runs\test_private_$m.json" @($priv) @("test-private") @("--agg", $agg)
    Write-Host "all 1,344 test clips:"
    $extra = @("--agg", $agg); if ($m -eq $primary) { $extra += "--published" }
    Ant "runs\test_all_$m.json" @($pub, $priv) @("test-public", "test-private") $extra
    $p = Get-Content "runs\test_private_$m.json" -Raw | ConvertFrom-Json
    $a = Get-Content "runs\test_all_$m.json" -Raw | ConvertFrom-Json
    $res[$m] = [ordered]@{ priv_map = $p.$agg.map; priv_auc = $p.$agg.auc_pooled; all_map = $a.$agg.map
                           all_ap = $a.$agg.ap_pooled; all_auc = $a.$agg.auc_pooled; n = $a.n_positive + $a.n_negative }
}

Write-Host "`n=== Results ===" -ForegroundColor Cyan
function F($x) { if ($null -eq $x) { return "-" }; $s = "{0:N3}" -f [double]$x.value; if ($x.ci95) { $s += " [{0:N3}, {1:N3}]" -f [double]$x.ci95[0], [double]$x.ci95[1] }; $s }
"{0,-6} {1,-10} {2,-9} {3,-9} {4,-26} {5,-26} {6,-26} {7,-26}" -f "model", "clip score", "held mAP", "held AUC", "test-private mAP", "test-private AUC", "all 1,344: pooled AP", "all 1,344: pooled AUC"
foreach ($m in $all.Keys) {
    $c = $choice[$m]; $r = $res[$m]
    "{0,-6} {1,-10} {2,-9:N3} {3,-9:N3} {4,-26} {5,-26} {6,-26} {7,-26}" -f $m, $c.agg, $c.heldout_map, $c.heldout_auc, (F $r.priv_map), (F $r.priv_auc), (F $r.all_ap), (F $r.all_auc)
}
Write-Host "`nPublished on the same 1,344 clips (pooled AP / AUC): UString 0.48 / 0.48, DSTA 0.53 / 0.54, FCW ADAS 0.58 / 0.64, BADAS-Open 0.86 / 0.88, BADAS 1.0 0.91 / 0.91"
$pa = $res[$primary].all_ap; $pp = $res[$primary].priv_auc
Write-Host ("Primary model: {0}. B1 (AP CI low > 0.58): {1}. B2 (AP CI high >= 0.86): {2}. B3 (test-private AUC {3:N3} >= held-out {4:N3} - 0.05): {5}" -f `
    $primary, ([double]$pa.ci95[0] -gt 0.58), ([double]$pa.ci95[1] -ge 0.86), [double]$pp.value, $choice[$primary].heldout_auc, `
    ([double]$pp.value -ge $choice[$primary].heldout_auc - 0.05))
Write-Host "`nAll done. Send me everything from '=== 1.' to the end (mining progress is shown every 100 clips)." -ForegroundColor Green
