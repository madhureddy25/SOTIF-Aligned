# Run Stage 1 on your Nexar data (Windows PowerShell)

## One-time setup
```
conda create -n sotif python=3.11 -y
conda activate sotif
cd D:\work
Expand-Archive "$HOME\Downloads\sotif-miner-src.zip" -DestinationPath D:\work -Force
cd D:\work\sotif-miner
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -c "import torch; print(torch.cuda.is_available())"     # must print True
pip install -e ".[detect,dev]"
pytest -q                                                       # 18 passed
```

## 1. Synthetic demo (no GPU needed)
```
sotif-miner demo
```

## 2. Quick real test: 20 positive + 20 negative train clips
```
sotif-miner nexar --root D:\data\nexar --split train --limit 20 --out runs\nexar_train_small
```
First run downloads the RF-DETR weights into D:\cache\torch (TORCH_HOME).

## 3. Full train split (about 1,500 clips; resumable, press Ctrl+C any time)
```
sotif-miner nexar --root D:\data\nexar --split train --out runs\nexar_train
```

## 4. Anticipation test (clips end 0.5-1.5 s before the event)
```
sotif-miner nexar --root D:\data\nexar --split test-public --out runs\nexar_test_public
```

## New feature code without re-running detection
Each mined clip also caches its perception results in `<run>\perception\*.json.gz`:
```
sotif-miner refeature --run runs\nexar_v4 --config configs\nexar.yaml --out runs\nexar_v4b
```

## Tune thresholds in seconds (no detection re-run)
Every mined clip stores its raw per-step features, so new settings only need a re-score:
```
sotif-miner nexar-diagnose --run runs\nexar_train_small          # which signals separate near-misses (AUC)
sotif-miner rescore --run runs\nexar_train_small --config configs\tune.yaml --out runs\nexar_tune1
sotif-miner nexar-eval --run runs\nexar_tune1 --root D:\data\nexar --split train
```

## Re-score without recomputing
```
sotif-miner nexar-eval --run runs\nexar_train --root D:\data\nexar --split train
```

## Your own phone videos
```
sotif-miner mine --input D:\data\own_videos --out runs\own
```

## Faster / slower
* `--stride 3` (default) processes 10 fps from 30 fps video. `--stride 2` = 15 fps, slower, finer.
* Smaller detector: create `configs\fast.yaml` containing
  `detector: {size: small}` and pass `--config configs\fast.yaml`.


## Learned Stage 1 (train on stored features, seconds; no detection re-run)
```
sotif-miner train-stage1 --run runs\nexar_v4 --root D:\data\nexar                # offline mining (+-2 s context)
sotif-miner train-stage1 --run runs\nexar_v4 --root D:\data\nexar --causal       # real-time anticipation variant
sotif-miner rescore --run runs\nexar_v4 --model runs\nexar_v4\stage1_model.joblib  # apply (in place)
sotif-miner nexar-eval --run runs\nexar_v4 --root D:\data\nexar --split train
```
All numbers printed by train-stage1 are clip-grouped cross-validated (no clip scored by a model trained on it).

## Stage 2 + 3: diagnose the mined windows on your GPU (Ollama)
One-time:
```
winget install --id Ollama.Ollama -e
ollama pull qwen3-vl:4b-instruct
pytest -m gpu tests\test_ollama_live.py -s        # live check: valid JSON from the model
```
Run (pass A = evidence + RF-DETR on crops, pass B = VLM; resumable):
```
sotif-miner diagnose --run runs\nexar_v4 --only positive --limit 20
```
Outputs per window in `runs\nexar_v4\evidence\<window>\`: keyframes, zoomed crops, evidence.json, card.json.
All cards: `runs\nexar_v4\cards.jsonl`; totals: `runs\nexar_v4\diagnosis_summary.json`.

Bigger model (slower on 6 GB, partly runs from system RAM): create `configs\vlm8b.yaml` with
`vlm: {ollama: {model: "qwen3-vl:8b-instruct"}}` and add `--config configs\vlm8b.yaml`.

## Stage 4: fleet failure taxonomy (offline, CPU, no GPU)
Cluster the diagnosed cards into ranked, SOTIF-tagged failure modes:
```
sotif-miner taxonomy --runs runs\nexar_v4 --out runs\taxonomy
start runs\taxonomy\clusters.md
```
INCONCLUSIVE cards (Stage-1 false positives) are excluded by default; add --include-inconclusive to keep them.
Outputs: clusters.md (ranked report), clusters.json, assignments.json (clip -> cluster).

## Industry-grade: held-out test, confidence intervals, consolidated report
The train numbers above are cross-validated. The *locked* number is on the untouched test split.

1) Honest train metrics = out-of-fold cross-validation from train-stage1 (NOT in-sample).
   It writes stage1_cv_metrics.json automatically:
```
sotif-miner train-stage1 --run runs\nexar_v4 --root D:\data\nexar
```
   Do NOT report `nexar-eval` on a model-rescored run: that is in-sample and reads ~1.0 recall (overfit).
2) Mine the held-out test-public split once (GPU; smaller than train), then score it with the learned model:
```
sotif-miner nexar --root D:\data\nexar --split test-public --config configs\nexar.yaml --out runs\nexar_test
sotif-miner rescore --run runs\nexar_test --model runs\nexar_v4\stage1_model.joblib
sotif-miner nexar-eval --run runs\nexar_test --root D:\data\nexar --split test-public --bootstrap 2000 --out-metrics runs\test_ci.json
```
3) One consolidated HTML report tying Stage 1/3/4 together, with provenance and limitations:
```
sotif-miner report --run runs\nexar_v4 --taxonomy runs\taxonomy --data-root D:\data\nexar `
    --train-metrics runs\nexar_v4\stage1_cv_metrics.json --test-metrics runs\test_ci.json --out runs\report.html
start runs\report.html
```
`report.html` is self-contained (no internet, no assets) -- the file to present or send.

## Held-out MINING number (the honest locked figure for this system)
The model trained on the first 100+100 train clips. Mine a DISJOINT slice it never saw, score it:
```
sotif-miner nexar --root D:\data\nexar --split train --config configs\nexar.yaml --skip 100 --limit 100 --out runs\nexar_heldout
sotif-miner rescore --run runs\nexar_heldout --model runs\nexar_v4\stage1_model.joblib
sotif-miner nexar-eval --run runs\nexar_heldout --root D:\data\nexar --split train --bootstrap 2000 --metrics-kind held_out --out-metrics runs\heldout_ci.json
sotif-miner report --run runs\nexar_v4 --taxonomy runs\taxonomy --data-root D:\data\nexar `
    --train-metrics runs\nexar_v4\stage1_cv_metrics.json --heldout-metrics runs\heldout_ci.json `
    --test-metrics runs\test_ci.json --out runs\report.html
```
Note: the Nexar `test-public` split (`--test-metrics`) is an ANTICIPATION benchmark (clips end before the event);
near-chance AP there is expected and does not reflect mining quality. The held-out MINING recall is the real number.

## Large held-out test (mine the rest of train, score with the 200-clip model)
Mine every remaining train clip into the same run (about 14 h on a 3050; resumable):
```
sotif-miner nexar --root D:\data\nexar --split train --config configs\nexar.yaml --skip 200 --out runs\nexar_v4
```
Ignore the summary it prints: it mixes in-sample learned scores (first 200) with default-scorer scores.
Copy ONLY the newly mined clips into their own folder (by write time; must count 1100), then score:
```
New-Item -ItemType Directory runs\nexar_big_heldout\clips
Get-ChildItem runs\nexar_v4\clips\*.json | Where-Object { $_.LastWriteTime -gt [datetime]'<start of the --skip 200 run>' } | Copy-Item -Destination runs\nexar_big_heldout\clips
(Get-ChildItem runs\nexar_big_heldout\clips\*.json).Count
sotif-miner rescore --run runs\nexar_big_heldout --model runs\nexar_v4\stage1_model.joblib
sotif-miner nexar-eval --run runs\nexar_big_heldout --root D:\data\nexar --split train --bootstrap 2000 --metrics-kind held_out --out-metrics runs\big_heldout_ci.json
```
Do this BEFORE retraining train-stage1 on nexar_v4: a model retrained on these clips can no longer be tested on them.

## Retrain Stage 1 on all mined clips (after the large held-out test)
Back up the 200-clip model first (training overwrites it), retrain (minutes), then test on the 200
clips that were never used for training (`runs\nexar_heldout`, clips 100–199 per label):
```
mkdir runs\baseline_200
copy runs\nexar_v4\stage1_model.joblib runs\baseline_200\
copy runs\nexar_v4\stage1_cv_metrics.json runs\baseline_200\
sotif-miner train-stage1 --run runs\nexar_v4 --root D:\data\nexar
sotif-miner rescore --run runs\nexar_heldout --model runs\nexar_v4\stage1_model.joblib
sotif-miner nexar-eval --run runs\nexar_heldout --root D:\data\nexar --split train --bootstrap 2000 --metrics-kind held_out --out-metrics runs\heldout_1300_ci.json
```
Do not evaluate the retrained model on `runs\nexar_big_heldout`: it has now trained on those clips.

## Re-feature after a feature fix (no detection re-run; CPU)
Every mined clip caches its detections/tracks in `perception\*.json.gz`, so fixed or new feature code only
needs `refeature` (writes a NEW run folder; the old one stays untouched), then retraining:
```
mkdir runs\model_1300
copy runs\nexar_v4\stage1_model.joblib runs\model_1300\
copy runs\nexar_v4\stage1_cv_metrics.json runs\model_1300\
sotif-miner refeature --run runs\nexar_v4 --config configs\nexar.yaml --out runs\nexar_v5
sotif-miner nexar-diagnose --run runs\nexar_v5
sotif-miner train-stage1 --run runs\nexar_v5 --root D:\data\nexar
```
Compare the `train-stage1` output with `runs\model_1300\stage1_cv_metrics.json` (step AUC 0.851 before).
Set `mining: {split_long_stretches: false}` in a config to reproduce the old single-window slicer.
Before testing the new model on held-out clips, re-feature them too (a model must see the same features
it was trained on):
```
sotif-miner refeature --run runs\nexar_heldout --config configs\nexar.yaml --out runs\nexar_heldout_v5
sotif-miner rescore --run runs\nexar_heldout_v5 --model runs\nexar_v5\stage1_model.joblib
sotif-miner nexar-eval --run runs\nexar_heldout_v5 --root D:\data\nexar --split train --bootstrap 2000 --metrics-kind held_out --out-metrics runs\heldout_v5_ci.json
```
High-recall triage: `sotif-miner train-stage1 --run runs\nexar_v5 --root D:\data\nexar --threshold 0.2`.

## Interaction cues (lead vehicle, cut-ins, VRUs, signed braking) — ablation
New features from cached tracks (no detection re-run). Re-feature from a run that has `perception\`
(e.g. `nexar_v4`), then train twice on the SAME features — without and with the new cues — so the only
difference is the cues:
```
sotif-miner refeature --run runs\nexar_v4 --config configs\nexar.yaml --out runs\nexar_v6
sotif-miner nexar-diagnose --run runs\nexar_v6
sotif-miner train-stage1 --run runs\nexar_v6 --root D:\data\nexar --legacy-features
sotif-miner train-stage1 --run runs\nexar_v6 --root D:\data\nexar
```
`--legacy-features` writes `stage1_model_legacy.joblib` / `stage1_cv_metrics_legacy.json`, so the two runs do
not overwrite each other. Compare the step AUCs (0.850 before) and the threshold tables at recall >= 0.9.
Only if the cues help, confirm on the untouched held-out clips:
```
sotif-miner refeature --run runs\nexar_heldout --config configs\nexar.yaml --out runs\nexar_heldout_v6
sotif-miner rescore --run runs\nexar_heldout_v6 --model runs\nexar_v6\stage1_model.joblib
sotif-miner nexar-eval --run runs\nexar_heldout_v6 --root D:\data\nexar --split train --bootstrap 2000 --metrics-kind held_out --out-metrics runs\heldout_v6_ci.json
```
Models trained before these cues still load and predict (they keep their own feature list).

## Confound check: does a cue time the event, or mark the kind of clip?
Seconds, on stored features. Compares each cue's pooled AUC with AUCs computed only *within* strata:
the same clip (event moment vs. its own quiet moments), the same light/weather/scene labels, and the same
traffic-density tertile. A cue near 0.5 "within" clips marks the clip, not the moment.
```
sotif-miner confound --run runs\nexar_v6 --root D:\data\nexar --out-json runs\confound_v6.json
sotif-miner confound --run runs\nexar_heldout_v6 --root D:\data\nexar
```
On a model-rescored run, `score.combined` is the learned model's probability; use the held-out run for it
(on training clips it would be in-sample).

## Diagnose the current model's windows (GPU, hours; resumable)
`nexar_v6` was written by `refeature`, so it has no `perception\` folder; borrow `nexar_v4`'s with
`--perception`. Apply the current model into a separate folder first (in-sample windows on training clips:
fine for diagnosis, not for measuring recall):
```
sotif-miner rescore --run runs\nexar_v6 --model runs\nexar_v6\stage1_model.joblib --out runs\nexar_v6_diag
sotif-miner diagnose --run runs\nexar_v6_diag --perception runs\nexar_v4 --only positive --limit 20
sotif-miner diagnose --run runs\nexar_v6_diag --perception runs\nexar_v4 --only positive
sotif-miner taxonomy --runs runs\nexar_v6_diag --out runs\taxonomy_v6
```
`--limit` counts clips (up to 2 windows each); time the first 20, then run the rest (Ctrl+C is safe).

## False-alarm experiments (CPU, minutes each, on stored features)
Leave out the clip markers (`--drop markers`), or give the model only change within each clip (`--no-raw`),
and compare false windows/min at recall >= 0.9 with the full model. Each writes its own files:
```
sotif-miner train-stage1 --run runs\nexar_v6 --root D:\data\nexar --drop markers
sotif-miner train-stage1 --run runs\nexar_v6 --root D:\data\nexar --no-raw
sotif-miner train-stage1 --run runs\nexar_v6 --root D:\data\nexar --drop markers --no-raw
```

## Step 1, automatic: are the false alarms real close calls? (GPU, no manual review)
One command cuts the clips, runs the blind VLM judge (no telemetry), scores it and prints the decision.
The judge is validated on the arms whose answer is known: labelled near-miss windows (it must call them close
calls) and unflagged normal windows (it should not). If it fails, the command says its verdicts are not usable.
Otherwise the false-alarm close-call share is corrected for the judge's own error rates (Rogan-Gladen) and the
judge's cause tags decide Step 2. Resumable: rerun the same command after a stop.
```
pip install -e ".[review]"
sotif-miner audit-false-alarms --run runs\nexar_heldout_v6_drop
```
If it reports the judge is not reliable, retry with the larger model (`ollama pull qwen3-vl:8b-instruct` once);
the clips are reused and only the judging restarts:
```
sotif-miner audit-false-alarms --run runs\nexar_heldout_v6_drop --config configs\vlm8b.yaml
```
Result: `runs\nexar_heldout_v6_drop\false_alarm_audit.json`.

### Optional: human review of the same clips
Three arms on real video, shuffled and blinded: every window the model fired on the held-out normal clips
(false alarms), random windows of the same normal clips it did NOT fire on (base rate), and windows around the
*labelled* event of near-miss clips (positive control). Clips are cut from the source videos with ffmpeg
(bundled by the `review` extra) under anonymous names; no GPU is needed for the human part.
```
pip install -e ".[review]"
sotif-miner review-sheet --run runs\nexar_heldout_v6_drop --near-miss 50 --unflagged 50
start runs\nexar_heldout_v6_drop\review.html
```
Type your name, review every item (keys 1-4, arrows, Space, S = slow motion, R = replay), press **Export CSV**.
A second person can review the same page in their own browser for an agreement score.
Independent blind judge on the GPU (Ollama; sees 10 frames per clip, no telemetry, resumable):
```
sotif-miner review-judge --run runs\nexar_heldout_v6_drop
```
Score everything together — open `review_key.json` only afterwards:
```
sotif-miner review-score --run runs\nexar_heldout_v6_drop --answers $env:USERPROFILE\Downloads\review_answers_<name>.csv --answers runs\nexar_heldout_v6_drop\review_judge.csv --out-json runs\review_scores.json
```
Native-video judge (journal #23): a small Qwen3-VL watches each whole clip at 4 frames/s instead of 10 stills, on
your GPU via transformers (2B in bf16; 4B in 4-bit). One command installs it, runs both and scores them against
your answers and the old judge, including "as a second-stage filter: keeps X of near-misses, removes Y of false
alarms":
```
& D:\work\SOTIF-Aligned\scripts\video_judge.ps1          # add -Skip4B to run only the 2B model
```
By hand: `sotif-miner review-judge --run runs\nexar_heldout_v6_drop --video-model Qwen/Qwen3-VL-2B-Instruct
--out runs\nexar_heldout_v6_drop\review_judge_video_2b.csv` (give each judge its own `--out`; runs resume from it).
Decision rule (set before running): the video judge is worth a second stage only if it keeps >= 90 % of the
near-misses AND removes >= 30 % of the flagged false alarms; it is a better judge if its close-call kappa with
you beats the old still-frame judge's.

Decision rules (set before reviewing): near-miss controls recognised < 70 % -> the review is not reliable;
flagged vs unflagged close-call rates (Fisher test) -> does the model find real close calls above the base rate;
"adjacent lane" in >= 30 % of flagged non-conflicts -> build lane-relative cues (corridor fix first).

## Scale checks: second reviewer, expert SOTIF tag check, second dataset (journal #24)
One command; steps 1-2 take minutes, step 3 hours (resumable):
```
& D:\work\SOTIF-Aligned\scripts\scale_check.ps1          # add -SkipCcd to do only steps 1-2
```
1. **Second reviewer:** `review-pack` zips the blind review page and its 236 clips (never the key) to
   `runs\nexar_heldout_v6_drop\review_pack.zip`. The reviewer unzips it, opens `review\review.html`, exports a CSV.
   Score it next to yours: `sotif-miner review-score --run runs\nexar_heldout_v6_drop --answers <yours> --answers <theirs>`.
   Until a second person answers, `review-score` also prints each rater against the dataset's own labels (Nexar's
   annotators, close call vs not): an independent second rater that needs nobody new.
   Rule (set before): close-call kappa >= 0.6 between the two people -> the human review is reproducible.
2. **Expert SOTIF tag check:** `expert-sheet` samples 50 diagnosed near-miss events at random and builds a blind page
   (`runs\expert_check_pack.zip`): the expert tags each clip's triggering condition, kinematic hazard, Euro NCAP 2026
   scenario and primary road user without seeing the pipeline's tags. Score:
   `sotif-miner expert-score --answers <expert csv>`. Rule (set before): a tag field is expert-supported if
   agreement >= 70 % and kappa >= 0.4. Functional insufficiency, causal layer and ISO area are not checkable from the
   video alone and stay unvalidated.
3. **Second dataset:** the Car Crash Dataset (CCD; 1,500 YouTube crash clips + 3,000 BDD100K normal clips, 5 s at
   10 fps). Download its `videos` folder from the Google Drive link on https://github.com/Cogito2012/CarCrashDataset
   and unzip under `D:\data\ccd`. Then `ccd-check` (counts, onset times), `ccd` (mining, same perception),
   `rescore --model` with the current Nexar-trained model (no retraining) and `nexar-eval --dataset ccd`.
   The same measures on the Nexar held-out clips are printed for comparison (step-level AUC is new in nexar-eval).
   Caveats, stated before the run: CCD clips are 5 s, so the miner's 2 s warm-up and short baselines leave ~3 s
   scored per clip; crashes (YouTube) and normals (BDD100K) come from different sources, so the pooled AUC partly
   measures source; recall (crash clips) and false windows/min (normal clips) are each within one source.

## Context check: why the Nexar model dropped on the Car Crash Dataset (journal #26)

On the Car Crash Dataset (5 s clips) the Nexar model fell from step AUC 0.93 to 0.60 (#24). Three suspects:
short clips, a model never trained on short context, and new footage. This separates them using cached
perception only (no detector re-run, no new data); about 30-60 min, resumable:

```powershell
cd D:\work\sotif-miner
conda activate sotif
Set-ExecutionPolicy -Scope Process Bypass
& D:\work\SOTIF-Aligned\scripts\context_check.ps1
```

- **A.** The 200 held-out clips are cut to 5 / 10 / 20 s / full (`sotif-miner crop`; positives end 0.4-2.0 s after
  the event, as in the Car Crash Dataset) and scored by v8. Same footage, less context.
- **B.** The training clips are cut to 5 s (held-out clips excluded with `--exclude`) and two models are trained on
  them: `s5` (feature levels + within-clip change) and `s5z` (within-clip change only).
- **C.** Both models score the Car Crash Dataset and 5 s Nexar cuts: same length, so the rest is new footage.

Rules, set before the run:
- sanity: v8 on full-length "cuts" reproduces the held-out step AUC (>= 0.90);
- R1: clip length is a main cause if v8 on 5 s Nexar cuts falls to <= 0.75;
- R2: a 5 s model works on Nexar if s5 or s5z reaches >= 0.80 on 5 s Nexar cuts;
- R3: the method transfers if that model's CCD step AUC is within 0.05 of its 5 s Nexar value;
- R4: absolute feature levels are camera-specific if s5z beats s5 on CCD by >= 0.03 while losing <= 0.03 on Nexar.

The last table (`sotif-miner metrics-table`) has every number, with per-scene step AUC for the Car Crash Dataset
(camera car involved vs other vehicles).

## Warm-up check: do the models fire at clip starts? (journal #27)

Journal #26 found that learned scores were not masked during the 2 s warm-up (fixed now), and that v8 drops on
10-20 s cuts, perhaps because z-scores are noisy while their 10 s baseline is still short. This measures where
false windows start, then re-scores everything with the fix (about 30-45 min, resumable; run context_check.ps1
first):

```powershell
cd D:\work\sotif-miner
conda activate sotif
Set-ExecutionPolicy -Scope Process Bypass
& D:\work\SOTIF-Aligned\scripts\warmup_check.ps1
```

Rules, set before the run:
- W1: warm-up firing is confirmed if >= 90% of s5's false windows on 5 s cuts start in the first 2 s;
- W2: v8 has a start-up effect if its false-window rate on held-out negatives is >= 2x higher at 2-10 s than
  after 10 s;
- W3: the mask is kept if, on the held-out clips, v8's false windows/min drop and recall drops by <= 0.02.

## Label check: the 5 s models with clean warm-up labels (journal #28)

The training labels let the event band override the warm-up (#27); fixed. This re-measures the step AUCs with
the fixed labels, re-trains the 5 s models and scores them on Nexar and the Car Crash Dataset (about 30-45 min,
resumable; needs context_check.ps1 and warmup_check.ps1 to have run):

```powershell
cd D:\work\sotif-miner
conda activate sotif
Set-ExecutionPolicy -Scope Process Bypass
& D:\work\SOTIF-Aligned\scripts\label_check.ps1
```

Rules, set before the run:
- L1: v8's dip on 10-20 s cuts is a labelling effect (steps before a Nexar event counted as normal driving) if
  its AUC against negative clips only is >= 0.85 on the 20 s and 10 s cuts;
- L2: a 5 s model is the better choice for new footage if it beats v8 on CCD by >= 0.05 step AUC while staying
  within 0.02 of v8 on full Nexar clips.

## Mixed-length check: one model for long clips and short / new footage (journal #29)

Trains one Stage-1 model on full, 20 s, 10 s and 5 s cuts of the same training clips (held-out clips excluded;
CV folds keep all cuts of a clip together), in four variants: with / without absolute levels, with / without
length balancing (`train-stage1 --add-run ... --balance-lengths`). Each is scored on the held-out clips at every
length and on the Car Crash Dataset. About 3-5 h, resumable; needs the context, warm-up and label checks:

```powershell
cd D:\work\sotif-miner
conda activate sotif
Set-ExecutionPolicy -Scope Process Bypass
& D:\work\SOTIF-Aligned\scripts\mixed_check.ps1
```

Rules, set before the run:
- M1 (keeps v8 on long clips): full held-out clips, step AUC >= 0.950 and false windows <= 2.30 / min at recall
  >= 0.90;
- M2 (keeps the short-clip robustness): CCD step AUC >= 0.711 and 5 s Nexar cuts >= 0.945;
- M3 (fixes the mid-length dip): 20 s and 10 s cuts step AUC >= 0.85;
- a model passing M1 and M2 becomes the single default (highest CCD AUC among those that pass); otherwise the
  v8 / s5z split stays.

## Benchmark check: the official Nexar test set and published methods (journal #30)

Scores the rule score, v8, mix, mixz and a new past-only `mixc` on the official Nexar test set (1,344 clips) with
the challenge's measures, next to the published results (UString, DSTA, FCW ADAS, BADAS-Open). It also checks the
diagnosis cards' light / weather tags against Nexar's annotators. Model and clip-score choices are made on 10 s
anticipation cuts of the held-out clips and saved to `runs\benchmark_choice.json` before any test clip is scored.
test-private has never been used.

First download the two test splits from the same Hugging Face dataset as the training clips, next to `train`:
`D:\data\nexar\test-public\{positive,negative}\` and `D:\data\nexar\test-private\{positive,negative}\`
(videos + `metadata.csv`). Then (about 4-6 h, resumable):

```powershell
cd D:\work\sotif-miner
conda activate sotif
git -C D:\work\SOTIF-Aligned pull
Set-ExecutionPolicy -Scope Process Bypass
& D:\work\SOTIF-Aligned\scripts\benchmark_check.ps1
```

Rules, set before the run (the reasons are in docs/PAPER_PLAN.md):
- B1 (beats the published academic and industrial baselines): primary model, all 1,344 clips, pooled AP 95% CI
  lower bound > 0.58;
- B2 (matches BADAS-Open): pooled AP CI upper bound >= 0.86; otherwise the gap is reported with the resource
  difference;
- B3 (held-out reuse did not inflate results): primary model's test-private pooled AUC >= its held-out pooled
  AUC - 0.05;
- C1 (scene tags agree with independent labels): light kappa >= 0.6; weather reported only.

## autoresearch: the Karpathy loop on Stage 1 (unattended)
An agent edits one file (`src/sotif_miner/mining/experimental.py`), runs one fixed experiment, and keeps or reverts
the change with git, round after round. The referee `sotif-miner autoresearch-eval` measures (5-fold CV AUC over 3
fold/seed draws, false windows/min at recall >= 0.9, within-clip AUC), decides KEEP/DISCARD and logs to
`autoresearch/state/` (git-ignored). Seven roles in `.claude/agents/` (planner, feature-engineer, runner, evaluator,
auditor, analyst, scribe); `.claude/settings.json` allows only the commands and the one file the loop needs and
denies reading the held-out run. Instructions: `autoresearch/program.md`. One round takes roughly 10-15 min.

Needs Claude Code on this PC (where the GPU and data are), started from the repo folder:
```
cd D:\work\SOTIF-Aligned
claude
```
then type: `Read autoresearch/program.md and run the loop. Tag: nov29.`
Check the referee alone first (baseline, ~10-15 min):
```
mkdir autoresearch\state
sotif-miner autoresearch-eval --run D:/work/sotif-miner/runs/nexar_v6 --perception D:/work/sotif-miner/runs/nexar_v4 --root D:/data/nexar --heldout D:/work/sotif-miner/runs/nexar_heldout --desc baseline
```

### autoresearch without Claude Code: the catalog sweep (PowerShell only)
The same loop and referee, with the ideas taken from a catalog of 13 physically motivated cues
(`src/sotif_miner/mining/cue_catalog.py`: curve-following corridor, adjacent-lane closing, headway, stopped ego,
lead braking, cut-in lead switch, VRU closing, ...). Round 0 scores the recommended model; each round adds one cue and
keeps it only on a KEEP verdict. All cues are computed once and cached (first run ~10-20 min), then each round only
retrains (~5-10 min). Survivors are written into `experimental.py` (`KEPT`). Run from the repo folder:
```
cd D:\work\SOTIF-Aligned
sotif-miner autoresearch-sweep --run D:/work/sotif-miner/runs/nexar_v6 --perception D:/work/sotif-miner/runs/nexar_v4 --root D:/data/nexar --heldout D:/work/sotif-miner/runs/nexar_heldout
git add src/sotif_miner/mining/experimental.py
git commit -m "autoresearch sweep: kept cues"
```
Every round is in `autoresearch\state\results.tsv`; the summary in `autoresearch\state\sweep_result.json`.

### Stage 1 on the GPU with XGBoost
`--gbm xgboost` swaps the Stage-1 booster for XGBoost with the same capacity (300 trees, rate 0.05, 31 leaves),
trained on the GPU (`--device cuda`, the default; it falls back to the CPU with a warning if CUDA is unusable).
A different booster is a different model: re-run the sweep with it (its own loop state, `autoresearch\state_xgboost`)
and use the XGBoost model in the held-out check - never mix cues chosen under one booster with the other.
```
pip install -e ".[xgboost]"
python -c "import xgboost; print(xgboost.__version__, xgboost.build_info().get('USE_CUDA'))"
sotif-miner autoresearch-sweep --run D:/work/sotif-miner/runs/nexar_v6 --perception D:/work/sotif-miner/runs/nexar_v4 --root D:/data/nexar --heldout D:/work/sotif-miner/runs/nexar_heldout --gbm xgboost
```
Its round 0 is the XGBoost baseline; compare it with the scikit-learn baseline (AUC 0.9168) before switching models.

**Paired keep rule (re-check).** The referee now also requires the AUC gain to survive a paired clip bootstrap
(the 95% interval of the gain over resampled clips must lie above zero); the table shows it per cue. To re-judge
the 13 catalog cues under the stricter rule without touching the working model, use a fresh state folder and
`--no-write` (~45 min on the GPU):
```
sotif-miner autoresearch-sweep --run D:/work/sotif-miner/runs/nexar_v8 --perception D:/work/sotif-miner/runs/nexar_v4 --root D:/data/nexar --heldout D:/work/sotif-miner/runs/nexar_heldout --gbm xgboost --state autoresearch/state_paired --no-write
```
**Paired false-windows check (re-check).** False windows/min at a single operating point jumps by ~0.3/min on
its own (the threshold grid is coarse), so a rise now vetoes a cue only when it is > 0.15/min *and* its paired
bootstrap interval lies above zero; guardrails use the seed-averaged predictions. Re-check the one cue that
passed the paired AUC test (~7 min on the GPU; reuses the cue cache, writes nothing):
```
sotif-miner autoresearch-sweep --run D:/work/sotif-miner/runs/nexar_v8 --perception D:/work/sotif-miner/runs/nexar_v4 --root D:/data/nexar --heldout D:/work/sotif-miner/runs/nexar_heldout --gbm xgboost --state autoresearch/state_paired --only z.edge_close_vehicles --no-write
```
`refeature` now uses all CPU cores (`--workers`), and z-scores are vectorised and built once per clip in
cross-validation (identical numbers, tested).

**False-alarm fixes (journal #22).** Two changes aimed at the ~2.3 false windows/min that the blind review showed
are genuine false alarms: `z.brake_no_conflict` (the car's own braking with no road user closing in - 13% of false
alarms) and hard-negative retraining (`train-stage1 --hard-negatives`: the model's own false alarms on ordinary
driving are found by inner cross-validation on the training clips and repeated). One command: the referee judges
both on the training clips (~40 min); only what it keeps is built and checked once on the 200 held-out clips,
paired against the current v8 model (~45-90 min more):
```
& D:\work\SOTIF-Aligned\scripts\false_alarm_fix.ps1
```

### autoresearch: final held-out check (once, by the human, after the loop)
Re-feature with the kept cues, retrain the recommended model, and score the untouched held-out clips once:
```
sotif-miner refeature --run runs\nexar_v4 --config configs\nexar.yaml --out runs\nexar_v7
sotif-miner train-stage1 --run runs\nexar_v7 --root D:\data\nexar --drop markers
sotif-miner refeature --run runs\nexar_heldout --config configs\nexar.yaml --out runs\nexar_heldout_v7
sotif-miner rescore --run runs\nexar_heldout_v7 --model runs\nexar_v7\stage1_model_drop.joblib
sotif-miner nexar-eval --run runs\nexar_heldout_v7 --root D:\data\nexar --split train --bootstrap 2000 --metrics-kind held_out --out-metrics runs\heldout_v7_ci.json
```
Compare with `runs\heldout_v6_drop_ci.json` (recall 0.92, 2.3 false windows/min, 0.74 discarded).
With XGBoost, add `--gbm xgboost` to `train-stage1` and rescore with `runs\nexar_v7\stage1_model_drop_xgb.joblib`.

## Phase 4 — closed loop (fine-tune the detector on mined failures, prove it helps)
Label-free (runs with what you have). The honest proof is re-mining held-out clips, not pseudo-label AP.
```
# 1) build a COCO co-training dataset from the top failure clusters + core replay frames
sotif-miner export-manifest --mine-run runs\nexar_v4 --taxonomy runs\taxonomy --diagnose-run runs\nexar_v4 --out datasets\cotrain_v1

# 2) fine-tune RF-DETR-nano (fits ~6 GB; raise --size on a bigger GPU)
sotif-miner finetune --dataset datasets\cotrain_v1 --out checkpoints\ft_v1 --size nano --epochs 20 --batch-size 2 --grad-accum 8

# 3) re-mine the SAME held-out clips with the fine-tuned detector
#    (make configs\ft.yaml = nexar.yaml but detector.weights: "checkpoints\ft_v1\...best.pth";
#     leave detector.class_names unset: the checkpoint reports its own class names)
sotif-miner nexar --root D:\data\nexar --split train --skip 100 --limit 100 --config configs\ft.yaml --out runs\nexar_heldout_ft

# 4) paired before/after comparison with CIs + anti-forgetting gate
sotif-miner eval-closed-loop --before runs\nexar_heldout --after runs\nexar_heldout_ft --root D:\data\nexar --out-metrics runs\closed_loop.json
```
For the labelled version, see the next section (CODA).

## Phase 4 with CODA labels — does fine-tuning really improve detection?
Fine-tunes RF-DETR on **CODA2022 val** (4,884 images, 29 categories, every box flagged corner case or not) plus
2,000 Nexar *replay* frames (labelled by the current detector, so ordinary cars and pedestrians are not forgotten;
held-out clips are never used), then scores base and fine-tuned on the **untouched CODA2022 test** set (43
categories, 14 never seen in training). One command, unattended, resumable (finished steps are skipped):
```
cd D:\work\sotif-miner
conda activate sotif
Set-ExecutionPolicy -Scope Process Bypass
& D:\work\SOTIF-Aligned\scripts\phase4_coda.ps1
```
(Run it with `&` in the same window: a new `powershell -File` window loads your profile, which can switch conda back
to base, and then `sotif-miner` is "not recognized".)
Fine-tuning dependencies (once): RF-DETR's training extras (pytorch_lightning etc.), pinned to the rfdetr version you
already have so pip does not swap it, then check that torch still sees the GPU:
```
$v = (pip show rfdetr | Select-String '^Version').ToString().Split()[-1]
pip install "rfdetr[train,loggers]==$v"
python -c "import torch, pytorch_lightning; print(torch.__version__, torch.cuda.is_available())"
```
If that prints `False` (pip replaced the CUDA build of torch), reinstall it as in the setup section:
`pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128`.

Steps it runs (same commands work by hand):
```
sotif-miner coda-prepare --coda-val D:\data\CODA2022-val --out datasets\coda_ft --replay-run runs\nexar_v4 --heldout runs\nexar_heldout --replay-frames 2000
sotif-miner coda-eval --coda-test D:\data\CODA2022-test --seen-from D:\data\CODA2022-val --size small --out runs\coda_eval\base_small.json
sotif-miner coda-eval --coda-test D:\data\CODA2022-test --seen-from D:\data\CODA2022-val --size medium --out runs\coda_eval\base_medium.json
sotif-miner finetune --dataset datasets\coda_ft --out checkpoints\coda_small --size small --epochs 15 --batch-size 2 --grad-accum 8
sotif-miner coda-eval --coda-test D:\data\CODA2022-test --seen-from D:\data\CODA2022-val --size small --weights <best .pth printed by finetune> --out runs\coda_eval\ft_small.json
sotif-miner coda-compare --coda-test D:\data\CODA2022-test --seen-from D:\data\CODA2022-val --base runs\coda_eval\base_small.json --tuned runs\coda_eval\ft_small.json --out runs\coda_eval\compare_small.json
```
What it reports: class-agnostic **recall** (a box with IoU >= 0.5 at the pipeline's 0.25 threshold, whatever class it
was given) on all objects, corner-case objects, the 14 unseen categories and night images, each with a paired
bootstrap 95% CI for the change; COCO AR@100 / AP; and mAP on the everyday classes both models name the same way
(a forgetting check). Base vs fine-tuned use the **same size** (small); base medium is the detector Stage 1 uses
today, shown for reference. `datasets\coda_ft` hard-links the CODA images (no extra disk on the same drive).
Quick smoke test first (a few minutes): add `--max-images 200` to a `coda-eval` command.
If small runs out of GPU memory: `-Size nano` (or `--resolution 448` on `finetune`).
Result on your GPU (journal #17): 15 epochs in 4.3 h; corner-case recall 0.343 -> 0.815, all objects 0.581 -> 0.806.

## Phase 4, part 2 — does the fine-tuned detector improve Nexar mining?
Re-mines Nexar with the CODA-fine-tuned detector, retrains Stage 1 on the new tracks with the working recipe
(XGBoost, drop markers) and scores the same 200 held-out clips next to `runs\heldout_v8_xgb_ci.json`. Held-out first
(~2 h, with a quick look using the current model), then the 1,300 training clips (~12-16 h). Resumable.
```
cd D:\work\sotif-miner
conda activate sotif
Set-ExecutionPolicy -Scope Process Bypass
& D:\work\SOTIF-Aligned\scripts\phase4_nexar.ps1
```
`-HeldoutOnly` stops after the quick look. By hand, mining with a fine-tuned checkpoint is
`sotif-miner nexar ... --detector-weights checkpoints\coda_small\checkpoint_best_total.pth --detector-size small`.

## Phase 4 control — fine-tuning or the smaller model?
Part 2 changed two things at once (base medium -> CODA-fine-tuned small). This mines the 200 held-out clips with
the **un-tuned** RF-DETR-small (~2 h, `runs\nexar_heldout_basesmall`), scores them with the v8 Stage-1 model, and runs
two paired comparisons in which only the detector differs: base small -> fine-tuned small (the fine-tuning effect)
and base medium -> base small (the size effect). Unattended, resumable:
```
cd D:\work\sotif-miner
conda activate sotif
Set-ExecutionPolicy -Scope Process Bypass
& D:\work\SOTIF-Aligned\scripts\phase4_control.ps1
```
Needs `runs\nexar_heldout_v8` and `runs\nexar_heldout_ft_oldmodel` from part 2. Stage 1 is not retrained per
detector (#18 showed that retraining did not change the pattern); `-Full` adds the 1,300 training clips and a
retrain (~18 h). `-CompareOnly` re-runs only the comparisons (`runs\closed_loop_finetune_effect.json`,
`runs\closed_loop_size_effect.json`).
