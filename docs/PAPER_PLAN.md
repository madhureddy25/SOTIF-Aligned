# Paper plan: closing the five gaps a Q1 reviewer would raise

This file records what each gap needs, what is now in place, and what is still open. It also fixes the paper's
one claim, so that results can be judged against it rather than collected.

| # | Gap | State | What closes it |
|---|---|---|---|
| 1 | No comparison with published methods | **Closed (#30)**: AP 0.73 [0.70, 0.76] vs UString 0.48, DSTA 0.53, FCW ADAS 0.58; BADAS-Open 0.86 | Our models on the official Nexar test set, same measures as the published table |
| 2 | The novelty is "the combination" | **Decided below** | One claim, with everything else as support |
| 3 | The SOTIF part is unvalidated | **Wording narrowed**; scene-condition check fixed, to rerun (one command); causes still need the expert | Tags against independent labels; narrower wording |
| 4 | The 200 held-out clips were reused | **Closed (#30)**: test-private AUC 0.743 vs held-out 0.708; same model ranking on both | test-private (never touched) with choices frozen beforehand |
| 5 | CCD numbers can be misread | **Framing fixed below** | Separate table, named metric, published cross-dataset context |

## 1. Comparison with published methods

The Nexar challenge test set (1,344 clips: test-public + test-private) has published results from the BADAS
paper (arXiv 2510.14876, Table 3). All were trained on Nexar's public 1,500 clips, as ours are, except BADAS 1.0.

| Method | Pooled AP | Pooled AUC | Trained on |
|---|---|---|---|
| UString | 0.48 | 0.48 | Nexar 1,500 |
| DSTA | 0.53 | 0.54 | Nexar 1,500 |
| FCW ADAS (YOLOv11 + lane rules) | 0.58 | 0.64 | rule-based |
| BADAS-Open (V-JEPA2 ViT-L, end to end) | 0.86 | 0.88 | Nexar 1,500 |
| BADAS 1.0 | 0.91 | 0.91 | 40k proprietary clips |

`anticipation-eval` computes the same measures (pooled AP and AUC, plus the challenge's mAP over the 0.5 / 1.0 /
1.5 s groups) with clip-bootstrap 95% CIs. `crop --before-event` makes the same kind of clip from our held-out
clips (10 s, ending 0.5 / 1.0 / 1.5 s before the event), so model and clip-score choices are made there and never
on the test set.

Why not run BADAS-Open ourselves: its public weights were trained on all 1,500 training clips, including our 200
held-out clips, so it cannot be scored fairly on the held-out set. On the test set the published numbers are the
fair comparison, and we quote them as published.

What the comparison can and cannot say:
- It is a **task mismatch in our disfavour**: the test clips end before the event, so they measure anticipation;
  the miner was built to find events in long recordings. A result near the baselines is therefore a lower bound
  for the mining task.
- The resource gap is part of the result: our scorer is a gradient-boosted model on 27 interpretable features
  from a frozen detector, trained on one laptop GPU; BADAS-Open fine-tunes a ~300M-parameter video
  transformer.
- Pre-set rules (B1-B3) are in the script header and in RUN_ON_WINDOWS.md. If B1 fails, the paper says so and the
  claim in section 2 still stands, because it does not rest on beating anyone.

## 2. The one claim

> **Near-miss mining results on dashcam benchmarks are inflated by evaluation artefacts — clip length,
> per-clip warm-up and the event-band definition — and controlling for them changes which model looks best.**

Evidence already in hand (journal numbers in brackets):
- **The benchmark flips the ranking (#30).** v8, the best model on full held-out clips (step AUC 0.960), is
  second-worst on the official Nexar test set (AP 0.583, the FCW ADAS level). The model trained on mixed lengths
  with past-only context reaches AP 0.732 [0.703, 0.763]. Choosing on the long-clip benchmark would have picked
  the wrong model for the short-clip one.
- **Clip length.** The full-clip model falls from step AUC 0.96 to 0.55-0.61 on 10-20 s cuts of the same clips
  (#26). Training on mixed lengths removes the collapse (0.95-0.96 at every length, #29).
- **Warm-up.** 27 of the 140 false windows on normal held-out clips start in the first 2 s, before the
  per-clip baseline exists; on 5 s cuts all 100 do, so every normal clip looked flagged (#27). Masking it cuts
  v8's false windows from 2.34 to 1.95 per minute at no cost in recall, and turns the 5 s models from useless
  (100% of normal clips flagged) into the best short-clip models (11-15%).
- **Event-band labels.** A labelling bug let the event band win over the warm-up; fixing it lowered the 5 s
  models' cross-validated AUC by about 0.02 (0.966 -> 0.948, 0.956 -> 0.932), so the earlier numbers were
  slightly optimistic (#28).
- **The remaining false alarms are real.** A blind reviewer, agreeing with Nexar's annotators at kappa 0.96,
  finds no hidden close calls in them (#20, #25), so precision is not understated by missing labels.
- **Zero-shot VLM judges do not fix them.** Still-frame judges recognise 8-12% of real near-misses (#14);
  video-native judges agree with the human at kappa 0.00-0.07 (#23).
- **Within-clip confounds.** Lead-vehicle size, corridor occupancy and glare separate clips, not moments (within
  clips they fall to about 0.5-0.6); the model still scores 0.938 within clips, and the markers were dropped
  (#10).

What the paper does with this:
- Title direction: *"What inflates near-miss mining results: clip-length, warm-up and label artefacts in dashcam
  event mining, with a laptop-scale miner as the test case."*
- Venue: IEEE T-ITS or Transportation Research Part C (evaluation methodology for ITS perception). The SOTIF
  taxonomy becomes a case study section, not the headline.
- The pipeline (diagnosis agent, taxonomy, fine-tuning) is presented as the system the artefacts were found in,
  in one section, with its own measured results. Each part's prior art is cited as such (RELATED_WORK.md,
  "What is not new").
- Each artefact gets the same layout: how it shows up, the controlled experiment, the size of the effect with a
  CI, and a recommended protocol fix. The recommended protocol is the paper's practical contribution.

Fallback if a reviewer says "artefacts in your own pipeline": the benchmark run checks the clip-length effect on
the official 10 s test clips, CCD shows it on 5 s clips, and the published methods were also trained and tested on
a single clip length. The protocol checks are cheap for anyone to run on their own model.

## 3. The SOTIF part

What changes in wording (applied in PROJECT_SUMMARY.md):
- "Area 2 / Area 3" becomes **"recurring / singleton in this corpus"**. ISO 21448's areas are about whether a
  scenario is known to the developer, which a corpus count cannot establish. The SOTIF link is stated as: the
  taxonomy's axes follow the standard's triggering-condition categories (environment, other road users, ego
  behaviour), and its output is an input to a hazard analysis, not a classification under the standard.

What can be validated now, with independent labels:
- **Scene conditions.** `condition-check` compares the diagnosis cards' illumination and weather tags with the
  light and weather labels of Nexar's annotators on all 650 near-miss clips (agreement, Cohen's kappa with a
  clip-bootstrap CI, confusion table). Rule C1: kappa >= 0.6 on light. Weather is reported but not ruled on,
  because nearly every clip is "clear" and kappa is unstable at that prevalence.

What still needs people:
- **Conflict type and root cause.** The 50-event expert page (`runs\expert_check_pack.zip`) is built and blind. A
  second rater would let us report inter-rater kappa too. Until then the paper reports cause tags as
  "VLM-assigned, unvalidated" and makes no claim that rests on them.
- If no expert answers arrive, the SOTIF section shrinks to the scene-condition result plus the taxonomy as a
  descriptive output. The main claim (section 2) does not depend on it.

## 4. Reuse of the held-out clips

- **test-private has never been mined, scored or looked at.** test-public was scored once in journal #4 with an
  old model and informed no decision since; it is mined again with today's detector.
- Every choice (which model is primary, which clip score each model uses) is made on held-out anticipation cuts
  and written to `runs\benchmark_choice.json` before any test clip is scored. The script reads that file back on a
  rerun instead of choosing again.
- **Rule B3** tests the reuse directly: if the primary model's test-private AUC is within 0.05 of its held-out AUC,
  reuse did not inflate the held-out numbers measurably. AUC is used, not AP, because AP depends on the share of
  positives, which differs between the two sets.
- In the paper, the held-out set is called a **validation set** from here on, and only test-private numbers are
  reported as test results.

## 5. Framing the Car Crash Dataset numbers

- Published CCD numbers (AP near 0.99) are **within-dataset**: trained on CCD's training split, tested on its test
  split, frame-level AP with mean time-to-accident. Ours are **zero-shot cross-dataset transfer**: trained on Nexar
  only, never shown a CCD clip, measured as step AUC. The two are not comparable and are never put in one table.
- Other benchmarks are hard for published methods too. In the BADAS paper's Table 3 (ego-centric subsets of DAD,
  DADA and DoTA), DSTA and UString reach ROC AUC 0.54-0.61 on every benchmark and AP 0.06 on DAD. Their training
  protocol there is not ours, so this is context, not a comparison. Our 0.73 step AUC is reported as zero-shot
  transfer, next to that context.
- CCD has a known shortcut: crash clips come from YouTube uploads and normal clips from BDD100K, so source, camera
  and resolution separate the classes. Within-dataset models can learn the source; a zero-shot model cannot. That
  is one more reason the published CCD AP is not a target for us.
- In the paper: one "transfer" table (CCD, zero-shot, step AUC with CIs, split by whether the camera car is
  involved: 0.82-0.86 when it is, 0.55-0.63 when it is not). The text states the metric and the protocol in the
  table caption.

## Benchmark result (#30)

| | pooled AP, all 1,344 test clips | pooled AUC | test-private AUC |
|---|---|---|---|
| mixc (primary, chosen on held-out cuts) | **0.732** [0.703, 0.763] | 0.736 [0.710, 0.763] | 0.743 [0.706, 0.778] |
| UString / DSTA / FCW ADAS (published) | 0.48 / 0.53 / 0.58 | 0.48 / 0.54 / 0.64 | - |
| BADAS-Open / BADAS 1.0 (published) | 0.86 / 0.91 | 0.88 / 0.91 | - |

B1 passes (beats the academic and industrial baselines), B2 fails (0.13 AP below BADAS-Open), B3 passes (no
inflation from reusing the held-out clips). How to say it in the paper: *a laptop-scale, interpretable miner
beats the published academic and industrial baselines on the official test set and is 0.13 AP behind the best
open video foundation model; the gap is the price of 27 features instead of end-to-end video learning.*

## What is still open after the benchmark run

1. Rerun the scene-condition check (gap 3; fixed after #30, minutes):
   `sotif-miner condition-check --run runs\nexar_v6_diag --root D:\data\nexar --out-json runs\condition_check.json`.
2. The expert's answers (gap 3, causes). Nothing else replaces them.
3. A second reviewer for the review pack (inter-rater kappa between humans; the reviewer-vs-annotator kappa 0.96
   already covers reproducibility of the close-call verdicts).
4. Writing the paper around section 2.
