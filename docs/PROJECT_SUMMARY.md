# Project summary: SOTIF-aligned dashcam edge-case miner

A short, self-contained summary of the whole project for a thesis chapter or report. Every number below was
measured; the full evidence, including every failed attempt, is in the project journal
([WHAT_WE_DID.md](WHAT_WE_DID.md), entries #1-#28). The `#n` references point there.

---

## 1. Problem and goal

Safety teams have far more dashcam video than they can watch, and the dangerous moments in it are rare and
brief. ISO 21448 (SOTIF) asks them to find *triggering conditions*: situations in which a system that works
as designed still behaves unsafely. They then have to move those conditions from "unknown" to "known".

The goal was an end-to-end pipeline that:
1. takes raw monocular dashcam video;
2. finds the rare near-miss moments and discards routine driving;
3. explains why each moment was dangerous;
4. groups the moments into recurring, SOTIF-tagged failure modes;
5. exports training data aimed at those modes.

Constraint: everything runs offline on one laptop GPU (RTX 3050, 6 GB) with local, permissively licensed
models (RF-DETR, Apache-2.0; local vision-language models).

## 2. System

| Stage | Method | State |
|---|---|---|
| 1. Mining | RF-DETR detector and a camera-motion-compensated tracker. Per-0.5 s features: change against the clip's own previous 10 s, interaction cues (lead road user, closing road users, nearby VRUs, ego braking) and absolute levels. A gradient-boosted scorer (XGBoost) slices 4-8 s candidate windows. | Validated on held-out clips |
| 2. Evidence | Keyframe compression, zoomed and contrast-enhanced crops, a telemetry header | Built |
| 3. Diagnosis | 4-step agent with a local VLM, deterministic root-cause attribution and a hallucination critic | Run on all 650 near-miss clips |
| 4. Taxonomy | Clusters events into ranked failure modes along ISO 21448's triggering-condition axes (environment, other road users, ego behaviour), marked recurring or singleton in the corpus | Run at full scale |
| 5. Remediation | Detector fine-tuning on corner-case labels (CODA) with replay frames, plus paired before/after tests | Measured (#17-#19) |

Engineering:
- a Python package (`sotif-miner`) with a CLI and 192 automated tests;
- one-command PowerShell scripts for every experiment;
- bootstrap confidence intervals on headline numbers;
- decision rules written down before each run.

## 3. Data and evaluation protocol

- **Nexar collision/near-miss dataset:** 1,500 training-split clips of about 40 s each, half with a labelled
  event and alert time.
  - 1,300 clips are used for training, always with 5-fold cross-validation grouped by clip.
  - **200 clips (100 with an event, 100 without) are held out.** They were never used for training, feature
    selection or threshold choice, and only scored once per finished model.
- **Car Crash Dataset (CCD)** as a second dataset: 1,500 crash clips (YouTube) and 3,000 normal clips
  (BDD100K), each 5 s long.
- **Measures:**
  - *Step AUC*: how well the score ranks moments inside the event band against all other moments.
  - *Recall*: share of event clips that get a window on the event.
  - *Early recall*: share of event clips flagged before the official alert time.
  - *False windows per minute*: windows on clips without an event.
  - *Video discarded*: share of footage a reviewer no longer has to watch.
- **Rules:** each experiment had its decision rules written down before it ran (RUN_ON_WINDOWS.md). Changes to
  the model were accepted only through a paired clip bootstrap on the training clips (#21).

## 4. Main results

### 4.1 Mining (Stage 1), working model on the 200 held-out clips

| Measure | Value [95% CI] |
|---|---|
| Step AUC | 0.930 [0.912, 0.946] |
| Recall | 0.93 [0.88, 0.98] |
| Early recall (before the official alert) | 0.79 [0.71, 0.87] |
| Median lead time before the alert | 2.94 s [2.49, 3.40] |
| False windows per minute of normal driving | 2.34 [2.00, 2.66], **1.95 after the warm-up fix** (#27) |
| Video discarded | 0.74 |

- **Cross-validated AUC on the 1,300 training clips:** 0.920.
- **Within-clip AUC: 0.938.** This is the score's AUC when the event moment is compared only with other moments
  of the same clip (#10). It shows the model times the event rather than recognising "dangerous-looking clips".
- **Larger held-out test:** an earlier model, trained on only 200 clips, was scored on 1,100 unseen clips. It
  reached recall 0.88 [0.86, 0.91], inside the interval that cross-validation predicted (#5).

How the miner got there:

| Step | Change | Effect |
|---|---|---|
| #1 | Signals rebuilt as change against each clip's own baseline | Ended saturation: the first signals fired on every clip |
| #7, #8 | Two pipeline bugs fixed: a feature that was always zero, and a window slicer that lost recall at low thresholds | Correctness |
| #9 | Interaction cues from the cached tracks | AUC 0.850 → 0.917; held-out false windows 3.8 → 2.1/min; video discarded 0.60 → 0.75 |
| #15, #21 | Automated cue search (13 candidate cues, paired bootstrap referee) | One cue kept: +0.0026 [+0.0013, +0.0040] |
| #16 | Pedestrians fixed in the interaction cues: a class-name mismatch had made them invisible | Small gain; removes a real flaw |
| #27, #28 | Warm-up mask, and a training-label fix that makes the warm-up win over the event band | False windows 2.34 → 1.95/min at the same recall |

### 4.2 Diagnosis and taxonomy (Stages 3-4)

- **Diagnosis at full scale.** All 650 near-miss clips were diagnosed: 1,142 windows and 3,360 VLM calls,
  with 99.97% valid JSON on the first try and 1.8% of cards sent to review.
- **Failure modes.** The 856 events that were not inconclusive form 56 modes (35 recurring). 45% of the
  events fall in two modes: closing conflicts with a car by day (246) and by night (139).

### 4.3 Detector fine-tuning (Stage 5)

RF-DETR-small was fine-tuned on CODA corner-case labels and scored on the untouched CODA test set
(39,345 objects):

| Objects | Base model recall | Fine-tuned recall | Change [95% CI] |
|---|---|---|---|
| Corner cases | 0.34 | 0.82 | +0.47 [+0.46, +0.49] |
| Categories never seen in training | 0.31 | 0.67 | +0.36 [+0.27, +0.44] |

Ordinary objects improved as well (0.75 → 0.80).

### 4.4 Is the evaluation itself trustworthy?

- **The flagged false alarms are real false alarms (#20).** One reviewer watched all 233 review clips blind.
  - The reviewer called 96% [87, 99] of the labelled near-misses close calls.
  - Of the windows the model fired on normal clips, the reviewer called 0.7% [0, 4] close calls, the same
    rate as in random normal driving (one-sided Fisher p = 0.74).
  - So Nexar's normal clips do not hide unlabelled close calls, and the precision numbers stand.
- **The reviewer is reproducible (#25).** Against Nexar's own annotators (an independent labelling), the
  reviewer agrees at **kappa 0.96** (raw agreement 0.987 [0.963, 0.996], n = 231).

### 4.5 Comparison with published methods (#30)

On the official Nexar test set (1,344 clips of about 10 s, ending 0.5-1.5 s before the event), the model chosen
beforehand on the held-out clips (mixed lengths, past-only context) reaches **pooled AP 0.732 [0.703, 0.763]**
and AUC 0.736. Published results on the same clips: UString 0.48, DSTA 0.53, an FCW ADAS system 0.58,
BADAS-Open 0.86 (a video foundation model fine-tuned end to end), BADAS 1.0 0.91 (40k proprietary clips). On
test-private, never used before, AUC is 0.743 against 0.708 on the held-out cuts, so reusing the held-out clips
did not inflate the results. The full-clip model v8 reaches only 0.583 here: the best model on one benchmark is
not the best on the other.

## 5. What did not work (negative results)

These results are reported because they limit the claims above and show where the remaining problems are.

1. **More training data did not help (#6).** Going from 200 to 1,300 clips left the step AUC unchanged
   (0.855 → 0.851). The model is limited by its features, not by data.
2. **The features look saturated near AUC 0.92 (#15, #21, #22).**
   - 12 of 13 candidate cues were within noise, including every lane-relative proxy.
   - A braking-without-conflict cue also failed: gain +0.0003 [-0.0005, +0.0010].
   - Hard-negative retraining failed too: gain -0.0005 [-0.0018, +0.0008].
   - The human review showed adjacent-lane traffic is equally common in false alarms and in random driving
     (37% vs 33%), so lane cues were not built.
3. **Diagnosis is not independent evidence of danger (#12, #13).** Root-cause attribution reads the same
   telemetry that made Stage 1 fire. The label mix on false alarms (55/24/9/8/3%) matches the mix on real
   near-misses (54/25/10/9/2%). The taxonomy therefore describes *what the miner reacts to*, not verified
   failures.
4. **Local VLMs cannot judge near-misses zero-shot (#14, #23).** The share of labelled near-misses each model
   called a close call:

   | Model | Near-misses recognised [95% CI] |
   |---|---|
   | Qwen3-VL-8B on 10 still frames | 8% [3, 19] |
   | Qwen3-VL-2B on video | 2% [0, 10] |
   | Qwen3-VL-4B on video | 0% [0, 7] |
   | Human reviewer (for comparison) | 96% [87, 99] |

   Agreement with the human on close call vs not was kappa 0.12 or lower for every model. All three models
   share a strong prior that driving is normal, so none is usable as a second-stage filter.
5. **Better detection did not mean better mining (#18, #19).** The large corner-case gain on CODA did not turn
   into clearly better near-miss mining on Nexar. About half of the 20% drop in false windows came from
   switching to the smaller model, not from fine-tuning, and neither half is clear on its own.
6. **The model does not transfer to the second dataset unchanged (#24, #26, #28, #29).** On CCD the Nexar model's
   step AUC fell from 0.93 to 0.60, below the hand-written rule score (0.66). Controlled tests with cached
   perception split the cause:
   - **Clip length explains about 40% of the drop.** Models trained on 5 s cuts of the training clips reach
     0.952-0.965 on 5 s Nexar cuts and stay level with the full-clip model on full Nexar clips
     (0.941-0.956 vs 0.960).
   - **New footage explains the rest.** On CCD the 5 s models reach 0.69-0.73: 0.82-0.83 on crashes the
     camera car is in, and 0.56-0.61 on crashes between other vehicles. The ego-centred miner cannot see the
     latter.
   - The CCD gap may partly come from its source split: crash clips are YouTube uploads and normal clips are
     BDD100K fleet video.
   - **One model for every length does not close it (#29).** Trained on full, 20, 10 and 5 s cuts together, a
     model holds 0.95-0.96 at every Nexar length (v8 fell to 0.55-0.61 on 10-20 s cuts), but the trade stays:
     with absolute levels it reaches only 0.70 on CCD; without them 0.75 on CCD (0.86 on crashes the camera car
     is in) and 0.94 on full Nexar clips. Its operating point on Nexar (1.45 vs 1.95 false windows per minute)
     comes with alerts 0.6 s later, so v8 stays the default.
7. **Three pipeline bugs were found by the experiments themselves:**
   - a feature that was always zero (#7);
   - pedestrians invisible to the interaction cues (#16);
   - training labels that let the event band override the warm-up (#27).

   Each was fixed with a regression test, and the affected numbers were re-measured and corrected in the
   journal.

## 6. Limitations

- **One main dataset.** The second dataset (CCD) differs in clip length, source and camera. Zero-shot (trained
  on Nexar only) the miner reaches step AUC 0.73-0.75. This is not comparable with published CCD results (AP
  near 0.99), which are trained and tested within CCD; see PAPER_PLAN.md, section 5.
- **False alarms.** About 2 false windows per minute of normal driving remain, and they are genuine (#20).
  No fix through features, training or zero-shot VLMs worked.
- **Human checks are partly single-rater.** The close-call verdicts are confirmed against Nexar's annotators.
  The hard-brake split and the cause tags rest on one reviewer. The expert check of the SOTIF tags is built
  but has no answers yet.
- **SOTIF mapping.** Earlier entries say "Area 2 / Area 3"; the accurate words are "recurring / singleton in
  this corpus", because ISO 21448's areas are about what the developer knows, which a corpus count cannot
  establish. Scene-condition tags are checked against Nexar's annotators (`condition-check`); conflict types and
  root causes are not validated until the expert's answers arrive.
- **Scope.** This is an offline triage and analysis tool, not an on-vehicle system. The full-clip model is weak
  on 10-20 s cuts (step AUC 0.55-0.61); training on cuts removes this (#29), but its mechanism is not identified.

## 7. Open work, in order of expected value

The gaps a journal reviewer would raise, and the plan for each, are in [PAPER_PLAN.md](PAPER_PLAN.md). The
comparison with published methods and the fresh test set are done (#30); the scene-condition check needs one
rerun, and the cause tags need the expert.

1. **Model choice is settled for now (#29).** v8 for Nexar-like long clips (earliest warnings), the mixed-length
   model `mix` where review load matters more than early warning, `mixz` for short or new footage. One model
   for both would need features that carry absolute context without being camera-specific.
2. **A second human reviewer and the expert's tag check.** The review pack and the 50-event expert page are
   ready; scoring is one command.
3. **A VLM fine-tuned on the 1,300 labelled training clips**, or a VLM's close-call probability used as a
   ranking score. This is the remaining lever against false alarms.
4. **A second dataset with long clips** (20 s or more), so the transfer can be tested without the clip-length
   confound.

## 8. Contributions, in one paragraph

The project delivers a working, fully local pipeline from raw dashcam video to SOTIF-tagged failure modes.
On untouched Nexar clips its learned miner finds 93% of near-misses, discards about three quarters of the
video and warns a median 2.9 s before the official alert. On the official Nexar test set it beats the published
academic and industrial baselines (AP 0.73 vs 0.48-0.58) and is 0.13 AP behind the best open video model. The evaluation was checked from several sides:
- a within-clip confound test;
- a blind human review that agrees with the dataset's annotators at kappa 0.96;
- pre-registered decision rules and a paired bootstrap referee.

These checks also produced well-supported negative results. More data, more track features, hard negatives
and zero-shot VLM judges did not reduce false alarms. Corner-case detector gains did not carry into mining.
Transfer to a second dataset is limited, about 40% by clip length (fixable by training on cuts) and
the rest by the change of footage.
