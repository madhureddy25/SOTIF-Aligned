# What we built — project journal

An honest, chronological account of this project: what was built, what it achieves, and the real
failures we caught and fixed along the way. Nothing here is estimated — every number was measured on
your hardware against real Nexar footage.

---

## The goal

Build, end-to-end, an **autonomous dashcam edge-case miner and causal root-cause agent**: take raw
monocular dashcam video, find the rare dangerous moments, explain *why* each was dangerous, group them
into recurring failure modes aligned to ISO 21448 (SOTIF), and close the loop by exporting training
data that fixes them. Constraint: must run on a single laptop GPU (RTX 3050, 6 GB).

---

## What exists now

A complete Python package (`sotif-miner`), **73 passing tests**, clean linting, and a one-command
self-contained HTML report. Five decoupled stages:

| Stage | What it does | Status |
|---|---|---|
| ① **Mining** | RF-DETR detector + camera-motion-compensated tracker; four trigger signals; a learned gradient-boosting scorer; slices 4–8 s candidate windows and discards routine video | ✅ validated |
| ② **Evidence** | Semantic keyframe compression, zoomed + contrast-enhanced ROI crops, a 5-line telemetry header | ✅ |
| ③ **Diagnosis** | A 4-step agent (local vision-language model) with **deterministic** root-cause attribution and a hallucination critic | ✅ validated |
| ④ **Taxonomy** | Clusters events into ranked, SOTIF-tagged (Area 2 known / Area 3 novel) failure modes | ✅ |
| ⑤ **Remediation** | COCO co-training manifest → RF-DETR fine-tune → paired before/after proof | ⚙️ machinery built |

---

## What we actually measured (real Nexar footage, your GPU)

- **Diagnosed all 650 near-miss clips**: 1,142 windows, 3,360 VLM calls, **99.97 % valid JSON** on the first try
  (1 retry, 0 failures), 1,121 accepted / 21 needs-review, 10.2 s per call (~10 h on the 3050).
- **Failure taxonomy: 856 events → 56 modes** (35 recurring, 21 singletons); 832 events (97 %) in recurring
  Area 2 modes, 24 in Area 3. Top modes: daytime (246) and night (139) closing conflicts with cars, daytime
  truck conflicts (41), occluded-actor emergence (36 day, 33 night), perception blind spots (34 day, 24 night).
  (First pass, 200 clips: 141 events → 21 modes, 99.8 % valid JSON.)
- **Confound check:** the model's held-out score is 0.938 AUC *within the same clip* — it times the event,
  not the clip type (see #10).
- **Current Stage-1 model** (interaction cues, 1,300 clips): 5-fold CV AUC 0.917, recall 0.92 at 1.8 false
  windows/min with 77% of video discarded; held-out (200 clips) recall 0.92 [0.87, 0.97], 2.1 [1.8, 2.4]
  false windows/min, 75% discarded (see #9).
- Retrained Stage 1 on **1,300 clips**: 5-fold CV recall 0.91 [0.89, 0.93], early recall 0.72 [0.68, 0.75];
  on the 200 untouched held-out clips recall 0.91 [0.85, 0.96], median lead 4.2 s — but AUC unchanged (see #6).
- Mined the **full Nexar train split: all 1,500 clips** (200 to train Stage 1; 200 + 1,100 held out), ~46 s per clip on the 3050.
- **Held-out mining recall 0.88** (95 % CI 0.86–0.91) on **1,100 clips** the model never saw (trained on
  200). 5-fold CV on the training clips predicted 0.90 [0.84, 0.95] recall and 0.67 [0.58, 0.76] early
  recall; held-out gave 0.88 and 0.65 — inside both CV intervals, so the model **generalizes**.
- Flags 65 % (CI 0.61–0.69) of near-misses **before** the official alert time, 3.1 s median early warning
  (CI 2.7–3.4), discards 65 % of video, at 3.2 false windows/min (CI 3.1–3.4) on normal driving.

---

## The honest failures we caught and fixed

This is the part that makes the results credible — we did not paper over anything.

1. **Signals saturated on real video.** The first trigger signals fired on *every* clip (uncertainty
   and optical stress sat at maximum on real footage). → Rebuilt them to score *change relative to each
   clip's own recent baseline*, not absolute levels. False-alarm rate dropped sharply.

2. **Diagnosis collapsed to one label.** The first real diagnosis run labelled 27 of 28 events the same
   ("model blind spot"). → Traced it to loose rules (any object in a crop counted as "recovered";
   normal confidence jitter counted as "unstable") and to ranking actors by instability and then blaming
   instability (circular). Fixed with the real telemetry — **no video hand-labelling required**.

3. **Reported recall was overfit.** An early report showed recall 1.00 — because the model was scored on
   the same clips it trained on. → Switched the report to honest **cross-validated** numbers and added a
   loud in-sample warning so it can't happen silently.

4. **The evaluation measured the wrong task.** The Nexar test split scores *predicting a crash before it
   is visible* — a different job from mining events in recorded video. Our near-chance AP there was
   expected and meaningless for mining. → Built the correct **held-out mining test** (re-mine unseen
   full-length clips), which gave the real 0.91, and relegated the anticipation AP to a labelled aside.

5. **A small held-out test was optimistic.** The first held-out test (100 clips) read recall 0.91 and
   early recall 0.73. Scaling the held-out set to 1,100 clips gave recall 0.88 (CIs overlap — consistent)
   but early recall 0.65, with the old 0.73 *outside* the new CI — and 0.65 matches the 0.67 that
   cross-validation had predicted, so the 100-clip figure was the outlier. → We report the 1,100-clip numbers and
   keep the 100-clip result only as history. It also surfaced that 93 % of normal clips get ≥1 window:
   the miner localizes events within a clip rather than classifying clips, now stated in the limitations.

6. **More data did not make the model better — and we say so.** Retraining Stage 1 on all 1,300 clips
   (6.5× more) left step-level AUC unchanged (0.855 → 0.851). On the same 200 held-out clips, recall stayed
   0.91, warnings came earlier (median lead 3.3 → 4.2 s), but false windows rose (3.1 → 3.4/min) and
   compression fell (0.67 → 0.63). → The model is **feature-limited, not data-limited**; the next
   improvement has to come from better signals. The threshold sweep also exposed a window-slicer quirk
   (recall *drops* at very low thresholds because long active stretches are clamped to one 8 s window
   around a single peak) — documented as a limitation, not hidden.

7. **A feature that was silently always zero.** The per-feature AUC table showed `c.mid_terminations`
   at exactly 0.000 on all 1,300 clips. Cause: the tracker reports a lost track ~3 s after it vanishes,
   but the feature looked up its last box in a 2.5 s history — every lookup missed. → Vanishes are now
   taken at the track's *last sighting* from the whole clip (also catching vanishes near the clip end).
   The feature came alive (AUC 0.556) but is weak: the learned model's AUC stayed 0.850, and as a
   hand-weighted rule it *hurt* the rule-based score (0.716 → 0.638), so the Nexar preset gives it rule
   weight 0 while the learned model keeps it.

8. **Recall fell at low thresholds.** The window slicer cut any long active stretch to one 8 s window around
   its single peak, dropping events elsewhere in the stretch (recall 0.79 at threshold 0.05 vs 0.94 at
   0.4). → Long stretches are now tiled into several windows. Recall is monotone again (0.99 at 0.05),
   which opens a high-recall triage mode: **0.98 recall, 0.88 before the alert, 38% of video discarded**
   at threshold 0.2. The default operating point is unchanged (0.92 recall, 62% discarded). On the
   200 untouched held-out clips (re-featured), the fixed model reached recall 0.95 [0.90, 0.99] and early
   recall 0.78, at 3.8 false windows/min and 60% discarded — more coverage for more windows, not a
   better curve (AUC 0.850).

9. **Breaking the ceiling with a new kind of signal.** Every change so far stayed at AUC ≈ 0.85, and the
   per-feature table showed the signal lived in motion. We added *interaction* cues computed from the
   cached tracks (no detection re-run): the lead road user in the ego corridor (proximity, closing rate,
   its change), road users moving toward the ego path with the camera's own motion removed, nearest VRU,
   and signed ego braking. A clean ablation — same re-featured clips, trained with and without the cues
   (`--legacy-features`) — gave AUC **0.850 → 0.917**; the legacy run reproduced the previous table
   exactly. On the 200 untouched held-out clips: recall 0.92 [0.87, 0.97], false windows **3.8 → 2.1/min**
   (non-overlapping CIs), video discarded **0.60 → 0.75**, at the cost of ~0.9 s less lead time.
   Honest caveats: the top cue is lead-vehicle size (AUC 0.70), which may partly reflect denser traffic in
   near-miss clips (a scene confound held-out clips cannot rule out); the VRU and ego-speed cues are ~0.50
   on Nexar. The cues feed the learned model only, so the rule-based scorer is unchanged.

10. **Checking the confound we flagged ourselves.** With lead-vehicle size as the top cue, the gain in #9
    could have come from near-miss clips simply having denser, closer traffic. `sotif-miner confound`
    recomputes every AUC only within strata: the same clip (event band vs. the clip's own steps > 2.5 s
    away), the same light/weather/scene labels (26 groups), and the same traffic-density tertile.
    Result on the 200 held-out clips: the model's score is **0.938 within clips** (0.913 pooled, 0.912
    scene-matched, 0.911 traffic-matched) — it times the event. The suspicion was partly right for the
    cue itself: lead-vehicle size falls from 0.70 to 0.61 within clips (0.56 held-out), and corridor
    occupancy, active tracks and glare fall to ~0.50 — clip markers, not moments. Ego-motion jerks rise
    from ~0.60 to 0.71–0.80 within clips: the driver's reaction marks the moment but its size varies
    between drivers, which pooled AUC hides.

11. **Where do the remaining false alarms come from? Not from shortcuts.** 72% of normal clips still got a
    window. Two hypotheses, each a clean ablation on the same 1,300 re-featured clips (5-fold CV, recall 0.92):
    - *Clip markers* (`--drop markers`: corridor occupancy, active tracks, saturation, lead present — the
      model inputs that are ~0.5 within clips): AUC 0.917 → 0.917, 1.80 → 1.83 false windows/min. On the
      200 held-out clips: recall 0.92 both, 2.1 → 2.3 false windows/min (overlapping CIs). No effect.
    - *Absolute levels* (`--no-raw`, z-scores vs. each clip's own baseline only): AUC 0.917 → 0.902, false
      windows 1.80 → **3.11**/min, normal clips with a window 0.72 → 0.95. Absolute context (how close the
      lead really is, how fast the ego car moves) is what separates routine change from danger.
    So the model is not leaning on "busy clip" shortcuts; the remaining false alarms are risky-*looking*
    moments in normal driving — some likely unlabelled close calls. Next: diagnose the false-alarm
    windows of normal clips with the VLM to see what they are. The no-markers model is equivalent and
    drops the inputs the confound check flagged, so it is the recommended model
    (`stage1_model_drop.joblib`). Writing the tests also showed `c.active_tracks` and `o.glare` were
    never model inputs (stored only), so they were never a shortcut risk.

12. **Can diagnosis tell a false alarm from a real event? No — and that is by design.** We diagnosed the
    123 windows the current model fires on the 100 held-out *normal* clips (out-of-sample false alarms).
    All 377 VLM calls returned valid JSON; 120 cards were accepted. Labels: AGENT_BEHAVIOR 68 (55%),
    INCONCLUSIVE 30 (24%), dynamic occlusion 11, perception gap 10, optical 4 — at least as "hazardous" as a
    near-miss sample (44% AGENT_BEHAVIOR, 32% INCONCLUSIVE). Reading the code explains it: attribution is
    deterministic over telemetry, and AGENT_BEHAVIOR fires on TTC ≤ 2 s or strong ego-path looming — the
    same measurements that made Stage 1 flag the window; the VLM's descriptions echo them ("closing at
    2.74 m/s with a 0.7 s TTC"). So a card explains *why* a window fired; it is not independent evidence
    that it was dangerous, and it cannot measure how many Nexar "normal" clips hide unlabelled close
    calls. That needs a human look at a sample (keyframes are saved per window).
    Also measured: a 20-clip timing run gave 34 windows at 8.9 s per VLM call (~27 s per window), so all
    650 near-miss clips (~1,100 windows) take ~9-10 h on the 3050; two diagnoses sharing the GPU slowed
    calls to 22 s.

13. **Diagnosis and taxonomy at full scale.** All 650 near-miss clips: 1,142 windows, 3,360 VLM calls,
    99.97 % valid JSON, 21 cards (1.8 %) left for review. The 286 INCONCLUSIVE cards (25 %) are mostly the
    second window of a clip that holds one event. The other 856 form 56 modes (35 recurring); 45 % of all
    events sit in two modes — closing conflicts with a car by day (246) and night (139) — which is what
    Nexar, a collision dataset, should look like. Scale also confirms #12: the label mix on near-miss
    windows (54 / 25 / 10 / 9 / 2 %) is the same as on false alarms (55 / 24 / 9 / 8 / 3 %), so the taxonomy
    describes the *triggers* the miner reacts to, not independently verified failures. Area 2 share rose
    from 71 % (100/141) to 97 % (832/856): with more events, more of them recur — Area 2 here means
    "recurs in this corpus", not "known to the standard".

14. **Can a local VLM verify false alarms instead of a human? Not up to 8B.** A fully automatic three-arm audit
    (`audit-false-alarms`) cut real video clips of the 136 windows the model fires on 100 held-out normal clips,
    50 random unflagged normal windows and 50 windows around the *labelled* event of near-miss clips, and asked a
    blind VLM judge (10 frames, no telemetry) what happened. The judge is only trusted if it recognises the
    labelled near-misses. It did not: qwen3-vl **4B recognised 12 %** [6, 24] and **8B 8 %** [3, 19] of the real
    near-misses, while calling 0 % of ordinary driving a close call. Both are blind to near-misses, not noisy, so
    the audit withheld any label-noise estimate - without that gate it would have reported "7 % (4B) / 0 % (8B) of
    false alarms are real close calls", which would have been wrong. The judges' cause tags for the false alarms
    (stopped traffic, adjacent lane, parked vehicles, lead braking) are unvalidated and only seed the cue catalog.
    Whether Nexar's normal clips hide close calls needs a stronger, video-native judge or human review.

15. **The Karpathy loop on Stage 1: one cue out of thirteen, and no lane detector.** `autoresearch-sweep` tried 13
    physically motivated cues from cached tracks, one per round, each scored by the fixed referee (5-fold CV over the
    1,300 training clips, 3 fold/seed draws; KEEP only above max(0.002, 2 x seed std), no rise in false windows, no
    fall in within-clip AUC; held-out clips locked). Baseline AUC 0.9168 (seed spread +-0.0005).
    - Discarded: curve-following corridor (lead size +0.0004, closing +0.0001), adjacent-lane closing (+0.0001),
      lead lateral offset (+0.0007), any closing, closing count, lead ground approach, time headway (-0.0009),
      stopped ego (+0.0007), VRU closing, lead braking (quadratic), cut-in lead switch - all within noise.
    - Kept: **z.edge_close_vehicles** (large road users touching the left/right image edge - vehicles right beside the
      car): AUC 0.9194 (+0.0026 vs. a 0.0020 bar), false windows unchanged (1.83/min), within-clip AUC 0.930 -> 0.933.
      Confirmed under the paired clip-bootstrap rule in #21.
    Readings: (1) every lane-relative proxy failed, so a lane-detector pass (Step 2) is not worth building - the
    lead-vehicle cues already carry that information; (2) track-based cues look saturated near AUC 0.92; (3) the kept
    gain is marginal and, with 13 tries, has roughly a one-in-four chance of being luck - it stays provisional until
    the one-time held-out check, and it did not reduce false alarms. The sweep took ~14 h on CPU; about half of each
    round is recomputing per-clip z-scores, which can be cached.

    *Confirmation.* (a) A second sweep with XGBoost on the GPU (same capacity; baseline AUC 0.9168, identical to
    scikit-learn) kept the **same single cue** (+0.0027) and rejected the same twelve, in ~45 min instead of ~14 h.
    Both sweeps share the training data and folds, so this rules out a booster quirk, not data luck. (b) The one-time
    held-out check, XGBoost with vs. without the cue on the same 200 untouched clips: recall 0.93 vs 0.93,
    false windows **2.39** [2.08, 2.71] vs 2.49 [2.16, 2.82] /min, video discarded **0.733** vs 0.724, normal
    clips with a window 0.81 vs 0.84, early recall 0.75 vs 0.78 (3 clips); CV AUC 0.920 vs 0.917. The cue passes
    the pre-set "no worse" rule, but every difference is inside the CIs: consistent with a small gain, not a
    demonstrated one. XGBoost + cue is equivalent on held-out clips to the scikit-learn headline model (recall 0.92,
    2.27 false windows/min, 0.74 discarded) and ~18x faster to train, so it becomes the working model.

16. **Pedestrians were invisible to the interaction cues.** Reading the detector code while planning Phase 4
    showed it reports unified ontology names (COCO "person" -> "pedestrian"), while the cues' road-user and VRU sets
    listed "person" - a name the detector never emits. Since #9, pedestrians never counted as a lead, a cut-in, an
    approaching road user or a nearby VRU (hence x.vru_near at AUC 0.503); the tests passed because they built tracks
    named "person". Fixed by using the ontology names, with tests that tie both sets to the class mapping (they fail
    on the old sets). Re-featured, retrained (XGBoost, GPU) and re-checked on the 200 held-out clips: x.vru_near
    0.503 -> 0.535; CV AUC 0.920 -> 0.920; held-out recall 0.93 -> 0.93, early recall 0.75 -> 0.79, median lead
    2.76 -> 2.94 s, false windows 2.39 -> 2.34/min, discarded 0.733 -> 0.736 - all within the CIs. Small because
    pedestrians are rare in Nexar near-misses, but a pipeline blind to pedestrians would be a real flaw elsewhere;
    the fixed model is the working model.

17. **Phase 4: fine-tuning on CODA labels makes the detector find corner cases (detection, not yet mining).**
    RF-DETR-small was fine-tuned for 15 epochs (4.3 h on the RTX 3050, batch 2 x 8 accumulation) on CODA2022 val
    (85% of its 4,884 images; categories mapped onto the pipeline's classes, unmapped ones as "other") plus 2,000
    Nexar replay frames pseudo-labelled by the medium detector (held-out clips excluded). Best epoch picked on the
    15% validation split. Scored on the **untouched CODA2022 test set** (4,884 images, 39,345 boxes) against the
    same-size base model; recall = share of objects hit by a box with IoU >= 0.5 at the pipeline's 0.25 threshold,
    class-agnostic; 95% CIs from a paired bootstrap over images:

    | objects | n | base small | fine-tuned | change [95% CI] |
    |---|---|---|---|---|
    | all | 39,345 | 0.581 | 0.806 | +0.225 [+0.217, +0.234] |
    | corner case | 16,199 | 0.343 | **0.815** | +0.472 [+0.459, +0.486] |
    | ordinary | 23,146 | 0.748 | 0.800 | +0.052 [+0.048, +0.057] |
    | night | 6,580 | 0.545 | 0.826 | +0.281 [+0.258, +0.303] |
    | 14 categories never in training | 320 | 0.309 | 0.672 | +0.362 [+0.271, +0.441] |

    COCO AP (all scores): 0.334 -> 0.549 overall, 0.176 -> 0.529 on corner cases, 0.027 -> 0.092 on unseen
    categories; mAP on the six everyday classes both models name alike 0.300 -> 0.440, so ordinary road users
    improved too (no forgetting inside CODA). The fine-tuned small also beats the medium model Stage 1 uses today
    (all 0.597 -> 0.806, corner case 0.347 -> 0.815) while emitting fewer boxes (321k vs 406k on the test set).
    What this does and does not show: (a) much of the corner-case gain is the closed-world gap closing - COCO has no
    class for cones, barriers, debris or most CODA obstacles, so the base model rarely boxes them; (b) CODA val and
    test come from the same sources and labelling protocol, so part of the gain is domain and annotation-style
    adaptation; (c) the unseen-category gain (+0.36, CI excludes zero, but only 320 boxes) is the best evidence that
    the learned "other obstacle" class generalises beyond the labelled categories; (d) recall@0.25 ignores false
    positives - AP, which counts them, rose as well, but forgetting on general scenes (COCO val2017) is not measured
    yet. Whether better detection improves near-miss mining on Nexar is a separate question, tested next (#18) by
    re-mining Nexar and retraining Stage 1 on the new tracks.

18. **Phase 4 on Nexar: the fine-tuned detector cuts false windows ~20% at the same recall, but warns later**
    **(about half of that is the smaller model, not fine-tuning - see #19).**
    All 1,500 clips were re-mined with the CODA-fine-tuned RF-DETR-small (~18 h), Stage 1 was retrained on the new
    tracks with the v8 recipe (XGBoost, drop markers, same features, threshold picked by the same recall >= 0.9
    rule on 5-fold CV: 0.6), and the same 200 held-out clips were scored once. CV AUC 0.920 -> 0.923.

    | held-out (200 clips) | v8 (base medium) | fine-tuned small |
    |---|---|---|
    | recall | 0.93 [0.88, 0.98] | 0.93 [0.87, 0.98] |
    | early recall (before alert) | 0.79 [0.71, 0.87] | 0.75 [0.66, 0.83] |
    | median lead time | 2.94 s [2.49, 3.40] | 2.47 s [2.27, 2.93] |
    | false windows / min (normal clips) | 2.34 [2.00, 2.66] | **1.87** [1.59, 2.16] |
    | video discarded | 0.736 [0.72, 0.75] | **0.764** [0.74, 0.78] |
    | normal clips with any window | 0.81 | 0.74 |

    The v8 model applied unchanged to the new tracks gave the same pattern (2.15 false windows/min, 0.75 discarded,
    2.51 s lead), so the change comes from the tracks, not the retraining. Reading: cleaner detections (fewer
    spurious and flickering boxes) remove false alarms, and the alerts that remain fire later, so the operating
    point slid along the curve rather than the whole curve moving. The per-run CIs above overlap, so the deciding
    test is the paired bootstrap over the same 200 clips (`eval-closed-loop`, 2,000 draws), change [95% CI]:
    recall +0.00 [-0.03, +0.03] (unchanged); early recall -0.04 [-0.10, +0.02] (no clear change); median lead
    -0.47 s [-0.94, -0.02] (**shorter**); false windows -0.47/min [-0.72, -0.20] (**fewer, -20%**); video
    discarded +0.028 [+0.015, +0.042] (**more**). Verdict: a real trade, not a free gain - the same near-misses
    are found with a fifth fewer false windows and ~3% more video discarded, but alerts fire about half a second
    later. For triage (the miner's job: cut review load at fixed recall) that is an improvement; for anticipation
    it is a regression. Not separated here: fine-tuning vs. the smaller model (medium -> small); see #19.

19. **Control: on Nexar mining, CODA fine-tuning adds little beyond switching to the small model.**
    All 1,500 clips were re-mined with the *un-tuned* RF-DETR-small, Stage 1 retrained with the same recipe (CV AUC
    0.921, threshold 0.6 by the same rule; v8 0.920, fine-tuned 0.923) and the 200 held-out clips scored once.
    Paired bootstrap over the same 200 clips (2,000 draws), change [95% CI]:

    | change | size: base medium -> base small | fine-tuning: base small -> fine-tuned small |
    |---|---|---|
    | recall | +0.03 [-0.01, +0.08] | -0.03 [-0.08, +0.01] |
    | early recall (before alert) | +0.03 [-0.03, +0.10] | -0.07 [-0.14, +0.00] |
    | median lead time | -0.08 s [-0.66, +0.31] | -0.40 s [-0.86, +0.12] |
    | false windows / min | -0.27 [-0.55, +0.02] | -0.20 [-0.47, +0.06] |
    | video discarded | +0.004 [-0.009, +0.017] | **+0.024** [+0.010, +0.039] |

    Base small on held-out: recall 0.96 [0.92, 0.99], early recall 0.82, lead 2.86 s, 2.07 false windows/min,
    0.740 discarded - no worse than v8's medium on any metric. Reading: the -20% false windows of #18 splits
    roughly evenly between the size change and fine-tuning, and neither half is clear on its own; the only clear
    fine-tuning effect is +2.4 points of video discarded. The later alerts lean towards fine-tuning (-0.40 s,
    early recall -0.07 at the edge of its CI) but are not established. So the large CODA gain (#17: corner-case
    recall 0.34 -> 0.82) does not turn into clearly better near-miss mining on Nexar, plausibly because Nexar
    near-misses involve ordinary cars and pedestrians, where the base model was already adequate (CODA ordinary
    recall 0.75 -> 0.80). Practical outcome: the base small model mines as well as medium at lower cost; the
    fine-tuned model is worth it for corner-case detection, not for this mining task. Not tested: fine-tuning
    on Nexar-like near-miss frames (CODA is Asian/European urban scenes with sparse corner objects).

20. **Human blind review: the false alarms are real false alarms, not hidden close calls.** One reviewer (the
    project author) judged all 236 clips of the #14 audit blind - shuffled, anonymously named, answer key unopened
    until scoring; 233 answered: the 136 windows the v6 model fired on 100 held-out *normal* clips, 50 random
    windows of the same clips it did not fire on, and 50 windows around the *labelled* event of near-miss clips.
    - **The reviewer is reliable:** 96% [87, 99] of the labelled near-misses called close calls (pre-set bar 70%),
      0% [0, 7] of random normal driving.
    - **False alarms:** 1 of 135 judged a close call - 0.7% [0, 4] (0.8% after correcting for the reviewer's own
      error rates); 13% [9, 20] hard braking with no other road user in conflict; 85% normal driving. Close calls
      in false alarms vs random normal driving: +0.01, one-sided Fisher p = 0.74 - the model does not find
      unlabelled close calls above the base rate.
    - **Hard braking without conflict** is more common in false alarms than in random normal driving (13% vs 4%,
      p = 0.06): part of the false alarms are the model reacting to the car's own braking.
    - **The local 8B judge on the same clips:** 8% of near-misses recognised, agreement with the human
      kappa = 0.07 (0.12 for close call vs not) - confirms #14: a local VLM cannot replace this review.

    Reading: Nexar's normal clips are clean (at most ~4% of the false windows hide a close call), so the
    ~2.1-2.3 false windows/min of the current models are genuine false alarms - reducing them is the real remaining
    work, not a labelling artefact - and the held-out precision numbers stand as reported. Near-misses are visually
    obvious to a person (96%), so the task is answerable from video; a stronger video judge is plausible, the
    local ones are not.

    *Cause enrichment (decides the lane question).* The pre-set rule (adjacent lane in >= 30% of flagged
    non-conflicts -> build lane-relative cues) is met at 37%, but the same tag is almost as common in random normal
    driving: **37% vs 33%** (one-sided Fisher p = 0.39). Tags were multi-select (2.3 vs 2.2 per clip) and none is
    clearly enriched in false alarms: turning vehicle 41% vs 27% (p = 0.06, the only near-miss of significance, and
    not significant across 10 tags), parked vehicle 32% vs 23% (p = 0.17), cut-in 46% vs 40% (p = 0.27); lead
    braking, stopped traffic and glare are *less* common in false alarms. Windows are clustered in 80 clips, so
    these p-values are, if anything, optimistic. Decision: **no lane-relative cues** - adjacent-lane traffic is
    ordinary background, not what makes the model fire, which agrees with #15 (every lane proxy within noise).
    The false alarms have no single visible cause a reviewer can name; the clearer lever is the 13% that are the
    car's own hard braking without a conflict.

    Limits: one reviewer (no inter-rater agreement); these are the v6 model's false alarms (v8 fires at a similar
    rate on the same clips, 2.3 vs 2.3 false windows/min, but not necessarily on the same moments).

21. **The kept cue survives a stricter referee; the false-windows guardrail was the noisy part.** The loop's
    keep rule gained a paired clip bootstrap (1,000 draws; positive and normal clips resampled separately, both
    models scored on the same draw; the 95% interval of the AUC gain must lie above zero), because the fold/seed
    spread misses which clips happened to be drawn. Re-running the 13-cue sweep (XGBoost, GPU, v8 features):
    - **12 of 13 cues: the interval includes zero** - the #15 discards are confirmed as noise.
    - **z.edge_close_vehicles: +0.0026 [+0.0013, +0.0040]** - the only cue whose gain survives clip resampling.
    - But the sweep then rejected it on false windows (1.46 -> 2.03/min). That guardrail was one seed's predictions
      at one threshold of a 12-step grid: cues that changed AUC by ~0 landed anywhere from **1.30 to 2.08**/min, and
      the same baseline measured 1.83 in #15 - its noise (~+-0.3) was twice its 0.15 slack.

    Fix: guardrails use the seed-averaged predictions, and false windows get the same paired clip bootstrap (each
    model at its own threshold, re-chosen on every draw, so threshold jumps count as uncertainty); a rise vetoes only
    if it is > 0.15/min *and* its interval lies above zero. The table-based operating point is tested to equal the
    old evaluate_train numbers. Re-check of the one cue: **KEEP** - AUC 0.9172 -> 0.9200, paired gain +0.0026
    [+0.0013, +0.0040]; false windows 1.70 -> 1.73/min, change **+0.03 [-0.08, +0.58]**; within-clip AUC
    0.933 -> 0.936.

    Reading: the ranking gain of z.edge_close_vehicles is real on the training clips, not a fold or clip-draw
    accident, and it does not clearly add false windows - but the false-window interval is wide and skewed
    (threshold jumps), so "no clear rise" is not "no rise", matching the held-out check in #15 (2.39 vs 2.49/min,
    overlapping CIs). The working model is unchanged. The referee is now stricter on gains and fairer on
    guardrails; the multiple-testing caveat of #15 (13 tries) is reduced, since the kept cue's interval clears zero
    by a margin, but not removed.

22. **Two targeted false-alarm fixes both fail on the training clips; the held-out clips stay untouched.** The
    blind review (#20) showed the ~2.3 false windows/min are genuine false alarms, 13% of them the car's own hard
    braking with no road user in conflict. Two pre-planned fixes, judged by the paired referee (#21) on the 1,300
    training clips (XGBoost, GPU, v8 features, on top of the working model with z.edge_close_vehicles):
    - **z.brake_no_conflict** (drop in camera expansion vs. the previous ~1 s, damped by the fastest closing road
      user): AUC 0.9200 -> 0.9202, paired gain **+0.0003 [-0.0005, +0.0010]**; false windows 1.73 -> 1.75/min,
      change +0.01 [-0.54, +0.64]. DISCARD.
    - **Hard-negative retraining** (inner clip-grouped CV inside every outer fold finds the top 5% scored
      ordinary-driving steps of the training rows; they are repeated 3x): AUC 0.9200 -> 0.9179, paired gain
      **-0.0005 [-0.0018, +0.0008]**; false windows 1.73 -> 1.92/min, change +0.19 [-0.50, +0.81]. DISCARD.

    Since neither passed, the one-time held-out check was not run (the script stops before it, by design).

    Readings: (1) the braking cue adds nothing because the model already has the signed ego-motion inputs (e.decel,
    e.pitch_dir) and the closing cues, and a booster learns "braking and nothing closing" from them itself - the
    braking false alarms look, in the tracks, like braking before a real conflict; (2) the model's worst false
    alarms are not under-weighted mistakes it can fix by studying harder - repeating them slightly hurt, so they
    behave like genuinely ambiguous moments, not easy negatives; (3) both point the same way as #15 and #20: the
    track and ego-motion features are saturated near AUC 0.92, and what separates a hard brake *for* someone from
    one for nothing is not in them. The next lever is information the features lack - a second-stage video look at
    the flagged windows (a video VLM, checked against the 233 human-reviewed clips) - not more weighting or cues.

    Limits: false windows/min on training CV has a 95% interval about +-0.6/min wide, so an effect the size of the
    braking share (~0.2/min) could not be detected here either way; the AUC, the more sensitive measure, also showed
    none. Both options stay in the code, off by default (`--hard-negatives`, catalog cue).

23. **A native-video VLM judge fails: zero-shot small models call almost every clip "normal".** #22 left one lever
    for the false alarms: a second-stage look at flagged windows with information the track features lack. Tested
    first where the answer is known - the 236 blind review clips (233 with human verdicts, #20) - with a small
    Qwen3-VL that watches each whole clip as video (4 frames/s, up to 32, long side 448 px; transformers on the
    laptop GPU; same blind, telemetry-free verdict prompt as the old judge). Rules set before the run: worth a
    second stage only if it keeps >= 90% of near-misses AND removes >= 30% of flagged false alarms; a better judge
    only if its close-call kappa with the human beats the old still-frame judge's.

    | rater | near-misses called close call | flagged false alarms called normal / hard brake | kappa vs human (close call) |
    |---|---|---|---|
    | human (reference) | 0.96 [0.87, 0.99] | 0.98 | - |
    | old judge: Qwen3-VL-8B, 10 stills (Ollama) | 0.08 [0.03, 0.19] | 0.99 | 0.12 |
    | video judge: Qwen3-VL-2B, bf16 | **0.02** [0.00, 0.10] | 0.99 | **0.01** |
    | video judge: Qwen3-VL-4B, 4-bit | **0.00** [0.00, 0.07] | 1.00 | **0.00** |

    Both rules fail. As a filter, each video judge would keep 2% and 0% of the real near-misses: it "removes" the
    false alarms only because it removes everything. The 4B model answered "normal" for all 236 clips. Mechanics
    were fine (valid JSON first try 0.992 and 0.979, no failures, 24.5 and 28.7 s per clip), so this is the
    models' judgement, not a broken pipeline.

    Readings: (1) motion in the input did not rescue small zero-shot models - they did worse than the larger 8B
    model on stills, so at this size model capacity matters more than seeing video; (2) all three VLMs share the
    same failure: a strong prior that dashcam driving is normal, so the rare, brief conflict is under-called - the
    opposite of the Stage-1 model, which over-calls; (3) this matches the related work (docs/RELATED_WORK.md): the
    VLM results on Nexar come from models fine-tuned on Nexar labels, not from zero-shot use. A zero-shot VLM
    verdict is not a usable second stage here; the human review remains the only reliable check of flagged
    windows.

    Limits: one prompt, one frame rate and 448 px frames (distant road users are small); the 4B ran in 4-bit. The
    verdict alone cannot tell "does not see the conflict" from "sees it but under-calls it" - the free-text reasons
    in the CSVs were not read here, and the models' probability of "close_call" (a ranking, judged by AUC rather
    than a forced verdict) was not measured. Fine-tuning on the 1,300 labelled training clips is the larger
    option. The judge stays in the code (`review-judge --video-model`, `scripts/video_judge.ps1`), off by default.

24. **Scale check: the Nexar-trained model does not transfer to a second dataset as tested.** Weakness #4 was
    scale: one dataset, one reviewer, rule-based SOTIF tags. Three parts, one script (`scripts/scale_check.ps1`):
    (a) the blind review page is packed for a second reviewer (`review_pack.zip`, no answer key inside);
    (b) 50 mined events are cut into a blind page for a safety expert, who tags what is visible (triggering
    condition, kinematic hazard, closest Euro NCAP scenario, main road user); (c) the Car Crash Dataset (CCD:
    1,500 crash clips from YouTube, 3,000 normal clips from BDD100K; 5 s at 10 fps; accident onset median 3.6 s,
    10-90% 3.0-4.6 s, all after the miner's 2 s warm-up) is mined and scored by the Nexar v8 model with no
    retraining. Parts (a) and (b) wait for the people; this entry is part (c).

    | measure | Nexar held-out (200 clips) | CCD, Nexar v8 model | CCD, rule score only |
    |---|---|---|---|
    | step AUC (event band vs everything else) | **0.93** [0.91, 0.95] | **0.60** [0.59, 0.62] | 0.66 |
    | crash / near-miss clips with a window on the event | 0.93 [0.88, 0.98] | 0.43 [0.40, 0.45] | 0.91 |
    | normal clips with any window | 0.81 | 0.40 | 0.67 |
    | false windows per minute of normal driving | 2.3 [2.0, 2.7] | 4.9 [4.7, 5.1] | 8.0 |

    Reading: the learned model loses most of its ranking power on CCD (step AUC 0.93 -> 0.60), and at clip level
    it barely separates the two groups - it flags 43% of crash clips and 40% of normal clips. It is also worse
    than the hand-written rule score it was trained to improve on (0.60 vs 0.66 step AUC), so what it learned on
    Nexar is partly specific to Nexar. As run, this test does not support a claim that the miner generalises.

    Why, and what this test cannot separate:
    - **Clip length, the likely main cause.** The features compare each moment with a 10 s baseline of the same
      clip; on 5 s clips with a 2 s warm-up the baseline is under 3 s of history and only about 7 steps per clip
      are scored. The model sees feature values it never saw on the 40 s Nexar clips. This shift alone could
      explain the drop, so the result says "does not transfer to 5 s clips", not "does not transfer to new
      footage".
    - **Source confound.** Crash clips are YouTube uploads, normal clips are BDD100K fleet video (different
      cameras, resolution, compression). Pooled AUC partly measures the source; recall within crash clips and
      false windows within normal clips each stay inside one source.
    - **Clip-level numbers are loose.** Windows are padded to at least 4 s, so on a 5 s clip any window almost
      covers the event: recall here is close to "the clip got a window", and lead time is meaningless (the
      padding reaches the clip start). Step AUC is the measure to trust.
    - **Many CCD crashes do not involve the camera car** (699 of 1,500), and the miner reads ego-centred
      kinematics. The split confirms it (Nexar v8 model, share of clips flagged, Wilson 95% CI):

      | group | n | flagged |
      |---|---|---|
      | crash, camera car involved | 801 | 0.52 [0.48, 0.55] |
      | crash, other vehicles only | 699 | **0.32** [0.29, 0.36] |
      | normal driving (BDD100K) | 3,000 | 0.40 [0.39, 0.42] |
      | crash, day / night | 1,325 / 175 | 0.42 [0.40, 0.45] / 0.46 [0.39, 0.53] |
      | crash, clear / rain / snow | 1,141 / 124 / 235 | 0.40 [0.37, 0.43] / 0.44 [0.35, 0.52] / 0.54 [0.48, 0.60] |

      Crashes the camera car is in are flagged clearly more often than normal driving (0.52 vs 0.40); crashes
      between other vehicles are flagged *less* often than normal driving (0.32). So the little signal that
      transfers is in ego-involved conflicts, which is what the features were built for; other-vehicle crashes
      are outside what this miner sees. Night does not hurt. Snow crashes are flagged more, but the normal clips
      have no weather label, so it is unknown whether snow raises flags on normal driving too.

    Run note: the first pass slowed from ~3 s to 25-90 s per clip after ~3,250 clips and then stopped; the resume
    skipped finished clips and ran at ~3 s per clip (likely laptop power or thermal state, not the code).

    Next, if a second dataset is pursued: one whose clips are long enough for the 10 s baseline (>= 20 s, e.g.
    DoTA or DADA-2000 long cuts), or the same CCD test with the baseline shortened to fit 5 s clips for both the
    rule score and the model, so the clip-length effect can be measured on its own.

25. **The human review agrees with an independent labelling: kappa 0.96 against Nexar's own annotators.** #20
    rests on one reviewer, and no second person was available. But every review item already carries a second,
    independent human judgement: the Nexar annotators' clip label (collision/near-miss vs nothing), which decided
    the item's arm and which the reviewer never saw. `review-score` now scores each rater against those labels,
    close call vs not (the dataset has no hard-brake or can't-tell class; can't-tell answers are left out). Rule
    set before scoring, the same as for a second reviewer: kappa >= 0.6 means the review is reproducible.

    | | Nexar label: near-miss | Nexar label: negative |
    |---|---|---|
    | reviewer: close call | 48 | 1 |
    | reviewer: not a close call | 2 (both called hard brake) | 180 |

    n = 231, raw agreement 0.987 [0.963, 0.996], **kappa 0.96**: passes. Of the three disagreements, two are
    labelled near-misses the reviewer called a hard brake (a judgement call between neighbouring classes, not a
    missed event) and one is a flagged negative the reviewer called a close call. So #20's main result - the
    flagged windows on negative clips are real false alarms, not hidden close calls - comes from a reviewer whose
    close-call judgement matches an independent labelling almost exactly.

    Limits: this checks only the close-call question. The hard-brake vs normal split and the cause tags (#20's
    "why did it fire" counts) have no independent reference and stay single-rater. The Nexar label is per clip,
    while the reviewer saw a cut window; for near-miss clips the cut contains the labelled event. A second person
    on the same page (`review_pack.zip`, #24) would still check those parts.

26. **Context check: the CCD drop is about 40% clip length and 60% new footage; models trained on 5 s cuts
    work on Nexar but not on other vehicles' crashes.** #24 left three suspects for the drop from step AUC 0.93
    to 0.60 on the Car Crash Dataset (CCD): its 5 s clips, a model that never saw short context, and new footage.
    `scripts/context_check.ps1` separates them on cached perception only: the 200 held-out clips are cut to
    5 / 10 / 20 s / full (`sotif-miner crop`; positive cuts end 0.4-2.0 s after the event, as in CCD; same
    event band as CCD, i.e. no alert time), and two models are trained on 5 s cuts of the *training* clips
    (held-out clips excluded by `--exclude`): `s5` (within-clip change + absolute feature levels) and `s5z`
    (within-clip change only). Rules were set before the run (RUN_ON_WINDOWS.md, "Context check").

    | model | Nexar full | Nexar 20 s | Nexar 10 s | Nexar 5 s | CCD | CCD, camera car in the crash | CCD, other vehicles |
    |---|---|---|---|---|---|---|---|
    | rule score | 0.72 | | | 0.69 | 0.66 | 0.72 | 0.59 |
    | v8 (trained on full clips) | **0.96** | 0.55 | 0.61 | 0.81 | **0.60** | 0.68 | 0.52 |
    | s5 (5 s cuts, with levels) | 0.95 | | | **0.97** | 0.71 | 0.83 | 0.58 |
    | s5z (5 s cuts, change only) | 0.94 | | | 0.95 | **0.74** | **0.84** | 0.63 |

    (Step AUC; 95% CIs about +-0.02-0.03 on Nexar, +-0.01 on CCD.)

    - **Sanity: passes.** v8 on full-length "cuts" gives 0.96 (>= 0.90): cutting itself does not corrupt the
      features (a test also checks that a full-length cut reproduces the original features exactly).
    - **R1 (clip length is the main cause): fails.** v8 on 5 s Nexar cuts is 0.81, above the 0.75 bar. Clip
      length explains (0.96 - 0.81) / (0.96 - 0.60) = about 40% of v8's drop.
    - **R2 (a 5 s model can work): passes.** s5 0.97 and s5z 0.95 on 5 s cuts, and they keep 0.95 / 0.94 on
      full clips, level with v8: training on short cuts costs almost nothing on long clips.
    - **R3 (the method transfers once length matches): fails.** With length matched, every model loses about
      0.2 on CCD: v8 0.81 -> 0.60, s5 0.97 -> 0.71, s5z 0.95 -> 0.74. The gap is consistent across models, so it
      belongs to the footage, not to one model. Restricted to crashes the camera car is in (closest to what
      Nexar labels), s5z reaches 0.84: the gap halves to 0.11 but stays above 0.05. Crashes between other
      vehicles stay near chance (0.52-0.63) for every model.
    - **R4 (absolute levels are camera-specific): passes, at the boundary.** s5z beats s5 on CCD by 0.03 (CIs
      do not overlap) while losing 0.02 on Nexar.

    Two unexpected findings:
    - **v8 is worse on 20 s and 10 s cuts (0.55, 0.61) than on 5 s cuts (0.81).** Not monotonic in length.
      Hypothesis: the z-scores compare each step with the previous 10 s, so for the first ~10 s of any clip the
      baseline is short and z-scores are noisy. In a 20 s or 10 s cut most normal steps fall in that start-up
      stretch while the event band (near the end) has a full baseline; in a 5 s cut both are in it, and in a full
      clip neither mostly is. v8 never had to rank start-up steps against full-baseline steps. If true, part of
      the Nexar false alarms may also sit in the first seconds of each clip. Tested next (#27).
    - **A scoring bug: learned scores were not masked during the 2 s warm-up.** The 5 s models flagged 100% of
      clips at every threshold (0.05 to 0.9 gave identical recall, false alarms and windows/min) - they opened
      a window inside the warm-up of every clip, where the model was never trained and its z-scores are all
      missing. Step AUC excludes the warm-up and is unaffected; the clip-level numbers (recall, clips flagged,
      windows/min) of s5 / s5z in this run are invalid, and v8's may be inflated too. Fixed: learned scores are
      0 inside the warm-up (`learned_samples`). #27 re-measures everything with the fix.

    So: the miner's within-clip change features carry most of what transfers; models trained on short cuts are
    at least as good on Nexar and better on new footage (0.74 vs 0.60); and roughly 0.1-0.2 of step AUC is lost
    to the new footage even for the crashes the miner is built for.

27. **Warm-up check: masking the warm-up cuts v8's false alarms from 2.34 to 1.95 per minute at no cost in
    recall; the root cause was the training labels.** #26 found that learned scores were never masked during the
    2 s warm-up. `scripts/warmup_check.ps1` measured where false windows start (`sotif-miner window-onsets`,
    negative clips only), then re-scored with the mask. Rules set before the run (RUN_ON_WINDOWS.md).

    | false windows on the 100 held-out negative clips | 0-2 s | 2-10 s | 10-20 s | >= 20 s |
    |---|---|---|---|---|
    | v8 as reported | **8.10 / min** (27 clips) | 1.88 / min | 3.42 / min | 1.21 / min |
    | v8 with the mask | 0 | 2.25 / min | 3.36 / min | 1.21 / min |
    | s5 on 5 s cuts, as in #26 | **30.0 / min (100 of 100 clips)** | 0 | - | - |

    - **W1 (warm-up firing): confirmed.** All of s5's false windows on 5 s cuts start in the first 2 s, one per
      clip.
    - **W2 (start-up effect of short z-score baselines): rejected.** v8's rate at 2-10 s (1.88 / min) is not
      higher than after 10 s (2.03 / min); #26's hypothesis for the 10-20 s dip is wrong. Unexplained: a bump at
      10-20 s (3.42 / min vs 1.21 after 20 s).
    - **W3 (keep the mask): passes.** On the 200 held-out clips v8's false windows drop **2.34 -> 1.95 per
      minute** (-17%), negative clips with a window 0.81 -> 0.76, recall 0.93 -> 0.94, step AUC unchanged at
      0.930. 27 of the 100 negative clips had a window that opened inside the warm-up. This is the first change
      that lowers the false-alarm rate on the held-out clips (#22's two attempts did not).

    **Root cause, found while reading the re-scored 5 s numbers:** `step_labels` let the event band override the
    warm-up. On 40 s Nexar clips events are never in the first 2 s, so v8 was unaffected; but in 5 s cuts (events
    3.0-4.6 s in, band from 1.5 s) warm-up steps appeared only as positives, and the 5 s models learned "start of
    clip = event". The same labels also judged warm-up band steps in the step AUC. Fixed: the warm-up now always
    wins. **Correction to #26:** its 5 s-cut and CCD step AUCs for s5 / s5z (0.97, 0.95, 0.71, 0.74) counted
    warm-up band steps where those models had learned to fire, so they are inflated; with the mask but the old
    labels they read 0.917, 0.905, 0.672, 0.702 (deflated: the masked steps still count as positives). v8's
    numbers move little (5 s cuts 0.81 -> 0.77 masked). #28 re-trains and re-measures with clean labels, and
    also tests whether the 10-20 s dip comes from steps before a Nexar event being counted as normal driving.

28. **Label check: with clean labels, models trained on 5 s cuts match v8 on Nexar and beat it on new footage
    by 0.10-0.14; about a quarter of step AUC is still lost to the new footage.** #27 fixed the training labels
    (the warm-up now always wins over the event band). `scripts/label_check.ps1` re-scored every context-check
    run with the fixed labels, re-trained the 5 s models (`s5`: change + levels, `s5z`: change only) on 5 s cuts of
    the training clips, and scored them. "vs negative clips" = AUC with normal steps taken from negative clips
    only. Rules set before the run (RUN_ON_WINDOWS.md, "Label check").

    | model (step AUC, warm-up masked) | Nexar full | Nexar 5 s | CCD | CCD, camera car in the crash | CCD, other vehicles |
    |---|---|---|---|---|---|
    | v8 (full clips) | **0.960** [0.943, 0.974] | 0.805 | 0.589 | 0.669 | 0.498 |
    | s5 (5 s cuts) | 0.956 [0.932, 0.973] | **0.965** | 0.694 [0.679, 0.708] | 0.817 | 0.555 |
    | s5z (5 s cuts, change only) | 0.941 [0.915, 0.961] | 0.952 | **0.731** [0.716, 0.744] | **0.834** | 0.614 |

    Cross-validated on the training cuts: s5 0.948, s5z 0.932. v8 on 20 s / 10 s cuts: 0.549 / 0.613 (0.562 /
    0.619 against negative clips only).

    - **L1 (the 10-20 s dip is a labelling effect): rejected.** Counting only negative clips' steps as normal
      leaves v8 at 0.56 / 0.62, so the dip is not about pre-event steps of Nexar positives. Two explanations are
      now ruled out (#27's start-up effect, this one); v8's behaviour on mid-length cuts stays unexplained. It
      matters less in practice: the 5 s models do not have it (they hold 0.96 from 5 s to full clips).
    - **L2 (a 5 s model is the better choice for new footage): passes for both.** On CCD s5 gains +0.105 and s5z
      +0.142 over v8, while on full Nexar clips they stay within 0.004 and 0.019 of v8.
    - **Corrected #26 numbers.** With clean labels s5 / s5z read 0.965 / 0.952 on 5 s cuts and 0.694 / 0.731 on
      CCD (#26 said 0.97 / 0.95 and 0.71 / 0.74): the conclusions of #26 hold, slightly weaker.
    - **The footage gap, length matched:** best Nexar 5 s 0.952-0.965 vs CCD 0.694-0.731, about 0.23-0.27; on
      crashes the camera car is in, 0.12-0.15. Crashes between other vehicles stay near chance (0.50-0.61).
    - **Operating points.** On full Nexar clips v8 (masked) keeps the fewest false windows: 1.95 / min at recall
      0.93, vs 2.42 (s5) and 3.02 (s5z) at the thresholds chosen on 5 s cuts. On 5 s Nexar cuts s5 gives recall
      0.92 with 11% of normal clips flagged; on CCD the same threshold gives recall 0.60-0.63 with 30-32% flagged.
      v8's threshold does not carry to short clips at all (recall 0.01 on 5 s cuts, 0.00 on CCD).

    Summary of #24-#28: on new, short footage the Nexar model fell from 0.93 to 0.60. Clip length explains about
    40% of that; training on short cuts recovers it without losing anything on Nexar; what remains (~0.25, ~0.13
    for crashes the camera car is in) is the change of footage - and the YouTube/BDD100K source split of CCD may
    account for part of it. Crashes between other vehicles are outside what this ego-centred miner sees. The
    default model stays v8 (best operating point on Nexar-like long clips); for short or new footage, s5z.

29. **Mixed-length check: one model for all clip lengths removes the mid-length dip, but no single model wins
    on both Nexar and new footage; v8 stays the default.** #28 left a split: v8 (full clips) has the best
    operating point on Nexar, s5z (5 s cuts) the best step AUC on the Car Crash Dataset (CCD). `scripts/mixed_check.ps1`
    trained one model on full, 20 s, 10 s and 5 s cuts of the same 1,300 training clips (`train-stage1 --add-run`;
    held-out clips excluded; CV folds keep every cut of a clip together), in four variants: with / without
    absolute levels (`z` = change only), with / without length balancing (`b`: rows of shorter cuts repeated so
    each length contributes about equally). Each was scored on the 200 held-out clips at every length and on CCD.
    Rules set before the run (RUN_ON_WINDOWS.md, "Mixed-length check").

    | step AUC (warm-up masked) | Nexar full | 20 s | 10 s | 5 s | CCD | CCD, camera car | false windows / min, full | recall, full |
    |---|---|---|---|---|---|---|---|---|
    | v8 (full clips) | **0.960** | 0.549 | 0.613 | 0.805 | 0.589 | 0.669 | 1.95 | 0.93 |
    | s5 (5 s cuts) | 0.956 | 0.937 | 0.933 | 0.965 | 0.694 | 0.817 | 2.42 | 0.92 |
    | s5z (5 s cuts, change only) | 0.941 | 0.911 | 0.904 | 0.952 | 0.731 | 0.834 | 3.02 | 0.93 |
    | **mix** (all lengths) | 0.953 | **0.960** | **0.961** | 0.963 | 0.699 | 0.828 | **1.45** | 0.92 |
    | **mixz** (all lengths, change only) | 0.940 | 0.952 | 0.952 | 0.948 | **0.749** | **0.856** | 2.24 | 0.92 |
    | mixb (balanced) | 0.951 | 0.959 | 0.960 | **0.968** | 0.703 | 0.832 | 1.95 | 0.91 |
    | mixbz (balanced, change only) | 0.932 | 0.947 | 0.947 | 0.957 | 0.741 | 0.850 | 2.25 | 0.89 |

    (95% CIs about +-0.02 on Nexar, +-0.013 on CCD; mix on CCD 0.699 [0.684, 0.713], mixz 0.749 [0.736, 0.762].)

    - **M1 (keeps v8 on long clips: full AUC >= 0.950, <= 2.30 false windows / min at recall >= 0.90):** mix and
      mixb pass; mixz (0.940) and mixbz (0.932) fail.
    - **M2 (keeps the short-clip robustness: CCD >= 0.711, 5 s cuts >= 0.945):** mixz and mixbz pass; mix (0.699)
      and mixb (0.703) fail.
    - **M3 (fixes the mid-length dip: 20 s and 10 s >= 0.85):** all four pass (0.947-0.961). s5 and s5z, measured
      on these lengths for the first time, hold 0.90-0.94 too.
    - **Decision: no model passes M1 and M2, so the split stays.**

    *Follow-up, rule set before running it:* mix fired fewer false windows than v8 on full held-out clips
    (1.45 vs 1.95 / min), so a paired bootstrap on the same 200 clips (`eval-closed-loop`, 2,000 draws) decided
    whether mix replaces v8 for long clips: only if the false-window change lies wholly below zero and the
    recall change's lower bound is >= -0.05. Change [95% CI], v8 -> mix: false windows **-0.50 / min
    [-0.75, -0.22]** (down), video discarded +0.052 [+0.038, +0.064] (up), recall -0.02 **[-0.062, +0.018]**,
    early recall -0.11 [-0.18, -0.05] (down), median lead -0.64 s [-1.08, -0.22] (shorter). The recall bound
    misses -0.05, so **mix does not replace v8**. As in #18, this is a trade, not a better model: a quarter fewer
    false windows, but alerts about 0.6 s later. The curve did not move (full-clip AUC 0.953 vs 0.960), only the
    operating point slid along it.

    Readings:
    1. **The 10-20 s dip came from training on one length.** Every model that saw cuts during training holds
       >= 0.90 at 20 s and 10 s, against v8's 0.55 / 0.61. What v8 learned about steps with a short z-score
       baseline is the likely cause; the exact mechanism (#27 and #28 ruled out two) is still not identified, but
       the problem is solved by training on cuts.
    2. **Absolute levels are the trade, not clip length.** With levels, one model holds 0.95-0.96 at every Nexar
       length but stays at 0.70 on CCD; without them it gains 0.05 on CCD (0.749) and loses about 0.013 on Nexar.
       This repeats #26's R4: levels are camera-specific.
    3. **Length balancing does not help.** mixb matches mix on AUC but raises false windows
       (1.95 vs 1.45 / min on full clips); mixbz is below mixz everywhere. Not needed.
    4. **For short or new footage, mixz is at least as good as s5z** at every length (CCD 0.749 vs 0.731, crashes
       the camera car is in 0.856 vs 0.834, 20 / 10 s cuts 0.95 vs 0.90-0.91, 5 s 0.948 vs 0.952). This is a
       reading of the table, not a pre-set test, and its CCD threshold is looser (recall 0.78 with 49% of normal
       clips flagged, vs 0.63 / 30% for s5z).

    Limits: the four variants and the follow-up were all chosen and judged on the same 200 held-out clips, so the
    paired check is not independent of the choice of mix; the CV intervals of the pooled models are slightly
    narrow (cuts of one clip are not independent). Defaults now: **v8** for Nexar-like long clips (earliest
    warnings, 1.95 false windows / min), **mix** where review load matters more than early warning (1.45 / min,
    0.6 s later), **mixz** for short or new footage.

30. **Benchmark check: on the official Nexar test set the miner beats UString, DSTA and an FCW ADAS system
    (AP 0.73 vs 0.48-0.58); BADAS-Open stays ahead (0.86).** A Q1 reviewer would ask how the miner compares
    with published methods, and whether reusing the 200 held-out clips inflated the numbers (docs/PAPER_PLAN.md,
    gaps 1 and 4). `scripts/benchmark_check.ps1` scored five models on the official Nexar test set: 1,344 clips of
    about 10 s, 672 ending 0.5 / 1.0 / 1.5 s before a collision or near-miss and 672 before a fake event. The BADAS
    paper (Table 3) reports pooled AP / ROC AUC on the same clips. test-private (677 clips) had never been mined,
    scored or looked at; test-public was scored once in #4 with an old model and mined again here.

    Protocol, fixed before the run (RUN_ON_WINDOWS.md, "Benchmark check"). The clip score (last step, max over the
    last 2 s, or max over the clip) and the primary model were chosen on 10 s anticipation cuts of the held-out
    clips (`crop --before-event`) and written to `runs\benchmark_choice.json` before any test clip was scored. The
    held-out pick: **mixc** (the mixed-length model of #29 with past-only context, `--causal`, trained in this run;
    CV step AUC 0.839), with the last-step score for every model.

    | model | held-out cuts mAP | held-out AUC | test-private mAP | test-private AUC | **all 1,344: pooled AP** | all 1,344: pooled AUC |
    |---|---|---|---|---|---|---|
    | rule score (no learning) | 0.768 | 0.559 | 0.559 [0.525, 0.614] | 0.572 [0.527, 0.615] | 0.536 [0.510, 0.568] | 0.564 [0.533, 0.597] |
    | v8 (full clips) | 0.794 | 0.605 | 0.592 [0.564, 0.633] | 0.638 [0.596, 0.676] | 0.583 [0.559, 0.610] | 0.616 [0.589, 0.644] |
    | mixz (all lengths, change only) | 0.801 | 0.575 | 0.640 [0.603, 0.694] | 0.675 [0.638, 0.718] | 0.633 [0.603, 0.666] | 0.652 [0.622, 0.680] |
    | mix (all lengths) | 0.832 | 0.642 | 0.701 [0.663, 0.749] | 0.729 [0.692, 0.766] | 0.691 [0.659, 0.723] | 0.709 [0.682, 0.738] |
    | **mixc** (all lengths, past only) | **0.870** | **0.708** | **0.735** [0.697, 0.777] | **0.743** [0.706, 0.778] | **0.732** [0.703, 0.763] | **0.736** [0.710, 0.763] |
    | *published:* UString / DSTA | | | | | 0.48 / 0.53 | 0.48 / 0.54 |
    | *published:* FCW ADAS (YOLOv11 + lane rules) | | | | | 0.58 | 0.64 |
    | *published:* BADAS-Open (V-JEPA2 ViT-L, end to end) | | | | | 0.86 | 0.88 |
    | *published:* BADAS 1.0 (40k proprietary clips) | | | | | 0.91 | 0.91 |

    mixc on all 1,344 clips, AP per time-to-event: 0.758 (0.5 s), 0.719 (1.0 s), 0.710 (1.5 s); challenge mAP 0.729
    [0.701, 0.759]. Held-out AP is not comparable with test AP: the held-out cuts are 75% positive (300 of 400),
    the test set 50%, and AP rises with the share of positives. That is why the reuse rule (B3) uses AUC.

    - **B1 (beats the published academic and industrial baselines: AP CI lower bound > 0.58): passes.** 0.703 >
      0.58; mixc is above UString (0.48), DSTA (0.53) and the FCW ADAS system (0.58) by 0.15-0.25 AP, and above FCW
      ADAS on AUC (0.736 vs 0.64).
    - **B2 (matches BADAS-Open: AP CI upper bound >= 0.86): fails.** 0.763 < 0.86; the gap is about 0.13 AP and
      0.15 AUC. BADAS-Open fine-tunes a ~300M-parameter video transformer end to end; mixc is a gradient-boosted
      model on 27 features from a frozen detector, trained on one laptop GPU.
    - **B3 (held-out reuse did not inflate the numbers: test-private AUC >= held-out AUC - 0.05): passes.** 0.743
      vs 0.708; the never-seen split is not worse. The held-out ranking of the five models (mixc > mix > mixz > v8 >
      rule) is also exactly the test-private ranking.
    - **C1 (scene tags vs the annotators): not measured.** The check matched no card to a Nexar label: cards carry
      their window's id (`<clip>_w000`), the labels are per clip, and the test had used clip ids. Fixed in the next
      commit (window id mapped back to its clip, test uses real ids); rerun with one command, minutes.

    Readings:
    1. **The ranking flips between benchmarks, which is the paper's claim (PAPER_PLAN.md, section 2).** v8 has the
       best step AUC on full held-out clips (0.960, #29) but is second-worst here (AP 0.583, the FCW ADAS level).
       Training on mixed lengths adds +0.11 AP (mix), and past-only context another +0.04 (mixc). A model chosen on
       the long-clip benchmark would have been the wrong choice for the short-clip one.
    2. **Past-only context wins on anticipation clips.** At the last step of a clip that ends before the event,
       the offline model's +2 s / +4 s offsets have no video after them, and in training the event band almost
       never sits at a clip's last step; the past-only model does not use those offsets. This is the likely
       reason, not a tested one.
    3. **The rule score alone (0.536) sits between DSTA and FCW ADAS.** The learned scorer adds 0.05 (v8) to 0.20
       (mixc) AP on top of the same detector and tracker.
    4. **Anticipation is harder further out:** 0.758 AP at 0.5 s before the event, 0.710 at 1.5 s.

    Limits: the published numbers are quoted, not re-run (BADAS-Open's public weights were trained on all 1,500
    training clips, including our held-out ones); their exact scoring code was not available to us, so small
    protocol differences cannot be ruled out, but clips, class balance (672 / 672) and measures are the same. One
    training seed; the CIs cover clip sampling, not training variance. The miner was built for long recordings,
    not for anticipation; this benchmark measures it on the harder task.

Each fix is a separate commit with the evidence in its message.

---

## Industry-grade layer

- **Confidence intervals** on every headline number (clip-level bootstrap).
- **Held-out test** on clips never used for tuning — the number an external reviewer trusts.
- **Provenance** (code version, config, dataset counts) and a standing **limitations** section in the report.
- **Licensing discipline:** RF-DETR (Apache-2.0) over AGPL YOLO; local VLMs; nothing copyleft in the path.

---

## Honestly not done (clearly scoped)

- **Phase 4, open controls:** the Nexar re-mine (#18) and the size control (#19) are done. Forgetting on
  general scenes (COCO val2017) is not measured.
- **Second reviewer:** the close-call verdicts agree with Nexar's own annotators at kappa 0.96 (#25). The
  hard-brake/normal split and the cause tags are still single-rater; the page is packed for a second person (#24).
- **Expert check of the SOTIF tags:** the blind 50-event page is built (#24); no expert answers yet. Rule set in
  advance: a tag type is supported if agreement >= 70% and kappa >= 0.4.
- **Comparison with published methods:** done on the official Nexar test set (#30): AP 0.73 vs 0.48-0.58 for
  UString, DSTA and FCW ADAS; 0.13 below BADAS-Open. Not re-run: the published models themselves.
- **Second dataset:** on CCD (5 s clips) v8 drops to step AUC 0.59; models trained on cuts reach 0.73-0.75
  (0.83-0.86 on crashes involving the camera car) while matching v8 on Nexar (#28, #29). One model trained on all
  lengths removes v8's dip on 10-20 s cuts, but no single model is best on both Nexar and CCD: absolute levels
  help on Nexar and cost about 0.05 on CCD (#29). About 0.2 is still lost to the new footage, partly perhaps to
  CCD's source split; crashes between other vehicles stay near chance.
- **Independent root-cause check:** the taxonomy groups *why windows fired* (#12, #13); validating causes
  needs labels the rules do not read — human review or CARLA counterfactuals.
- **Lane-relative cues (Phase B):** lane position needs pixels the perception cache does not keep; a
  decode-only pass (no detector) would add it. Worth it only if the confound check leaves headroom.
- **False alarms (~2.0/min):** masking the warm-up cut them from 2.34 to 1.95 per minute (#27). The
  mixed-length model fires 1.45 per minute, but only by warning about 0.6 s later (#29). The two
  feature/training fixes failed (#22), and a zero-shot video VLM as a second stage failed too (#23: it calls
  nearly everything normal). Open: a VLM's close-call probability as a ranking
  score, or a VLM fine-tuned on the training clips.
- **Real-time / on-vehicle:** out of scope; this is an offline analysis and triage tool.
- **Perception-failure causes** aren't independently validated (needs CARLA counterfactuals or human review).

---

## Where it fits in the real world

The industry is shifting from "collect more miles" to "curate the long tail," and 2026 regulations
(UNECE automated-driving framework, ISO 21448 continuous monitoring, Euro NCAP 2026) *mandate* exactly
this kind of auditable failure catalog. Because dashcams are cheap and everywhere, an automated miner
like this is the natural first step between raw fleet video and everything a safety or ML team does next:
curating training data, building a SOTIF safety case, triaging fleet incidents, and steering synthetic
world-model generators toward the verified blind spots.
