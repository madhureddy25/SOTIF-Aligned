# Related work and what is new here

Literature check done in December 2026: about 55 targeted web searches in three passes (the third a year-by-year sweep of 2021-2026) across twelve
research areas, and full-text
reading of the four closest systems (Semantic-Drive, AIDE, VLM-AutoDrive, the failure-taxonomy paper). It is a
careful search, not a systematic review: papers that are very recent, paywalled or industry-internal may be
missing, and entries marked *(abstract)* were checked from abstracts or summaries only.

## Bottom line

No published work found does what SOTIF-Aligned does **end to end**: raw dashcam video -> mined near-miss windows
(tracking and kinematic interaction cues, learned scorer) -> VLM diagnosis checked by rules -> clustered,
SOTIF-tagged failure modes -> detector retraining measured again, on one consumer GPU, with held-out, confound,
blind-human and paired-bootstrap controls.

Each component on its own has prior art. The contribution is the **combination**, the **evaluation discipline**,
and several **negative results** that agree with, and add evidence to, recent findings by others.

## Closest systems, side by side

✓ = does it, ~ = partly, ✗ = does not (as far as the paper shows).

| System | Real dashcam video | Mines long video into windows | Tracking / kinematic cues | VLM explanation | Failure-mode taxonomy | SOTIF tags | Retrain + re-measure | Held-out + human + paired stats | Local consumer GPU |
|---|---|---|---|---|---|---|---|---|---|
| **SOTIF-Aligned (this repo)** | ✓ Nexar | ✓ | ✓ | ✓ local, rule-checked | ✓ 56 modes | ✓ | ✓ CODA + Nexar | ✓ | ✓ RTX 3050 6 GB |
| Semantic-Drive [1] | ~ nuScenes cameras | ✗ single frames | ✗ | ✓ VLM consensus | ✗ retrieval index | ✗ | ✗ | ~ 108-frame gold set | ✓ RTX 3090 24 GB |
| VLM-AutoDrive [2] (NVIDIA) | ✓ Nexar | ~ 4-6 s chunks, classified | ✗ | ✓ fine-tuned | ✗ | ✗ | ✗ (VLM post-training) | ~ 198-clip test set | ✗ 32x H100 |
| AIDE [3] (CVPR 2024) | ✗ image datasets | ✗ | ✗ | ✓ issue finder | ✗ | ✗ | ✓ novel classes | ~ | ? |
| Failure taxonomies from logs [4] | ~ simulated / In-D driving | ✗ | ✗ | ✓ | ✓ | ✗ | ~ guided data collection | ~ | ? |
| Nexar challenge / BADAS [5, 6] | ✓ Nexar | ~ per-clip prediction | ? | ✗ | ✗ | ✗ | ✗ | ✓ challenge test set | ? |
| DriveSOTIF [7] | ✗ curated SOTIF scenes | ✗ | ✗ | ✓ fine-tuned MLLM | ✗ | ✓ perception SOTIF | ✗ | ~ | ~ 1B model |
| ScVLM [8] | ✓ SHRP2 | ✗ events given | ✗ | ✓ | ~ 16 conflict types | ✗ | ✗ | ~ | ? |
| Hierarchical incident reports [9] | ✓ 2COOOL | ~ finds the incident frame | ✗ | ✓ | ✗ | ✗ | ✗ | ~ leaderboard | ✗ GLM-4.5V |
| RefAV / AV2 scenario mining [45, 46] | ✗ lidar logs + tracks | ✓ language-queried | ✓ given tracks | ~ LLM writes programs | ✗ | ✗ | ✗ | ✓ challenge test set | ✗ cloud LLMs |
| Trajectory embedding + HDBSCAN [53] | ✗ trajectories | ✗ | ✓ | ~ GPT-4o names clusters | ✓ | ✗ | ✗ | ? | ? |
| Near-miss incident DB [10] | ✓ taxi recorders | ✓ | ~ TTC labels | ✗ | ✗ | ✗ | ~ | ~ | ? |

## By area

### 1. Accident anticipation and near-miss detection from dashcam video
- **Benchmarks:** DAD, CCD, DoTA, DADA-2000, A3D, reviewed in a 147-paper survey [11]; Nexar 2025 [5]; the
  Japanese taxi near-miss database [10]; SAVeD [12]. Methods are per-clip or per-frame scorers (graphs, LSTMs,
  transformers) judged by AP and mean time-to-accident.
- **Kinematic and edge approaches:** SHRP2 kinematic-trigger work [13], and a dashcam near-crash detector built on
  bounding-box TTC [14]. Monocular collision risk from detection + tracking + TTC [49]; a learned generalised
  surrogate safety measure [50]; a comparison of deep tracking pipelines for TTC/PET from video [51]. These compute
  risk indicators; none learns a mining scorer at a fixed false-window rate or connects it to diagnosis.
- **Video classifiers for near-misses:** SlowFast on dashcam clips (accuracy 0.67, recall 0.56) [52].
- **Unsupervised accident detection:** future object localisation on A3D/DoTA [54] - anomaly scoring, no explanation.
- **Commercial fleet dashcams** (harsh-braking and near-collision alerts) report false-alarm cuts only as vendor
  claims; no independent false-positive study was found. Our blind review (13% of false alarms = ego hard braking
  without conflict) is direct evidence on exactly that failure.
- **Our difference:** we treat the task as **mining** (windows, recall at a fixed false-window rate, fraction of video
  discarded) rather than clip classification, and feed what we find into explanation and taxonomy.
- **Shortcut risk is recognised but rarely tested:** DAD fixes the accident at frame 90 [11]; CCD is "near-perfect for
  all models" [11]; EQ-TAA calls background confounding a core problem [15]. Our within-clip AUC (0.938) is a direct
  test of the timing shortcut, which we did not find reported elsewhere for Nexar.

### 2. VLMs for safety-critical driving video
- **Systems and benchmarks:** VLM-AutoDrive [2], ScVLM [8], INSIGHT [16], RAC3 [17], DVBench [18], RoadSafe365 [19],
  AUTOPILOT-VQA [20], VRU-Accident [21], MM-AU [22], the 2COOOL challenge [9, 23].
- **Shared finding:** zero-shot VLMs do poorly on rare events and on causal "why" questions. VLM-AutoDrive reports
  zero-shot Cosmos-Reason1 collision recall of 0.000; DVBench reports no model above 40%; VRU-Accident and CrashSight
  report weak causal reasoning.
- **CODA-LM** [47]: GPT-4V-class models struggle on road corner cases; a driving-tuned VLM catches up.
- **VLM judges vs humans elsewhere:** kappa from about 0.39 (Robusto-2) to 0.96 (a text judge on a corner-case
  benchmark) [55, 56]; one study finds human-human kappa 0.84 vs VLM-human 0.51 [57]. These judge *answers*;
  ours judged whether a *video window* is a close call.
- **Our matching result:** a local 8B VLM agreed with a blind human reviewer at only kappa 0.07 (journal #20). So the VLM
  explains events, but never decides what counts as one. Deterministic rules and a critic keep its output valid
  (99.97% valid JSON over 3,360 calls).

### 3. SOTIF (ISO 21448) and triggering conditions
- **Prior work:**
  - Bayesian-network discovery of triggering conditions on LiDAR data [24];
  - triggering-condition ontologies [25];
  - the PeSOTIF dataset [26] and DriveSOTIF [7];
  - STEAM/MoSAFE error models [27];
  - SinD 2.0, with trajectory-based SOTIF labels from drones [28];
  - an agentic framework that turns triggering conditions into simulation scenarios [29];
  - ten LVLMs evaluated as detectors on PeSOTIF (better recall than YOLO in degraded scenes) [48];
  - an LLM-defined language for sensor-data recording triggers [58].
- **Our difference:** none of these mines real dashcam video for **Area 3 (unknown unsafe) candidates** and tags the
  resulting clusters by triggering condition. Most start from curated scenes, expert models or simulation.

### 4. Failure discovery and taxonomies
- **Slice discovery:** Domino [30], Spotlight, and work on predefined weakness dimensions [31] cluster a model's errors in
  embedding space.
- **Failure taxonomies from logs:** [4] uses a VLM to explain failures and an LLM to cluster them into a taxonomy, and
  reports that clustering in reasoning space beats perceptual embeddings.
- **Scenario clustering:** trajectory embeddings clustered with HDBSCAN and named by GPT-4o for retrieval [53] -
  the closest *method* to our taxonomy step, but on trajectories, not dashcam near-misses, and without SOTIF tags.
- **Corner-case taxonomies:** Bogdoll and Heidecker [32]; trajectory corner cases [33]; a distribution-based view [34].
- **Our difference:** we cluster **real-world near-miss events** (856 events -> 56 modes) and attach SOTIF tags,
  rather than errors of a single model or simulated runs.

### 4b. Language-queried scenario mining
- **RefAV / Argoverse 2 challenge** [45]: an LLM writes programs over given lidar tracks to find scenarios named in
  text; off-the-shelf VLMs do poorly. A 2026 entry uses a Claude Code agent plus Qwen3-VL verification [46].
- **Our difference:** we mine *unnamed* hazards (Area 3) from monocular dashcam video, where tracks must first be
  built, and score them with a learned model rather than a query.

### 5. Data engines: mine, retrain, measure again
- **AIDE [3]:** finds missing classes, retrieves and pseudo-labels images, and retrains (+2.3 AP on novel classes).
  It targets missing classes in image datasets, not near-miss events in video.
- **Others:** VLM-C4L [35]; CODA [36], a corner-case benchmark used only for evaluation; active learning in embedding
  space [37]; SSE [38]; industry data engines (Tesla, Waymo, Nexar) that are not published in this form.
- **Our difference:** the retraining data comes **from the mined near-misses themselves**, and the result is checked
  two ways:
  - CODA corner-case recall 0.34 -> 0.82, AP 0.334 -> 0.549;
  - a paired Nexar re-mine, with a **size control** showing that about half of the gain came from model size (#19).

  We found no data-engine paper that separates model size from fine-tuning this way.

### 6. Autonomous research loops and their statistics
- **Prior work:** Karpathy-style keep/discard loops [39], labloop [40], an auditable economics variant [41], and AI-scientist
  surveys that name post-hoc selection bias as a main failure mode [42].
- **The closest statistical work (NeurIPS 2026):**
  - "Separating Real Improvements from Lucky Runs" [43]: in nanoGPT, picking the best of 32 seeds creates a gain
    2.7x the meaningful-effect threshold, even though nothing changed.
  - "Your Research Loop Is Measuring Noise" [44]: best-of-one keeps 49.9% of truly neutral candidates, and the
    authors propose e-process accept rules.
- **Our relation:** we reached the same diagnosis independently and fixed it with a different tool:
  - a paired clip bootstrap for the gain (#21);
  - a paired bootstrap of the false-windows guardrail, with the threshold re-chosen on every draw (#21).

  The **guardrail** part is not covered by [43, 44], and nobody else applies such a loop to driving-safety mining.
  Under these rules, 12 of 13 cues are noise and one survives.

## Year by year, 2021-2026

How the field moved, and where this project sits. Numbers in brackets are references below.

| Year | What appeared | Still missing (that this project does) |
|---|---|---|
| 2021 | Attention-based accident anticipation (DSTA [59]); data-driven SOTIF triggering-condition discovery with Bayesian networks on LiDAR [24]; corner-case definitions and detection guidance [32, 60] | Learned mining of long video; explanations; any link from mined cases to retraining |
| 2022 | CODA corner-case benchmark [36]; DoTA anomaly benchmark (unsupervised, from [54]); PeSOTIF dataset [26]; triggering-condition ontology [25]; trajectory corner-case taxonomy [33]; slice discovery (Domino [30]) | Real dashcam near-misses tagged by SOTIF triggering condition |
| 2023 | Accident detection and anticipation survey [61]; STEAM/MoSAFE SOTIF error model [27]; graph-based anticipation (Graph(Graph), WACV 2024 [62]) | VLMs not yet applied to dashcam mining |
| 2024 | VLMs enter: AIDE data engine (CVPR) [3]; VLMine long-tail mining with a VLM [63]; CODA-LM [47]; ScVLM on SHRP2 [8]; MM-AU accident reasoning [22]; SlowFast near-miss classifier [52]; RAC3 [17] | Mining stays image- or clip-level; no tracking cues, no taxonomy, no SOTIF |
| 2025 | The busiest year: Nexar dataset [5] and BADAS [6]; DriveSOTIF [7]; SeeUnsafe (MLLM near-miss detection on roadside video) [64]; INSIGHT [16]; VLM-C4L [35]; DVBench [18]; failure taxonomies from logs [4]; LLM crash-detection survey [65]; 2COOOL incident reports [9, 23]; RefAV / AV2 scenario-mining challenge [45]; Semantic-Drive on a consumer GPU [1] | Each covers one or two stages; none chains mining -> explanation -> SOTIF taxonomy -> retraining, and none reports held-out + human + paired controls |
| 2026 | VLM-AutoDrive on Nexar (32 H100s) [2]; LVLMs under SOTIF conditions [48]; RefAV at CVPR [45] and an agentic AV2 entry [46]; REVELIO failure modes of VLMs [66]; SinD 2.0 SOTIF labels [28]; statistics of autonomous research loops [43, 44] | Still no end-to-end open pipeline; the research-loop statistics work does not cover guardrail metrics |

Reading: 2021-2023 built the vocabulary (corner cases, triggering conditions, benchmarks); 2024 brought VLMs into
data mining; 2025-2026 produced many single-stage systems and benchmarks. The gap this project fills, one
consumer-GPU pipeline joining all stages with strict evaluation, is still open in the most recent work found.

## What is genuinely new, stated carefully

1. **An end-to-end, open, single-GPU pipeline** from raw dashcam video to SOTIF-tagged failure modes with measured
   retraining. Semantic-Drive [1] is the closest local system, but it works on single frames, retrieves scenes, and
   does no tracking, taxonomy, SOTIF tags or retraining.
2. **Near-miss mining framed as an operating point:** recall at a fixed false-window rate and fraction of video
   discarded, rather than clip AUC alone.
3. **Interaction cues over data scale:** more training clips did not help; road-user interaction cues raised step AUC
   0.85 -> 0.92 and nearly halved false windows.
4. **Evaluation controls that, together, we did not find elsewhere in this field:**
   - a locked held-out set;
   - a within-clip confound test;
   - a detector-size control;
   - a blind three-arm human review with sensitivity gating and Rogan-Gladen correction;
   - paired-bootstrap keep rules for both the metric and its guardrail.
5. **Negative results reported as results:** the local VLM is not a valid judge; fine-tuning's Nexar gain is half
   model size; lane cues are unnecessary; 12 of 13 candidate cues are noise.

## Published numbers we compare against

On the official Nexar test set (1,344 clips: test-public + test-private, each ~10 s, ending 0.5 / 1.0 / 1.5 s
before the event), the BADAS paper [6] (Table 3) reports pooled AP / ROC AUC:

| Method | AP | AUC | Training data |
|---|---|---|---|
| UString | 0.48 | 0.48 | Nexar 1,500 public clips |
| DSTA | 0.53 | 0.54 | Nexar 1,500 public clips |
| FCW ADAS (YOLOv11 + lane rules) | 0.58 | 0.64 | rule-based |
| BADAS-Open (V-JEPA2 ViT-L, end to end) | 0.86 | 0.88 | Nexar 1,500 public clips |
| BADAS 1.0 | 0.91 | 0.91 | 40k proprietary clips |

Same table, ego-centric subsets of other benchmarks: DSTA and UString reach AUC 0.54-0.61 on DAD, DADA and DoTA,
and AP 0.06 on DAD. Published Car Crash Dataset results (AP near 0.99) are trained and tested within CCD; our CCD
numbers are zero-shot transfer and are not comparable (PAPER_PLAN.md, section 5). `scripts/benchmark_check.ps1`
scores our models on the same 1,344 clips with the same measures.

## What is not new (say so to a reviewer)

- Each component exists: detectors and trackers, TTC-style cues, VLM explanations, clustering, retraining loops,
  autoresearch.
- Industry runs fleet-scale data engines on the same idea, unpublished and at far larger scale.
- The scale here is small: one dataset for mining (Nexar, 1,500 clips), one zero-shot transfer set (CCD), one for
  remediation (CODA), and one human reviewer.
- "SOTIF-tagged" means the taxonomy follows ISO 21448's triggering-condition axes; it is not a classification
  under the standard, and only the scene-condition tags are checked against independent labels so far.

**Safe claim:**
> To our knowledge, the first open, single-GPU pipeline that goes from raw dashcam video to SOTIF-tagged failure
> modes with measured detector retraining, evaluated with held-out, confound, blind-human and paired-bootstrap
> controls.

## References

1. Guillen-Perez, *Semantic-Drive: Democratizing Long-Tail Data Curation via Open-Vocabulary Grounding and
   Neuro-Symbolic VLM Consensus*, arXiv 2512.12012 (2025). https://arxiv.org/html/2512.12012v2
2. Bhat et al. (NVIDIA), *VLM-AutoDrive*, arXiv 2603.18178 (2026). https://arxiv.org/html/2603.18178
3. Liang et al., *AIDE: An Automatic Data Engine for Object Detection in Autonomous Driving*, CVPR 2024,
   arXiv 2403.17373. https://arxiv.org/abs/2403.17373
4. *Unsupervised Discovery of Failure Taxonomies from Deployment Logs*, arXiv 2506.06570. https://arxiv.org/pdf/2506.06570
5. Moura et al., *Nexar Dashcam Collision Prediction Dataset and Challenge*, CVPRW 2025, arXiv 2503.03848.
   https://arxiv.org/abs/2503.03848
6. Goldshmidt et al., *BADAS: Context Aware Collision Prediction Using Real-World Dashcam Data*, arXiv 2510.14876.
   https://arxiv.org/html/2510.14876v1 *(abstract)*
7. *DriveSOTIF: Advancing SOTIF Through Multimodal Large Language Models*, arXiv 2505.07084.
   https://arxiv.org/html/2505.07084 *(abstract)*
8. Shi et al., *ScVLM*, WACV 2025 workshops, arXiv 2410.00982. https://arxiv.org/abs/2410.00982 *(abstract)*
9. *Hierarchical Reasoning with Vision-Language Models for Incident Reports from Dashcam Videos*, arXiv 2510.12190.
   https://arxiv.org/abs/2510.12190 *(abstract)*
10. Kataoka et al., *Drive Video Analysis for the Detection of Traffic Near-Miss Incidents*, arXiv 1804.02555.
    https://arxiv.org/pdf/1804.02555 *(abstract)*
11. *Deep Learning Advances in Vision-Based Traffic Accident Anticipation: A Comprehensive Review*, arXiv 2505.07611.
    https://arxiv.org/pdf/2505.07611 *(abstract)*
12. *SAVeD: a first-person social-media video dataset for ADAS near-miss and crash analyses*, arXiv 2512.17724.
    https://arxiv.org/pdf/2512.17724 *(abstract)*
13. Khattak et al., inferring safety-critical events from vehicle kinematics (ORNL, 2022).
    https://www.ornl.gov/publication/inferring-safety-critical-events-vehicle-kinematics-naturalistic-driving-environment *(abstract)*
14. Edge-based near-crash detection on dashcams, arXiv 2008.00549. https://arxiv.org/pdf/2008.00549.pdf *(abstract)*
15. *EQ-TAA: Equivariant Traffic Accident Anticipation*, arXiv 2506.10002. https://arxiv.org/html/2506.10002v1 *(abstract)*
16. *INSIGHT*, arXiv 2502.00262. https://arxiv.org/pdf/2502.00262 *(abstract)*
17. *RAC3*, arXiv 2412.11050. https://arxiv.org/pdf/2412.11050 *(abstract)*
18. Zeng et al., *Are Vision LLMs Road-Ready? (DVBench)*, arXiv 2504.14526. https://arxiv.org/abs/2504.14526 *(abstract)*
19. *RoadSafe365*, arXiv 2602.07212. https://arxiv.org/html/2602.07212 *(abstract)*
20. *AUTOPILOT-VQA*, arXiv 2607.08745. https://arxiv.org/pdf/2607.08745 *(abstract)*
21. *VRU-Accident*, arXiv 2507.09815. https://arxiv.org/html/2507.09815v2 *(abstract)*
22. *When, Where, and What? accident anticipation and localization with LLMs (MM-AU based)*, arXiv 2407.16277.
    https://arxiv.org/html/2407.16277v2 *(abstract)*
23. *2COOOL: Challenge of Out-Of-Label Hazards*, ICCV 2025 workshop, arXiv 2508.21080. https://arxiv.org/pdf/2508.21080 *(abstract)*
24. *Discovery of Perception Performance Limiting Triggering Conditions in Automated Driving*, arXiv 2303.04037.
    https://arxiv.org/pdf/2303.04037 *(abstract)*
25. Perception triggering-condition ontology, arXiv 2210.08724. https://arxiv.org/pdf/2210.08724v1.pdf *(abstract)*
26. *PeSOTIF*, arXiv 2211.03402. https://arxiv.org/pdf/2211.03402.pdf *(abstract)*
27. *STEAM & MoSAFE*, arXiv 2312.09559. https://arxiv.org/pdf/2312.09559 *(abstract)*
28. *SinD 2.0*, arXiv 2607.16943. https://arxiv.org/html/2607.16943 *(abstract)*
29. *A Local Agentic AI Framework to Generate Edge Case Scenarios for Safety Assurance*, arXiv 2610.13479.
    https://arxiv.org/pdf/2610.13479 *(abstract)*
30. Eyuboglu et al., *Domino*, ICLR 2022, arXiv 2203.14960. https://arxiv.org/abs/2203.14960 *(abstract)*
31. *Detecting Systematic Weaknesses in Vision Models along Predefined Human-Understandable Dimensions*,
    arXiv 2502.12360. https://arxiv.org/pdf/2502.12360 *(abstract)*
32. Bogdoll et al., *Description of Corner Cases in Automated Driving*, arXiv 2109.09607. https://arxiv.org/pdf/2109.09607 *(abstract)*
33. Rösch et al., *Space, Time, and Interaction: corner cases in trajectory datasets*, arXiv 2210.08885.
    https://arxiv.org/abs/2210.08885 *(abstract)*
34. *A Machine Learning Perspective on Automated Driving Corner Cases*, arXiv 2510.10653. https://arxiv.org/pdf/2510.10653 *(abstract)*
35. *VLM-C4L*, arXiv 2503.23046. https://arxiv.org/pdf/2503.23046 *(abstract)*
36. Li et al., *CODA: A Real-World Road Corner Case Dataset*, ECCV 2022, arXiv 2203.07724. https://arxiv.org/pdf/2203.07724
37. Jarl et al., *Active Learning of Driving Scenario Trajectories*, arXiv 2108.03217. https://arxiv.org/abs/2108.03217 *(abstract)*
38. *SSE: Multimodal Semantic Data Selection and Enrichment*, arXiv 2409.13860. https://arxiv.org/html/2409.13860v1 *(abstract)*
39. Karpathy-style autoresearch loops, e.g. arXiv 2603.17381. https://arxiv.org/pdf/2603.17381 *(abstract)*
40. labloop. https://pypi.org/project/labloop/
41. Auditable research-loop protocol, arXiv 2606.14945. https://arxiv.org/html/2606.14945 *(abstract)*
42. *The More You Automate, the Less You See*, arXiv 2509.08713. https://arxiv.org/html/2509.08713v2 *(abstract)*
43. *Separating Real Improvements from Lucky Runs in Autonomous ML Research*, NeurIPS 2026.
    https://neurips.cc/virtual/2026/157611 *(abstract)*
44. *Your Research Loop Is Measuring Noise: Accept Rules for Autonomous Experimentation*, NeurIPS 2026.
    https://neurips.cc/virtual/2026/156529 *(abstract)*
45. Davidson et al., *RefAV: Towards Planning-Centric Scenario Mining*, CVPR 2026, arXiv 2505.20981.
    https://arxiv.org/abs/2505.20981 *(abstract)*
46. Deng et al., *Claude Code-Driving Scenario Mining for the Argoverse 2 Challenge*, arXiv 2606.09180.
    https://arxiv.org/abs/2606.09180 *(abstract)*
47. *Automated Evaluation of Large Vision-Language Models on Self-driving Corner Cases (CODA-LM)*, WACV 2025,
    arXiv 2404.10595. https://arxiv.org/abs/2404.10595 *(abstract)*
48. Zhou et al., *A Comparative Evaluation of LVLMs for 2D Object Detection under SOTIF Conditions*, arXiv 2601.22830.
    https://arxiv.org/abs/2601.22830 *(abstract)*
49. Phillips et al., *Real-time Prediction of Automotive Collision Risk from Monocular Video*, arXiv 1902.01293.
    https://arxiv.org/pdf/1902.01293.pdf *(abstract)*
50. Jiao et al., generalised surrogate safety measure (GSSM), arXiv 2505.13556. https://arxiv.org/pdf/2505.13556v1 *(abstract)*
51. Liu, Saunier, Bilodeau, *How good are deep learning methods for automated road safety analysis using video
    data?*, arXiv 2503.09807. https://arxiv.org/pdf/2503.09807 *(abstract)*
52. Zhang, Emura, Watanabe, *Using SlowFast Networks for Near-Miss Incident Analysis in Dashcam Videos*,
    arXiv 2412.03903. https://arxiv.org/pdf/2412.03903 *(abstract)*
53. Sohn et al., *LLM-Informed Geometric Trajectory Embedding for Driving Scenario Retrieval* (2025).
    https://www.scitepress.org/PublishedPapers/2025/132765 *(abstract)*
54. Yao et al., *Unsupervised Traffic Accident Detection in First-Person Videos*, arXiv 1903.00618.
    https://arxiv.org/abs/1903.00618 *(abstract)*
55. *Evaluating Video LLMs' Understanding of Corner Cases in Autonomous Driving*, arXiv 2611.16767.
    https://arxiv.org/pdf/2611.16767 *(abstract)*
56. *Robusto-2: Benchmarking Humans & VLMs for Autonomous Driving*, arXiv 2606.20980. https://arxiv.org/pdf/2606.20980 *(abstract)*
57. *SketchVLM*, arXiv 2604.22875. https://arxiv.org/pdf/2604.22875 *(abstract)*
58. Reis et al., LLM-driven language for sensor data triggers, arXiv 2604.13046. https://arxiv.org/html/2604.13046 *(abstract)*
59. Karim et al., *A Dynamic Spatial-temporal Attention Network for Early Anticipation of Traffic Accidents (DSTA)*,
    IEEE T-ITS 2022, arXiv 2106.10197 (2021). https://arxiv.org/abs/2106.10197 *(abstract)*
60. Breitenstein et al., *Corner Cases for Visual Perception in Automated Driving: Some Guidance on Detection
    Approaches*, arXiv 2102.05897 (2021). https://arxiv.org/pdf/2102.05897 *(abstract)*
61. Fang et al., *Vision-Based Traffic Accident Detection and Anticipation: A Survey*, arXiv 2308.15985 (2023).
    https://arxiv.org/pdf/2308.15985 *(abstract)*
62. Thakur et al., *Graph(Graph): A Nested Graph-Based Framework for Early Accident Anticipation*, WACV 2024.
    https://openaccess.thecvf.com/content/WACV2024/papers/Thakur_GraphGraph_A_Nested_Graph-Based_Framework_for_Early_Accident_Anticipation_WACV_2024_paper.pdf *(abstract)*
63. Ye et al., *VLMine: Long-Tail Data Mining with Vision Language Models*, WACV 2025 workshops, arXiv 2409.15486.
    https://arxiv.org/abs/2409.15486 *(abstract)*
64. *SeeUnsafe: When language and vision meet road safety - MLLMs for video-based traffic accident analysis*,
    Accident Analysis & Prevention 2025, arXiv 2501.10604. https://arxiv.org/abs/2501.10604 *(abstract)*
65. Akter, Shihab, Sharma, *Large Language Models for Crash Detection in Video: A Survey*, arXiv 2507.02074.
    https://arxiv.org/abs/2507.02074 *(abstract)*
66. Chaudhary et al., *Revealing Interpretable Failure Modes of VLMs (REVELIO)*, arXiv 2605.12674 (2026).
    https://arxiv.org/abs/2605.12674 *(abstract)*
