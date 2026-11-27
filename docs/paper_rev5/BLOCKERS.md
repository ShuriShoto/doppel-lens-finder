# Submission-blocker register (prioritised)

25 Nov 2026. Claim IDs refer to `CLAIM_REGISTER.md`.

**Classes**
* **SB**: submission-blocking.
* **MJ**: major scientific concern.
* **RI**: recommended improvement.
* **MC**: minor correction.
* **FR**: future research (not for this paper).

**Owners**
* Agent: Claude can do it.
* Authors: needs a decision or action by Vihaan and Manan.
* Graders: needs human grading.

## Submission-blocking

| # | Issue | Claims | Remedy | Owner | Status |
|---|---|---|---|---|---|
| SB-1 | The simulation-only result is not independent of the evaluation lenses: v2 source colours were tuned to the 407 Huang evaluation lenses (g−r 1.11), while the disjoint training lenses measure 0.82 [0.77, 0.85] | A7, V1, V14, C2 | Disclose the exposure in the four-condition wording, with the measurement (training lenses 0.82, evaluation lenses 1.11, simulations 1.10). Arm **A_cal** (prior g−r mean 0.196, an empirical match, not a physical prior; spiral and tidal negatives move with it) against arm A, evaluated in the paper (D-17) | Agent | **Done**: experiment (D-28); text in the rev-5 source (D-29) |
| SB-2 | The simulation-only vs real-trained comparison is confounded (seeds, epochs, ensemble size, checkpoint rule, re-weighting, calibration) and claims equivalence from overlapping intervals | A7, V14, C2 | Controlled 2×2 (real lenses × re-weighting), 3 seeds, a 20-epoch budget arm, four pre-registered rules, a ±0.02 equivalence margin, all evaluated in the paper (D-17). The text calls the rev-4 comparison confounded | Agent | **Done**: experiment (D-28); §8.5 rewritten with two tables and the trajectory figure (D-29) |
| SB-3 | The abstract and conclusion 3 quote ROC-read completeness as "at a 1 per cent false-positive rate"; the pipeline flags that point as unresolvable | A6, V6, C1, G3 | Headline the validation-fixed numbers: 66.6% (271/407), 5.9% (4/68), 50% (6/12) at a realised 0.60% plain / 0.91% hard FPR; label every ROC-read number | Agent | **Done (D-29)** |
| SB-4 | The research question and protocol claim evaluation on "independently confirmed lenses never used in training". The Huang sample consists of candidates; test samples were reused for release choice; one test lens is a training lens | I5, E1, D1, V2, V4 | Reframe the RQs; disclose reuse in §5; drop the duplicate and recompute; build a frozen independent evaluation set if one is feasible (`PROTOCOL_independent.md`) | Agent | **Done (D-29)**: RQ-A/B/C; five departures stated in §5; duplicate recomputed (D-22); BELLS 24 independent set (D-19) |
| SB-5 | Required paper furniture is missing: two survey acknowledgements, licence, AI-use statement, final data-availability text | C7 | Authors paste the survey texts from the official pages. Claude drafts an AI-use statement for the authors to correct. Licence is the authors' decision | Authors (+Agent draft) | Drafts and placeholders in the paper (D-31); **authors** |
| SB-6 | The title promises candidates | C6 | Decide after grading round 2; alternatives in `AGENT_REPLY.md` | Authors | Provisional title in the Day-4 draft; **authors decide** |

## Major scientific concerns

| # | Issue | Claims | Remedy | Owner | Status |
|---|---|---|---|---|---|
| MJ-1 | Deflector matching is undiagnosed: the core-box descriptors (±0.79″) may contain arc light; weights are fixed in the bootstrap; no balance table; sensitivity unknown | A12, V5 | Balance (SMD) before and after weighting; arc contamination of the descriptors from simulated lens–parent pairs; re-fit the weights inside each bootstrap; trimming and drop-one-descriptor sensitivity; nearest-neighbour matching as an alternative | Agent (CPU) | **Done** (D-22); wording and Appendix C in the text (D-29) |
| MJ-2 | Physics overstatements: κ > 1 "required"; critical curve "an ellipse" under shear; "no method can recover" below 1.3″; "set by the data, not by training" | P1, P3, P6, W5, C3 | Correct the text; PSF-varied injection–recovery test (EXP-R) to separate observational and model limits | Agent | **Text done (D-29)**; PSF injection only if time (D-26) |
| MJ-3 | λ is interpreted as a fraction of information; TTA variance is called epistemic uncertainty | P5, G7, N3, C5 | Rename and qualify | Agent | **Done (D-29)** |
| MJ-4 | Statistical reporting: 68% and 95% mixed; two-seed SDs read as intervals; no cluster bootstrap where simulations share a parent | E3, D7, V11 | 95% for headline comparisons; cluster (parent) bootstrap for simulated metrics; equivalence only with a margin | Agent | **Done in text (D-29)**: levels stated, headline at 95%, stamp-bootstrap caveat; no cluster bootstrap run |
| MJ-5 | Morphology vs generic excess light is not isolated | V11, W3 | Counterfactual set on the same parents: arc vs flux- and colour-matched blob at the same radius; tangential vs radial orientation; with and without counter-image; source moved off-caustic; scored by S, G and v2.3 (EXP-M, inference only) | Agent | Planned |
| MJ-6 | Missing related work and name clashes (Jacobs+22, HOLISMOKES XI, Herle+24, González+25, LUMA 2026, Geirhos+20, Petrillo+17 precedence; GLASS ×2, LensCNN) | I6, I7, W2 | Cite and position. Renaming is an author decision | Agent / Authors | **Citations done (D-29)**; name Doppel (D-25), applied Day 4 |
| MJ-7 | The real-trained "benefit" may partly be learning the selection of the CNN searches that produced both training and test candidates | V3 | Say so in §3/§5. The independent set (spectroscopic and HST-selected lenses) tests it | Agent | **Done**: measured (D-28), stated in §3, §5, §8.5 (D-29) |
| MJ-8 | The early peak in real-validation AUC (epoch 19) rests on two seeds and is retrospective | V15 | Prospective replication: arm A (3 seeds, every epoch logged), arm A20 (fixed 20-epoch budget, chosen in advance) | Agent | **Done**: replicates on validation, no rule recovers it (D-28, D-29) |
| MJ-9 | v2.3 adoption used test results | V4, E1 | Disclose in §5; the independent set is the only clean test | Agent | **Done (D-29)** |

## Recommended improvements

| # | Issue | Remedy | Status |
|---|---|---|---|
| RI-1 | Independent evaluation set (BELLS GALLERY, S4TM, SL2S, extra lensed quasars, DESI SLF I/V HST-confirmed after de-duplication against training) | `PROTOCOL_independent.md`, frozen before scoring; ~0.05 GB of cutouts | **Done**: BELLS 24 (D-19), in the text (D-29) |
| RI-2 | Search of 12,634 unused galaxies: the first real-sky measurement of v2.3's flag rate on ordinary galaxies; known-lens recovery check; grading round 2 | `PROTOCOL_search.md` (frozen before scoring) | Download 66%; grading by humans |
| RI-3 | Precision/recall and purity under stated prevalence; recall at review budgets; false positives per searched population | Analysis of existing scores | Planned |
| RI-4 | θE on real resolved lenses (DESI SLF V GIGA-Lens radii) | Only if de-duplicated objects exist | Optional |
| RI-5 | The floor-free stretch discards absolute colour (v2 invariance); report what this costs | Discuss; no new representation unless cheap and decisive | Discussion only |
| RI-6 | Spectroscopic check as supporting evidence; report false-alarm rates by spectrograph (BOSS 3.7%, 9/243; SDSS 0.8%, 2/257) | Text | Ready |

## Minor corrections

Euclid Q1 wording (I1); LSST date source (I2); "399 new" (I3); unlogged early numbers (I4); "only
remaining difference" (D5); threshold labels for FP classes (A9, V10, W4); balanced-sample ECE
(N2, V9); four decimals for the G re-run SLACS AUCs (G5); quote the G re-run rather than the
original runs (A4); state the Wilson level in Table 8 (V7).

## Future research (not this paper)

Zoobot or other pretrained backbones; vision transformers; deflector-subtracted input
channel; real-galaxy (HST) sources; quasar-specialist member; conformal FDR control for
surveys (needs >10^5 calibration negatives); cross-survey deployment; a spectroscopic
neural network.

## Added 25 Nov, 14:45

| # | Issue | Remedy | Status |
|---|---|---|---|
| MJ-10 | Real-sky flag rate is heterogeneous: one region 3.1% against 0.32% elsewhere (D-16); cause unidentified | Report with the tests performed; warn that the test FPR is a sky average | **Done (D-31)**: diagnosed from catalogue values (imaging explains part), reported in §6.4 |
