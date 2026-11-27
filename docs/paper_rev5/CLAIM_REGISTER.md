# Claim–evidence register: GLASS paper, revision 4

Written 25 Nov 2026, before any further training run (the gate of review note 1).
One row per significant claim, abstract to conclusions. Each row records the claim, its
evidence, whether it is reproducible, whether the comparison is valid, confounders, the
action and the issue class. Issue classes are defined in `BLOCKERS.md`.

**Status codes.**
* **R**: reproduced or recomputed by a script in the repository.
* **V**: matches stored repository outputs, but the checking script is still outside the
  repository (rev-4 check scripts live in a scratch folder; moving them is task C-07).
* **H**: historical record only (no code or logs in the repository).
* **P**: depends on an experiment that is pending.
* **X**: contradicted by the evidence.

**Actions.** Retain, Qualify (keep with corrected wording or limits), Strengthen (needs new
evidence), Remove.

Sections refer to the v4 PDF.

## Abstract

| ID | Claim | Evidence | Status | Problems / confounders | Action | Class |
|---|---|---|---|---|---|---|
| A1 | Model S: AUC 0.951 on simulated test lenses | `reports/reproduction/model_s.json`; Table 4 | R | Simulations later shown unrealistic (A3) | Retain | OK |
| A2 | Model S: AUC 0.740 on 407 Huang "lenses" against companion-injected negatives | Same | R | The 407 are **grade ≥ 3 candidates** from a CNN search, not confirmed lenses (some are HST-confirmed; Huang+25 SLF I) | Qualify: "lens candidates" | MJ (wording) |
| A3 | Model S matched AUC 0.50; arcs 1.2 mag too blue and 4× too prominent | `evaluation.json` real_lenses; `sim_realism.json` | V | "Too blue" is measured against the Huang test lenses, the same population later used to tune v2 (B2) | Retain, cross-reference B2 | OK |
| A4 | Normalisation fix: simulated AUC 0.945 → 0.989 ± 0.001; matched AUC 0.50 → 0.66 | `reproduce_ablation_g.py`, `ablation_g.json`, `g_real_galaxies.json` | R | 0.989 is from the historical runs (H); the re-run gives 0.988. ± is a two-seed SD, not an interval | Qualify: quote the re-run, label the SD | MC |
| A5 | v2 matched AUC 0.922 (Huang), 0.750 (SLACS), 0.781 (CASTLES) | `evaluation.json` real_lenses | V | Test samples reused across releases; the v2.3 adoption rule used test results (E7); one Huang test lens duplicates a training lens (L1) | Qualify: disclose reuse, recompute without the duplicate | MJ |
| A6 | v2 "recovers 69.5, 10.3 and 50 per cent at a 1 per cent false-positive rate" | `evaluation.json`: tpr@0.01 vs *plain* negatives, ROC-read | **X** as worded | ROC-read, not operational; the code flags it `resolvable: false`. Operational (threshold 0.895, from validation): 66.6% (271/407), 5.9% (4/68), 50% (6/12) at a realised 0.60% (6/998) plain and 0.91% (48/5,286) hard FPR | Replace with the operational numbers and their FPRs | **SB** |
| A7 | "An earlier version ... trained with no real lens at all reaches 0.675, 0.708, 0.831 ... so realistic simulations alone do find real lenses" | `reports/glass/simonly/`, Table 9 | V for the numbers, **X** for the inference | Source colours were tuned to the **Huang evaluation lenses** (B2). The comparison with v2.1 differs in seeds, epochs, members, selection, re-weighting and calibration (B3) | Remove the inference until the controlled experiments (`PROTOCOL_controlled.md`, arms A–A_cal) settle it; describe the model as "simulation-trained, with simulations calibrated against the evaluation sample" | **SB** |
| A8 | "Low SLACS completeness is consistent with a resolution limit below ≈ 1.3″" | Fig. 6 (S), v2 completeness vs θE | V | "Consistent with" is acceptable. SLACS also differs in source brightness and selection, and v2 improved SLACS over S, so the limit is not purely observational (P6) | Qualify: practical limit under these data and methods | MJ (wording) |
| A9 | v2 flags 6% of spiral look-alikes and 3–4% of compact neighbours | `false_positives_by_class` | V | Thresholds read on plain test galaxies (ROC-read); procedural spirals only (real GZ spirals 0/24) | Qualify the threshold type | MC |
| A10 | θE RMS 0.23″ on resolved simulations; not measured on SLACS; q not measurable | `model_s.json`, `parameter_recovery` | R/V | "Not measurable" holds for this model and imaging, not in principle | Qualify | MC |
| A11 | "No new candidate is reported" | Grading round 1 | R | Will change only if search round 2 yields one | Retain | OK |
| A12 | "A real-lens AUC is only as meaningful as its negatives ... quote against ordinary galaxies with a deflector-only baseline" | Table 7, deflector-only AUC 0.900 / 0.834 | V | This is the central contribution. Matching diagnostics are not yet shown (M1–M4) | Retain and strengthen with diagnostics | MJ |

## 1. Introduction

| ID | Claim | Evidence | Status | Problems | Action | Class |
|---|---|---|---|---|---|---|
| I1 | Euclid Q1: 497 galaxy–galaxy lenses, 250 grade A | Walmsley+26 | Lit | The paper calls the graded set candidates | Match their wording | MC |
| I2 | "Rubin LSST began survey operations in 2026" (UW News) | Press release | Lit, unverified | Check the date and source; prefer an observatory or journal source | Verify | MC |
| I3 | Table 1: Jacobs+19 "399 new probable or definite lenses" | Abstract | X (wording) | The abstract does not call all 399 new | Drop "new" | MC |
| I4 | Early pipeline: AUC 0.958 on sims, 0.325 on real | Project history | H | No log in the repository | Label as unlogged history, or remove the numbers | MC |
| I5 | RQ: "...as measured on independently confirmed lenses never used in training" | — | **X** | Huang test lenses are candidates; one duplicates a training lens (L1); test reused across releases | Reframe the RQs (`AGENT_REPLY.md` §RQ) | **SB** |
| I6 | Novelty implied for probes, matched negatives, deflector baseline | — | Lit | Jacobs+22 (sensitivity probe, same journal), HOLISMOKES XI (real-negative evaluation), Herle+24 (selection functions), González+25, LUMA (2026) are not cited | Cite and position | MJ |
| I7 | Name "GLASS" and class name "LensCNN" | — | Lit | GLASS = Treu+15 (lensing survey) and Coles+14 (lens modelling); LensCNN = Davies+19 (ASCL) | Author decision: rename or disambiguate | MJ (author) |

## 2. Background

| ID | Claim | Evidence | Status | Problems | Action | Class |
|---|---|---|---|---|---|---|
| P1 | "Multiple imaging requires κ > 1 somewhere" / "strong lensing requires κ > 1" | — | **X** | κ > 1 somewhere is a **sufficient** condition for an isolated, non-singular lens; with shear, multiple images can form where κ < 1 (Subramanian & Cowling 1986) | Correct | MJ |
| P2 | SIE equations (3)–(4) | `src/dataset/lens_simulation.py`, 28 unit tests | R | Matches Kormann+94 with the stated normalisation | Retain | OK |
| P3 | "Once flattened the critical curve is an ellipse" with semi-axes θE and θE/q | Algebra: SIE has γ = κ, so det A = 1 − 2κ and the curve is κ = 1/2 | R (no shear) | Exact only **without external shear**; the simulator adds shear | Qualify | MJ |
| P4 | Area-equivalent radius θE/√q; mass is low by a factor q if the semi-minor axis is used | Algebra | R | — | Retain | OK |
| P5 | Shrinkage model: "λ = fraction of the axis-ratio information that is missing" | Eq. 7 fit, λ = 0.52 ± 0.06 | R (fit) | λ is a phenomenological shrinkage coefficient; reading it as an information fraction is unsupported | Rename, drop the information reading | MJ |
| P6 | "Below ≈ 1.3″ ... no method can recover what the atmosphere has mixed; a property of the data, not of any method" | Fig. 6 trend | **X** | Overclaim: PSF-aware modelling, deflector subtraction, deeper data and spectroscopy (SLACS itself) recover such systems; v2 improved SLACS over S (0.442 → 0.750 matched) | Rewrite as a practical, method-dependent limit; injection test with varied PSF (EXP-R) | MJ |
| P7 | Purity equation and examples (0.08, 0.009) | Arithmetic | R | Assumes the FPR transfers to the sky; balanced-sample calibration is not prevalence calibration | Retain, add the caveat | MC |
| P8 | Mass RMS ratio √(4 + 3σ²) = 2.02 predicted, 2.52 observed; slope 2.47 | Algebra; `model_s.json` | R | — | Retain | OK |
| P9 | Cosmology: flat ΛCDM, H0 = 70, Ωm = 0.3 | `src/analysis/cosmology.py` | R | — | Retain | OK |

## 3. Data

| ID | Claim | Evidence | Status | Problems | Action | Class |
|---|---|---|---|---|---|---|
| D1 | Table 2: "Real-lens sets are never used for training, model selection or threshold choice" | — | **X** for v2 | v2 trains on the same catalogues (Huang 2021 grade < 3); v2.3 adoption used test results; one exact duplicate (L1) | Qualify per model | MJ |
| D2 | Target selection 0.15 < z < 0.35, r < 18.5; 1,501 parents; 70% at RA 0–30° | Manifest | V | — | Retain | OK |
| D3 | Huang+21 "grade ≥ 3 (415)" sample; 407 pass gates | `data/cutouts/huang/index.csv` | V | Define the grade scale; these are candidates | Qualify | MC |
| D4 | Simulation parameters (Table 3) for model S | `lens_simulation.py` | R | — | Retain | OK |
| D5 | Matched companion negatives: "the only remaining difference is morphology" | Design | Qualify | Colour and brightness are matched in distribution, not per pair; position and multiplicity differ | Soften "only" | MC |
| D6 | Stretch: legacy floor 0.5 exceeds nanomaggie sky noise in every stamp | Code + numbers | R | — | Retain | OK |
| D7 | Grouped SHA-256 splits; no parent in two splits | Assertion in code | R | Simulations sharing a parent are correlated, and the bootstraps resample stamps, not parents (S3) | Retain; cluster bootstrap | MJ (stats) |

## 4. Network and training (model S)

| ID | Claim | Evidence | Status | Problems | Action | Class |
|---|---|---|---|---|---|---|
| N1 | 493,667 parameters; architecture table | Instantiated model | R | Class name clash (I7) | Retain | OK |
| N2 | ECE 0.12 on the simulated split; scores 0.3–0.4 are lenses 57% of the time | `model_s.json` | V | Balanced-sample calibration | Retain with caveat | MC |
| N3 | "Scatter of the predicted mean across views = epistemic part" | Eq. 13 | **X** (overreach) | View variance is a TTA sensitivity term, not complete epistemic uncertainty; seed disagreement is separate | Rename, qualify | MJ |
| N4 | Thresholds 0.517 / 0.739 / 0.792 from 241 validation negatives | `model_s.json` | R | — | Retain | OK |

## 5. Evaluation protocol

| ID | Claim | Evidence | Status | Problems | Action | Class |
|---|---|---|---|---|---|---|
| E1 | "No set used to judge a model is ever used to train it, select its checkpoint or set its threshold" | — | **X** for releases | v2.3 vs v2.2 adoption was decided on test results; "60 epochs motivated 90" | State reuse here, not only in §8; add an independent evaluation set (`PROTOCOL_independent.md`, pending) | **SB** (disclosure) |
| E2 | ROC-read vs validation-fixed completeness defined | §5 | R | Used inconsistently later (A6, G3, V6) | Enforce everywhere | MJ |
| E3 | Uncertainties: Wilson, stratified bootstrap (68%), two-seed SD | §5 | R | Confidence levels mixed (68% here, 95% in §8); no cluster resampling; matching weights held fixed in the bootstrap | Standardise on 95% for headline comparisons; cluster bootstrap; weight re-estimation | MJ |
| E4 | "Treat a difference as real only if it exceeds both the seed spread and the bootstrap interval" | §5 | R | Fine as a conservative rule; not an equivalence test | Retain | OK |

## 6. Results (model S and G)

| ID | Claim | Evidence | Status | Problems | Action | Class |
|---|---|---|---|---|---|---|
| G1 | Table 4 headline metrics | `model_s.json`, `ablation_g.json` | R | — | Retain | OK |
| G2 | S's real-lens AUC comes from a rise near FPR 0.35; TPR@1% and TPR@10% at chance | Fig. 5 | R | — | Retain | OK |
| G3 | G "finds 14 per cent of them at the plain-galaxy 1 per cent threshold" | `g_real_galaxies.json` | R | ROC-read on test plain galaxies | Label as ROC-read | MJ (wording) |
| G4 | Ablation: only the floor fix matters; C1 a small gain | Table 5 | H (A–C2), R (baseline, G) | A–C2 cannot be re-run; TPR definition unknown | Retain as labelled historical records (authors' decision) | OK (disclosed) |
| G5 | G re-run SLACS AUC 0.642 for both seeds | `ablation_g.json`: 0.64192 and 0.64218; checkpoint hashes differ (57392b8b…, a6f7dde2…) | R | Coincidence at three decimals; scored separately | Retain; give four decimals in the appendix | MC |
| G6 | Regression: RMS 0.226″, calibrated σ, retention test passed | `model_s.json` | R | Compare with a constant predictor (given: 62% better) | Retain | OK |
| G7 | Ellipticity bias, λ = 0.52 ± 0.06; "network recovers about half of the axis-ratio information" | Fit | R (fit) | See P5; "GLASS v2 r = 0.34 confirms" → "is consistent with" | Qualify | MJ |
| G8 | SLACS physics: median ratio 1.102; J0037 mass 2.94e11 vs Auger 2.95e11 | `verify_literature.py` | R | — | Retain | OK |
| G9 | Network θE on SLACS: r = 0.19, RMSE 0.33″, clusters at the prior | `literature_verification.json` | R | Compare with a constant (prior) predictor explicitly | Strengthen (one number) | RI |
| G10 | Catalogue run and 227-galaxy blind search with model S | `model_s.json` | R | — | Retain | OK |

## 7. What the network learned

| ID | Claim | Evidence | Status | Problems | Action | Class |
|---|---|---|---|---|---|---|
| W1 | Matched pairs: lens beats its twin in 94.2% (S, its own sims) | `model_s.json` | R | Both pair members carry unrealistic colours (stated) | Retain | OK |
| W2 | Invariance probes trace flux and colour sensitivity to the floor | Fig. 12, v2 invariance | R | Same method as Jacobs+22 (not cited); probes not repeated on G | Cite; optionally run the probes on G (cheap) | MJ (citation) |
| W3 | Grad-CAM: evidence lies where lensed light is | `gradcam_model_s.py` | R | Correctly hedged in v4; occlusion would be stronger | Retain; optional occlusion test (EXP-M) | RI |
| W4 | S flags 20% of rings, 8% of GZ spirals | `evaluation.json` v1 FP | V | Threshold type (ROC-read on plain) | Label | MC |
| W5 | "The limit is set by the data, not by training" (§7.5) | Fig. 6 | **X** | v2 (different training) recovers more small-θE lenses than S | Rewrite (see P6) | MJ |

## 8. GLASS v2

| ID | Claim | Evidence | Status | Problems | Action | Class |
|---|---|---|---|---|---|---|
| V1 | Huang lenses' excess colours +1.11 / +0.86 / S/N 51; sims "draw colours to match" | `sim_realism.json` | R | **Calibration population = evaluation population.** Disjoint training lenses measure g−r 0.82 [0.77, 0.85] (`reports/paper_rev5/calibration_population.json`) | Disclose; A_cal experiment | **SB** (sim-only claim) |
| V2 | 1,659 real training candidates; anything within 5″ of an evaluation lens removed | `lenses_train/index.csv` | R | **One exact duplicate at 5.5″** (J19_DESJ0138−2844 = H21_024.5974−28.7358, same group-scale arc, different centring) | Raise the radius to 20″ for this audit; recompute without it; disclose | MJ |
| V3 | Training lenses and test lenses come from different grades of the same CNN catalogues | — | R | Population-selection bias (disjoint objects, same selection) — stated in §8.5 but must be explicit in §3 and §5 | Qualify | MJ |
| V4 | Release history and adoption rule; v2.3 better on Huang and SLACS, worse on quasars | `paired_vs_v2.2.json` | V | Adoption decided on test data | Disclose as reuse (E1) | MJ |
| V5 | Table 7: matched AUCs; deflector-only 0.834 (plain) / 0.900 (v1 negatives) | `evaluation.json` | V | Matching descriptors may include arc light (7×7 px core = ±0.79″); weights not re-estimated in the bootstrap; no balance table; ESS 296 / 188 / 477 | Diagnostics M1–M4 | MJ |
| V6 | "Compl. @1%": 69.5 / 50.0 / 10.3 | As A6 | X (label) | ROC-read on plain test | Label, or use Table 8 | MJ |
| V7 | Table 8 operational thresholds, test FPR 0.6% plain / 0.9% hard, recall 66.6 / 50 / 5.9 | `v2_operating_points` | V | Correct; intervals given are 68% Wilson — state the level | Retain, promote to the headline | OK |
| V8 | "0.1% band ... should not be relied on" | Table 8 | V | Correctly hedged | Retain | OK |
| V9 | ECE 0.022 after Platt scaling | `calibration` | V | Class-balanced sample, not sky prevalence | Qualify | MC |
| V10 | FP classes: spiral 6.2%, point source 3.5%, companion 2.9%, grade X 2/42 | `false_positives_by_class` | V | Thresholds at the plain 1% ROC-read point | Label | MC |
| V11 | Matched pairs: 92.8% vs parent, 78.3% vs companion twin | `matched_pairs` | V | Pairs share a parent; the interval should be cluster-aware. Morphology vs generic excess light is not isolated (EXP-M) | Strengthen | MJ |
| V12 | Invariance: v2 score change < 1e-5 under flux and colour scaling | `invariance` | V | Expected by construction (floor-free stretch). It also means v2 **discards absolute colour**, which may carry information (review §14) | Qualify | RI |
| V13 | θE RMS 0.373″; q not measured (r = 0.34); SLACS θE not measured | `parameter_recovery` | V | — | Retain | OK |
| V14 | Sim-only v2: 0.675 / 0.831 / 0.708; "within the interval" of the real-trained model on quasars and SLACS | Table 9 | V numbers; **X** inference | Overlapping intervals are not equivalence; confounded comparison; calibration exposure (V1) | Replace with the controlled results | **SB** |
| V15 | Real-validation matched AUC peaked at epoch 19 (0.824, 0.830) then fell | `history_glass_sim_s*.json` | V | Two seeds only; real-validation lenses are training-catalogue lenses; cannot choose epoch 19 retrospectively | Replicate prospectively (arms A, A20) | MJ |
| V16 | Blind search of 227 galaxies: 11 above candidate, 0 above high; grading pilot results | `search`, `reports/grading` | R | — | Retain | OK |

## 9. Scaling

| ID | Claim | Evidence | Status | Problems | Action | Class |
|---|---|---|---|---|---|---|
| T1 | Timings (Table 11), RTX 4050 ranges | `gpu_timings.json`; screenshots | R / H | — | Retain | OK |
| T2 | "Inference is not the constraint; download is" | Download log | R | Download measured at 0.15–0.8 stamps/s | Update with search numbers | MC |

## 10–11. Discussion and conclusions

| ID | Claim | Evidence | Status | Problems | Action | Class |
|---|---|---|---|---|---|---|
| C1 | Conclusion 3: v2 "recovers 69.5 per cent of them at a 1 per cent false-positive rate" | A6 | X | Operational number | Replace | **SB** |
| C2 | Conclusion 4: "Simulations alone can find real lenses once they and their negatives are realistic" | V14, V1 | X as worded | Calibration exposure and confounding | Rewrite after experiments | **SB** |
| C3 | Conclusion 5: "resolution sets the floor ... no change to the model closed this gap" | P6 | Qualify | v2 narrows the gap; "floor" is too strong | Rewrite | MJ |
| C4 | Conclusion 6: remaining FPs are spirals and compact neighbours | V10 | V | — | Retain with threshold label | MC |
| C5 | Conclusion 7: θE measured on resolved sims only; q not measured; λ = 0.52 | G7, P5 | R | λ wording | Qualify | MJ |
| C6 | Title: "Automated Identification of Strong Gravitational Lens Candidates..." | — | — | No candidate yet; the contribution is methodological | Author decision after search round 2 | **SB** (author) |
| C7 | Acknowledgements (survey texts), data availability, licence, AI-use statement | back.tex | Missing | Required for submission | Authors paste; Claude drafts the AI-use statement for authors to edit | **SB** (author) |
