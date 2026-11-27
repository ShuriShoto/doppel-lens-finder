# Pre-registered protocol: controlled simulation-only vs real-trained experiments

Written and frozen on 25 Nov 2026, **before any run below was started**. Any later change is
recorded at the end with its date and reason; results obtained before a change are not
re-analysed under the changed rule.

## Question

How much of GLASS v2's real-lens performance comes from (R) real positive lenses in the
training set, (W) deflector re-weighting, and (D) the training budget and checkpoint rule,
with everything else held fixed? The historical comparison (paper rev 4, Table 9: sim-only
v2, 2 seeds, 35 epochs, sim-selected, vs v2.1, 3 seeds, 40 epochs, real-assisted
selection, re-weighted, with real lenses) changed all of these at once.

## Fixed in every run

* Code: `src/glass/train.py` as of 25 Nov 2026 (switches `--no-real-lenses`/`--real-lenses`,
  `--no-match`/`--match`, `--select`, `--device`, `--save-every-epoch`; defaults unchanged).
* Data: the frozen stamp bank `data/glass/bank` (hashes in `FROZEN_MANIFEST.csv`); the
  same train/validation/test split as every v2 release.
* Architecture: default GLASSNet (1,204,313 parameters).
* Recipe of release v2.1 (the comparator of the historical experiment): AdamW, lr 1e-3,
  weight decay 5e-4, 2-epoch warm-up, cosine schedule over the budget, epoch size 8,192,
  batch 64, EMA 0.998, no kind weights. Early stopping disabled (`--patience 999`), so
  every run trains its full budget and every epoch's averaged weights are saved.
* Device: one RTX 4060 Laptop GPU for every run (CUDA; not bit-identical to the CPU
  releases, which is why the real-trained arm is re-run here rather than borrowed).
* Seeds: 1234, 7, 42 in every arm.

## Arms (2 x 2, plus a budget arm)

| Arm | Real lenses in training | Deflector re-weighting | Budget |
|---|---|---|---|
| A   | no  | no  | 40 |
| AW  | no  | yes (weights fitted to real training lenses' deflector photometry; no lens images) | 40 |
| B   | yes | yes | 40 |
| BnoW| yes | no  | 40 |
| A20 | no  | no  | 20 (cosine over 20 epochs) |

## Checkpoint rules (applied afterwards from the saved per-epoch weights)

* **LAST**: the final epoch of the budget. Uses no validation information.
* **SIM**: the epoch maximising `selection_sim` (mean of simulated-validation AUC against
  all validation negatives and simulated TPR at 1% FPR). Uses no real lens.
* **REAL** (labelled "real-validation-assisted" wherever reported): the epoch maximising
  `selection_real` (validation real-lens matched AUC and completeness terms). Uses real
  validation lenses, which are training-catalogue lenses disjoint from every evaluation set.
* **FIXED20**: arm A20, final epoch. This rule was motivated by the historical runs'
  real-validation peak at epoch 19; it is tested here prospectively on new runs. The epoch-20
  snapshot of the 40-epoch runs is reported as a secondary check, never as the rule.

## Evaluation

Each arm is evaluated as the 3-seed ensemble (mean logit, D4 averaging) and per seed.
Stamps: the v2 test split (plain galaxies, look-alikes, simulated lenses) and the three
historical real samples (Huang et al. 2021 grade >= 3, 407; SLACS grade A, 68; CASTLES, 12).
These samples have been used across releases; they are benchmarks, not untouched test sets.
The independent sample of `PROTOCOL_independent.md` is scored once, after the analysis code
is frozen.

**Primary endpoint**: matched AUC (deflector-matched plain test galaxies, weights from
`src.glass.evaluate.matching_weights`) on the Huang sample, 3-seed ensemble, LAST rule.

**Primary contrasts** (paired bootstrap over lenses and negatives, 2,000 replicates, 95%
intervals on the difference; the same matching weights for every arm):
1. R effect: B - AW (both re-weighted) and BnoW - A (neither re-weighted).
2. W effect: AW - A (no real lenses) and B - BnoW (real lenses).
3. Rule effect within A: SIM - LAST, REAL - LAST, FIXED20 - LAST.
4. Historical check: A (SIM rule) against the rev-4 sim-only v2 (0.675).

**Secondary**: matched AUC on SLACS and CASTLES; ROC-read completeness at the plain 1%
FPR; completeness at the validation-fixed threshold (set on all validation negatives at
1% FPR, i.e. with no real lens); flagged fractions of point sources, companions and
spirals; and the same contrasts on the independent sample.

**Equivalence**: two arms are called equivalent on a metric only if the whole 95% interval
of their difference lies within +-0.02 in AUC (+-3 points in completeness). Otherwise a
non-significant difference is reported as "not resolved", never as "equal".

## Predictions (written before the runs)

* P-R: B > AW on Huang matched AUC by more than 0.1 (the historical gap was 0.22).
* P-W: |AW - A| and |B - BnoW| are smaller than the R effect.
* P-D: within A, REAL >= SIM >= LAST is plausible if simulated-domain optimisation erodes
  real-domain ranking; if LAST >= SIM >= REAL instead, the historical early peak was noise.
* P-Q: on CASTLES and SLACS the R effect is not resolved (12 and 68 lenses).

## Changes after freezing

**25 Nov 2026, ~12:25 IST, while run ctl_A_s1234 was at epoch < 20 and before any test
evaluation of any arm: one arm added.** Reason: the audit found that the v2 source colour
prior (g-r mean 0.75) was tuned against the excess light of the 407 Huang evaluation lenses
(g-r 1.11), while the disjoint training lenses measure 0.82 [0.77, 0.85]
(`reports/paper_rev5/calibration_population.json`). Re-tuning by the same procedure to the
training lenses gives a prior mean of 0.196 (`colour_prior_tuning.json`).

| Arm | Bank | Real lenses | Re-weighting | Budget |
|---|---|---|---|---|
| A_cal | `data/glass/bank_cal_train`: same seed, parents, splits, geometry and negatives as the frozen bank; only the shared source colour prior (arcs, companions, spirals, tidal features) set to g-r mean 0.196 | no | no | 40 |

Seeds 1234, 7, 42; rules and endpoints as above. Contrast: A_cal - A (the effect of
calibrating the simulator on the evaluation sample rather than on independent lenses).
Prediction: A_cal <= A on the Huang sample, because A's simulations were matched to that
sample's colours; on SLACS and CASTLES no prediction. Only real-lens metrics (and the
identical plain/look-alike negatives' real stamps) are compared, since the two banks'
simulated test lenses differ by construction.

**25 Nov 2026, 14:43 IST: status changed to development (authors' decision).** The authors
decided that the paper reports only GLASS v2.3 (with the historical models S and G) and that
development continues in isolation. This experiment is therefore development and does not
enter the paper. Until the paper is frozen, no arm is scored on any paper evaluation set
(v2 test split, Huang 407, SLACS 68, CASTLES 12, the search set, grading round 2, an
independent set). Analysis uses the validation logs only. The arms, rules, endpoints and
predictions above are unchanged. They will be applied to the test data after submission and
reported as development results.

**25 Nov 2026, 14:46 IST: the 14:43 amendment is withdrawn.** It was written before the
reviewer's round-2 notes reached this machine, on a misreading of the authors' decision. The
decision as written (`REVIEW_NOTES_ROUND2.md` §A.2, confirmed by Manan) keeps **these
controlled arms, including A_cal, in the paper**, alongside v2.3, S and G. Only *other*
models are development (outputs in `models/glass/dev/`, `reports/glass/dev/`). The arms are
therefore evaluated on the paper's evaluation sets exactly as pre-registered above (plan
Day 2). No arm had been scored on any evaluation set at either time.

**25 Nov 2026, 21:05 IST: factual correction to the 12:25 amendment (no change of design).**
The bank check (`reports/paper_rev5/cal_bank_check.json`, banks aligned by parent, kind and
order) shows which stamps the shared colour prior moves: simulated galaxy arcs, companions,
spirals and **rings**. Tidal features are unchanged; the 12:25 text wrongly listed them.

Unchanged and pixel-identical: plain galaxies, simulated quasars, edge-on, merger, artefact,
point-source and tidal stamps, and the real training lenses. Every geometric and structural
column is identical.

The builder writes rows in completion order, so the same seed visits a different sequence of
stamps in the two banks. This is equivalent to a change of data order and is noted as a
minor confound of A_cal − A.

On 400 test-split simulations, A_cal's arcs measure excess g−r 0.77 against the frozen bank's
1.00. The targets are 0.82 (training lenses) and 1.11 (evaluation lenses).
