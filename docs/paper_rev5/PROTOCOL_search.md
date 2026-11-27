# Pre-registered protocol: blind search of unused SDSS parent galaxies

Frozen 25 Nov 2026, while the cutouts were still downloading and **before any of them was
scored**. Changes after this date are listed at the end with reasons.

## Targets

* Source: `data/catalogs/glass/parents.csv` (18,294 SDSS DR16 spectroscopic galaxies queried in
  right-ascension slices for GLASS v2; two regimes, `lowz` and `highz`).
* Excluded: every galaxy within 3 arcsec of a GLASS v2 training/validation/test parent
  (`data/glass/cutouts/parents/index.csv`, 5,558 matches) or of a v1 parent or v1 held-out
  search galaxy (102 matches). Remaining: **12,634** targets, `reports/search/targets.csv`.
* Known lenses are **not** removed; they are flagged (5 within 10 arcsec of a training-
  catalogue lens) so that recovering them is a check and none is reported as new.

## Images and quality control

* Legacy Surveys DR9 FITS cutouts, g, r, z, 96 x 96 pixels, via the public cutout service
  (6 parallel requests, retries with back-off; `src/glass/download.py`).
* Quality gates as for the v2 parents: central source detected at >= 8 sigma within 2 arcsec,
  <= 20% exactly-zero pixels, finite values. Rejections are recorded by reason.
* The v2 artefact flag (`src/glass/quality.py`) is recorded; flagged stamps are scored and
  listed but excluded from the grading budget.

## Model and thresholds (frozen)

* GLASS v2.3: `models/glass/ensemble.json` (members `glass_s{1234,7,42}_e90ps3.pt`), D4
  averaging, Platt calibration and thresholds exactly as stored (candidate 0.681,
  high 0.895, very high 0.965). SHA-256 of every file in `FROZEN_MANIFEST.csv`.
* No threshold, prior or ranking rule is changed after the scores are seen.

## Outputs to record

Targets requested; downloaded; passing each gate; scored; number in each band; artefact
flags; the full score distribution; the expected number of plain-galaxy false positives at
or above each score (`fpr_plain x N_scored`) and the conformal p-value against the 1,057
validation plain galaxies.

## Review budget and grading

* Budget: the **40** highest-ranked scored galaxies that are neither within 5 arcsec of a
  published lens or candidate (`data/catalogs/glass/known_lenses.csv`, 20 catalogues) nor
  artefact-flagged. Known lenses in the ranking are reported separately as recoveries.
* Hidden checks: 10 Huang et al. (2021) test lenses spread across v2.3's score range and
  10 plain test galaxies, none shown in round 1. Shuffled with seed 20261125, ids R01-R60,
  identical presentation (28-sigma and 8-sigma stretches), no scores or labels shown.
* Graders: both authors independently, without discussion until both have finished; an
  external grader if one can be recruited (same file, same instructions).
* Candidate rule (unchanged from round 1): a galaxy is reported as a candidate only if
  **both** authors grade it A or B. Single-grader A/B objects are listed as "possible".
* Statistics: performance on the hidden checks (AUC of grades, A/B rates), quadratic-weighted
  Cohen's kappa, and agreement on search objects.

## Supporting evidence (only for candidates)

Cross-match with the catalogues not on VizieR (Storfer et al. 2024, Inchausti et al. 2025,
the DESI single-fibre search, SLED) by hand; archival SDSS spectrum checked with
`src/glass/spectro.py` (validated on SLACS: 109/131 recovered at the published z_BG; 2.2%
of 500 control galaxies flagged); HST/Euclid imaging if any exists. A second redshift is
supporting evidence, not confirmation. Nothing is called confirmed without independent
high-resolution imaging or a published confirmation.

## Changes after freezing

**26 Nov 2026, 06:20 IST: cross-match catalogues extended after grading (D-21, D-30).** No
threshold, selection or grading rule changes. Storfer+24, Inchausti+25, Hsu+25 and SLF I were
added on 25 Nov (D-21). On 26 Nov the Master Lens Database was added through lenscat (Vujeva et
al. 2024, pinned commit; it also carries Stein+22), because the MLD site refuses access. SLED
needs a login and is not yet covered. Any graded object found in an added catalogue is reported
as a recovered known lens or candidate, never as new (R45: CS82 candidate, graded C by both).
The "by hand" check of SLED listed above was not done; that is recorded here.

**27 Nov 2026: SLED checked for the three candidates (D-37).** No threshold, selection or
grading rule changes. The reviewer searched SLED in the authors' signed-in session (cone radius
in degrees, verified on a known entry): no lens, candidate or contaminant within 5′ of ranks 6,
27 or 41. The other graded galaxies were not searched in SLED.
