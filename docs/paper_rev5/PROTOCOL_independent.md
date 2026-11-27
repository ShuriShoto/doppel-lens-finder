# Pre-registered protocol: the independent evaluation set (DESI Strong Lens Foundry I)

Frozen 25 Nov 2026, about 15:15 IST, **before any de-duplication result or any score was
seen**. Scope follows `REVIEW_NOTES_ROUND2.md` §B.3: SLF I only for this paper. BELLS
GALLERY is added only if its stamps are in hand by the end of Day 2 (26 Nov), under the same
rules.

## Source

Huang et al. (2025, arXiv:2502.03455), "DESI Strong Lens Foundry I": 51 Legacy Surveys
systems observed with HST (GO-15867) and all confirmed as lenses. Positions are taken from the
paper's own table (`photometry-single-arc.tex`, live rows only) and stored in
`data/catalogs/glass/slf1_hst_systems.csv`: 51 systems.

What this sample is:
* confirmed lenses (HST imaging), not candidates;
* **selected from earlier CNN candidate lists in the same imaging** (Huang+20/21, Storfer+24),
  and biased towards bright, large systems chosen for HST.

So it is independent of GLASS's training and test *objects*, but not of the *selection*
that produced GLASS's real training positives. The paper will say exactly that.

## Exclusions (applied in this order, every excluded system listed with its reason)

1. **Catalogue de-duplication.** Exclude any system within **20″** of:
   * any GLASS v2 real training lens (`data/glass/cutouts/lenses_train`);
   * any entry, of any grade, of the catalogues v2 trains or tests on: Huang+20,
     Huang+21, Jacobs+19 (VizieR, `known_lenses.csv`);
   * any SLACS or CASTLES system;
   * any GLASS parent galaxy (v1 or v2, any split);
   * any of the 12,634 search targets.
2. **Stamp de-duplication.** For each survivor, every training or evaluation stamp whose
   centre lies within 60″ is compared by normalised cross-correlation of the r band over
   their overlap. A peak above **0.8** marks the same system (the group-scale leak of D-07
   had a 5.5″ offset).
3. **Quality gates** as for the real-lens samples: a central source at ≥ 5σ within 2″, at most
   20% exactly-zero pixels, finite values. Artefact flags are recorded, not used to exclude.

## Models and scoring

* GLASS v2.3 (frozen `ensemble.json`), D4 averaging, TF32 off (D-18).
* The controlled arms of `PROTOCOL_controlled.md` are scored under that protocol's rules
  and the same settings.
* Each set is scored **once**, after this file is frozen. No threshold, matching rule or
  exclusion changes after scores are seen.

## Metrics

* **Primary:** recall at the frozen v2.3 thresholds (0.681 / 0.895 / 0.965), with counts and
  Wilson 95% intervals.
* **Secondary:**
  * AUC against the 998 plain test galaxies, unweighted, and with deflector-matching weights
    fitted to this sample's own descriptors (`src.glass.evaluate.matching_weights`), with
    the Kish effective sample size;
  * the deflector-only baseline on the same negatives;
  * recall against Einstein radius where SLF I gives one (descriptive only).

## Prediction (written before scoring)

Because the systems are HST-confirmed, bright and large, and were found by CNNs in this
imaging, v2.3's recall at 0.895 is expected to be **at least** its Huang-sample value (66.6%).
A clearly lower value would point to over-fitting to the specific Huang+21 test population.
If fewer than about 15 systems survive, only counts and intervals are reported, and no AUC
comparison is drawn.

## Changes after freezing

**25 Nov 2026, 15:07 IST: SLF I yields no independent system; BELLS substituted, before any
scoring.** At the catalogue step all 51 SLF I systems lie within 20″ (median 3″) of GLASS
objects. 27 are Huang test lenses, 23 are v2 training lenses, and 1 is a Huang+21 catalogue
entry (`reports/paper_rev5/independent_set.json`). None survives.

Following §B.3 of the round-2 notes (a second spectroscopic selection), the set becomes the
**25 HST-confirmed BELLS lenses** (Brownstein et al. 2012), taken from the compilation of
Shu et al. (2018, VizieR J/ApJ/864/91, Survey = BELLS). The 17 confirmed BELLS GALLERY lenses
are not separable from their 21 HST targets in any table reachable today, so they are not
used.

Every rule above applies unchanged to BELLS. The prediction for BELLS replaces the one above:
like SLACS, it is spectroscopically selected with small Einstein radii, so **low recall is
expected** (SLACS: 5.9% at 0.895). Recall well above the SLACS value would be a surprise worth
reporting.

The 27 HST-confirmed Huang test lenses are reported separately, as a confirmed **subset of the
reused benchmark** (not independent): v2.3 recall at the three thresholds, with counts.
