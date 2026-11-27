# Revision backlog (response-to-referee items)

These items were **deliberately not done** before author approval. Each is kept here so it can
be done if a referee asks, or after submission. Nothing here has been run.

| # | Item | Why it is deferred | How to do it if asked |
|---|---|---|---|
| B1 | **Stronger population baseline.** Score Doppel (frozen v2.3, inference only) on stamps with the non-axisymmetric light removed, to measure how much of its matched AUC the deflector alone supports. Raised in `REFEREE_REPORT.md` (M1); deferred by review round 4 (D5) and the authors (round 6). | It would be one more post hoc analysis two days before approval. Full azimuthal symmetrisation also removes the deflector's own ellipticity, so the stamps would be out of distribution and the result hard to interpret. | Symmetrise only outside the core (beyond ~1″), or use the arc-to-blob counterfactual of the future-work list (C-20): replace the arc by a blob of matched flux and colour at the same radius on the same parent. Alternatively fit a flexible deflector-only model (gradient boosting on more descriptors) and report the margin against it. |
| B2 | **Outside experienced grader** for the three candidates and the hidden checks. | None available before approval. | Same file as round 2 (`outputs/GLASS_lens_grading_round2.html`), same instructions, grades kept separate; recompute with `grading_round2.py`. |
| B3 | **Hotspot injection test.** Inject simulated lenses and look-alikes with the PSF and depth of the box (RA 50–64°, Dec −7.5° to +1.5°) and of the rest of the south, and compare v2.3's flag rates. | Training-time or simulation work; the paper reports the hotspot as partly explained. | Use the DR9 brick values in `reports/paper_rev5/hotspot_diagnosis_targets.csv` to set per-region PSF and noise; inference only with frozen v2.3. |
| B4 | ~~**SLED check** of the three candidates and the graded galaxies.~~ **Done for the three candidates (27 Nov, D-37): nothing within 5′.** | The other graded galaxies were not searched. | Cone search in SLED (radius in degrees); record any match as a recovered known lens. |
| B5 | **`elsarticle` conversion.** | Encouraged, not required; after approval. | Use `\cortext` and `\ead` for the corresponding author and e-mails (review round 6). |
| B6 | **Morphology counterfactuals** (C-20) and **PSF-varied injection** (C-21). | Scope cut by the authors (D-26). | As planned in `CHECKLIST.md`. |
