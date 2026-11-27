# Referee-style report on the revision-5 draft (Day 5, 26 Nov 2026)

Written by the agent, in the voice of a sceptical referee for *Astronomy and Computing*, on
`paper_rev5_draft_day5.pdf`. Each point says whether it is **addressed** in the draft,
**disclosed** (stated as a limitation, no new work), or **open** (needs work or an author
decision). The number check (`scripts/number_check.py`, 123 of 123 checks pass) is described in
§4.

## 1. Summary of the submission

The paper evaluates two CNN lens finders for SDSS-selected galaxies in Legacy Surveys DR9.

**Model S (simulation-only).** Its 0.74 real-lens AUC came from the host population and from
synthetic companions. Against matched real galaxies it falls to 0.50.

**Doppel (the second model).**
* Matched AUC 0.922 on 407 imaging-selected candidates, 0.26 above a deflector-only baseline.
* At a validation-fixed threshold it recovers 66.6% of those candidates and 5 of 24 independent
  BELLS lenses.
* On BELLS its lead over the deflector-only baseline is not resolved.

**Controlled experiment (pre-registered).**
* Simulations alone beat the deflector baseline only on SLACS.
* Real training lenses help only on the sample that shares their selection.

**Search.** Over 11,540 galaxies the flag rate matches the test rate on average, but not in one
region. Blind grading gives three unconfirmed candidates.

**The contribution.** It is methodological, and the paper says so: how to evaluate a lens
finder, and how far its evidence goes.

**Overall.** The paper is unusually candid about reuse, leakage and post hoc analyses, and its
central recommendation is well supported. My main concerns are:
* the strength of the population baseline;
* how much of the evidence for Doppel rests on a reused benchmark;
* the number of post hoc analyses that now shape the conclusions.

## 2. Major points

**M1. The deflector-only baseline is one particular model, and a weak one by construction**
(open; recommend disclosure now and a test later).
* **What it is:** a quadratic logistic regression on four core descriptors.
* **The problem:** a stronger population model (more descriptors, a flexible learner, or a CNN
  that sees the stamp with the arc region masked) would reach a higher AUC. So "+0.26 above the
  deflector-only baseline" is an upper bound on lens signal beyond the population as these four
  descriptors capture it, not beyond the population as such.
* **Draft status:** the arc-light test shows the baseline is not contaminated by arcs, but it says
  nothing about the baseline's power.
* **Recommendation:** add one sentence to §6.3 and the limitations. As a later test, score Doppel
  itself on azimuthally symmetrised stamps (inference only, frozen model), which keep the
  deflector and remove most non-axisymmetric arc light.
* **Agent action:** the sentence has been added (see §5). The test is not run: it is new
  analysis after the analysis plan, so the authors should decide.

**M2. Most evidence for Doppel's lens finding comes from a reused, selection-sharing benchmark**
(disclosed).
* **The case:** the clean sample (BELLS, 24 lenses, effective 103 negatives) cannot resolve
  Doppel's advantage over the population. SLACS (68) shows +0.22 over the baseline and is better
  balanced, but it was also reused across releases. The paper states all this (§5, §6.3,
  conclusions 1 and 3).
* **The consequence:** "useful lens finding" (conclusion 3) is supported mainly by the Huang and
  SLACS benchmarks.
* **Recommendation:** keep the wording as it is. Do not strengthen it without a larger
  independent sample. The text already says "the only clean test … intervals are wide".

**M3. Post hoc analyses change a headline conclusion** (disclosed).
* **What happened:** the pre-registered reference for a matched AUC was 0.5. Judging against the
  deflector-only baseline (post hoc) turns RQ-B's answer from "simulations alone rank real
  lenses above matched galaxies" into "only on SLACS".
* **Draft status:** the paper labels every such comparison post hoc and keeps the pre-registered
  contrasts between arms unchanged. That is the right handling.
* **Recommendation:** state once, in §7, what the pre-registered analysis alone concluded. The
  draft does so implicitly through Table 10 and the reference row. The authors may want an
  explicit sentence.
* **Agent action:** added (see §5).

**M4. The controlled experiment uses the v2.1 40-epoch recipe, not v2.3's** (disclosed).
* The transfer conclusions apply to that recipe.
* The real-positive arms (B, BnoW) reproduce v2.1 closely (0.900 against 0.898), so the design is
  internally sound.
* Whether a 90-epoch simulation-only run would differ is untested. The trajectories (Fig. 6)
  show the simulated score still rising at 40 epochs, while the real-validation AUC falls after
  epochs 14–18. That argues against a large gain from longer training.

**M5. The hotspot** (addressed as a finding).
* The catalogue diagnosis is careful.
* Two further sentences would help a reader:
  * the high-band rate outside the box (0.32%) is below the test rate (0.60%);
  * because of the box, the overall rate is not a good guide to the rate in any one region.
* The paper says the second already. The first is in Table 6.

**M6. Grading by the authors** (disclosed).
* **Strengths:** the hidden checks and kappa quantify how far the grades can be trusted, and the
  candidates are explicitly unconfirmed.
* **What is missing:** an experienced outside grader. The paper lists it as future work.
* **Title:** it should not promise candidates. The provisional title does not.

## 3. Minor points

1. Several figures (look-alikes, AUC by negative set, ROC on plain galaxies) label the models
   "v2" and "v1". The captions explain, but relabelled figures ("Doppel", "model S") would read
   better. **Open:** it needs a figure-script change in shared code; after approval.
2. Some intervals are 68% (model S table, figure error bars). Each is labelled. **Addressed.**
3. Many comparisons are reported. The pre-registered contrasts are few and stated in advance; the
   rest are descriptive. One sentence on multiplicity in §5 would pre-empt a referee.
   **Agent action:** added.
4. The purity example in §2.5 uses the test FPR (0.6%). The search shows 0.32–3.1% depending on
   the region; the cross-reference to §6.4 is there. **Addressed.**
5. Model S's matched-pair score (94%) is quoted in §6.1 and the appendix; consistent.
   **Addressed.**
6. The SLED check is not done (P14). **Open: authors.**
7. Elsevier's `elsarticle` class is encouraged, not required. **Open: after approval**; the
   current class compiles and is readable.
8. The candidates' internal names ("Pp229.8140p11.8850") appear only in Fig. 4 titles; the text
   gives coordinates. **Acceptable.**

## 4. Number check
`scripts/number_check.py` recomputes 123 numbers from the stored outputs and confirms each
appears in the TeX exactly as printed. It covers:
* the headline table;
* the operating points;
* the controlled arms and contrasts;
* the deflector baselines and paired differences;
* the arc-light test;
* the search and hotspot;
* the grading;
* the calibration population;
* parameter recovery;
* look-alikes and pairs.

**First run: 120 of 124 passed.** Three of the failures were rounding slips in the text, now
fixed:
* the Huang matching sensitivity is 0.009, not 0.010;
* the BELLS Wilson upper bound is 40%, not 41%;
* the box's z-band PSF is 1.06″, not 1.07″.

The fourth checked a sentence no longer in the paper and was dropped. **123 of 123 now pass.**

Two labels were also missing and are added: the feature baseline's "8 of 12" quasars and
Doppel's simulated completeness by θE are read on the test set.

Numbers not covered by the script:
* model S's own-simulation results (reproduced in revision 4: 60 of 60 values agree, R2);
* the ablation tables (historical records plus the re-run);
* the throughput figures.

## 5. Changes made after this report
* §6.3: one sentence on M1, saying the baseline is a weak population model, so the margins are
  upper bounds on lens signal beyond these four descriptors.
* §7: one sentence on M3, giving the pre-registered result alone.
* §5: one sentence on multiplicity (minor point 3).
