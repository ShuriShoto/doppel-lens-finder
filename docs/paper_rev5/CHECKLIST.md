# Completion checklist: paper rev 5

Status: **done**, **running**, **planned**, **blocked** (with owner), **inconclusive**, **unnecessary**.
Nothing is marked done unless it was executed. Updated 28 Nov 2026 (round 9). Deadline: **author approval on Sun 29 Nov 2026** (D-17).

## Priority 1: integrity

| ID | Task | Status | Output |
|---|---|---|---|
| C-01 | Freeze models and results (SHA-256) | done | `FROZEN_MANIFEST.csv` (164 files, 25 checkpoints) |
| C-02 | Read the v4 paper in full; read the Deep Review | done | — |
| C-03 | Claim–evidence register | done (first pass) | `CLAIM_REGISTER.md` |
| C-04 | Blocker register | done | `BLOCKERS.md` |
| C-05 | Decision log and checklist | done | `DECISION_LOG.md`, this file |
| C-06 | Verify v2.3 operational numbers against stored outputs | done | `evaluation.json` → A6, V7 |
| C-07 | Move the rev-4 verification scripts (scratch) into the repository and rerun them | planned | `docs/paper_rev5/scripts/` |
| C-08 | Leakage audit: training vs evaluation lenses at 3–60″; duplicates within samples | done (lenses); planned (parents, grade X, contaminants) | one duplicate at 5.5″ (D-07) |
| C-09 | Recompute headline metrics without the duplicate lens | done: 0.922 unchanged, recall 66.5% (D-22) | — |
| C-10 | Physics and statistics corrections in the text | done in rev-5 source (D-29): κ, critical curve, 1.3″ limit, λ, TTA variance, interval levels, cluster caveat | — |
| C-11 | Independent set (SLF I empty → BELLS 24, D-19) | done, scored with v2.3; arms tonight | `PROTOCOL_independent.md` |

## Priority 2: the simulation-only question

| ID | Task | Status | Output |
|---|---|---|---|
| C-12 | Calibration-population audit | done | `reports/paper_rev5/calibration_population.json` |
| C-13 | Re-tune the colour prior on the training lenses | done (0.196) | `reports/paper_rev5/colour_prior_tuning.json` |
| C-14 | Controlled arms A, B, AW, BnoW × 3 seeds; A20 × 3 | done: 15 clean runs (D-27); evaluated (D-28) | `models/glass/exp_controlled/` |
| C-15 | Recalibrated bank and arm A_cal × 3 | done: bank checked (D-27), 3 runs, evaluated (D-28) | `data/glass/bank_cal_train` |
| C-16 | Evaluation script for the arms (rules, paired bootstrap, equivalence) | done (D-28) | — |
| C-17 | Training-trajectory figure (sim vs real validation, 3 seeds per arm) | done: `docs/paper_rev5/figs/trajectories.{png,pdf}` | — |

## Priority 3: the methodological contribution

| ID | Task | Status |
|---|---|---|
| C-18 | Matching diagnostics (balance, arc contamination, weight re-estimation, sensitivity, nearest-neighbour alternative) | done (D-22) |
| C-19 | Deflector-only baseline on every negative set and on the independent set | done for plain negatives: Huang 0.834, BELLS 0.960 (D-19); 226 negatives 0.900 |
| C-20 | Morphology counterfactuals (EXP-M) for S, G, v2.3 | **after submission** (D-26) |
| C-21 | PSF-varied injection–recovery (EXP-R) | only if Day 2 finishes early (D-26) |
| C-22 | Regression vs constant and geometric baselines on real resolved lenses | not run: no de-duplicated resolved lenses with θE (D-26) |

## Priority 4: practical use

| ID | Task | Status |
|---|---|---|
| C-23 | Search download (12,634) | done: 11,540 kept |
| C-24 | Score the search with frozen v2.3; record all counts | done (`reports/search/ranked.csv`); hotspot analysis done (D-16) |
| C-25 | Fetch Storfer+24, Inchausti+25, Stein+22, DESI SLF I tables for cross-match | done except Stein+22 (see C-43) |
| C-26 | Grading round 2 file | done, sent 14:22 |
| C-27 | Human grading | done (D-23); Vihaan's R33/R34 blank; no external grader |
| C-28 | Spectroscopic check of candidates (supporting evidence only) | planned |

## Priority 5: manuscript

| ID | Task | Status |
|---|---|---|
| C-29 | Restructured rev-5 manuscript (new source folder; rev 4 untouched) | done: Day-4 build `paper_rev5_draft_day4.pdf` (D-31) |
| C-30 | Literature additions and verification (from the reviewer's register) | done: 11 references added, each checked on arXiv/Crossref (D-29) |
| C-31 | Figures regenerated from recorded data, with scripts | done: new figures from recorded data (trajectories, candidates); five rev-4 figures dropped (D-31) |
| C-32 | Survey acknowledgements | done: official texts and image credit (revision record V18) |
| C-33 | Licence | done: MIT, both authors (D-33) |
| C-34 | AI-use statement | done: the reviewer's wording kept on the authors' instruction (D-34); models named (D-35) |
| C-35 | Title | done: final title (D-35) |
| C-36 | Referee-style report and readiness assessment | done: `REFEREE_REPORT.md`, `READINESS.md` (D-32) |
| C-37 | Future-development roadmap (separate document) | **after submission** (D-26) |

## Not doing (scientifically unnecessary for this paper)

New architectures, Zoobot or ViT members, larger ensembles, a deflector-subtracted channel,
HST source library, quasar specialist, survey-scale conformal FDR (D-02).

## Added 25 Nov (round 2)

| ID | Task | Status |
|---|---|---|
| C-38 | `tests/test_frozen.py`: manifest hashes, inference default = v2.3, test-split regression | done (CPU 400 at 1e-5; full split on the GPU with TF32 off at 3.3e-7) |
| C-39 | End-of-day guard runs (Day 1 to Day 5) | Day 1 passed (D-28) |
| C-40 | `DEV_LOG.md` for development decisions | done (empty) |
| C-41 | Markdown copy of the Deep Review | done (Manan added `DEEP_REVIEW.md` and the PDF) |
| C-42 | Search re-scored with TF32 off | done (55 high; grading set unchanged) |
| C-43 | Cross-match with Storfer+24, Inchausti+25, Stein+22, SLF I | done except Stein+22 (not obtainable) (D-21) |
| C-44 | Training-trajectory figure; matching balance and ESS; headline without the leaked lens | done (D-22, D-28); figure in the rev-5 source |
| C-45 | PSF injection–recovery (inference only) | Day 2 only if time; otherwise words |
| C-46 | Journal requirements (`JOURNAL.md`) | done (D-24) |
| C-47 | Name clash check (ADS, ASCL) | done: no clash (D-25) |
| C-48 | Headline table with 95% intervals for both models, incl. model S on BELLS | done (D-29), `docs/paper_rev5/scripts/headline_ci95.py` |
| C-49 | Grading recomputed with Vihaan's complete file (R33 X, R34 A) | done (D-23 amendment): candidates unchanged |
| C-50 | Cross-match with the Master Lens Database (via lenscat) and SLED | MLD done (D-30; R45 = known CS82 candidate); **SLED done for the three candidates (D-37): nothing within 5′** |
| C-51 | Matched AUCs judged against the deflector-only baseline (post hoc) | done (D-30); text changed |
| C-52 | Arc-light test of the deflector-only baseline (post hoc) | done (D-31): lens scores below its parent in 94% of pairs |
| C-53 | Hotspot diagnosis from catalogue values (review A3) | done (D-31): imaging explains part; rest unexplained |
| C-54 | Review round 3 items A1–A10 | done (D-31) |
| C-55 | Highlights file | done: `docs/paper_rev5/highlights.txt` |
| C-56 | Number check of the manuscript against the repository | done: 123/123 (`number_check.py`, D-32) |
| C-57 | Citation/reference cross-check | done: 0 missing (`check_citations.py`, D-32) |
| C-58 | Approval build and clean preview | done: `paper_rev5_draft_day5.pdf`, `paper_rev5_clean_preview.pdf` |
| C-59 | Commit identity: history rewritten to the GitHub no-reply address; local user.email set | done (D-33) |
| C-60 | First commit of this week's work on `paper-rev5` | done: `161ac6f` (D-33); pushed (D-34), now in the fresh repository (D-40) |
| C-61 | Review rounds 4–6: D2, D3, D4, D6, D7, D8, D10 | done (D-33); committed and pushed (D-34) |
| C-62 | Release files (LICENSE, CITATION.cff, .zenodo.json) | prepared; **release and making public: authors** |

## Added 28 Nov (round 9)

| ID | Task | Status |
|---|---|---|
| C-63 | Round 9: RQ1–RQ3, search as its own section, headline figure, three checks, abstract, moves | done by the reviewer; checked against the stored results, two corrections (D-41) |
| C-64 | Verify Pearce-Casey et al. and Fogliardi et al. | done: published version cited (A&A 696, A214); Fogliardi title completed and sentence corrected (D-41) |
| C-65 | Elsevier submission build (`doppel_els.tex`) and `submission/` package | done (D-41); cover letter date and optional sentence: **authors** |
| C-66 | Zenodo DOI; making the repository public | done: public; release v2.3-paper.1 archived, DOI 10.5281/zenodo.24634626 cited (D-46; v2.3-paper, D-44, lacked the dataset manifest); manuscript rebuilt |
| C-67 | Proofreading of the submission PDF | **authors** |
