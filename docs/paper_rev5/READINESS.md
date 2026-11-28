# Readiness assessment (28 Nov 2026, after review round 9)

**Verdict: ready to submit once the authors have done the four things below.** No analysis in the
paper is unexecuted or unverified. Of the author decisions in the 26 Nov assessment, only the
Zenodo DOI and making the repository public remain.

## Ready
| Area | Status | Evidence |
|---|---|---|
| Claims match evidence | yes | `CLAIM_REGISTER.md`, `BLOCKERS.md`; final reads in rounds 8 and 9 (D-38, D-41) |
| Numbers match the repository | 123/123 automated checks | `scripts/number_check.py` → `reports/paper_rev5/number_check.json` |
| Citations ↔ references | 0 missing; 91 references; new entries checked on arXiv, Crossref or INSPIRE | `scripts/check_citations.py` (its one "unused" entry, Jørgensen et al. 1995, is cited in Appendix A.3; the checker cannot parse the name) |
| Pre-specification honoured | yes; amendments dated; post hoc analyses labelled; the renumbered research questions are disclosed in §1 | `PROTOCOL_*.md`, D-30, D-31, D-41 |
| Frozen models unchanged | yes | `tests/test_frozen.py` 3/3 |
| Journal format | `elsarticle` build with line numbers; abstract 247 words (limit 250); 6 keywords; 5 highlights of ≤ 84 characters; declaration sections present | `source/doppel_els.tex` → `submission/Doppel_manuscript.pdf`; `submission/README_submission.md` |
| Length | 30 pages in the `elsarticle` preprint layout, including appendices | `submission/Doppel_manuscript.pdf` |
| Repository | fresh private repository with a clean history; its URL is in the paper, README, `CITATION.cff` and `.zenodo.json` | D-40 |
| Author decisions made | title; byline and corresponding author; CRediT, funding, competing interests; survey acknowledgements; AI declaration; MIT licence; Vihaan's blind grading of R33/R34 confirmed; SLED checked | D-33 to D-37 |

## Blocking submission (authors; P15 in the record build)
1. Make `ShuriShoto/doppel-lens-finder` public. Keep `doppel-lens-finder-stale` and
   `old-private` private (D-40).
2. Add the Zenodo DOI to Data availability, `submission/cover_letter.txt`, `CITATION.cff`,
   `.zenodo.json` and the README, then rebuild `submission/Doppel_manuscript.pdf`.
3. In the cover letter, fill in the date, and keep or delete the optional sentence.
4. Both authors proofread `submission/Doppel_manuscript.pdf`. Check the journal's Guide for
   Authors on the day of submission.

## Optional, not needed for this paper (listed in `REFEREE_REPORT.md`)
* A stronger population baseline. One option is scoring Doppel on azimuthally symmetrised stamps,
  inference only.
* An outside experienced grader for the three candidates.
* PSF- and depth-matched injections for the hotspot.

## After submission (decided earlier)
* Code rename to Doppel, keeping the old names as aliases (D-25).
* Morphology counterfactuals (C-20) and the development roadmap (C-37).
* The development track (`DEV_LOG.md`).
