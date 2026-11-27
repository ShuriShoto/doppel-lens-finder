# Readiness assessment (Day 5, 26 Nov 2026)

**Verdict: scientifically ready for author approval. Not yet ready to submit.** What remains
consists of decisions only the authors can make, plus a handful of optional improvements. No
analysis in the paper is unexecuted or unverified.

## Ready
| Area | Status | Evidence |
|---|---|---|
| Claims match evidence | yes | `CLAIM_REGISTER.md`; every SB/MJ blocker closed or disclosed (`BLOCKERS.md`) |
| Numbers match the repository | 123/123 automated checks | `scripts/number_check.py` → `reports/paper_rev5/number_check.json` |
| Citations ↔ references | no cited work missing; no uncited entries | `scripts/check_citations.py`; new entries checked on Crossref or the publisher |
| Pre-registration honoured | yes; amendments dated; post hoc analyses labelled | `PROTOCOL_controlled.md`, `PROTOCOL_search.md`, `PROTOCOL_independent.md`, D-30, D-31 |
| Frozen models unchanged | yes | `tests/test_frozen.py` 3/3; v2.3 test-split regression 3.3e-7 (GPU, TF32 off) |
| Journal format | abstract 239 words (limit 250); 6 keywords; highlights 5 × ≤ 84 characters; declaration sections present | `highlights.txt`, `main.tex` |
| Length | 27 pages including appendices and revision record (about 18 of main text) | `paper_rev5_draft_day5.pdf` |
| Referee-style pass | done; three sentences added | `REFEREE_REPORT.md` |

## Blocking submission (authors; marked P15 in the draft)
1. Title (provisional now) and corresponding author.
2. CRediT roles; funding statement; competing-interests declaration.
3. Code and data: make the repository public at submission with a persistent identifier (e.g.
   Zenodo) and a licence, or write the Option C statement of why not. The data-availability
   paragraph is a marked draft until then.
4. The Legacy Surveys and SDSS-IV acknowledgement texts, pasted from the official pages.
5. Read Elsevier's current generative-AI policy and approve or edit the declaration draft.
6. Confirm that Vihaan graded R33 and R34 without seeing any results.

## Should be done before submission (authors, or the agent on request)
* **SLED check** (P14): needs a login. Otherwise record it as not done; the text already says so.
* **Proofreading by both authors.** The draft has been rebuilt many times in three days.
* **`elsarticle` conversion**: encouraged, not required. About an hour, after approval.
* **Relabel three v2-era figures** ("v2"/"v1" → "Doppel"/"model S"): needs a figure-script
  change; after approval.

## Optional, not needed for this paper (listed in `REFEREE_REPORT.md`)
* A stronger population baseline. One option is scoring Doppel on azimuthally symmetrised stamps,
  inference only.
* An outside experienced grader for the three candidates.
* PSF- and depth-matched injections for the hotspot.

## After submission (decided earlier)
* Code rename to Doppel, keeping the old names as aliases (D-25).
* Morphology counterfactuals (C-20) and the development roadmap (C-37).
* The development track (`DEV_LOG.md`).
