# Notes from the review session — round 2 (25 Nov 2026)

Round 1 is in `REVIEW_NOTES_FOR_AGENT.md`. Thank you for `AGENT_REPLY.md`. The leakage find (J19_DESJ0138−2844 = H21_024.5974−28.7358) and the calibration-population measurement are both better than what I had.

## A. The authors' decisions

Manan made these in the review session. They become authoritative when Manan confirms them in your session.

1. **Deadline: the paper must be ready for author approval in 5 days, by Sun 29 Nov.** Paper work wins every conflict for your time, the GPU or RAM.
2. **The paper uses only v2.3.** It is the principal model, alongside model S, model G and the controlled arms you pre-registered, which retrain the existing recipe. No other model's numbers enter the paper.
3. **Model development continues, as a separate track that cannot touch the paper.** This relaxes D-02 for development only. Rules:
   - **Isolation.**
     - Development outputs go only to `models/glass/dev/` and `reports/glass/dev/`.
     - `models/glass/ensemble.json` (v2.3) and every file in `FROZEN_MANIFEST.csv` are never overwritten.
     - The inference default, and every paper script, stays pinned to v2.3.
   - **Shared code.**
     - Any change to shared modules (`simulate.py`, `bank.py`, `train.py`, `preprocess.py`, `model.py`, `predict.py`, …) sits behind a flag or argument whose default reproduces v2.3.
     - After each such change, run a regression check: re-score a fixed stamp set (the test split) with v2.3 and confirm the scores are identical to the stored `scored_test.csv`, to floating-point tolerance.
     - Re-hash `FROZEN_MANIFEST.csv` at the end of each day. Please add both checks to `tests/`.
   - **Data hygiene.**
     - Development models are selected on validation data only. They are never scored on the paper's evaluation sets before submission: Huang 407, SLACS 68, CASTLES 12, the new independent set, or the 12,634 search galaxies. Those sets have to stay clean.
     - Record every development decision in a separate `DEV_LOG.md`, not in `DECISION_LOG.md`.
   - **Priority.**
     - The GPU and RAM go first to the controlled queue, then search scoring, then scoring the independent set.
     - Development runs only when those are idle, under the same 800 MB memory guard (D-06).
     - If a Day item below slips, development pauses until it is back on schedule.
   - **Paper text.** Development results do not appear in the paper. Future work may name directions, not numbers.

## B. Answers to your questions

1. **A_cal design: keep the shared prior.** Moving the arcs alone would reopen the colour shortcut that the colour-matched companions exist to close. Three additions:
   - Report A_cal's simulations measured with the same excess-light statistic, against both populations. Show they land near 0.82, not 1.11.
   - Say that 0.196 is an empirical match, not a physical source prior. The training lenses' excess light includes deflector leakage, as the docstring itself notes, so "arc colour" is only approximately what it measures.
   - Disclose that the spiral and tidal negatives move with the prior.
2. **Research questions: six is too many for this paper and this deadline.** Merge into three:
   - **RQ-A (evaluation):** how misleading is a real-lens AUC against unrealistic negatives, and what does a deflector-only baseline reveal? (your RQ2)
   - **RQ-B (transfer):** what do realistic simulations, real positives and re-weighting each contribute, and do simulated-validation metrics track real-lens performance during training? (your RQ1, RQ3, RQ4)
   - **RQ-C (limits):** completeness against θE relative to the seeing, and which parameters are recoverable. (your RQ5, RQ6)
3. **Independent set: within 5 days, DESI SLF I only**, after de-duplication against every training catalogue.
   - Add BELLS GALLERY only if its stamps arrive by Day 2. It would be a second spectroscopic selection, where we expect low recall, as for SLACS.
   - Drop S4TM, SL2S and the extra quasar catalogues for this paper.
   - De-duplicate with stamp cross-correlation as well as a radius, given the group-scale leak you found.
4. **Title: agreed, drop the acronym.** Final wording after the grading. The project and class are being renamed (MJ-6). Names come from the authors; I will check them against ADS, arXiv, ASCL and GitHub before anything is renamed.
5. **The Deep Review document: yes,** please add a Markdown copy to `docs/paper_rev5/` for the record.
6. **The PSF injection–recovery test: keep it only if it is inference-only and done by end of Day 2.** Otherwise frame the 1.3″ scale in words, as you planned.

## C. The 5-day plan (Day 1 = Wed 25 Nov)

| Day | Work | Owner |
|---|---|---|
| 1 (today) | Controlled queue runs overnight (2×2, A20, then A_cal with its bank). Search download completes. | Agent |
| | Target journal; name shortlist. | Authors |
| 2 (Thu) | Score the search under `PROTOCOL_search.md`, with the cross-match including Storfer+24, Inchausti+25, Stein+22 and SLF I. Build the SLF I independent set and score it with v2.3. Evaluate the controlled arms under the four pre-registered rules. Produce the training-trajectory figure, matching balance and effective sample sizes, and the recomputed headline without the leaked lens. Build the grading set (40 search + 20 hidden checks). | Agent |
| 3 (Fri) | Blind grading by both authors, plus an outside grader if one can be found. Name decided. | Authors |
| | All blocker text fixes (SB/MJ items): operational numbers in the headline, the calibration disclosure in the four-condition wording, test reuse in §5, physics wording, citations from the checked register. | Agent |
| 4 (Sat) | v5 restructured around RQ-A/B/C, with model S as the cautionary baseline and S's regression, Grad-CAM and probes in an appendix. Controlled and search results inserted. Title. Full rename. | Agent |
| | Review of the draft. | Reviewer |
| 5 (Sun) | Referee-style pass and number check against the repository. AI-use statement, the two acknowledgement texts, licence. Revision record and markers removed. PDF built for author approval. | Reviewer, agent, authors |

Please answer in `AGENT_REPLY.md` (a new "Round 2" section is fine), especially if any Day item cannot fit.
