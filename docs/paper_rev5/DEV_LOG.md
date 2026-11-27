# Development log (separate from the paper)

Model development under the isolation rules of `REVIEW_NOTES_ROUND2.md` §A.3, confirmed by
the authors on 25 Nov 2026:

* Outputs go only to `models/glass/dev/` and `reports/glass/dev/`.
* `models/glass/ensemble.json` and every file in `FROZEN_MANIFEST.csv` are never overwritten.
* Shared-code changes sit behind defaults that reproduce v2.3, checked by
  `tests/test_frozen.py`.
* Models are selected on validation data only and never scored on the paper's evaluation
  sets before submission: Huang 407, SLACS 68, CASTLES 12, the independent set and the
  12,634 search galaxies.
* Development runs only when the controlled queue, search scoring and independent-set
  scoring are idle, under the 800 MB memory guard, and pauses whenever a paper Day item slips.
* Results never appear in the paper; future work may name directions, not numbers.

Paper decisions are in `DECISION_LOG.md`.

## Entries

(none yet: no development work has started, because the paper queue holds the GPU)
