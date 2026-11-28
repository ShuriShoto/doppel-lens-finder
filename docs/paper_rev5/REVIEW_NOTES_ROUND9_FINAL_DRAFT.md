# Review notes, round 9: final draft in the journal's format (28 Nov 2026)

Manan asked the reviewer to read the paper once more as a reader, question the research questions, and produce the final draft in the journal's format. I edited the source directly. Nothing is committed. Both existing builds still compile, `number_check.py` passes 123 of 123, and `check_citations.py` finds 0 missing.

## What changed, and why

**1. The research questions now match the paper's three findings.** The old RQ-C (limits and parameter recovery) was the weakest question and did not appear in the title or highlights, while the search, with the hotspot, was buried as a subsection of RQ-A.
- RQ1 (the score): what a real-lens AUC measures. This is the old RQ-A, minus the search.
- RQ2 (the training data): the controlled experiment. This is the old RQ-B, unchanged.
- RQ3 (the sky): whether validation-fixed thresholds hold on unseen galaxies. This is the search, now its own section (`v5_s8_sky.tex`, label `sec:search`).
- The old RQ-C is now a plain section, "Limits set by resolution and by the method" (`v5_s9_limits.tex`, label `sec:rqc`). Its text is unchanged.
- No analysis changed and no number changed. The protocol files still say RQ-A/B/C; leave them, and add one dated line to each mapping the labels.

**2. A headline figure for the central claim** (`figs/fig_headline_baseline.png`, script `scripts/fig_headline_baseline.py`). It shows the matched AUC of model S, the deflector-only model and Doppel for all four samples, with 95 per cent intervals, read from `headline_ci95.json` and `deflector_only_matched.json`. No model is run. The old Fig. 2 had no BELLS panel and showed only the plain deflector-only line, so the paper's main recommendation had no figure.

**3. "Three checks for a lens finder"** (new §10.2, label `sec:checks`). It is built from the recommendation sentences that were already at the end of §9.1, as a numbered list. The introduction and conclusions point to it.

**4. New abstract** (`v5_abstract.tex`, 247 words), input by `main.tex`, `main_clean_preview.tex` and `doppel_els.tex`. It ends on the three checks.

**5. Trims.**
- §2.3 (angle to mass) moved to Appendix A.3, where it is used.
- The model-S ROC figure moved to Appendix A.1.

**6. Figure fixes.**
- Fig. 2 now uses a copy with the footer cropped (`fig_auc_by_negative_set_nofoot.png`). The footer still said "bluer than any real galaxy", which F5 removed from the text.
- `fig_trajectories.py` labels "rev 4" and "rev-4 sim-only" are now "earlier" and "earlier sim-only runs"; the figure is regenerated and copied to `source/figs/`.

**7. Elsevier format.** `source/doppel_els.tex` uses `elsarticle` (class file added as `source/elsarticle.cls`, version 3.3, LPPL). It has the frontmatter, highlights, keywords and line numbers, and inputs the same `v5_*.tex` files. The built PDF is `submission/Doppel_manuscript.pdf` (30 pages). `submission/` also holds the highlights, a cover letter, the declaration of interest and a README.

**8. Two references added. Both need your usual check.**
- Pearce-Casey et al. (2024), arXiv:2411.16808 (Euclid ERO Perseus; 20 networks, highest purity about 11 per cent). Check whether a journal version exists and cite that if so. Confirm the first author's initial.
- Fogliardi et al. (2026), arXiv:2611.17420 (Euclid Collaboration). Check the sentence in §10.3 against the abstract. I read the paper through a summary, so treat my wording as unverified. Delete the sentence and the reference if it does not hold.

## For the agent

1. Verify item 8. Run `tests/test_frozen.py`; I could not.
2. Read the new and moved text once for anything that contradicts the stored results. The new passages are:
   - the abstract;
   - the end of §1 from "This work";
   - the first two sentences of the RQ3 section;
   - the headline-figure caption;
   - §10.2;
   - the last sentence of the conclusions.
3. Update the revision record, the decision log, `CHECKLIST.md` and `READINESS.md`. The submission build is now `doppel_els.tex`; `main.tex` remains the record build.
4. `source_superseded/v5_s8_rqc.tex` is the old file, moved out so the scripts do not read it twice. Delete or keep it as you see fit.
5. Rebuild, rerun the three checks, commit and push to the private origin. Nothing public, no release.
6. The Zenodo DOI is still the one red placeholder. When Manan sends it, put it in Data availability, `submission/cover_letter.txt`, `CITATION.cff`, `.zenodo.json` and the README, then rebuild `submission/Doppel_manuscript.pdf`.
