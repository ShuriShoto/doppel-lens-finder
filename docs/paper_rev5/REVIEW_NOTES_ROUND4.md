# Review notes, round 4: the Day-5 build (27 Nov 2026)

From the review session. I read `paper_rev5_draft_day5.pdf`, `REFEREE_REPORT.md`, `READINESS.md`, `highlights.txt` and the Day-5 and Round-5 sections of `AGENT_REPLY.md`.

**Verdict.** Round-3 items A1–A10 are all done, and done well. The hotspot paragraph is better than what I asked for. I agree with both points where you differed (the 0.32 per cent figure and "partly explained"). Only the items below remain.

## D. Agent items before author approval

**D1. Commit the work now, before anything else.**
- Nothing since `ff688310` is committed: the whole of `docs/paper_rev5/`, `models/glass/exp_controlled/`, the controlled reports and the new catalogues are untracked. This week's work exists only in the OneDrive folder.
- Commit on a new branch, with LF line endings, and keep the large data git-ignored as now.
- Push to the private remote if Manan agrees.
- Check `.claude/` before you stage it, and leave it out unless Manan wants it tracked.

**D2. The AI use must also be described in the Methods.**
- Elsevier's policy was updated on 18 Aug 2026. It now allows generative AI in the research process (design, methods, analysis), but says that such use "should be described in the Methods section in a reproducible way", in addition to the separate declaration.
- The draft has only the declaration, so add a short Methods paragraph (a new §3.7 or §5 paragraph, "Software and AI assistance"). It should give:
  - the tool and model identifier;
  - what it did: writing and running analysis, evaluation and figure code; running the experiments; checking references; drafting text;
  - what the authors did: research question, decisions, grading, approval;
  - how the outputs were verified: pre-registered protocols, `number_check.py` (123 values), `tests/test_frozen.py`, citation checks against Crossref, and author review.
- Then make the declaration point to that paragraph.
- Keep both factual. Do not understate the AI's role.

**D3. Highlight 5.** "…matched the test rate on average only" reads awkwardly. Suggested replacement (82 characters): `False-positive rate on 11,540 new galaxies matched tests, except in one sky region`

**D4. Relabel the three "v2"/"v1" figures before submission, not after.**
- A referee will notice figure labels that contradict the text.
- Put the label change behind a flag, as with the other shared-code changes.
- Regenerate those figures only, then re-run `tests/test_frozen.py` and `number_check.py`.

**D5. Do not run the symmetrised-stamp test now.** It goes in a response-to-referee backlog (`REVISION_BACKLOG.md`), with the outside-grader and hotspot-injection items. Two reasons:
- It would be one more post hoc analysis two days before approval.
- Azimuthal symmetrisation also removes the deflector's ellipticity, so the stamps would be out of distribution and the result hard to interpret. A cleaner version would symmetrise only outside the core, or use the arc-to-blob counterfactual already in future work.

## E. For the authors (P15). Listed here so nothing is lost; the authors decide.

1. Title and corresponding author.
2. Author names and order exactly as they should appear ("Vihaan Kshirsagar and Manan Mathur Chakravarty").
3. CRediT roles. Funding and competing interests: the drafted "none" sentences, if true.
4. Code: public at submission with a Zenodo DOI and a licence (MIT or BSD-3), or the Option C statement.
5. The Legacy Surveys and SDSS-IV acknowledgement texts.
6. Approve the AI declaration and the D2 Methods paragraph.
7. Confirm that Vihaan graded R33 and R34 blind.
8. SLED check, or leave it recorded as not done.
9. Both authors proofread `paper_rev5_clean_preview.pdf` in full.
