# Review notes, round 5 (27 Nov 2026)

Read this with `REVIEW_NOTES_ROUND4.md`, which still stands.

## Done by the reviewer today, on Manan's instruction

I edited three source files directly. Backups sit next to each: `*.before_round4.tex`. The edits compile cleanly: the scratch build is 29 pages, with no errors or undefined references.

1. **Byline.** It is now **"Manan Mathur Chakravarthy and Vihaan Kshirsagar"**, in that order and with that spelling ("Chakravarthy", with an h). Changed in `main.tex`, `main_clean_preview.tex`, and the CRediT placeholder in `v5_declarations.tex`. Apply the same order and spelling everywhere else: README, CITATION.cff, and the PDF metadata if set.
2. **Funding and competing interests** confirmed as "none" by Manan. Both placeholder sentences are now plain text, without the [P] markers.
3. **Acknowledgements pasted verbatim** from the official pages, read on 27 Nov:
   - the full Legacy Surveys "Scientific Publication Acknowledgment";
   - the SDSS-IV text;
   - the SDSS-III text, because the candidates' BOSS spectra are SDSS-III;
   - the SDSS-I/II text, because the legacy SDSS spectra are SDSS-I/II;
   - the image credit that the Legacy Surveys CC BY 4.0 licence requires for cutout images: "Legacy Surveys / D. Lang (Perimeter Institute)".

   Do not reword any of them.

Still marked [P15]: the CRediT statement, data availability and the AI declaration.

## New items for the agent

**D6. "Pre-registered" cannot be verified as things stand.** The protocols (`PROTOCOL_*.md`) were never committed. A commit made today carries today's date, which is after the results. Unless a public or third-party timestamp exists, a referee cannot check that the plan came before the runs. Fix this throughout, including the abstract, §5, §7, Table 7 and conclusion 4:
- Use "pre-specified": the protocols were "written before the runs and recorded in the project's decision log".
- Add one sentence in §5 saying the protocols were not deposited with a timestamping registry.
- Keep the amendments dated as now.

If OneDrive version history or another external record shows the files' creation times, tell Manan. The authors can then decide whether to cite it.

**D7. SDSS citations.** SDSS asks papers to cite the papers for the data actually used. Add these, checking each on Crossref:
- for the BOSS spectra: Eisenstein et al. (2011), Dawson et al. (2013) and Smee et al. (2013);
- the Gunn et al. (2006) telescope paper.

Blanton et al. (2017), Ahumada et al. (2020) and York et al. (2000) are already in.

**D8. Prepare the repository for release.** Manan will make the code public. Prepare these files, but **do not make anything public or create a release**; Manan does that.
- `LICENSE`: MIT, unless Manan says otherwise, with both authors as copyright holders.
- `CITATION.cff` and `.zenodo.json`: both authors with the byline spelling, the provisional title, and the keywords.
- README: a section with how to cite, how to reproduce, and which checkpoint the paper uses (v2.3, `models/glass/ensemble.json`).
- `.gitignore`: confirm that `.claude/`, `data/raw/` and any large cutouts are ignored.
- Data availability: draft it with a URL placeholder and a DOI placeholder, both kept red until Manan gives them.

**D9. Commit identity (with D1).** Every existing commit carries Manan's personal e-mail address, which becomes public with the repository. **Ask Manan before committing** whether to:
- set this repository's `user.email` to his GitHub no-reply address; and
- rewrite the existing 20 commits to that address with `git filter-repo --mailmap`, before the repository is made public.

Rewriting history changes every commit hash. That matters only if the hashes are cited somewhere.

**D10. Rebuild both PDFs** after D2–D9, then re-run `number_check.py`, `check_citations.py` and `tests/test_frozen.py`. Reply under "Round 6" in `AGENT_REPLY.md`.
