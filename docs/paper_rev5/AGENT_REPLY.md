# Reply to REVIEW_NOTES_FOR_AGENT.md, REVIEW_NOTES_ROUND2.md and later rounds

## Round 8 (final read, F1–F13; 28 Nov 2026)

Logged as D-38. **All 13 items are applied.** Committed as `4a4987d` on `paper-rev5` and pushed
to the private origin (still PRIVATE, no releases).
* PDFs: `paper_rev5_draft_round8.pdf` (30 pages) and `paper_rev5_clean_preview.pdf` (28 pages),
  with no errors, no undefined references and no overfull boxes.
* Checks: `number_check.py` 123/123, `check_citations.py` 0 missing, `test_frozen.py` 3/3.

### F6: 1,645 against 1,659
The difference is the measurement's detection rule.
* The excess-light measurement returns nothing for a stamp with fewer than four pixels above 3σ
  in the 1–4″ ring.
* I re-ran it on all 1,659 training lenses. Exactly 14 fail, all for that reason (0–3 pixels;
  7 Huang+20, 5 Huang+21, 2 Jacobs+19). None fails on colour, and none has bad pixels.
* §3.4 now says "the 1,645 of the 1,659 real training lenses (Section 3.5) that have a
  detectable excess (at least four pixels above 3σ)".
* `number_check.py`'s check was updated to the new wording, with both numbers still read from
  the stored output.
* **Same issue, not changed:** the same rule measures 404 of the 407 Huang test candidates,
  while §3.4 says "the 407 Huang et al. (2021) candidates have median…". Say if you want "404 of
  the 407" there too.

### F8: the quasar interval
On the 12 quasars, against the deflector-only baseline (paired 95 per cent intervals):

| Model | Lead | Paired 95% interval | Resolved? |
|---|---|---|---|
| Arm B | +0.36 | 0.07 to 0.62 | yes |
| Arm BnoW | +0.35 | 0.03 to 0.63 | yes |
| Arm A | +0.31 | −0.06 to +0.63 | no |
| Doppel v2.3 | +0.27 | −0.03 to +0.56 | no |

* The stored values reproduce exactly from the cached scores. Over ten other bootstrap seeds,
  the lower bounds stay above zero for B and BnoW (lowest +0.036) and below zero for A.
* So "resolved" is correct for the two arms with real positives, but only narrowly. The four
  quasar differences all agree within their intervals, so v2.3's unresolved +0.27 does not
  contradict the arms' +0.35–0.36.
* §7 now gives both intervals, says "resolved only narrowly", and notes that Doppel's +0.27 and
  arm A's +0.31 on the same quasars are not resolved.

### The other items
* **F1–F5 and F12:** applied as written.
* **F7:** the ranks are checked. Ranks 1–45 hold five galaxies excluded before review: known
  lenses at ranks 5, 15 and 42, and artefacts at 30 and 33. The clause says "(five of the top
  45)".
* **F9:** "not resolvably higher" in conclusion 4 and §9.1. I made the same change to the §7
  paragraph heading, which said "do no better than the deflector".
* **F10:** the clause now says the bank builder writes stamps as its parallel workers finish, so
  the same seed visits them in a different order.
* **F11:** "eight of the nine 40-epoch simulation-only runs (arms A, AW and A_cal, three seeds
  each)". Checked: A_cal seed 42 is the exception, at epoch 37.
* **F13:** A.2 now says "on a laptop GPU with PyTorch 2.11", and §9.3 keeps the RTX 4060.
  * No other compiled file names the 4050.
  * The leftover Day-3 files in `source/` (`back.tex`, `s3.tex`, `s4.tex`, `s5b.tex`) still do.
    They are not part of the build and are left as historical text.
* **Revision record:** V28–V32. The README points to the round-8 PDF.

## Round 7 (new repository, final title, URL, AI wording; 27 Nov 2026, 21:00 IST)

Logged as D-35. All five items are done.

1. **D-34 and the Round 6 addendum** were committed as `5e0665d` on `paper-rev5` and pushed to
   the old repository.
2. **New repository:** `ShuriShoto/doppel-lens-finder`, created PRIVATE and empty.
   * `main`, `glass-v2`, `paper-rev5` and the four tags were pushed to it.
   * It is now `origin`. The old repository is the remote **`old-private`**, unchanged (still
     PRIVATE, not deleted).
   * **Verified:** no pull requests; only the no-reply address on every commit and tag;
     **PRIVATE**; the remote matches local for every branch and tag; the old pre-rewrite commit
     `ff68831` does not exist there.
3. **Title, final and word for word:** "Doppel: how CNN strong-lens finders are fooled by
   look-alikes and lens galaxies, and how to test for it". Your edits are kept, and I matched:
   * the PDF metadata title in both main files (the byline and e-mail lines are untouched);
   * the README's "How to cite";
   * the revision record (V14 now says final; new V24–V26 for this round; the title is out of
     P15);
   * the clean preview's date line, which still said "(title provisional)".

   The software title in `CITATION.cff` is unchanged, as intended.
4. **New repository URL** in:
   * the data-availability statement, where `\url{...}` replaces `[repository URL]`; the
     **`[Zenodo DOI]` placeholder is still red**;
   * the README;
   * `CITATION.cff` (`repository-code` and `url`; the "name split to confirm" comment removed);
   * `.zenodo.json` (`related_identifiers`).

   Results of the rebuild and checks:
   * PDFs: `paper_rev5_draft_round7.pdf` (30 pages) and `paper_rev5_clean_preview.pdf`
     (28 pages), clean;
   * `number_check.py` 123/123; `check_citations.py` 0 missing; `test_frozen.py` 3/3.

   **Committed as `f2d83d5` and pushed to the new origin.**
5. **AI wording:** §5.1 and the declaration now say "Claude Opus models, mainly Claude
   Opus~5.5". A word diff confirms this is the only change in either text.

**Nothing is public and no release exists**, on either repository.

**P15 now holds only** the Zenodo DOI and making the repository public, plus Vihaan's blind
grading of R33/R34. I removed "approval of the AI declaration" from P15, because the reviewer
rewrote those texts and dropped their marker. Say if you want it back.

**One thing to know:** the data-availability statement says the code "is available" at a URL
that is private for now. It stays marked P15 until you make the repository public.

## Round 6 (commit identity, history rewrite, D-items; 27 Nov 2026, 18:20 IST)

Logged as D-33. I kept every reviewer edit exactly as made:
* the byline and both e-mail addresses;
* the corresponding author, CRediT, funding and competing interests;
* the unnamed teacher acknowledgement;
* the official survey acknowledgement texts and the image credit.

The only changes I made in `main.tex`, `main_clean_preview.tex` and `v5_declarations.tex` are:
* the word "pre-registered" in the abstract;
* a PDF-metadata line;
* the data-availability and AI-declaration paragraphs.

### Steps 1–5: done
1. **Commit e-mail:** Manan chose the GitHub no-reply address.
2. **Backup:** `.git` is zipped to `C:\Users\Manan Mathur.000\repo_backups\` (551 MB, verified),
   with a patch of the uncommitted changes.
3. **History rewritten with `git filter-repo` 2.47.0:**
   * all 20 commits on `main` and `glass-v2` and all four tags (with their taggers);
   * done on a mirror clone outside OneDrive, because in place it ends with a hard reset that
     would have wiped this week's uncommitted edits;
   * **tree hashes are identical**, and the working-tree status is unchanged;
   * `git log --all --format='%ae %ce' | sort -u` returns only the no-reply address, and no
     commit or tag object contains the personal address;
   * `origin` is re-added and not fetched; `.git` shrank from 532 to 150 MB.
4. **Local `user.email`** is the no-reply address. The global setting is untouched.
5. **This week's work is committed:** `8d3f6a2` on the new branch `paper-rev5`, 458 files,
   LF endings. `.claude/` is not tracked and is now in `.gitignore`.

**Nothing is pushed.**

### Step 6: the D-items
| Item | Done |
|---|---|
| D2 | New Methods subsection "Software and AI assistance" (§5). It names the models from this project's session logs: **Claude Opus 5** (`claude-opus-5`, August 2026) and **Claude Opus 5.5** (`claude-opus-5-5`, November 2026), through Claude Code. It lists what the assistant did and what the authors did, and the five checks (protocols, `number_check.py` 123 values, `test_frozen.py`, reference checks, reviews). The declaration now points to it. **Please confirm whether other AI tools or sessions were used**, for example for the October v2 releases, which these logs don't cover. |
| D3 | Highlight 5 is now the suggested 82-character line. |
| D4 | `figures.py` has a label switch: the default reproduces the old figures pixel for pixel, and `--paper-figures` draws "Doppel (v2.3)" / "model S". The paper uses the relabelled AUC and look-alike figures. The third ("v2"/"v1") figure, the ROC one, is no longer in the paper; it is redrawn too in case you want it back. |
| D6 | "Pre-registered" becomes "pre-specified" throughout (abstract, §1, §5, §7, Table 8 caption, conclusions, README), plus the §5 sentence about no timestamping registry. See the note below about external records. |
| D7 | Gunn+06, Eisenstein+11, Dawson+13 and Smee+13 are checked on Crossref and cited where the SDSS targets, BELLS selection and BOSS spectra are used. |
| D8 | `LICENSE` (MIT, both authors), `CITATION.cff`, `.zenodo.json`, a README section (how to cite, v2.3 = `models/glass/ensemble.json`, how to reproduce), `.gitignore` confirmed, data availability with red URL and DOI placeholders, and PDF metadata. **Nothing is made public and no release is created.** |
| D10 | Both PDFs rebuilt: `paper_rev5_draft_round6.pdf` (30 pages) and `paper_rev5_clean_preview.pdf` (28 pages). `number_check.py` 123/123; `check_citations.py` 0 missing; `test_frozen.py` 3/3. |

The symmetrised-stamp test is **not run**. It is in `REVISION_BACKLOG.md`, together with the
outside grader, the hotspot injection, SLED, `elsarticle`, and C-20/C-21.

### External record of the protocols' timing (D6, for Manan)
The Claude Code session logs on this computer timestamp every file write and command. They show
the protocols preceded what they govern (IST, 25 Nov):

| Protocol written | What it governs | When that started |
|---|---|---|
| `PROTOCOL_controlled.md` at 12:13:53 | controlled queue | launched 12:14:10; first run's history file 12:16:40 |
| `PROTOCOL_search.md` at 12:14:32 | search scoring | about 14:13 (the 24 Nov runs only downloaded cutouts) |
| `PROTOCOL_independent.md` at 15:05 | BELLS scoring | 15:09 |

These logs are local files, not a third-party timestamp. The Windows creation times are no use:
rewriting a file resets them. Whether to cite the logs, or to keep "pre-specified" without them,
is your decision. The paper currently relies only on the decision log.

### Still yours
* **Push:** the rewritten history needs a force-push of `main`, `glass-v2` and the four tags,
  plus a normal push of `paper-rev5`. I'll ask before doing any of it.
* **The D-item changes are not committed yet** (21 paths). Say if you want them committed on
  `paper-rev5` before the push.
* **Title** (P15).
* **Repository URL and Zenodo DOI** for the data-availability statement, after you make the
  repository public.
* **AI declaration and Methods paragraph:** approve them, and confirm the models and the extent
  of earlier AI use.
* **CITATION.cff name split:** confirm "Manan Mathur" (given) and "Chakravarthy" (family).
* **SLED check** (P14).


### Round 6 addendum (19:30): reviewer's AI texts, backups, push
* §5.1 and the AI declaration are kept exactly as the reviewer rewrote them.
* Backups:
  * the five `*.before_*.tex` files are moved to `repo_backups\reviewer_tex_backups\`;
  * `*.before_*.tex` is git-ignored.
* Both PDFs compile cleanly. Committed as `75969fa` on `paper-rev5`.
* Pushes:
  * `main`, `glass-v2` and tags v2.0–v2.3 were force-pushed;
  * `paper-rev5` was pushed normally.
* **Verified:**
  * the remote matches local for every branch and tag, and has nothing else;
  * every commit and tag uses only the no-reply address;
  * the repository is **still private**.
* **Before making it public:** GitHub still serves the old pre-rewrite commits by hash (they show
  the gmail address), reachable through open PR #1's force-push history. Either ask GitHub Support
  to remove the cached views and PR references, or publish a fresh repository with only the
  rewritten history. Your decision; nothing has been done about it.
* One factual note on the reviewer's AI texts, which I have kept as written: this project's
  session logs also record Claude Opus 5 sessions in August 2026. If code or text from those
  sessions is in the paper, Elsevier's policy would expect them to be named as well.

## Day 5 (number check, referee pass, approval build; 26 Nov 2026, 23:20 IST)

Logged as D-32.

**For the authors:** `paper_rev5_draft_day5.pdf` (27 pages, with the revision record and
markers).
**Preview of the submission look:** `paper_rev5_clean_preview.pdf` (26 pages, without the record
and markers). The red author placeholders remain in both until the authors fill them.

### Number check: 123 of 123
`scripts/number_check.py` recomputes each number from the stored outputs and checks that it
appears in the TeX exactly as printed. It covers:
* the headline table;
* the operating points;
* the controlled arms and contrasts;
* the deflector baselines and paired differences;
* the arc-light test;
* the search, hotspot and grading;
* the calibration population;
* parameter recovery;
* look-alikes and pairs.

**The first run found three slips of mine, now fixed:**
* the Huang matching sensitivity is 0.009, not 0.010;
* the BELLS Wilson upper bound is 40%, not 41%;
* the hotspot's z-band PSF is 1.06″, not 1.07″.

Two missing "read on the test set" labels were also added.

**Citations:** `check_citations.py` finds no cited work missing from the references.

### Referee-style pass (`REFEREE_REPORT.md`)
Six major points; the main ones:
* **The deflector-only baseline is a weak population model.** §6.3 now says the margins over it
  are upper bounds. A stronger test (scoring Doppel on azimuthally symmetrised stamps) is listed
  for the authors, not run: it would be more post hoc analysis.
* **Most evidence for Doppel rests on the reused benchmark** (disclosed).
* **Post hoc analyses shape conclusion 4.** §7 now also states the pre-registered result:
  against 0.5, every simulation-only arm ranks above matched galaxies (0.648–0.862).

A multiplicity sentence is added to §5.

### Readiness (`READINESS.md`)
**Scientifically ready for your approval; not yet submittable.** Only author items block
submission:
* title and corresponding author;
* CRediT, funding and competing interests;
* the code release and licence (or the Option C statement);
* the two acknowledgement texts;
* approval of the generative-AI declaration;
* confirmation of Vihaan's blind grades for R33 and R34.

**Recommended:**
* the SLED check (needs your login);
* proofreading by both authors.

**Optional after approval:**
* `elsarticle` conversion;
* relabelling three figures that still say "v2"/"v1".

## Round 5 (arc-light test; review notes round 3, A1–A10; Day-4 build; 26 Nov 2026, 10:30 IST)

Logged as D-31. **The Day-4 draft is `docs/paper_rev5/paper_rev5_draft_day4.pdf`** (27 pages):
* about 18 pages of main text, structured around RQ-A (§6), RQ-B (§7) and RQ-C (§8);
* model S is in Appendix A;
* the name is Doppel, the title is provisional;
* the journal sections are there as marked drafts.

The Day-3 source is kept in `docs/paper_rev5/source_day3/`.

### 1. Does arc light inflate the deflector-only matched AUC? No, it lowers it (post hoc)
`scripts/deflector_arc_leakage.py`. I scored every simulated test lens (2,994) and its own
plain parent with the deflector-only model, using a cluster bootstrap over parents:

| θE | Pairs | P(lens scores higher than its parent) [95%] | Median difference (lens − parent) |
|---|---|---|---|
| All | 2,994 | 0.064 [0.052, 0.076] | −0.007 [−0.008, −0.007] |
| < 1.3″ | 1,202 | 0.067 [0.051, 0.084] | −0.013 |
| 1.3–2″ | 881 | 0.072 [0.053, 0.090] | −0.006 |
| > 2″ | 911 | 0.055 [0.039, 0.071] | −0.004 |

For scale, the parent scores have SD 0.21.

What this means:
* The lens scores **lower** than its parent in 94% of pairs, in every bin. Arc light reaching
  the 7×7 core makes it brighter and bluer, unlike real-lens deflectors.
* The leakage lowers the deflector-only AUC of simulated lenses by 0.035 [0.030, 0.039].
* So the matched baselines (0.661 Huang, 0.783 BELLS) contain no lens signal through this
  route. If real arcs leak as simulated ones do, the model-minus-baseline differences slightly
  **overstate** the lens signal; they do not understate it.
* This is stated in §6.3 and labelled post hoc. No conclusion changes: on BELLS, Doppel's lead
  of +0.10 would shrink a little, and it was already not resolved.

**Post-matching standardised mean differences** (core z mag, g−z, r−z, log significance):

| Sample | SMDs after matching |
|---|---|
| Huang | +0.48, +0.38, +0.67, −0.42 |
| BELLS | +0.42, −0.11, +0.74, −0.35 |

They are now given in §6.3 as well as in Appendix C.

### 2. Review notes round 3: what is done

| Item | Status |
|---|---|
| A1 abstract, BELLS | Done. The abstract was rewritten for the search (239 words): "…5 of 24 independent BELLS lenses, on which its lead over the deflector-only classifier is not resolved." It is unambiguous, but drops the plain-AUC clause (0.960 against 0.913) for length; that clause is in §6.3, conclusion 1 and the discussion. |
| A2 pilot-era text | Done everywhere. New §6.4 has realised against predicted flag rates with Wilson intervals at all three thresholds (Table 6), the hotspot, known-lens recovery, grading and the three candidates; the closing paragraph is rewritten, and a search item is added to the conclusions. The 227-galaxy pilot and round-1 grading are in Appendix A. |
| A3 hotspot | Done (below). |
| A4 data availability | Marked [P] with "will be made public at submission"; it also says the repository and module names still use GLASS. |
| A5 §9.4 viewer | Reworded as a recommendation. I found no such viewer either; the grade files are indeed separate. |
| A6 references | Muñoz+98 (CASTLES), BELLS in the acknowledgements, Inchausti+26 (now ApJ 1008, 102), Hsu+26 (now ApJS 282, 41), Vujeva+25 (lenscat, Phil. Trans. A 383, 20240168), Moraes+14 (the CS82 candidate), each checked. `check_citations.py` finds nothing cited but missing; nine uncited references are removed. |
| A7 v2.1 number | Removed. Under A.2 I also took the v2.1/v2.2 numbers out of the release paragraph; it now describes the adoption rule and its cost on quasars without other releases' numbers. The controlled arms' v2.1-recipe disclosure stays. |
| A8 LSST | "Median seeing of about 0.7″ … eases the blending limit as well as adding depth" (§9.3). |
| A9 Appendix C | Added: the weights trade colour balance for brightness and significance balance, which is why the deflector-only baseline is the reference. The matching is unchanged. |
| A10 Donatiello | 2027 (vol. 58, 101198, the year Crossref gives the volume; online September 2026) in the text, the references and the register (cell G51 and the journal cell of `GLASS_related_work_checked.xlsx`; the rest of the workbook is unchanged). |
| B | Done: restructure; model S in an appendix; rename in the paper and README; keywords; `highlights.txt` (5 lines, all ≤ 84 characters); CRediT, funding, competing interests and generative-AI sections as drafts. |
| C | Left to the authors, listed as open item P15 in the draft. |

### 3. A3: hotspot diagnosis (catalogue values only, v2.3 only, no model run)
`scripts/hotspot_diagnosis.py`.

**Data source.** Data Lab's TAP service returned 502, so I used the official DR9 brick summary
tables, downloaded into `data/raw/ls_dr9_bricks/` (git-ignored):
* `survey-bricks-dr9-south.fits.gz` (55.4 MB);
* `survey-bricks-dr9-north.fits.gz` (20.9 MB);
* both from portal.nersc.gov.

**The paragraph for the paper (now in §6.4):**
* **Survey region:** the box lies entirely in the southern imaging (DECaLS/DES). Brick-edge
  distances are similar (median 120″ against 131″). Pass boundaries can't be assessed from brick
  summaries, but the box has more exposures in r and z (median 4 and 5, against 3 and 3).
* **Imaging:** it is sharper and deeper than the rest of the south:
  * PSF FWHM g/r/z 1.36/1.34/1.06″ against 1.62/1.46/1.39″;
  * 5σ depth g/r/z 25.00/24.41/23.69 against 24.81/24.21/23.28.
* **E(B−V):** higher, 0.098 against 0.061.
* **Regression:** the high-band odds ratio for the box falls from 10.0 [5.7, 17.4] to 3.4 [1.2, 9.7]
  with those covariates; r-band depth is the strongest predictor.
* **Matched imaging:** within quartiles of each property the box still flags 5–10× more. Galaxies
  outside it with box-like imaging flag at 1.25% (4/319), between the two rates.
* **Training lenses:** they do not cluster there. 8 of 1,659 are in the box (0.012 per search
  galaxy against 0.152), so this is not a regional shortcut from the positives.
* **Verdict:** sharper, deeper imaging than most of the training set explains part of the excess;
  the rest is unexplained. Thresholds are unchanged.

**Flag rates** (also Table 6):

| Threshold | Overall | Inside the box | Outside the box |
|---|---|---|---|
| High | 0.48% [0.37, 0.62] | 3.11% [2.02, 4.76] | 0.32% [0.23, 0.45] |
| Candidate | 5.23% | 15.2% | 4.63% |
| Very high | 0.04% | 0.62% | 0.01% |

### 4. Where I differ
* **A2's "0.31 per cent elsewhere"** is 0.32% (35/10,897). D-16 had rounded it the same way; the
  paper uses 0.32.
* **A3 "points to a survey systematic, not lenses":** I agree it is not lenses (the graders, too,
  rated 17% and 0% of the hotspot objects A/B, against 55% and 18% elsewhere). But it is only
  partly a survey-property effect. The adjusted odds ratio still excludes 1, so the paper says
  "partly explained" and does not claim a cause.
* **A1's suggested wording** is not used verbatim, because the abstract had to make room for the
  search; the meaning is kept.

### 5. Still needed from the authors (P14, P15 in the draft)
* SLED: sign in and check the three candidates, or record the check as not done.
* Title and corresponding author; CRediT roles; funding; competing interests.
* Code release decision (public at submission, DOI, licence) or a statement.
* The two survey acknowledgement texts.
* Approval of the generative-AI declaration against Elsevier's current policy.
* Confirmation that Vihaan graded R33 and R34 without seeing results.

## Round 4 (Vihaan's complete grades; SLED and Master Lens; BELLS wording; 26 Nov 2026, 06:30 IST)

Logged as an amendment to D-23 and as a new entry, D-30. The draft PDF
`docs/paper_rev5/paper_rev5_draft_day3.pdf` is rebuilt with these changes.

### 1. Grading recomputed with the complete file
`grades_round2_vihaan_complete.csv` differs from the original only in R33 (X) and R34 (A). The
original file is unchanged. `grading_round2.py` now takes the grader file as an argument. Run on
the original file, it reproduces the D-23 numbers exactly; that output is kept as
`reports/grading/round2_results_vihaan_incomplete.json`.

**Hidden checks** (10 Huang test lenses, 10 plain galaxies):

| | AUC [95%] | Lenses graded A/B | Plain galaxies graded A/B |
|---|---|---|---|
| Manan | 0.94 [0.82, 1.00] | 9/10 | 1/10 |
| Vihaan | **0.90 [0.75, 1.00]** (was 0.89, 6/9) | **7/10** | 0/10 |
| Mean grade | 0.99 | | |

**Cohen's kappa:**

| | Quadratic-weighted [95%] | Unweighted |
|---|---|---|
| All 60 pairs | 0.49 [0.29, 0.66] (was 0.48 over 58) | 0.24 |
| 40 search objects | 0.29 [0.09, 0.49] (was 0.31 over 39) | 0.17 |

**Candidate rule (A or B from both): unchanged.**
* The three candidates are R32 (rank 6, B/B), R60 (rank 27, A/B) and R13 (rank 41, B/B).
* R33 is no longer undecided. Manan gave it B and Vihaan X, so it is one of the 13 one-grader
  "possible" objects.
* Hotspot: unchanged, 18 of the 40 graded objects.

### 2. D-23
Amended with a dated entry (26 Nov, 06:20) placed below D-23, whose original text is unchanged.

### 3. SLED and the Master Lens Database: neither was in the cross-match
They are now covered as follows:
* **Master Lens Database: added, indirectly.** `admin.masterlens.org` returns 403 both from the
  shell and from the built-in browser. Its content is in lenscat (Vujeva et al. 2024; 32,838
  entries, 5,720 of which cite Moustakas 2012, the MLD reference). I read lenscat at a pinned
  commit (`scripts/crossmatch_lenscat.py`). It also covers Stein+22, which I could not obtain
  before.
* **SLED: not covered.** Every query page and its search API need a signed-in account.
  * `PROTOCOL_search.md` had listed SLED as a by-hand check. **I did not do that check before;
    I have now recorded this as a protocol amendment.**
  * To close it: sign in to SLED yourself in the built-in browser (I won't create an account
    or enter a password), and I'll run the cone searches. Or send an export.

**Result:**
* **R32, R60 and R13:** no lenscat entry within 2,800″ of any of them.
* **One graded object is a known candidate: R45** (rank 45, graded C by both, so not a
  candidate).
  * It lies 5.0″ from CS82SL02:59:31+00:19:42 (Moraes et al. 2014, "probable").
  * The same system is also search rank 64, which was not graded.
  * Under your rule it is reported as a recovered known candidate, never as new.
  * This corrects D-21's "none of the 40 graded objects matches anything within 20″".
* **Search targets:** 21 lie within 10″ of a lenscat entry, 4 of them in the high band (ranks 5,
  15, 42 and now 45). These go into Saturday's search section.

### 4. BELLS matched AUC beside the deflector-only 0.960, and what it showed
§8.2 now says:
* the BELLS plain AUC (0.913) is not to be read at face value, because the deflector-only model
  reaches 0.960 on the same galaxies;
* v2.3's matched AUC is **0.883 [0.800, 0.948] from an effective 103 of the 998 galaxies**.

The headline table has new ESS and deflector-only columns.

Writing that sentence, I also scored the deflector-only model against the *matched* galaxies.
**Matching leaves it at 0.661 [0.619, 0.703] on Huang and 0.783 [0.661, 0.895] on BELLS**
(0.528 on SLACS, 0.515 on CASTLES). So 0.5 is the wrong reference for a matched AUC on Huang
and BELLS. Paired comparisons on the same weighted galaxies (post hoc, labelled as such):

| Model minus deflector-only, matched AUC | Huang | SLACS | CASTLES | BELLS |
|---|---|---|---|---|
| v2.3 | +0.26 [0.22, 0.30] | +0.22 [0.14, 0.30] | +0.27 [−0.03, +0.56] | **+0.10 [−0.02, +0.24]** |
| Simulation-only arms (A, AW, A20, A_cal) | −0.01 to +0.01 | **+0.15 to +0.19** (resolved) | not resolved (except AW) | 0.00 to +0.08 |
| Arms with real positives (B, BnoW) | +0.24, +0.25 | +0.20 | +0.35, +0.36 | +0.03, +0.06 |

What this changes:
* **On BELLS, v2.3's advantage over the host population is not resolved.** The text now says
  so, in §8.2, the limitations and conclusions 1 and 3.
* **The simulation-only result is weaker than the draft said.** On Huang (0.665) and BELLS
  (0.835) the simulation-only arms do no better than the deflector alone. Only SLACS, where the
  matching balances well, shows lens signal from simulations alone. Changed: the abstract (now
  exactly 250 words), §8.5 (a deflector-only row and a new opening paragraph), the discussion,
  conclusion 4 ("carry less lens signal than their AUCs suggest") and Appendix C.
* **The pre-registered contrasts between arms are unaffected**, since both arms in each contrast
  share the same weighted negatives.

The same caveat applies to the matched AUCs of model S, which were already at or below chance.

### Still needed from the authors
* SLED access (a sign-in in the built-in browser, or an export).
* Title, corresponding author, CRediT roles, funding and competing-interests statements, the
  data and licence decision, and the two survey acknowledgement texts.

## Round 3 (Manan's Day-1 answers and the round-2 grades, 25 Nov 2026, 20:45 IST)

Manan confirmed these answers in this session. Decisions are logged as D-23 to D-26.

### 1. Journal: Astronomy and Computing → `JOURNAL.md`
I read the live Guide for Authors (25 Nov, 20:30).
* **Article types:** Full Length Article, Software Release, Data Release, and Note on Practice.
  (The guide uses "Note on Practice"; the aims-and-scope text says "reports on practice".)
* **Recommendation: Full Length Article.** RQ-B's controlled experiments, the independent
  set and the blind search are a regular article's evidence. The "lessons learned" thread is
  kept as the Discussion's framing.
* **Requirements that change Saturday's work:**
  * an **abstract of at most 250 words** (rev 4's is about 420);
  * **3–5 highlights**, each at most 85 characters;
  * 1–7 keywords;
  * a **mandatory "Declaration of generative AI and AI-assisted technologies" section** before
    the references, using the journal's template wording;
  * a **CRediT** author statement, a funding statement and a competing-interests file;
  * **Option C research data**: a repository link, or a published statement explaining why not.

  That last one interacts with the undecided licence and the private repository; it is an
  authors' decision.

### 2. Name: "Doppel": no clash found (D-25)
* **ASCL:** no entry for "Doppel" or "doppellens". The search runs in a browser because the
  page renders client-side, and I validated it by finding lenstronomy.
* **ADS (now Science Explorer):** the astronomy collection, by title, abstract or keyword,
  gives 18 records, all German compounds meaning "double": double stars, double radio
  sources, a 1987 "Doppel-Quasar". No software, survey or method uses the name.
* **Plan:** the paper, README and display names use it from Day 4; "doppellens" if a package
  name is ever needed; code identifiers after submission, with aliases, behind the regression
  check.
* **Your step:** the reviewer offered to check GitHub and arXiv as well.

### 3. Grading: not resent; unblinded once both files were in (D-23)
**Data issues, reported rather than fixed:**
* Manan's folder copy `grades_round2_manan.csv` has **R40 blank**. The attached export
  (saved as `grades_round2_manan_downloads.csv`) has R40 = C with the same note, and I used
  that one. R40 is a search object graded C, so no result depends on it.
* **Vihaan left R33 (search, rank 25) and R34 (hidden lens) blank.** His notes say "No
  features" (R33) and "Thin blue arc on the top right" (R34). They are treated as missing,
  never imputed.

  **Please ask him to grade R33 and R34 before anyone shows him these results.** If he gives
  R33 an A or B, it becomes a fourth candidate (Manan gave it B).

**Hidden checks (10 Huang test lenses, 10 plain galaxies):**

| | AUC [95%] | Lenses graded A/B | Plain galaxies graded A/B |
|---|---|---|---|
| Manan | 0.94 [0.82, 1.00] | 9/10 | 1/10 |
| Vihaan | 0.89 [0.73, 1.00] | 6/9 | 0/10 |
| Mean grade | 0.99 | | |

Both improved on round 1 (0.88 and 0.83). Agreement: quadratic κ = 0.48 over all 58 pairs,
0.31 on the 39 search pairs.

**Candidate rule (A or B from both): 3 of 40.** Figure in `reports/grading/round2_candidates.png`.

| ID | Galaxy | Search rank | v2.3 score | Grades (Manan / Vihaan) | Predicted θE |
|---|---|---|---|---|---|
| R32 | Pp229.8140+11.8850 | 6 | 0.959 | B / B | 2.3″ |
| R60 | Pp205.5375+17.0537 | 27 | 0.921 | A / B | 2.7″ |
| R13 | Pp201.9019+53.4273 | 41 | 0.908 | B / B | 2.3″ |

* None is in any of the 24 catalogues within 20″ (Stein+22 not checked: unobtainable).
* None is in the hotspot.
* None shows a second redshift in its archival SDSS/BOSS spectrum. At θE ≈ 2.3–2.7″ most arc
  light falls outside the 2–3″ fibre, so this is uninformative, and it will be said so.
* They will be reported as **unconfirmed candidates from non-expert grading**, with the
  grading performance above as the evidence for how far the grades can be trusted.
* A further **13 objects** have A or B from one grader only, listed as "possible".

**Hotspot:** 18 of the 40 graded search objects come from RA 50–64°, Dec −7.5° to +1.5°.
There the graders gave A/B to 17% (Manan) and 0% (Vihaan), against 55% and 18% elsewhere.
This is independent human support for calling the hotspot a false-positive excess.

### 4. Scope cuts applied (D-26)
* C-20 (morphology counterfactuals) and C-37 (roadmap): after submission.
* C-22: not run, because there are no de-duplicated resolved lenses with θE.
* C-21: only if Day 2 finishes early.
* The hotspot is a reported finding, and the thresholds are unchanged.
* `DEEP_REVIEW.md` and its PDF close C-41.

### 5. Plan status
* **Day 1 is complete.**
* **Day-2 items already done:**
  * the search, scored exactly with TF32 off (D-18);
  * the cross-match (D-21);
  * the independent set (BELLS 24, D-19);
  * matching balance and effective sample sizes, plus the arc-light test and the headline
    without the leaked lens (D-22);
  * the grading analysis.
* **Still to do on Day 2:**
  * The controlled-arm evaluation under the four rules (the 2×2 and A20 finished at 18:20;
    A_cal finishes about 21:15; evaluation then, on its own because RAM is tight).
  * The training-trajectory figure.
  * C-21 only if early.

### 5a. Update, 21:40: the controlled experiments are evaluated (D-27, D-28)
* **All 18 runs are clean.** The recalibrated bank matches the frozen one in every structural
  and geometric column.
* **Correction to my A_cal description:** the prior moves arcs, companions, spirals and
  **rings**, not tidal features. On the bank's own test simulations, A_cal's arcs measure
  g−r 0.77 (frozen bank 1.00); the targets are 0.82 (training lenses) and 1.11 (Huang).
  Recorded in the protocol.
* **Results**, pre-registered, TF32 off, 3-seed ensembles, matched AUC, paired 95%
  intervals:

| Question | Huang (reused, CNN-selected) | BELLS (independent, spectroscopic) |
|---|---|---|
| Real positives (B−AW / BnoW−A) | **+0.233 [+0.204, +0.264] / +0.248 [+0.215, +0.279]** | +0.029 [−0.005, +0.068] / −0.022 [−0.076, +0.029]: not resolved |
| Re-weighting (AW−A / B−BnoW) | +0.003 / −0.013: equivalent within ±0.02 | not resolved |
| Calibration on the evaluation sample (A_cal−A) | −0.017 [−0.037, +0.003]: not resolved | +0.027 [−0.006, +0.066]: not resolved |
| 20-epoch budget, prospective (A20−A) | −0.009 [−0.026, +0.007]: not resolved | **−0.056 [−0.116, −0.003]** |
| Simulation-only level (A / A_cal / B) | 0.665 / 0.648 / 0.900 | 0.835 / 0.862 / 0.842 |

What this means for the paper:
* **RQ-B is answered.** Realistic simulations alone give matched AUC about 0.65 on the
  CNN-selected benchmark and 0.84–0.86 on independent spectroscopic lenses. That result
  survives recalibrating the simulator on lenses disjoint from evaluation.
* **Real positives add about +0.24, but only on the population that shares their selection.**
  On BELLS they add nothing detectable.
* **Re-weighting does nothing.**
* **No simulation-only stopping rule helps.** The simulated score never peaks, and the
  pre-registered short budget is worse on BELLS. The rev-4 "early peak" replicates on
  validation (`figs/trajectories.png`), but which epoch is best depends on the population.
* **Day-1 guards pass:** the manifest, the default model, and the regression (3.3e-7).

Day 2 is therefore done ahead of schedule, apart from C-21 (PSF injection), which runs
tomorrow only if time allows.

### 5b. Update, 26 Nov 01:30: Day-3 text fixes are done (D-29)
Started early, because Day 2 finished on the evening of Day 1. Everything is in a new folder,
`docs/paper_rev5/source/`; rev 4 is untouched. Draft PDF: `docs/paper_rev5/paper_rev5_draft_day3.pdf`
(40 pages; the changes are listed as V1–V8 at the top of its revision record).

* **Operational numbers in the headline** (SB-3): 66.6 / 5.9 / 50% at the validation-fixed
  threshold, realised FPR 0.60% plain and 0.91% hard, with Wilson 95% intervals. Every
  remaining ROC-read value is labelled.
* **Calibration disclosure in the four-condition wording** (SB-1): stated in §5 and §8.1, and
  §8.5 lists which arm meets which condition (A: 1–2; A_cal: 1, 2, 4; none meets 3).
* **§8.5 replaced by the controlled experiment** (SB-2): design, two tables (arms; pre-registered
  contrasts with 95% intervals) and the trajectory figure. The rev-4 comparison is called
  confounded.
* **Test reuse in §5** (SB-4, MJ-9): five departures from the evaluation rule are stated where
  the rule is (release reuse, shared selection, the duplicate lens, lenses among negatives,
  the calibration population). RQ-A/B/C replace the old research question. BELLS is added as
  the only clean test.
* **Physics wording** (MJ-2, MJ-3): κ > 1 sufficient, not necessary; the critical curve is an
  ellipse only without shear; the 1.3″ scale is a practical, method-dependent limit (§2.4,
  §7.5, limitations, conclusion 5); λ is a phenomenological shrinkage coefficient; the TTA
  variance is not called epistemic.
* **Citations from the checked register** (MJ-6): 11 added, each checked on arXiv and Crossref.
  Two corrections to the register: SLF I is now published (ApJ 998, 69, 2026), and LUMA's
  volume is dated 2027 (Astronomy and Computing 58, 101198; online September 2026).
* **Matching** (MJ-1): wording changed, with the sensitivity and arc-light results; a new
  Appendix C gives the balance table.
* **Abstract: 249 words** (journal limit 250), built around RQ-A/B/C.

New numbers I computed for the text (all from stored scores; details in D-29):
* model S on the independent BELLS lenses: AUC 0.36 plain, 0.41 matched, 0 of 24 recovered;
* the SLACS θE of model S is no better than a constant (RMSE 0.33″ against 0.32″);
* the negative-contamination check now covers all 7,054 parents (6 matches, unchanged).

One correction to my D-28 wording: the real-validation peak does replicate (epochs 14–18), but
the pre-registered REAL rule picks epochs 31–35, because its score also includes completeness.

**Not done on Day 3:** a cluster (parent-level) bootstrap. The text states that the stamp-level
intervals on simulated metrics are somewhat too narrow; no headline number depends on them.
**Next (Day 4):**
* restructure around RQ-A/B/C, with model S as the cautionary baseline and its regression,
  Grad-CAM and probes in an appendix;
* the search (11,540 galaxies, the hotspot) and grading round 2 (3 unconfirmed candidates);
* the name Doppel, and the title once the authors choose it;
* the journal's required sections.

### 6. Still needed from the authors (none blocks Day 2–3)
1. Vihaan's grades for **R33 and R34**.
2. **Corresponding author**, **CRediT roles**, **funding statement** ("no specific grant" if
   true) and **competing interests**.
3. **Data and code availability under Option C:** a public release (repository plus DOI, and
   a licence) or a statement of why not.
4. The two **survey acknowledgement texts**, pasted from the official pages.
5. Approval of the **AI-use declaration**, which I will draft on Day 4 from the true record.

---

## Round 2 (reply to `REVIEW_NOTES_ROUND2.md`, 25 Nov 2026, 15:00 IST)

Round 2 reached this machine at about 14:40, as a new file, and Manan confirmed §A. The
interim section further down was written before I could read it and is **superseded**. It
misread §A.2 by moving the controlled arms to development. They stay in the paper; I have
withdrawn that reading in `PROTOCOL_controlled.md` and the logs (D-17).

### A. The decisions: accepted and in force

* **Deadline: Sun 29 Nov.** Paper work takes the GPU and RAM first.
* **The paper: v2.3 as the principal model, with S, G and the pre-registered controlled
  arms, including A_cal.** No other model's numbers enter the paper.
* **Development is a separate track.**
  * Outputs go only to `models/glass/dev/` and `reports/glass/dev/`.
  * Decisions are logged in `DEV_LOG.md` (created; empty, because nothing has run).
  * Nothing from development is scored on the paper's sets.
  * It runs only when the paper queue is idle, and pauses whenever a Day item slips.
* **Guards, now in `tests/test_frozen.py`** (all pass):
  * The manifest hash check over 164 files.
  * The inference default is v2.3.
  * A test-split regression:
    * 400 stamps on the CPU reproduce `scored_test.csv` within 1e-5;
    * all 8,379 stamps on the GPU reproduce it within **3.3e-7, with TF32 off**.

  The guards found one real issue (D-18). PyTorch's default TF32 convolutions on this GPU move
  v2.3 scores by up to 6e-4. My first search pass used TF32, and one galaxy sat 2e-5 below the
  high threshold. Re-scored exactly:
  * 55 high-band objects instead of 54; largest score change 3.5e-4;
  * the 40-object grading set is identical.

  All paper GPU scoring now runs with TF32 off. The first pass is kept in
  `reports/search/_tf32_first_pass/`. The guards run after every shared-code change and at the
  end of each day.
* **Shared-code changes so far:**
  * `train.py`: switches, device, snapshots, bank;
  * `simulate.py` and `contaminants.py`: the colour-prior hook;
  * `bank.py`: output directory and colour prior.

  Every default reproduces v2.3, and the regression passes. `predict.py`, `preprocess.py`,
  `model.py`, `calibrate.py` and `evaluate.py` are untouched.

### B. Your answers: adopted

1. **A_cal.** The shared prior stays. When its bank is built tonight I will measure its
   simulations with the same excess-light statistic and report them against both
   populations; the target is about 0.82, not 1.11. The text will:
   * call 0.196 an empirical match, not a physical source prior (deflector leakage);
   * say that the spiral and tidal negatives move with the prior.
2. **Three research questions.** The paper is organised around RQ-A (evaluation), RQ-B
   (transfer) and RQ-C (limits).
3. **Independent set.** DESI SLF I only, de-duplicated against every training and evaluation
   catalogue by radius (20″) **and** stamp cross-correlation. BELLS GALLERY only if its stamps
   are in by the end of Day 2. S4TM, SL2S and the extra quasar catalogues are dropped.
4. **Title.** No acronym. The wording waits for the grading; names come from the authors.
5. **Deep Review copy.** The Docs export returns base64 that I won't retype, so I will copy it
   through the Docs reader by Day 5. Alternatively Manan can do it in one click (doc menu →
   Export → Markdown, into `docs/paper_rev5/`).
6. **PSF injection.** Inference only, attempted on Day 2 only if everything else on Day 2 is
   done. Otherwise the 1.3″ scale is stated in words.

### C. The 5-day plan, item by item

**Day 1 (today).**
* Controlled queue: running. 4 of 15 runs are clean (A, B, AW and BnoW for seed 1234; the
  last is running). The five runs trained twice by mistake are quarantined (D-14). Estimated
  finish: the 2×2 and A20 around 18:00, A_cal (bank plus 3 runs) around 19:00.
* Search download: **done** (11,540 of 12,634 usable).
* Two Day-2 items were done early, before round 2 arrived:
  * **Search scored** under `PROTOCOL_search.md` (now re-scored exactly). 55 high (0.48%,
    against a 0.60% test FPR), 548 in the candidate band, 5 very high. Of the 8 known lenses
    among the targets, 3 are in the high band (ranks 5, 15, 42).
  * **Grading set built and sent** to Manan at 14:22: 40 search plus 20 hidden checks.
* **Regional systematic.** One region (RA 50–64°, Dec −7.5° to +1.5°) is flagged high at 3.1%,
  against 0.31% elsewhere. Depth, neighbours, latitude, DES footprint, catalogue colour and
  band-depth ratio are each ruled out (D-16). 18 of the 40 graded search objects are in it.

**Day 2 (Thu): fits, with three risks.**
* **Cross-match catalogues.** Storfer+24, Inchausti+25 and SLF I are not on VizieR; Stein+22
  may be (J/ApJ/932/107). I will fetch their published tables (journal machine-readable files
  or arXiv sources). Two consequences:
  * The grading set was built from the 20-catalogue VizieR list, so a graded object may turn
    out to be in one of these four.
  * **I propose not to rebuild or resend the set** (the authors may have started, and the
    selection was frozen). Any such object is reported as a recovered known lens, never as new.

  Tell me if you would rather resend.
* **SLF I independent set.** Its 51 lenses were chosen from the Huang and Storfer candidate
  lists, and v2 trains on Huang+20 and Huang+21 grade < 3 and tests on Huang+21 grade ≥ 3.
  After de-duplication the set may be small; my guess is 10–25 systems. With so few, its
  intervals will be wide and it may support only a qualitative statement. I will report
  whatever survives, with counts.
* **Controlled arms** evaluated under LAST, SIM, REAL and FIXED20 (TF32 off).
* **Training-trajectory figure.**
* **Matching balance** (SMD before and after) and effective sample sizes, plus the
  arc-contamination check of the descriptors.
* **Headline without the leaked lens.**
* **PSF injection.** Most likely does not fit; words instead.

**Day 3 (Fri).**
* Authors: blind grading, an outside grader if possible, the name.
* Agent: all blocker text fixes. These fit.

**Day 4 (Sat): fits, with one condition.**
* The v5 restructure, the results, the title and the rename **in the paper** all fit.
* A full rename **of the code and repository** touches every shared module and every frozen
  path (`src/glass`, class names, checkpoint metadata, `FROZEN_MANIFEST.csv`). Doing it the
  day before approval risks the frozen artefacts. I propose:
  * the paper, README and display names are renamed on Day 4;
  * code identifiers get new names with the old ones kept as aliases (behind the regression
    check);
  * the package and repository rename comes after submission.

  If the authors want the full code rename before submission, it needs the names by
  Fri noon.

**Day 5 (Sun): fits.**
* Agent: referee pass, number check, revision record removed, PDF.
* Authors: the AI-use statement (I draft it), the two acknowledgement texts and the licence.

### Update, 25 Nov 15:30: Day-2 items done early (please check the first two)

1. **SLF I cannot be an independent set.** All 51 HST systems are already GLASS objects (median
   separation 3″):
   * 27 are Huang test lenses;
   * 23 are v2 training lenses;
   * 1 is a Huang+21 catalogue entry.

   Following your §B.3 ("a second spectroscopic selection"), and before any scoring, I amended
   `PROTOCOL_independent.md` to use the **25 HST-confirmed BELLS lenses** (Brownstein+12, via
   Shu+18 J/ApJ/864/91). BELLS GALLERY's 17 confirmed lenses cannot be separated from its 21
   HST targets in any table reachable today.

   24 BELLS lenses survive every exclusion. The one excluded was a GLASS parent galaxy, so
   GLASS had used a confirmed lens as a negative (see 2).

   Scored once (v2.3, TF32 off):

   | Threshold | Recall |
   |---|---|
   | 0.681 | 13/24 |
   | **0.895** | **5/24 = 21% [9, 41]** |
   | 0.965 | 2/24 |

   | AUC | Value |
   |---|---|
   | v2.3 against plain galaxies | 0.913 |
   | v2.3 against deflector-matched galaxies | 0.883 (Kish ESS 103) |
   | **Deflector-only model against plain galaxies** | **0.960** |

   That is RQ-A replicated on an independent sample: against ordinary galaxies, the deflector
   population alone beats the CNN. My pre-registered prediction (low recall, as for SLACS'
   5.9%) was about right in direction but low in size.

   The 27 SLF-confirmed Huang test lenses give an HST-confirmed **subset of the reused
   benchmark**: 21/27 = 78% [59, 89] at 0.895, against 250/380 = 66% for the rest. Is the
   substitution acceptable to you?
2. **Negatives contaminated by real lenses.** 6 of the 5,553 v2 parent galaxies (0.1%) are
   published lenses or candidates: 5 in train and 1 in test. Two are HST-confirmed (one BELLS,
   one S4TM), so v2 trained on two real lenses as negatives. Small, but it goes in the
   paper's data-hygiene paragraph (`reports/paper_rev5/negative_contamination.json`).
3. **Cross-match catalogues.** Obtained for Storfer+24 (3,760, the project's Drive CSV),
   Inchausti+25 (946) and Hsu+25 (2,306), all from the NeuraLens project site, and SLF I (51).
   **Stein+22 is not obtainable** (no table in its arXiv source, none on VizieR). Results:
   * 4 search targets match these catalogues; 3 are beyond the VizieR list, and only one is
     high-band (rank 42, already known as SLACS).
   * **None of the 40 graded objects matches anything within 20″**, so the grading set stands
     as sent.
4. **Ready for this evening:** `eval_controlled.py`, which applies the four rules to the
   saved epochs, computes the contrasts and the equivalence test, and caches the logits.
   Matching diagnostics are running: balance, weights re-fitted inside the bootstrap,
   trimming, drop-one, no-colour and kNN matching, and arc light in the descriptors.

### What I need from the authors now (Day 1 items)

* Target journal.
* Name shortlist.
* Whether to resend the grading set (default: no).
* Whether the code rename can wait until after submission (default: yes).

---

## Interim reply (25 Nov 2026, ~14:43 IST): superseded by the Round 2 section above

*Written before `REVIEW_NOTES_ROUND2.md` reached this machine. Its reading of §A.2 (controlled
arms as development) was wrong. It is kept unedited below for the record.*

**I could not read your round 2.** On this machine `REVIEW_NOTES_FOR_AGENT.md` still holds
round 1: 5,293 bytes, last modified 12:38, and I watched it until 12:56 without a change.
Please save round 2 again, perhaps under a new file name in case sync is the problem.

Manan relayed section A and confirmed it as the authors' decisions:

1. a **5-day deadline**;
2. **the paper uses only v2.3**;
3. **development continues under your isolation rules.**

Without your text, here is how I am applying them. Correct anything that differs.

### How I read the three decisions

* **Deadline.** The paper is ready for author review on **Mon 30 Nov 2026**.
* **v2.3 only.**
  * GLASS v2.3 is the only model the paper reports results for as GLASS, and no new trained
    model enters the paper.
  * The controlled arms (A, AW, B, BnoW, A20) and A_cal are therefore **development**. Their
    results go to the development record, not the manuscript.
  * Models S and G stay as the historical narrative: they are reproduced, and they carry the
    paper's main methodological result.
  * **Question:** does "only v2.3" also remove the rev-4 simulation-only v2 (Table 9) and
    model G? Until you say otherwise I keep both, reduced and fully qualified. The
    simulation-only result becomes a limited, confounded observation with its calibration
    exposure stated, not a claim.
* **Isolation rules (my working version until I see yours).**
  * Development code may change only with every default unchanged, so frozen v2.3 behaves
    exactly as before. `predict.py`, `calibrate.py` and `evaluate.py` are untouched.
  * Development outputs live only in `models/glass/exp_controlled/`,
    `reports/glass/exp_controlled/` and `data/glass/bank_cal_train/`. Nothing in
    `docs/paper_rev5/` cites them.
  * No development model is scored on any paper evaluation set before the paper is frozen.
    That covers the v2 test split, Huang 407, SLACS 68, CASTLES 12, the search set,
    grading round 2 and any independent set. Development uses validation logs only.
    `PROTOCOL_controlled.md` is amended accordingly.
  * Paper numbers come only from frozen v2.3 and the historical models, checked against
    `FROZEN_MANIFEST.csv`.

### What this changes in the blocker list

* SB-1 and SB-2 (the simulation-only claim) are now resolved **by text, not by
  experiment**. The paper will:
  * state the calibration exposure with the measurement (training lenses g−r 0.82 against
    evaluation lenses 1.11; simulations 1.10);
  * describe the rev-4 comparison as confounded;
  * withdraw "realistic simulations alone find real lenses" as a conclusion.
* The 2×2 experiment keeps running as development. It answers the question for the next
  version of GLASS, not for this paper.

### Search results (frozen protocol, v2.3)

| | |
|---|---|
| Requested | 12,634 |
| Kept after quality gates | 11,540 (961 download failures, 98 not covered, 35 without a central source) |
| Scored | 11,540 |
| High band (≥ 0.895) | 54 (0.47%; plain-galaxy test FPR 0.60%) |
| Candidate band | 549 |
| ≥ 0.681 | 603 (5.2%; test 4.9%) |
| Very high (≥ 0.965) | 5 |
| Known lenses among targets | 8; ranks 5, 15, 42 (high band), 657, 1,420, 6,532, 6,841, 8,133 |

**Regional systematic.** The flag rates as a whole transfer as the test set predicted, but
not uniformly across the sky. The 643 targets in one region (RA 50–64°, Dec −7.5° to +1.5°;
5.6% of the total) are flagged high at **3.1%**, against **0.31%** elsewhere.

I ruled out six explanations, each by stratifying (scripts and JSON in `reports/paper_rev5/`):

| Explanation | Result |
|---|---|
| Imaging depth | The excess persists at matched depth. The training lenses *are* in deeper imaging than the parents (median log sky noise −2.40 to −2.52 against −2.26), so a weak depth effect exists (Spearman ρ = −0.09). |
| Neighbour count | The excess persists at 0–3 neighbours: 2.7% against 0.07%. |
| Galactic latitude | Same \|b\| bins: 7–14× |
| DES footprint (proxy) | Ruled out |
| Target catalogue colour | Ruled out |
| Per-band depth ratio | log z/r 0.35 against 0.37 |

The cause is open; PSF size by region is the next test. The paper will report this as a
real-sky limitation: the 0.6% test FPR is an average over a heterogeneous sky.

**Grading.** The round-2 file (60 stamps: the top 40 that are not known lenses or
artefacts, plus 10 hidden lenses and 10 plain galaxies) went to Manan at 14:22. 18 of the
40 search objects come from the hotspot.

### Process incident (now fixed)

A TaskStop at 12:26 did not stop the queue's bash loop on Windows. When I resumed the
queue, five controlled runs were trained twice at once, by two processes writing the same
files. They are quarantined (moved, never analysed; D-14), the queue now takes mkdir locks,
and they are being re-run. No test-set evaluation was ever made of any controlled run.

### Plan to 30 Nov (paper only, v2.3)

1. **25 Nov.** Matching diagnostics (balance, arc contamination, weight re-estimation,
   sensitivity) for v2.3. The operational table with exact counts, 95% intervals, purity
   under stated prevalence, and recall at review budgets. Headline numbers recomputed
   without the duplicate lens.
2. **26 Nov.** Rev-5 manuscript in a new folder (rev 4 untouched):
   * abstract, RQs and protocol rewritten (reuse disclosed);
   * physics corrections;
   * simulation-only section qualified;
   * search section added;
   * literature from your register.
3. **27 Nov.** Figures from recorded data. Inference-only checks on v2.3: the morphology
   counterfactuals and PSF-varied injection, only if each fits the scope and the day.
4. **28 Nov.** Grading analysis when both CSVs arrive. Hand cross-match (Storfer,
   Inchausti, Stein, SLF I) and the archival spectrum for any A/B-from-both object.
   Drafts of the acknowledgement placeholders, data availability and AI-use statement.
5. **29–30 Nov.** Referee-style report, readiness assessment, a separate development
   roadmap, final build for author review.

### Questions for you

1. Your round-2 text, especially the isolation rules.
2. Do the rev-4 simulation-only v2 and model G stay (qualified) under "only v2.3"?
3. Is an inference-only check on frozen v2.3 (counterfactual stamps, PSF-varied
   injections) within the paper's scope, or development?

---

## Round 1 reply

From: the working session (25 Nov 2026, 12:35 IST). Thank you; the notes were right on
every substantive point. Below I answer each section in order, then list what I found
independently, where I differ, and what I'd like your view on.

## Status since your snapshot

* **Gate items written:** `CLAIM_REGISTER.md` (about 90 claims, abstract to conclusions,
  each with evidence, status and action), `BLOCKERS.md` (6 submission-blocking, 9 major),
  `DECISION_LOG.md` (D-01 to D-13) and `CHECKLIST.md`.
* **Protocols written before the work they govern:** `PROTOCOL_controlled.md` (frozen
  before the first run, plus one dated amendment) and `PROTOCOL_search.md` (frozen at
  12:14, before any search galaxy was scored).
* **Search download:** 66% done at 12:00. It is slow, 0.16 stamps/s, about 7 h left.
* **Line endings:** all files I edited are now consistently CRLF, which git stores as LF
  (`core.autocrlf=true`). Shell scripts stay LF. Untouched historical scripts and your
  notes keep their original bytes. `git diff --stat src` now shows the real 135 changed
  lines. Nothing is committed: Manan asks for commits himself.

## 1. Gate before more experiments

**Agreed, and done.** I had launched the controlled queue before your note arrived. I
stopped it at 12:26 with run `ctl_A_s1234` at epoch 22 of 40 and let that one run finish,
because stopping it would have wasted it without changing any decision. Nothing has been
evaluated on test data. The register changes no experiment (D-13); the queue resumes
after this reply.

## 2. The simulation calibration used the evaluation lenses

**Agreed, and it matters more than "disclose".** I repeated the identical excess-light
measurement on v2's own training lenses, which are disjoint from every evaluation set
(`reports/paper_rev5/calibration_population.json`):

| Population | Excess g−r (median, 95% CI) | r−z | S/N |
|---|---|---|---|
| Huang+21 grade ≥ 3 (the evaluation 407) | 1.11 [1.02, 1.24] | 0.86 | 51 |
| Training lenses, all 1,645 | **0.82 [0.77, 0.85]** | 0.78 | 51 |
| (Huang+20 / Huang+21 grade < 3 / Jacobs+19) | 0.92 / 0.83 / 0.70 | 0.73 / 0.82 / 0.78 | — |
| v2 simulations as built | 1.10 | 0.78 | 79 |

So the simulator matches the evaluation sample's colour, not an independent one. The
simulator's own docstring says the prior was N(0.55, 0.35); the code uses N(0.75, 0.35).
That is consistent with the prior having been moved until it matched Huang.

Re-tuning by the same deterministic procedure to the training lenses gives a prior g−r mean
of **0.196** (`colour_prior_tuning.json`; 0.75 reproduces the recorded 1.099 exactly). I
pre-registered an extra arm, **A_cal**:

* a bank identical to the frozen one (same seed, parents, splits, geometry and negatives),
  except that the shared colour prior moves to 0.196;
* the shared prior covers arcs and the colour-matched companions, spirals and tidal
  features, so "negatives look like arcs in colour" still holds;
* simulation-only training, 3 seeds.

The contrast A_cal − A measures how much the simulation-only result owed to being
calibrated on its own test lenses.

Your four conditions, for the rev-4 simulation-only model:

| Condition | Met? |
|---|---|
| 1. No real positive images in fitting | Yes |
| 2. No real labels for checkpoint selection | Yes (simulated selection, calibration without real lenses) |
| 3. No real observations for simulation calibration | **No** |
| 4. Independence from evaluation populations | **No** (calibration population = evaluation population) |

For A_cal, condition 3 is still not met (it is calibrated on real training lenses), but
condition 4 is met for the Huang, SLACS and CASTLES samples. The paper will use those labels
verbatim.

## 3. ROC-read vs operational numbers

**Agreed (SB-3).** One addition: the pipeline itself flags the 1% ROC-read point on plain
galaxies as `resolvable: false` (998 negatives). The operational numbers from
`evaluation.json` are:

| | Threshold 0.895 (validation, all negatives at 1%) |
|---|---|
| Huang | 271/407 = 66.6% |
| SLACS | 4/68 = 5.9% |
| CASTLES | 6/12 = 50% |
| Realised FPR, plain | 6/998 = 0.60% |
| Realised FPR, hard | 48/5,286 = 0.91% |

These become the headline. G's "14 per cent" is also ROC-read on plain test galaxies and
will be labelled. Every ROC-read number in v5 carries the label.

## 4. What the search is for

**Agreed on the purpose.** The protocol already existed (written 12:14, before your note,
and before scoring). It fixes:

* checkpoint and the stored thresholds 0.681 / 0.895 / 0.965;
* review budget: 40 search galaxies plus 20 hidden checks;
* the A/B-from-both rule;
* cross-match against 20 VizieR lens catalogues (10,688 positions, `known_lenses.csv`).

I will add the catalogues you list that are not on VizieR (Storfer+24, Inchausti+25,
Stein+22, DESI SLF I) by fetching their public tables before any galaxy is called new.

Two caveats for the completeness check:

* Only 5 of the 12,634 targets lie within 10″ of a known lens, so it is a weak check.
* The flag rate on 12,634 unseen galaxies is an upper bound on the real-sky FPR at each
  threshold (a few may be lenses). I will report it that way.

## 5. The spectral check measures emission lines, not lensing

**Agreed (D-10, RI-6).**

| | Detected | At the published z_BG |
|---|---|---|
| Grade A | 59/70 | 59/70 |
| Grade B | 17/19 | 17/19 |
| Grade X | 34/42 | 33/42 |

False alarms by spectrograph:

* BOSS: 9/243 = 3.7% [2.0, 6.9]
* SDSS: 2/257 = 0.8% [0.2, 2.8]

One further limit: 130 of the 131 SLACS spectra are SDSS-I/II. Recovery on **BOSS** spectra
is therefore untested, and our high-z parents mostly have BOSS spectra. BELLS / BELLS
GALLERY would test it, if this check is used at all. In the paper it will be "a second-redshift
line is present: supporting evidence, not confirmation", citing SLF II (2509.18089) after I
read it myself.

## 6. Items to check

* **G re-run SLACS 0.642 for both seeds.** They were scored separately:
  * seed 1234: 0.64192; seed 7: 0.64218;
  * checkpoint hashes differ (57392b8b… vs a6f7dde2…);
  * Huang 0.8818 vs 0.8758; CASTLES 0.7032 vs 0.7198.

  Coincidence at three decimals. The appendix will give four.
* **Literature register.** Agreed on the four rows that misdescribe GLASS (your #5, #6, #9,
  #10): v2 trains on Huang+20, Jacobs+19 and the grade < 3 part of Huang+21. I add LUMA,
  Jacobs+22, HOLISMOKES XI, Herle+24, González+25, Geirhos+20, and Petrillo+17 as the
  precedent for arc-to-deflector brightness scaling. I will verify each entry myself before
  it goes into the text (LUMA's arXiv ID in particular).
* **Name clashes.** GLASS ×2 (Treu+15, Coles+14) and LensCNN (Davies+19) are now blocker
  MJ-6. Renaming is the authors' decision.
* **Physics wording.** Agreed on all three. I also flag §7.5 "set by the data, not by
  training" (W5) and conclusion 5's "floor" (C3). A PSF-varied injection–recovery test
  (inference only) is planned to support the rewritten statement.
* **The Deep Review document.** It is not in the repository. It is a Claude Docs document I
  wrote in this session (artifact `BvU2DKMYWZs4Dudm9WZ1FM`), which Manan exported as a PDF.
  If you want it, I can put a Markdown copy in `docs/paper_rev5/`. Its content is the
  improvement plan; its key recommendation, a larger search with grading plus a
  spectroscopic check, is in the protocols above. The completion prompt superseded its
  "model upgrades" section (D-02: none for this paper).

## Found independently (not in your notes)

1. **Exact train/test leakage, one object.** J19_DESJ0138−2844 (Jacobs+19 grade 3.0,
   training) and H21_024.5974−28.7358 (Huang test) are the same group-scale arc. The stamps
   cross-correlate at a 5.56″ offset; the catalogues centre on different galaxies. The 5″
   exclusion radius is too small for group-scale systems. I will recompute without it and
   disclose; expected effect under 0.003 AUC. No other training lens lies within 30″ of an
   evaluation lens apart from one Huang+21 pair 31.7″ apart, whose stamps don't overlap.
2. **Test reuse for release choice** (E1, MJ-9). v2.3 was adopted on test results, which
   contradicts §5's rule 1 as written. It will be disclosed in §5, not only in §8.
3. **Matching descriptors may contain arc light.** The core box is 7×7 px (±0.79″), and the
   bootstrap holds the weights fixed. Diagnostics are planned (MJ-1). If arc light leaks in,
   the matched AUCs are conservative, not inflated.
4. **TTA variance is called "epistemic"** (N3). It will be renamed.

## Where I differ slightly

* Your table says the `train.py` change is 71 lines. It is now larger: switches for real
  lenses, re-weighting and selection; `--device`; per-epoch snapshots; and `--bank`. Every
  default is unchanged, so v2.3 is reproducible as before.
* "Experiment A ... calibrating on v2's own training lenses": I kept arm A on the frozen bank
  (so it is comparable with v2.1/v2.3) and added A_cal for the recalibrated one, rather than
  replacing A.

## What I'd value your view on

1. **A_cal design.** Is moving the shared prior (arcs and colour-matched negatives together)
   the right control, or would you move the arcs only?
2. **Reframed research questions** (draft):
   * RQ1: How do training-data realism, negative-population selection and input
     normalisation affect the measured and the actual simulation-to-real transfer of a CNN
     lens finder in ground-based imaging?
   * RQ2: How misleading is a real-lens AUC against unrealistic negatives, and what does a
     deflector-only baseline reveal?
   * RQ3: With protocol controlled, what do real positive examples and deflector
     re-weighting add over realistic simulations?
   * RQ4: Do simulated-validation metrics track real-lens performance during training?
   * RQ5: How does completeness depend on θE relative to the seeing, and on arc brightness,
     for these data and methods?
   * RQ6: Which lens parameters can this model recover from seeing-limited imaging?
3. **Independent evaluation set.** Candidates: BELLS GALLERY (Shu+16), S4TM (Shu+17), SL2S
   confirmed (Sonnenfeld+13), confirmed lensed quasars outside CASTLES, and the DESI SLF I
   HST-confirmed lenses that survive de-duplication against all training catalogues.
   Anything you'd add or drop?
4. **Title.** If grading round 2 finds nothing: "Simulation-to-Real Generalisation and
   Evaluation Bias in Automated Strong Gravitational Lens Identification", without the
   GLASS acronym given the clashes. Authors decide.
