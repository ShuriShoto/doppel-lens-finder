# Submitting "Doppel" to Astronomy and Computing

- **Package date:** 4 December 2026
- **Checked against:** the official Guide for Authors, https://www.sciencedirect.com/journal/astronomy-and-computing/publish/guide-for-authors
- **Corresponding author and submitter:** Vihaan Kshirsagar
- **Publishing model:** subscription (no fee)

## A. Before you click submit

| # | Item | Status |
|---|---|---|
| 1 | Both authors read the final PDF and `for_review/Doppel_changes_vs_Manan_28Nov.pdf` (blue = added, red = removed). The author list and order cannot change after acceptance | **To do (both)** |
| 2 | In the submission system, fill in the competing-interests declarations tool and choose "I have nothing to declare". Upload the Word file it produces; `declaration_of_interest.docx` is a ready backup with the same content | **To do (Vihaan)** |
| 3 | Figures 5 and 6 are still below the journal's minimum width (see C). Fine for first submission; replace before acceptance | **At revision** |
| 4 | Update the date in `cover_letter.txt` if you submit after 4 December 2026 | If needed |
| 5 | Optional: cross-match the 3 candidates against the Euclid DR1 ECLIPSE catalogue | Optional |

Done:
- Address confirmed (Heritage Avenue, near Sector 58, Gurugram 122102).
- AI declaration kept in its current form, plus one clause for the graphical abstract.
- Cover letter dated, with the school sentence kept.
- Spell check done.
- DOIs added: 83 of 93 references. The other 10 have none (conference papers, old A&A articles, a web page) or could not be confirmed.
- Graphical abstract made.

## B. What to upload (all files in this folder)

| Submission item | File(s) |
|---|---|
| Manuscript (LaTeX source) | `manuscript/doppel.tex` and `manuscript/elsarticle.cls` |
| Figures (one file each) | `manuscript/figures/`: Figure_1.pdf, Figure_2.png, Figure_3.pdf, Figure_4.pdf, Figure_5.png, Figure_6.png, Figure_A1.png, Figure_A2.pdf, Figure_A3.png, Figure_A4.png |
| PDF, to compare with what the system builds | `manuscript/doppel.pdf` (31 pages) |
| Highlights | `highlights.txt` (5 bullets, each ≤85 characters) |
| Graphical abstract | `graphical_abstract/graphical_abstract.tif` (3070 px wide, 600 dpi) or `.pdf` |
| Cover letter | `cover_letter.txt` (paste or upload) |
| Declaration of interest | Word file from the declarations tool, or `declaration_of_interest.docx` |
| Supplementary material | `supplementary/run_statistics.json`, `supplementary/aggregate_runs.py`; captions in `supplementary/README.txt` |

Do not upload:
- `for_review/` (only for the two of you).
- `graphical_abstract/graphical_abstract.py` (the script that drew it; kept for the record).
- `graphical_abstract/graphical_abstract.png` (a preview).

## C. Figures: what changed and what is left

- **Figures 1, 3 and 4** are now vector PDFs, rebuilt from the repository's own plotting code and stored results. They are identical to the previous versions at any size, so they meet the resolution rule.
- **Figures 2, A1, A3 and A4** already meet 300 dpi at the width they are printed.
- **Figure 5** (the three candidates) is 1488 px wide; it needs ≥1616 px at its printed width.
  - Manan can re-export it on his computer, which has the image stamps: in `docs/paper_rev5/scripts/fig_candidates.py`, change `dpi=160` to `dpi=400`, run it, and replace `Figure_5.png`.
- **Figure 6** (model S completeness) is 1938 px wide; it needs ≥2244 px.
  - Its plotting script is not in the repository. Whoever made it should re-save it at 300 dpi or more, or as a PDF.

## D. Step by step in the submission system (Vihaan)

1. On the journal's ScienceDirect page, click **Submit your article**. Sign in with vihaankshirsagar@gmail.com and link your ORCID.
2. Choose the article type **Full Length Article**.
3. Enter the authors in this order:
   - Manan Mathur Chakravarthy
   - Vihaan Kshirsagar (corresponding)

   The affiliation for both is Heritage International Xperiential School, Heritage Avenue, near Sector 58, Gurugram 122102, Haryana, India.
4. Paste the title, abstract and the 6 keywords from the PDF.
5. Upload the files in B, choosing the matching item type for each.
6. Fill in the declarations tool and upload the Word file it produces.
7. Funding: none. Data: the GitHub repository and the Zenodo DOI 10.5281/zenodo.24634626.
8. SSRN preprint offer: optional, and both authors must agree.
9. Suggested reviewers, if asked:
   - Pick people you have never worked with, for example C. Jacobs, R. Cañameras, A. Herle, J. González or A. More.
   - Take their email addresses from their latest papers.
10. Confirm the declarations: original work, not under review elsewhere, approved by both authors.
11. Check every page of the PDF the system builds, then submit.

## E. After submission

- **Review:** the editors screen the paper first, then it goes to at least two reviewers. The review is single-anonymised: reviewers see your names, but you do not see theirs.
- **Revision:** reply to every point and upload the higher-resolution Figures 5 and 6.
- **Acceptance:**
  - Vihaan gets the publishing agreement by email; choose **subscription**.
  - If either of you is under 18, ask the editorial office how they handle the agreement.
- **Proofs:** check them carefully. References are reformatted to journal style at that stage.
- **Code archive:** keep GitHub and Zenodo matching the published version. Make a new Zenodo release for any change.

## F. Changes from Manan's 28 Nov version (all marked in the changes PDF)

- **New citations:** Euclid DR1 ECLIPSE catalogue (Lines et al. 2026), in §1 and Table 1; DR1 network-bias study (Vincken et al. 2026), in §10.3.
- **Authors and affiliation:** Vihaan is the corresponding author; CRediT adds Investigation for Vihaan; the affiliation now has a postal address.
- **Model G:** §6.2, §10.1 and Conclusion 2 note that its matched AUC of 0.66 equals the deflector-only baseline. The baseline re-run also gives 0.50.
- **Ablation records:** the Table A.2 caption now says TPR@1% is read from the ROC curve. The run summary is supplementary material, and §10.5, Appendix A.2 and Data availability are updated to match.
- **Appendix layout:**
  - "Appendix Appendix" removed.
  - Tables and figures numbered per appendix.
  - Appendix B has text, and its tables come before Appendix C.
- **References:**
  - Hunter (2007) moved into alphabetical order.
  - DOIs added to 83 references.
  - Rojas et al. (2022) title corrected to "Search of strong lens systems in the Dark Energy Survey using convolutional neural networks", which Crossref confirms for A&A 668, A73.
- **AI declaration:** adds "and to plot the graphical abstract from the article's results"; §5.1 has a matching clause.
- **Figures:** files renamed Figure_N; Figures 1, 3 and 4 are now vector PDFs.
- **Single file:** the manuscript is one `doppel.tex`.
