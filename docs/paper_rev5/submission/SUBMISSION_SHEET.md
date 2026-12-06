# Submission sheet: text to copy into the journal's forms

Journal: Astronomy and Computing (Elsevier). Article type: **Full Length Article**.
Check the journal's live Guide for Authors once more on the day you submit.

## Files to upload

Everything except the graphical abstract comes from the 4 December package, `../submission_dec6/`. Its `SUBMISSION_GUIDE.md` has the full list. The older files in this folder (`Doppel_manuscript.pdf`, `Doppel_source.zip`, `cover_letter.txt`) are the 28 November versions, with the first author as corresponding author. **Do not upload them.**

| The form asks for | Upload this file |
|---|---|
| Manuscript (LaTeX source) | `../submission_dec6/manuscript/doppel.tex` and `elsarticle.cls` |
| Figures | the ten files in `../submission_dec6/manuscript/figures/` |
| PDF, to compare with what the system builds | `../submission_dec6/manuscript/doppel.pdf` (31 pages) |
| Cover letter | `../submission_dec6/cover_letter.txt` (dated 4 December) |
| Highlights | `../submission_dec6/highlights.txt` |
| Declaration of interest | `../submission_dec6/declaration_of_interest.docx` |
| Graphical abstract | **Choose one.** `graphical_abstract.tiff` in this folder (3070 x 1227 px, 600 dpi; the one `number_check.py` checks), or `../submission_dec6/graphical_abstract/graphical_abstract.tif` (3070 x 1559 px, 600 dpi) |
| Supplementary material | `../submission_dec6/supplementary/run_statistics.json` and `aggregate_runs.py` |

## Title

Doppel: how CNN strong-lens finders are fooled by look-alikes and lens galaxies, and how to test for it

## Authors

1. Manan Mathur Chakravarthy. Given names: Manan Mathur. Family name: Chakravarthy. E-mail: manan.m.chakravarthy@gmail.com
2. Vihaan Kshirsagar (corresponding author, as in the 6 December manuscript). Given name: Vihaan. Family name: Kshirsagar. E-mail: vihaankshirsagar@gmail.com

Affiliation for both: Heritage International Xperiential School, Heritage Avenue, near Sector 58, Gurugram 122102, Haryana, India

## Abstract (247 words; limit 250)

Convolutional neural networks (CNNs) are the standard tool for finding strong gravitational lenses, but the scores used to validate them can measure something other than lens finding. We test this with two CNN lens finders for SDSS-selected galaxies in DESI Legacy Surveys imaging. The first, trained only on simulations, ranks 407 imaging-selected lens candidates with an area under the ROC curve (AUC) of 0.74 against its own simulated negatives but 0.50 against real galaxies matched in deflector properties; a deflector-only classifier scores 0.90 on the first test. The second, Doppel, trained on realistic simulations, real galaxies and real lens candidates, reaches a matched AUC of 0.922, 0.26 above the deflector-only classifier, and recovers 66.6 per cent of the candidates at a validation-fixed threshold, though lenses with Einstein radii below about 1.3 arcsec are largely missed. On 24 independent BELLS lenses its lead over the deflector-only classifier is not resolved. A pre-specified retraining experiment shows that real training lenses add about 0.24 only on the sample sharing their selection, and that realistic simulations alone beat the deflector-only baseline only on SLACS lenses. In a search of 11,540 unseen galaxies that threshold flags 0.48 per cent, near the 0.60 per cent predicted, but 3.1 per cent in one region of sharper, deeper imaging; grading by both authors yields three unconfirmed candidates. We recommend three checks: a deflector-only baseline on the same negatives, a test sample that does not share the training selection, and realised flag rates on unseen sky.

## Keywords (6; limit 7)

strong gravitational lensing; convolutional neural networks; simulation-based training; model evaluation; selection effects; DESI Legacy Imaging Surveys

## Highlights (5; each at most 85 characters)

- A simulation-trained lens finder's AUC fell from 0.74 to 0.50 against real galaxies
- A deflector-only classifier, not 0.5, is the reference for a matched real-lens AUC
- Real training lenses help only on test lenses found the same way (+0.24 AUC)
- On independent BELLS lenses the network does not resolvably beat the deflector model
- False-positive rate on 11,540 new galaxies matched tests, except in one sky region

## CRediT roles

- Manan Mathur Chakravarthy: Conceptualization, Methodology, Software, Investigation, Data curation, Resources, Visualization, Writing – original draft, Writing – review & editing, Project administration.
- Vihaan Kshirsagar: Conceptualization, Investigation, Validation, Formal analysis, Visualization, Writing – original draft, Writing – review & editing, Project administration.

## Funding

This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors.

## Declaration of competing interest

The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

## Data availability

Choose the option saying the data and code are deposited in a repository, and give:
- Repository: https://github.com/ShuriShoto/doppel-lens-finder
- Archived version cited in the paper: https://doi.org/10.5281/zenodo.24634626 (release v2.3-paper.1)

## Generative AI

If the form asks whether generative AI was used: **yes**. Statement, as in the manuscript:

During the preparation of this work the authors used Claude (Anthropic; Claude Opus models, mainly Claude Opus 5.5), through the Claude Code agent, to update the analysis code, to run and analyse the experiments, to check and revise the manuscript, and to plot the graphical abstract from the article's results, as described in Section 5.1. After using this tool, the authors reviewed and edited the content as needed and take full responsibility for the content of the published article.

## Statements the form will ask you to confirm

- The work is original, is not published and is not under consideration elsewhere.
- Both authors have approved the manuscript and agree to its submission.
- Figures showing Legacy Surveys images carry the credit the licence requires (it is in the Acknowledgements).
