# Review notes, round 3: the Day-3 draft (26 Nov 2026)

From the review session. I reviewed `paper_rev5_draft_day3.pdf` (built 26 Nov 00:50 UTC, 40 pages) in full. These notes are for the Day-4 build. As before, the authors decide; if a note is wrong, say so in `AGENT_REPLY.md`.

**No new analysis is requested except item A3**, which is needed before the search can be written up.

## Overall

The Day-3 text fixes landed well:
- §8.5 and Tables 10–11 match D-28.
- §8.2 already has the arc-leak and balance diagnostics.
- Conclusions 1–7 match the evidence.
- The deflector-only baseline is now the reference throughout.
- The physics wording is fixed.

Most of what remains is **stale pilot text**: the paper still says the search and grading have not happened. Most of the rest is small.

## A. Fix in the Day-4 build

**A1. Abstract, BELLS sentence.** "its lead against matched galaxies is not resolved" reads as the deflector-only model's lead. On matched galaxies it is v2.3 that leads (+0.10 [−0.02, +0.24]). Suggested wording: "On BELLS a deflector-only classifier outranks the network against ordinary galaxies (0.960 against 0.913), and against matched galaxies the network's lead over it (0.10) is not resolved."

**A2. Replace every pilot-era statement with the search results.** All of these must change, not only §8.6:

| Where | Current text | Replace with |
|---|---|---|
| §8.6 and the Fig. 19 caption | 227-galaxy pilot, 11 above candidate threshold | The 11,540-galaxy search and round-2 grading |
| §10.3 *Evaluation*, last sentence | "the 227 held-out galaxies are too few to test [thresholds]" | Compare realised and predicted flag rates (below) |
| §10.3 *Observations*, last sentence | "found no candidate … has not yet produced a discovery" | Three candidates graded A/B by both authors, unconfirmed |
| §10.4, first paragraph | "Two things are needed … a search at scale … visual grading" | Both are done. What remains is grading by an experienced outside grader and spectroscopy. |
| §10.4 | κ = 0.31 | κ = 0.49 overall, 0.29 on search objects |
| Closing paragraph after the conclusions | "A search … grading … are the steps between this validation and a discovery" | Rewrite from the results |
| Conclusions | (no search item) | Add an item for the search: realised false-positive rate, hotspot, 3 candidates |
| §6.5, Table 2 row, §3 (lines ~326, 353, 992–1002) | 227 held-out galaxies | Keep only as model S's pilot, or move it to the appendix with the rest of model S |

**A realised-against-predicted check for RQ-A.** The validation-fixed high threshold (0.895) was set to flag 0.60 per cent of plain test galaxies. The search flagged 55 of 11,540 (0.48 per cent): about 3.1 per cent inside the hotspot and 0.31 per cent elsewhere. This is the paper's first measurement of the false-positive rate on ordinary galaxies, and it can be stated plainly.
- Give Wilson intervals.
- Do the same at 0.681 and 0.965.

**A3. The hotspot needs a diagnosis before it is written up.** It covers RA 50–64°, Dec −7.5° to +1.5°. The high-band rate there is 3.1 per cent against 0.31 per cent elsewhere, and it holds 18 of the 40 graded search objects. **None of the three candidates is in it** (R32 RA 229.8, R60 RA 205.5, R13 RA 201.9). That points to a survey systematic, not lenses.

Please check, inside the box against outside, using catalogue or header values only. No retraining, and no development model may touch these galaxies:
1. PSF FWHM per band.
2. Depth.
3. E(B−V).
4. Whether the region is DECaLS or BASS/MzLS, and whether it is near a brick or pass boundary.
5. The density of Huang 2020/2021 training lenses in the box. If the training lenses cluster there, the network may have learned a regional shortcut. That would be a selection-sharing finding and belongs under RQ-A.

Report what you find in one paragraph. Give the false-positive rates with and without the box. If nothing explains it, say so.

**A4. Data availability is currently false.** It says the code and checkpoints "are available at" the GitHub repository, but the repository is private. The repository name also contains "GLASS". Until the authors decide, mark it as a [P] item with the wording "will be made public at submission". This is an author decision (see C).

**A5. §9.4 describes software I cannot find.** It describes a viewer that preserves channel order, has an adjustable stretch, and shows θE with both uncertainty components. I found no such code: the grading page from `make_offline_grading.py` is blind and shows no θE. Either:
- point to the code, or
- reword the passage as a recommendation, e.g. "we recommend that candidates be presented with …".

The sentence about storing reviewer decisions separately is true: the grade CSVs are separate files.

**A6. Missing references.** Check each one against Crossref or the publisher, as in V7.
- **CASTLES** is used but never cited. Cite the CASTLES database; Muñoz et al. (1998) is the usual reference.
- **BELLS** is missing from the Acknowledgements list of samples used.
- **Inchausti et al. (2025)** and any catalogue used to check the candidates (lenscat, Vujeva et al. 2024, if used) are needed once the cross-match is described.

**A7. A v2.1 number is still in the paper.** §10.3 says calibration error 0.022 "against 0.011" for v2.1. Under decision A.2, give only v2.3's 0.022. Keep the sentence saying that the controlled arms use the 40-epoch v2.1 recipe, because that disclosure is needed.

**A8. §9.3, LSST.** "Seeing-limited in the same regime" understates LSST. Its median seeing (about 0.7″) is much better than DR9's (about 1.2–1.3″), so it also eases the blending limit of RQ-C, not just depth. One clause fixes this.

**A9. Appendix C / Table 16.** Weighting enlarges the r − z imbalance for the Huang sample (+0.33 → +0.67) and for BELLS (+0.35 → +0.74). Add one sentence saying that the weights trade colour balance for brightness and significance balance, and that this is why the deflector-only baseline, not 0.5, is the reference. Do not change the matching now: that would move headline numbers post hoc.

**A10. Donatiello et al.** Use the year on the Crossref record (vol. 58, 101198), and use the same year in the register and the text.

## B. Already planned, so only a reminder

- Day-4 restructure around RQ-A/B/C, with model S in an appendix. Aim for about 30 pages; 40 is long for A&C.
- Rename and title.
- Journal sections (Highlights, Keywords, CRediT, Funding, Competing interests, Declaration of generative AI use) are all still absent.
- The abstract is at 249 words, and the search must fit into it. Cut model-S detail to make room.

## C. Author items. The agent should not decide these.

1. Title and corresponding author.
2. CRediT roles, funding and competing interests.
3. Code: make the repository public at submission, with a Zenodo DOI and a licence (MIT or BSD-3). Rename it after submission, keeping the old URL redirecting.
4. Paste the Legacy Surveys and SDSS-IV acknowledgement texts.
5. Read Elsevier's current generative-AI policy and approve the declaration wording.
6. SLED: sign in and check the 3 candidates, or record the check as not done.
7. Confirm that Vihaan graded R33 and R34 without seeing anyone's results.
