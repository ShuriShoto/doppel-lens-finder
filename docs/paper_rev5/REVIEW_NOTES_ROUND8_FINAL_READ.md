# Review notes, round 8: full read of the clean preview (27 Nov 2026)

I read the whole of `paper_rev5_clean_preview.pdf` (28 pages), including the appendices, and checked a sample of numbers by hand.

**Checked and correct.** Everything in this list agrees with the stored outputs or the literature:
- the SIE deflection (eq. 4), checked against a numerical solution;
- the purity figures (eq. 7);
- the asinh mapping of a 10σ feature to 0.52;
- the mass-error RMS ratio √(4+3σ²) = 2.02;
- ⟨√q⟩ = 0.82 and the sign change at q = 0.67;
- the 1.2 mag and "four times" realism figures;
- the deflector-baseline differences (+0.26, +0.18, +0.05, +0.31, +0.35/0.36, +0.20);
- the BELLS completeness figures;
- the hidden-check counts (9/10 and 1/10; 7/10 and 0/10);
- the hotspot grading fractions (17/0 and 55/18 per cent), recomputed from the grade files and the answer key;
- Jacobs et al. (2019), 399 probable or definite lenses from 7.9 M sources, against the VizieR ReadMe;
- the 111 GB storage figure and the throughput figures.

The page layout is clean.

Apply these. Each is small, and none changes a result.

**F1 (§1, end of "From inspection to learned classifiers").** "In all of them a network trained largely on simulations…" contradicts Table 1, where Huang et al. (2021) trains on real lenses. Write "In most of them".

**F2 (§1).** "CMU DeepLens (Lanusse et al., 2018) introduced deep residual networks (He et al., 2016)" reads as if they invented ResNets. Write "brought deep residual networks (He et al., 2016) to lens finding".

**F3 (§1).** Delete the parenthetical "(1′′ = 4.85 µrad; …)" and keep the Dey et al. citation. It is out of place in this journal.

**F4 (§3.4).** Delete the sentence "An early version of the pipeline scaled arcs to the sky noise; by the project's notes (no log of that run survives) it reached an AUC of 0.958 on simulations and 0.325 on real lenses." It is an unverifiable number with no log, the paper does not need it, and a referee will question it.

**F5 (§3.4, Fig. 2 caption).** "Its arcs were bluer than any real arc" overstates a comparison of medians. Write "far bluer than real arcs (median excess g − r of −0.11 against +1.11)". In the Fig. 2 caption, replace "synthetic companions bluer than any real galaxy" with "synthetic companions far bluer than real arcs".

**F6 (§3.4 / §3.5).** §3.4 says "the 1,645 real training lenses"; §3.5, Table 2 and §6.4 say 1,659. Reconcile the two numbers in one clause, e.g. "the 1,645 of the 1,659 with a measurable excess". Use whatever the true reason is.

**F7 (§6.4, Candidates).** The review budget is "the 40 highest-ranked" galaxies, yet the text names ranks 41 and 45. Add one clause where ranks first appear: search ranks count every search galaxy, including those excluded from review as known lenses or artefacts.

**F8 (§7, "Real training positives help…").** The text says the arms with real positives exceed the deflector-only model on the quasars by 0.35–0.36, "all resolved", while §6.3 says v2.3's +0.27 on the same 12 quasars is not resolved. Recheck the quasar contrast and give its paired interval in the text. If it is not resolved, say so.

**F9 (conclusion 4, §9.1).** "No higher than the deflector-only baseline" should read "not resolvably higher than the deflector-only baseline". The point estimates on BELLS are +0.05 higher.

**F10 (§7, end of the calibration paragraph).** "The data-order difference between the two banks is a minor additional confound." This is unexplained. Add a clause saying what differs, or delete the sentence.

**F11 (§7, stopping rule).** "Eight of the nine simulation-only runs": name the arms (A, AW and A_cal, three seeds each), since A20 is excluded.

**F12 (§1, Open problems, item 2).** Move the Geirhos et al. (2020) citation to "Shortcut learning", where it belongs, rather than leaving it on the quoted phrase.

**F13 (GPU, Appendix A.2 against §9.3).** A.2 says the original ablation ran on an RTX 4050 laptop GPU; §9.3 times Doppel on an RTX 4060 Laptop GPU, which is what `PROTOCOL_controlled.md` records. Manan will confirm whether these were two machines. If they were, add "a different laptop" to A.2.

Then rebuild both PDFs, rerun `number_check.py`, `check_citations.py` and `tests/test_frozen.py`, commit, and push to the private origin. Nothing public, no release.

## F13 resolved (28 Nov)
Manan says only an RTX 4060 was ever used. The summary of the original ablation run records says RTX 4050 (see revision 4, R-items). The two cannot be reconciled from here, and the GPU model affects no result. So: in Appendix A.2, replace "on an RTX 4050 laptop GPU with PyTorch 2.11" with "on a laptop GPU with PyTorch 2.11". Do the same wherever else the current rev5 source names the 4050. Keep "RTX 4060" in §9.3, where it was measured this month. Record this in the decision log.
