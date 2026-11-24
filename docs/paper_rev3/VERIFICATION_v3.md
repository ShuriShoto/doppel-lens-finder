# Verification of GLASS paper, revision 3 (17 Nov 2026)

> **Correction, 22 Nov 2026.** The first version of this report said that several results were
> produced with separate code on the co-author's machine. That was an inference from file names
> in the draft's margin notes, not something established. Manan reports that there is no separate
> code, only the repository that was shared. Since then:
> - the catalogue run, all nine invariance probes and the calibration figures **reproduce** from
>   this repository, 60 of 60 values (`docs/paper_rev4/scripts/reproduce_model_s.py`);
> - the ablation runs, Grad-CAM maps, GPU timings and web application have **no known source**
>   in the repository. This says nothing about whether they were run, only that they cannot
>   currently be traced.
>
> **Cosmology settled, 24 Nov 2026 (error 11):** the authors chose flat ΛCDM with H0 = 70,
> Ωm = 0.3 for the paper, the IA and the code. J0037−0942 is now 2.94 × 10¹¹ M☉ (published
> 2.95 × 10¹¹, Auger et al. 2009, same cosmology); the SLACS median ratio is 1.102.
>
> **Update, 22 Nov 2026, evening:** the default is now **GLASS v2.3** and paper revision 4
> reports it (`docs/paper_rev4/SECTION8_v2.3_CHANGES.md`). The v2.2 note below is history.
>
> **Update, 22 Nov 2026:** the repository's default model is now **GLASS v2.2**: the same
> recipe, trained for 60 epochs instead of 40.
> - The checks below verified the draft's v2 numbers against **v2.1**, which the draft
>   reports. v2.1 is archived in `models/glass/v2.1/` and `reports/glass/v2.1/`, and those
>   checks still hold for it.
> - 60 of the 117 §8 checks give different values under v2.2. They are listed in
>   [`SECTION8_v2.2_CHANGES.md`](SECTION8_v2.2_CHANGES.md), with the two ways to keep the
>   paper and the repository consistent.
> - Paths below that point to `reports/glass/` or `models/glass/` for v2 numbers now mean
>   the `v2.1/` subfolders.

Every quantitative claim in `GLASS_paper_v3.pdf` (source: `GLASS_paper_v3_source.zip`) was
checked against this repository using three methods:

1. **Result files in the repo:** `reports/*.json`, `reports/*.csv`, `reports/glass/evaluation.json`,
   `models/glass/ensemble.json`, `data/manifest.csv`, the training logs and the catalogues.
2. **Recomputation from the shipped checkpoints:** `models/lens_cnn_detect.pt`, `models/lens_cnn.pt`
   and the v2.1 ensemble. This covers numbers the paper cites but the repo never stored:
   thresholds, the completeness panels, matched pairs, correlations, the blind search, and the
   spread across the D4 views.
3. **Re-running the paper's own `analysis.py`** on the saved predictions.

Figures were compared byte-for-byte with repo outputs where possible. Otherwise they were
checked by eye against the underlying data.

**Verdict:**
- The v2 section (§8) is correct number for number: 114 of 117 checks pass, and the other three
  are rounding or the wording listed below.
- The model-S numbers that come from this repo are correct.
- There are **eleven errors to fix**, listed below. One of them is substantive: the
  2.47-versus-2.52 amplification.
- Seven of the paper's own open items (P-numbers) can now be closed.
- The ablation, Grad-CAM and GPU timings cannot be verified from this repository, because it
  holds no code or run records for them (see the correction at the top).

---

## 1. Errors to correct

| # | Where | Paper says | Should say | Evidence |
|---|---|---|---|---|
| 1 | §6.4, network on SLACS (Fig. 11b text) | RMSE 0.36″ | **RMSE 0.33″** (0.333) | `reports/literature_verification.json` → `rmse_arcsec` 0.3328, n = 62, r = 0.188. Converting conventions (θ/√q) gives 0.52″, not 0.36″, so 0.36 matches no computation. |
| 2 | §2.3 eq. (10) discussion; §6.4 "RMS amplification … is 2.47" | 2.47 called the RMS ratio; "the slope is a theorem" | The **RMS ratio is 2.52** (0.4132 / 0.1638) against 2.02 predicted. **2.47 is the least-squares slope through the origin**, which for ΔM/M = 2ε + ε² equals 2 + Σε³/Σε², above 2 because of the positive tail. The conclusion (a heavy positive tail) stands. | `src/analysis/cosmology.py::verify_error_amplification` fits a slope; `analysis.py` itself prints a ratio of 2.53. |
| 3 | §3.1 | "Of 6,000 returned galaxies, 1,501 passed the quality gates … a further 227" | 1,600 of the 6,000 were sampled and downloaded, of which 1,501 passed (94%). 250 further, disjoint galaxies were downloaded for the search set, of which 227 passed. | `download_cutouts --galaxies 1600 --search-set 250` (METHODS.md, RESULTS.md, `.gitignore`). Closes **P2**. |
| 4 | §3.2 | "Published SIE radii exist for 63 of them" (them = the 68) | 63 of the **70** grade-A systems; **62 of the 68** in the test set. | Catalogue plus manifest join. Closes **P8**. |
| 5 | Table 12 (training settings) | Regression checkpoint 60 / 12 | **70 / 18**, seed 1234 (both checkpoints) | `reports/train_log_hetero.txt` (70 epochs logged), HANDOFF.md lines 333–334. Closes part of **P10**. |
| 6 | §4.5, §6.1, Fig. 6 and Fig. 14 captions | no-TTA 1% threshold "0.791" | **0.792** (0.79173) | `reports/evaluation.json` → `threshold_at_1pct_fpr_on_val`; recomputed identically. |
| 7 | §8.1 | "six procedural look-alikes (… saturated star or point source)" | **seven**: spiral, ring, tidal feature, edge-on disc, merger, saturated star, point source | `src/glass/contaminants.py::KINDS`; bank composition in `data/glass/bank/summary.json`. |
| 8 | §7.2 | deflector brightness "\|ρ\| < 0.1" in both classes | positives ρ = 0.07, negatives ρ = −0.11 (not significant, p ≈ 0.1); write "\|ρ\| ≤ 0.11, not significant" | Recomputed with central significance as the brightness measure. |
| 9 | Fig. 10 caption (file `fig9b.png`) | left panel is "scatter" | The left panel plots **RMS**, which includes the bias. Either relabel it "RMS", or plot the bias-subtracted scatter from `reports/precision_analysis.json`. | `src/analysis/evaluate_mass.py::figure_vs_ellipticity` plots `rms`. |
| 10 | §4.1, §3.4 | each checkpoint stores "image geometry, stretch parameters and architecture" and inference "refuses to run if any disagree"; the floor "is stored in the checkpoint and re-applied" | True of **GLASS v2** (`src/glass/predict.py` refuses a stretch mismatch). In this repo's v1 code, only the image size is checked, the architecture is not stored, and the 0.5 floor is hard-coded in `src/dataset/transforms.py`. State which code the sentence describes. | `src/predict.py` lines 91–96; `src/training/train.py::save` |
| 11 | §2.3, reference to Planck18 | masses use Planck18 | Correct for every number in the paper. **But the current, uncommitted `src/analysis/cosmology.py` uses flat ΛCDM with H0 = 70, Ωm = 0.30** (the IA's choice). Released as it is, it reproduces J0037−0942 as 2.94 × 10¹¹ M☉, not 3.04 × 10¹¹. Decide which cosmology the released code uses, and make the paper and the IA each state theirs. | Recomputed: Planck18 3.044 × 10¹¹; H0 = 70 gives 2.942 × 10¹¹. |

## 2. Open items now closed

| Item | Answer |
|---|---|
| **P1** | In this repository: **407** Huang stamps (of 415 grade ≥ 3; 8 failed the gates) and **68** SLACS grade-A cutouts on disk, the same 68 as in the manifest. The draft's "70 on disk / 415" figures refer to a rebuilt set that is not in this repository. |
| **P2** | See error 3. CASTLES: the catalogue has 13 systems; 12 pass the gates. |
| **P5** | **0.719 is the shipped detection checkpoint without TTA** (median 0.257; with D4 the maximum is 0.722). HANDOFF's 0.657 is from an older checkpoint. Use 0.719. |
| **P6** | **SLACS J2225+1259 is a training negative** (manifest split = `train`). Its rank-3 score is therefore "the more striking" case. |
| **P8** | 63 of 70 grade A have published radii; 62 of the 68 test lenses do. Both counts are right in their place. |
| **P9** | **Not converted.** `verify_literature.py` compares the network's semi-minor-axis output directly with the published radii. Converting with the published q_SIE makes it r = 0.13, RMSE 0.52″, so the conclusion (the network returns its prior) is unchanged. |
| **P10** (part) | Both production checkpoints: 70-epoch budget, patience 18, seed 1234. |

## 3. Verified correct

**Numbers.**
- *Abstract and conclusions:* every model-S and v2 figure.
- *Equations:* eq. (6)–(7): ⟨√q⟩ = 0.816, sign change at e = 0.33, −14λ and +22λ per cent. Eq. (10): 2.02 at σ = 0.164. Eq. (11) purities: 0.079 and 0.009, and 2.9% at 0.92 / 3.1%.
- *Table 2* (all splits); *Table 3* (all distributions, `lens_simulation.py`).
- *Table 5:* every model-S row (`reports/evaluation.json`).
- *Model-S operating points:*
  - D4 thresholds 0.517 and 0.739; checkpoint epochs 61 / 66 with validation AUC 0.933 / 0.810;
  - 419/651 recovered at 1 false positive; D4 view spread 0.028;
  - Huang recall 0.010 (+0.006 −0.004).
- *Matched pairs and correlations:* 94.2% (93.2–95.0), median margin 0.67; Spearman −0.36 and 0.45.
- *From `analysis.py`:*
  - λ = 0.52 ± 0.06, correlation 0.40, and 0.52 again with θ_E as a covariate;
  - binned bias −6.8 / −1.5 / +2.4 / +12.5%;
  - retention test 0.123 / 0.155 / 0.186 / 0.226″; z-std 0.890 and coverage 72.7 / 98.3 / 99.8%;
  - mass RMS 41.3% (35.9–46.3), mean +5.7%.
- *§6.4 literature checks:* 58 systems, correlation 0.68, scatter 21%, ratio 1.105 (1.081–1.146); J0037 3.04 × 10¹¹ M☉ (Planck18).
- *Simulated sample:* median S/N 77 over 4,503 positives; 70 / 19 / 42 SLACS grades; median 1.17″, range 0.69–1.78″.
- *v1 description:* parents 70% at RA 0–30°, none above 180°; stretch values 0.09 / 0.24 / 0.52 and the 0.005–0.05 compression; split 69.8 / 15.8 / 14.5% and w₊ = 0.343.
- *Architecture:* layer-by-layer parameter counts (928 / 18,560 / 57,728 / 144,960 / 271,104 / 129 / 258 = 493,667), 7-pixel receptive field, 28 simulator tests, 110.7 kB per stamp, 6,046 stamps.
- *§8 (GLASS v2):* 114 of 117 values exact to the printed precision, including Tables 8 and 9, every contaminant rate, the matched pairs, the parameter recovery, the Kish sizes 296 / 188 / 477, the selected epochs 39 / 36 / 40, the bank composition and the blind search (8 above candidate, 0 above high). The three remaining checks are r−z 0.775 ("0.78", correct rounding), the "exactly zero" score change (2 × 10⁻⁶, float precision) and error 7 above.

**Figures.**

| Figure (file) | Status |
|---|---|
| Fig. 2 (`fig2.png`) | All six medians match the manifest (1.76, 0.673, 0.172, 76.8, 0.631, 0.0298). |
| Fig. 5 (`fig5.png`) | AUCs match (0.9510, 0.7399, 0.5636). Panel titles still say "vs real galaxies" (P12): the plotting script is fixed in this repo; regenerate with `python -m src.analysis.evaluate`. |
| Fig. 6 (`fig6.png`) | Recomputed with the shipped detection checkpoint at the 0.792 threshold. θ_E 0.33 / 0.47 / 0.62 / 0.79 / 0.81 / 0.88; offset 0.78 / 0.52 / 0.51 / …; q 0.66 / 0.73 / 0.76 / 0.65 / 0.50 / 0.58. These agree with the figure to within its Wilson bars. Differences of up to 0.04 come from bin edges not recorded in the repo. |
| Fig. 8, Fig. 9 (`fig8.pdf`, `figA.pdf`) | Regenerated by `analysis.py` from the saved predictions; every annotated number reproduces. |
| Fig. 10 (`fig9a.png`, `fig9b.png`) | Match `reports/mass_evaluation.json` and `regression_evaluation.json` exactly; caption issue: error 9. |
| Fig. 11 (`fig10.png`) | n = 58, ratio 1.105; n = 62, r = +0.188. |
| Figs 15–18 (`v2_*.png`) | **Byte-identical** to `reports/glass/fig_auc_by_negative_set.png`, `fig_real_roc.png`, `fig_false_positives.png`, `gallery_search.png`. |

## 4. Not verifiable from this repository

No code or run records for these are in this repository, its history or on GitHub, and their
origin is not known (see the correction at the top):

- **Model G and the ablation:** Table 4, the model-G rows of Table 5, Table 6, Table 13, Fig. 7
  and §6.3. `reproduce_ablation_g.py` can re-run the baseline-to-G comparison only.
- **Grad-CAM:** Fig. 14.
- **GPU timings:** Table 10. The CPU timings in §9.2 for v2 and S are verified.
- **Web application:** no such code here.

Reproduced on 22 Nov and so no longer in this list: the invariance probes (Fig. 13), the
catalogue run (Table 7 and its quoted medians and counts) and model S's calibration error of 0.12.

## 5. Before the repository is released with the paper

1. **Find the records, regenerate or remove each result in section 4, and narrow the data-availability
   statement.** At present it says every number is computed from the released code; for
   section 4 above, it is not.
2. **Settle the cosmology** (error 11).
3. The repository README describes v1 only; it needs the v2 usage and results.
4. Regenerate Fig. 5 with the corrected panel titles.
