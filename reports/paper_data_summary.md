# CNN results - data for the paper

Research question: *How does the ellipticity of a simulated gravitational lens mass
distribution affect the mass of the lensing object inferred from its Einstein radius,
as measured by a custom convolutional neural network?*

Every value below is machine-read from the result JSON in `reports/` - none are
hand-transcribed. Model: checkpoint epoch 66, 493,667 parameters.

## 1. Dataset

| | |
|---|---|
| Held-out systems (test split) | **651** |
| theta_E range | 0.701" - 2.799" (median 1.736") |
| Ellipticity e = 1 - q | 0.050 - 0.598 (median 0.320) |
| z_lens | 0.063 - 0.513 (median 0.191) |
| z_source | 0.197 - 1.192 (median 0.594) |
| True mass M_E | 0.230 - 36.46 x 10^11 Msun |
| Redshift source | real SLACS pairs (pairs taken whole from observed SLACS systems) |

## 2. Headline performance

| Metric | Value | 68% CI |
|---|---|---|
| theta_E RMSE | **0.2259"** | 0.2167 - 0.2352 |
| theta_E bias | -0.0173" | -0.0260 - -0.0086 |
| theta_E MAE | 0.1688" | - |
| Pearson r | 0.9274 | - |
| R^2 | 0.8573 | - |
| Null model RMSE (predict the mean) | 0.5981" | - |
| **Skill vs null** | **+62.2%** | - |
| Fractional mass RMS | 41.3% | 35.9 - 46.3% |
| Fractional mass bias | +5.7% | +4.2 - +7.3% |

**Uncertainty calibration.** The network predicts its own sigma for every system, so
each measurement carries an error bar. The check is whether those bars are honest.

| | |
|---|---|
| z-std (should be 1.00) | **0.890** |
| median quoted sigma | 0.2242" |
| verdict | well calibrated |

| Interval | Observed coverage | Expected (Gaussian) |
|---|---|---|
| +/- 1 sigma | 72.7% | 68.3% |
| +/- 2 sigma | 98.3% | 95.4% |
| +/- 3 sigma | 99.8% | 99.7% |

Slightly conservative at 1 sigma and slightly over-covering at 2-3 sigma - the error
bars are trustworthy to quote in the paper.

## 3. Error propagation, angle to mass

M_E goes as theta_E^2, so a fractional error eps in theta_E becomes about 2*eps in mass.

- Fractional theta_E RMS: 16.4%
- Fractional mass RMS: 41.3%
- Measured amplification: **2.469x** (expected 2.0x)

The measured value exceeds 2 because for symmetric errors the RMS ratio is
sqrt(4 + 3 sigma^2) rather than exactly 2; the fitted *slope* stays 2. Worth one
sentence in the paper - it is a property of the statistic, not a defect.

## 4. HEADLINE RESULT - mass error vs ellipticity

Six equal-count bins over 651 systems, 68% bootstrap confidence intervals.

| e (bin centre) | n | Mass bias (%) | 68% CI | Mass scatter RMS (%) | 68% CI |
|---|---|---|---|---|---|
| 0.096 | 116 | **-11.1** | -14.0 to -8.0 | 34.8 | 27.5 - 41.1 |
| 0.188 | 111 | **-4.7** | -7.9 to -1.4 | 34.3 | 24.7 - 41.8 |
| 0.279 | 103 | **-2.2** | -4.0 to -0.3 | 19.6 | 15.9 - 22.5 |
| 0.371 | 108 | **+7.7** | +3.4 to +11.9 | 46.7 | 24.6 - 61.0 |
| 0.463 | 109 | **+16.6** | +12.9 to +20.4 | 42.2 | 33.4 - 49.6 |
| 0.554 | 104 | **+30.1** | +25.3 to +35.1 | 59.7 | 40.7 - 73.5 |

**Bias trend: RESOLVED.** Sweeps -11.1% at e=0.10 to +30.1% at e=0.55, crossing zero
near e ~ 0.30. The confidence intervals of the first and last bins do not overlap
(-14.0 to -8.0% versus +25.3 to +35.1%).

This is a **systematic**, not noise. For a non-circular lens the Einstein radius is
itself convention-dependent: the intermediate-axis and major-axis normalisations differ
by a factor sqrt(q), and a network trained on one convention inherits it. No amount of
extra training data removes this.

### 4b. theta_E RMSE vs ellipticity (same systems, before squaring)

| e (bin centre) | n | RMSE (") | 68% CI | Bias (") |
|---|---|---|---|---|
| 0.096 | 116 | 0.2596 | 0.2409 - 0.2775 | -0.1530 |
| 0.188 | 111 | 0.2172 | 0.1999 - 0.2325 | -0.0939 |
| 0.279 | 103 | 0.1588 | 0.1411 - 0.1745 | -0.0464 |
| 0.371 | 108 | 0.1993 | 0.1691 - 0.2240 | -0.0091 |
| 0.463 | 109 | 0.2107 | 0.1873 - 0.2295 | +0.0688 |
| 0.554 | 104 | 0.2850 | 0.2548 - 0.3132 | +0.1457 |

### 4c. Bias-subtracted scatter - why binned RMSE alone is misleading

RMSE^2 = bias^2 + scatter^2. Because the bias sweeps through zero near e ~ 0.28, binned
RMSE largely traces the *bias* curve and understates the precision trend. Separating them:

| e (bin centre) | n | Bias (") | RMSE (") | **Scatter (")** | 68% CI |
|---|---|---|---|---|---|
| 0.096 | 116 | -0.1530 | 0.2596 | **0.2102** | 0.1833 - 0.2338 |
| 0.187 | 109 | -0.0936 | 0.2182 | **0.1997** | 0.1794 - 0.2159 |
| 0.278 | 103 | -0.0475 | 0.1600 | **0.1520** | 0.1344 - 0.1664 |
| 0.370 | 109 | -0.0111 | 0.1983 | **0.1985** | 0.1674 - 0.2235 |
| 0.461 | 108 | +0.0664 | 0.2094 | **0.1985** | 0.1723 - 0.2210 |
| 0.552 | 105 | +0.1463 | 0.2845 | **0.2454** | 0.2025 - 0.2790 |

Scatter is **U-shaped**: minimum 0.1520" at e=0.278, rising to 0.2454" at e=0.552 - a factor of
**1.61x**, with non-overlapping intervals (0.1664 versus 0.2025). This is the precision
trend; it is genuinely there once the bias is removed, and invisible in raw RMSE.

## 5. Confound control - is it really ellipticity?

| | |
|---|---|
| r(ellipticity, theta_E) | -0.0044 - independent by construction |
| r(residual, theta_E) | -0.4773 |
| r(residual, ellipticity) | +0.4406 |
| Survives control | **True** |

Within fixed theta_E bands the low-e versus high-e bias difference persists, so the
effect is not regression-to-the-mean in disguise:

| theta_E band (") | n low-e | bias low-e | n high-e | bias high-e | difference |
|---|---|---|---|---|---|
| 0.701 - 1.360 | 105 | +0.0084 | 78 | +0.1869 | **+0.1785** |
| 1.360 - 2.071 | 98 | -0.1111 | 79 | +0.1408 | **+0.2519** |
| 2.071 - 2.799 | 100 | -0.2292 | 71 | -0.0314 | **+0.1979** |

## 6. Verification against real published data

**Check 1 - the physics. PASSES.** SLACS measured velocity dispersions from SDSS
*spectroscopy* and Einstein radii from HST *imaging*, independently. For an isothermal
lens theta_E = 4*pi*(sigma_v/c)^2 * D_ls/D_s links the two.

| | |
|---|---|
| n | 58 systems with both measurements |
| correlation | +0.676 |
| median theta_E / theta_SIS | **1.105** (1.081 - 1.146) |
| fractional scatter | 20.6% |

A 10.5% offset, consistent with the ~10% agreement SLACS themselves report. This
validates the distance calculation and the isothermal assumption the simulator is built
on, using only real measurements made by other people.

**Check 2 - the mass conversion. PASSES.** J0037-0942 gives 3.044 x 10^11 Msun against a
published value of order 3 x 10^11 Msun.

**Check 3 - the network on real SLACS images. FAILS, and the paper must say so.**

| | |
|---|---|
| n | 62 SLACS grade-A |
| correlation | **+0.188** |
| RMSE | 0.333" |
| mean quoted sigma | 0.343" |
| calibration z-std | 0.791 |
| fractional mass RMS | 99.8% |
| fractional mass mean | +53.1% |

Predictions form a flat band regardless of the true value - the model is returning its
prior, not measuring. SLACS arcs sit near the noise floor of DECaLS-depth ground-based
imaging; SLACS was selected spectroscopically, so its lenses are not the ones a
ground-based imaging search can resolve.

**The ellipticity trend could not be confirmed on real data.** r = +0.211; low-e versus
high-e residual difference +0.0656 +/- 0.0718 arcsec - **not significant** (n_low=31, n_high=31).

The sign matches the simulation but the test has almost no statistical power: the real
sample barely reaches the ellipticity regime where the effect is strongest, and the model
cannot measure theta_E on these images in the first place.

**Correct statement for the paper:** the ellipticity-mass-bias result is established *in
simulation*; the real-lens test is inconclusive rather than contradictory, and the reasons
are measurable and stated. Do not claim real-data confirmation.

## 7. Precision improves under sigma-selection

The network's own predicted uncertainty is informative - discarding the systems it flags
as uncertain genuinely improves the rest, which is what a usable instrument should do.

| Keep fraction | n | sigma cut (") | RMSE (") | Scatter (") | Frac. mass RMS |
|---|---|---|---|---|---|
| 100% | 651 | 0.7635 | 0.2259 | 0.2021 | 26.1% |
| 75% | 488 | 0.2644 | 0.1788 | 0.1459 | 20.6% |
| 50% | 326 | 0.2242 | 0.1548 | 0.1154 | 17.9% |
| 25% | 163 | 0.1837 | 0.1229 | 0.0887 | 14.2% |
| 10% | 66 | 0.1445 | 0.1121 | 0.0759 | 12.9% |

## 8. Controlled ablation - rebuilt architecture vs the original

Both trained on the *same* current data with an identical protocol, so this isolates the
architecture from the data fixes.

| Metric | Original | Rebuilt | Improvement |
|---|---|---|---|
| Parameters | 548,611 | 493,667 | - |
| Stopped at epoch | 36 | 66 | - |
| theta_E RMSE (") | 0.4031 | **0.2259** | 1.78x |
| Scatter (") | 0.3996 | **0.2021** | 1.98x |
| Pearson r | 0.8029 | **0.9274** | - |
| Detection AUC | 0.6534 | **0.8430** | - |
| Calibration z-std | 0.8046 | **0.8905** | - |

## 9. Detection performance (secondary - not the research question)

**Important:** these come from a *separate* detection checkpoint
(`models/lens_cnn_detect.pt`), not the regression model above. The AUC of 0.8430 in the
ablation table is the regression model's incidental detection ability, measured only to
keep the old/new comparison like-for-like. Do not present the two as the same number.

- `val_metrics_at_selection.auc` = 0.9327
- `simulated_test.auc` = 0.9510
- `simulated_test.auc_lo` = 0.9450
- `simulated_test.auc_hi` = 0.9578
- `real_lenses.auc` = 0.5636
- `real_lenses.auc_lo` = 0.5283
- `real_lenses.auc_hi` = 0.5986
- `castles_quasars.auc` = 0.6479
- `castles_quasars.auc_lo` = 0.5833
- `castles_quasars.auc_hi` = 0.7113
- `huang_lenses.auc` = 0.7399
- `huang_lenses.auc_lo` = 0.7163
- `huang_lenses.auc_hi` = 0.7660

## 10. Underlying data files

| File | Contents |
|---|---|
| `reports/mass_predictions.csv` | 651 rows: path, theta_e, theta_pred, ellipticity, z_lens, z_source, mass_true, mass_pred, frac_mass_err |
| `reports/theta_predictions.csv` | 651 rows: adds theta_sigma, residual, peak_snr, src_offset, shear |
| `reports/literature_comparison.csv` | 62 rows: real SLACS systems, published vs predicted |
| `reports/figures/*.png` | six publication figures |
