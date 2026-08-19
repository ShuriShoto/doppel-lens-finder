# Results

Complete record of every measured quantity, with uncertainties and the figure
each corresponds to.

This is a **data record**, not a draft write-up: it states what was measured and
how certain it is, so the interpretation and argument can be written from it.
Every number here is reproducible with the commands in §8; none is quoted from
memory.

**Research question.** How does the ellipticity of a simulated gravitational
lens mass distribution affect the mass of the lensing object inferred from its
Einstein radius, as measured by a custom convolutional neural network?

---

## 1. Configuration

| | |
|---|---|
| Imaging | DESI Legacy Imaging Surveys DR9, FITS, *g/r/z* |
| Pixel scale | 0.262 arcsec px⁻¹, no resampling |
| Stamp | 96 px stored, central 64 px (16.8 arcsec) to the network |
| Network | Residual CNN, global average pooling, 493,667 parameters |
| Heads | classification logit; Einstein radius mean **and** log-variance |
| Training set | 4,217 stamps (3,141 positive / 1,076 negative) from 1,501 parent galaxies |
| Test set | 877 stamps (651 positive / 226 negative), **disjoint parents** |
| Checkpoint | epoch 66 of 70, selected on validation θ_E RMSE |
| Inference | test-time augmentation over the 8 dihedral views |
| θ_E sampled | uniform, 0.70–2.80 arcsec |
| Ellipticity sampled | uniform, *e* = 1 − *q* ∈ 0.05–0.60 |

Ellipticity and θ_E are sampled **independently and uniformly** so that
performance can be measured *as a function of* each. Correlation between them in
the test set is **r = −0.004**, i.e. they are uncorrelated by construction.

---

## 2. Einstein radius recovery

*651 held-out simulated systems. Figure `fig2_theta_recovery.png`.*

| Quantity | Value |
|---|---|
| RMSE | **0.226 arcsec** (+0.009 −0.009) |
| Mean bias | −0.017 arcsec (+0.009 −0.009) |
| MAE | 0.169 arcsec |
| Pearson *r* | 0.927 |
| *R*² | 0.857 |
| Null model (always predict the mean) | 0.598 arcsec |
| **Skill relative to null** | **+62.2 %** |

The null model is the standard deviation of the true values — what an RMSE of
0.226 arcsec must be judged against. Quoted alone the figure means nothing;
against a 2.1 arcsec sampled range it represents a 62 % reduction in error over
ignoring the image entirely.

---

## 3. Uncertainty calibration

*Figure `fig4_calibration.png`.*

The network predicts a per-object standard deviation σ alongside each Einstein
radius. If σ is honest, the standardised residual *z* = (θ_pred − θ_true)/σ has
unit spread and the quoted intervals contain the stated fraction of systems.

| Quantity | Measured | Expected |
|---|---|---|
| std(*z*) | **0.890** | 1.000 |
| Within 1σ | 72.7 % | 68.3 % |
| Within 2σ | 98.3 % | 95.4 % |
| Within 3σ | 99.8 % | 99.7 % |
| Median predicted σ | 0.224 arcsec | — |
| Actual RMSE | 0.226 arcsec | — |

**Verdict: well calibrated, marginally conservative.** The median predicted σ
(0.224 arcsec) matches the actual RMSE (0.226 arcsec) to within 1 %. Coverage
exceeds nominal at every level, so quoted intervals are if anything slightly too
wide — the safe direction.

---

## 4. Mass inference against ellipticity — the research question

*651 systems, redshifts taken whole from observed SLACS lens/source pairs.
Figures `fig3_mass_vs_ellipticity.png`, `mass_recovery.png`.*

### 4.1 Overall

| Quantity | Value |
|---|---|
| RMS fractional mass error | **41.3 %** (+5.0 −5.4) |
| Mean fractional mass error | **+5.7 %** (+1.5 −1.6) |
| RMS fractional θ_E error | 16.4 % |
| Error amplification, measured | **2.47×** |
| Error amplification, first-order prediction | 2.00× |

Since *M*_E ∝ θ_E², a fractional error ε in the Einstein radius becomes
2ε + ε² in mass. The measured amplification of 2.47× is consistent with that
relation once the second-order term is included. **The mass result is therefore
an amplified view of the Einstein-radius result, not an independent
measurement.**

### 4.2 Binned by ellipticity

| Ellipticity *e* | *n* | RMS fractional mass error | Mean fractional mass error |
|---|---|---|---|
| 0.050 – 0.142 | 116 | 34.8 % (+6.3 −7.2) | **−11.1 %** (+3.1 −2.9) |
| 0.142 – 0.233 | 111 | 34.3 % (+7.4 −9.7) | −4.7 % (+3.3 −3.3) |
| 0.233 – 0.325 | 103 | 19.6 % (+2.9 −3.8) | −2.2 % (+1.8 −1.8) |
| 0.325 – 0.417 | 108 | 46.7 % (+14.3 −22.0) | +7.7 % (+4.2 −4.3) |
| 0.417 – 0.508 | 109 | 42.2 % (+7.4 −8.9) | +16.6 % (+3.8 −3.7) |
| 0.508 – 0.600 | 104 | 59.7 % (+13.8 −19.0) | **+30.1 %** (+4.9 −4.8) |

Intervals are 68 % bootstrap.

### 4.3 What is and is not established

**Accuracy — a systematic bias, RESOLVED.** The mean fractional mass error rises
monotonically from −11.1 % at *e* ≈ 0.10 to +30.1 % at *e* ≈ 0.55, a swing of
41 percentage points. The 68 % intervals of the extreme bins do not overlap.
The network **underestimates** mass for near-circular lenses and
**overestimates** it for flattened ones, crossing zero near *e* ≈ 0.30.

**Precision — NOT resolved.** RMS error ranges 19.6 %–59.7 %, a ratio of 1.72×
between extremes, but the curve is not monotonic (minimum at *e* ≈ 0.28) and the
extreme bins' intervals overlap. **No claim should be made that ellipticity
degrades precision.**

> An earlier run on 217 systems appeared to show a resolved 2.09× precision
> degradation. Tripling the sample removed it. The precision trend was a
> small-sample artefact; the bias trend survived the same increase.

---

## 5. Is the ellipticity trend real?

*Printed by `evaluate_regression.py`; no separate figure.*

Any regressor trained on a bounded range pulls predictions toward the centre,
producing a residual that depends on the *true* value. If ellipticity happened
to correlate with extreme θ_E, that alone would manufacture an apparent trend.

| Test | Result |
|---|---|
| *r*(ellipticity, θ_E) | −0.004 — uncorrelated, as designed |
| *r*(residual, θ_E) | −0.477 — regression to the mean is present |
| *r*(residual, ellipticity) | **+0.441** — the effect of interest |
| ∂residual/∂θ_E (joint fit) | −0.179 |
| ∂residual/∂ellipticity (joint fit) | **+0.624** |

**Decisive test — does the trend survive inside narrow θ_E bands?** Within a
narrow band the regression-to-the-mean pull is nearly constant, so any remaining
spread across ellipticity cannot be caused by it.

| θ_E band | bias at *e* < 0.30 | bias at *e* ≥ 0.40 | difference |
|---|---|---|---|
| 0.70 – 1.36 arcsec | +0.008 arcsec (n=105) | +0.187 arcsec (n=78) | **+0.179** |
| 1.36 – 2.07 arcsec | −0.111 arcsec (n=98) | +0.141 arcsec (n=79) | **+0.252** |
| 2.07 – 2.80 arcsec | −0.229 arcsec (n=100) | −0.031 arcsec (n=71) | **+0.198** |

Positive in all three bands. Regression to the mean is present but is a
secondary term: the ellipticity coefficient exceeds it by a factor of 3.5.

**Conclusion: the ellipticity–bias relation is not an artefact of regression
toward the mean.**

---

## 6. Verification against published measurements

*Figure `fig5_literature.png`. Source: Bolton et al. 2008, VizieR J/ApJ/682/964.*

Agreement with the simulator proves only internal consistency. These three
checks use measurements made by other people.

### 6.1 Physics — PASSES

SLACS measured stellar velocity dispersions from SDSS **spectroscopy** and
Einstein radii from HST **imaging**, independently. For an isothermal lens the
two are linked by θ_E = 4π(σ_v/c)²·D_ls/D_s — a relation nothing in this project
touches.

| | |
|---|---|
| Systems with both measurements | 58 |
| Correlation | +0.676 |
| Median θ_E / θ_SIS | **1.105** (+0.041 −0.023) |
| Fractional scatter | 20.6 % |

A 10.5 % offset, consistent with the ≈10 % agreement SLACS themselves report.
This validates the distance calculation and the isothermal assumption the
simulator is built on, using only real data.

### 6.2 Mass conversion — PASSES

SLACS J0037−0942 (θ_E = 1.53 arcsec, z_lens = 0.1955, z_source = 0.6322):

**Computed M_E = 3.044 × 10¹¹ M☉**, against a published lensing mass of order
3 × 10¹¹ M☉.

### 6.3 Network on real images — FAILS, as expected

| | |
|---|---|
| SLACS grade-A systems | 62 |
| Published θ_E | 1.197 ± 0.259 arcsec |
| Predicted θ_E | 1.377 ± 0.172 arcsec |
| Correlation | **+0.188** |
| RMSE | 0.333 arcsec |
| Mean predicted σ | 0.343 arcsec (vs 0.226 on simulations) |
| Calibration std(*z*) | 0.791 |
| RMS fractional mass error | 99.8 % |
| Mean fractional mass error | +53.1 % |

Predictions cluster near the training-set prior regardless of the true value
(right panel of `fig5_literature.png` shows a flat band). The model is returning
its prior, not measuring. This is consistent with `REVIEW.md` finding F2: SLACS
was selected **spectroscopically**, biasing it toward systems whose arcs sit
near the noise floor of this imaging.

The predicted σ does widen appropriately out of distribution (0.343 vs 0.226
arcsec), but not enough to cover the error — calibration was learned on
simulations.

### 6.4 Does the ellipticity bias appear in real lenses? — INCONCLUSIVE

| | |
|---|---|
| Published ellipticity range | 0.03 – 0.49 (median 0.21) |
| *r*(residual, ellipticity) | +0.211 |
| Mean residual, low *e* | +0.147 arcsec (n = 31) |
| Mean residual, high *e* | +0.213 arcsec (n = 31) |
| Difference | **+0.066 ± 0.072 arcsec — not significant** |

The sign matches the simulation but the test has almost no statistical power:
the real sample barely reaches the high-ellipticity regime where the simulated
effect is strongest (0.49 against the simulation's 0.60), and the network cannot
measure θ_E on these images in the first place (§6.3).

**This is inconclusive, not contradictory.** The ellipticity–mass-bias result is
established *in simulation only*.

---

## 7. Detection performance (secondary)

*Separate checkpoint, epoch 61, selected on validation ROC AUC.
Figures `test_curves.png`, `huang_curves.png`, `castles_curves.png`,
`real_curves.png`.*

| Test set | *n* (lens / non-lens) | ROC AUC | AP |
|---|---|---|---|
| Simulated test split | 651 / 226 | **0.951** (+0.007 −0.006) | 0.984 |
| Huang et al. 2021, imaging-selected | 407 / 226 | **0.740** (+0.026 −0.024) | 0.761 |
| CASTLES lensed quasars | 12 / 226 | 0.648 (+0.063 −0.065) | 0.084 |
| SLACS grade-A | 68 / 226 | 0.564 (+0.035 −0.035) | 0.240 |

Simulated completeness: 68.5 % at 1 % false-positive rate, 87.1 % at 10 %.

Huang et al. is the appropriate real benchmark — those lenses were found by a
neural network in this same survey, so they are visible by construction. SLACS
at 0.564 is barely above chance, for the reasons in §6.3.

Candidate search over 227 held-out galaxies: scores 0.131–0.657, **zero above
the 1 % FPR threshold**. Correct — the sample contains no known lenses.

Detection is **not part of the research question**; it is reported for
completeness.

---

## 8. Reproduction

```bash
python -m src.dataset.catalogs
python -m src.dataset.download_cutouts --galaxies 1600 --search-set 250
python -m src.dataset.build_dataset --sims-per-galaxy 3 --companion-fraction 1.0
python -m src.training.train --epochs 70 --patience 18 --select-on theta_rmse
python -m src.analysis.evaluate_mass
python -m src.analysis.evaluate_regression
python -m src.analysis.verify_literature
python -m src.analysis.make_figures
```

Seeds fixed (`config.RANDOM_SEED = 1234`); split assignment is a stable hash of
each parent's name, so it does not change when data is added; catalogues are
cached. Verified: rebuilding the manifest reproduced identical split counts,
θ_E median (1.76 arcsec) and arc-brightness median (76.8σ).

Test suite: **54 tests**, including the SIE deflection against the analytic
circular limit, the ring radius against its input θ_E, the isothermal
σ_v–θ_E relation against J0037−0942, and the error-amplification algebra.

---

## 9. Robustness checks performed

| Check | Outcome |
|---|---|
| Redshift assumption: synthetic ranges vs observed SLACS pairs | Fractional results **identical to 3 d.p.** — dM/M depends only on fractional θ_E error |
| Sample size: 217 → 651 systems | Bias trend survived; precision trend did not |
| Regression toward the mean | Ellipticity effect survives within all three θ_E bands |
| Manifest rebuild with fixed seed | Reproduced identically |
| Uncertainty honesty | Coverage checked at 1σ/2σ/3σ, not asserted |

---

## 10. Figure index

| File | Content |
|---|---|
| `fig1_examples.png` | Simulated lens, matched negative, real SLACS — identically processed |
| `fig2_theta_recovery.png` | Predicted vs true θ_E coloured by ellipticity; residual distribution |
| `fig3_mass_vs_ellipticity.png` | **Main result** — precision and accuracy against ellipticity |
| `fig4_calibration.png` | Standardised residuals and coverage curve |
| `fig5_literature.png` | Physics vs literature; network vs literature |

Machine-readable: `regression_evaluation.json`, `mass_evaluation.json`,
`literature_verification.json`, `evaluation.json`. Per-object predictions:
`theta_predictions.csv`, `mass_predictions.csv`, `literature_comparison.csv`.
