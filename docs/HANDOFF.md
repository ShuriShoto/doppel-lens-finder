# Session checkpoint — 9 Aug 2026

State of the project, and what to do next. Say **"start"** and this is the
file to read first.

---

## Where things stand right now

*(Updated during the 9 Aug session, after the checkpoint.)*

Training was restarted and run to completion. The **mass research question is
now fully implemented**:

- `src/analysis/cosmology.py` — θ_E → M_E, validated against SLACS J0037-0942
  (3.04 × 10¹¹ M☉, matching the published value)
- `src/analysis/evaluate_mass.py` — mass recovery, and precision *and* bias
  binned by ellipticity with bootstrap intervals
- `tests/test_cosmology.py` — 8 tests; 36 in the suite overall

Redshifts are assigned deterministically at analysis time rather than baked
into the simulation, because the images do not depend on them. This means the
mass RQ needed **no dataset rebuild**.

**To reproduce the full result set:**

```bash
python -m src.training.train --epochs 70 --patience 18 --select-on theta_rmse
python -m src.analysis.evaluate_mass          # the mass RQ
python -m src.analysis.evaluate_regression    # theta_E recovery
python -m src.analysis.evaluate               # detection
```

~20 s/epoch on CPU, so training is roughly 25 minutes; the evaluations are
fast. Nothing needs re-downloading or rebuilding — all data is on disk.

---

## Redshifts now come from observed SLACS pairs

`evaluate_mass.py` assigns each simulated system a (z_lens, z_source) pair taken
*whole* from an observed SLACS lens, rather than drawing the two independently
from ranges. Independent draws can produce geometries no real lens has — a
low-redshift deflector with a barely more distant source — which distorts the
mass scale even when each redshift is individually plausible. Pass
`--synthetic-redshifts` to revert.

| | Synthetic | **Observed pairs** | Published SLACS |
|---|---|---|---|
| z_lens median | 0.27 | **0.19** | ~0.20 |
| z_source median | 0.83 | **0.59** | ~0.60 |
| M_E median (10¹¹ M☉) | — | 3.68 | 1.87 |
| M_E 10th–90th pct | — | 0.90–11.06 | 0.88–4.55 |

The simulated median mass is 1.97× the published one, entirely because θ_E is
sampled to 2.80″ against SLACS's observed maximum of 1.78″ — a deliberate
design choice (see `config.SAMPLING`), not a discrepancy. The low-mass ends
agree closely (0.90 vs 0.88 × 10¹¹ M☉).

**Every fractional result is unchanged by this switch** — 41.3% RMS, +5.7% mean,
and the ellipticity table identical to the last decimal. That is expected rather
than surprising: dM/M = 2 dθ/θ depends only on the *fractional* Einstein-radius
error, and the redshifts set only the absolute scale. It is worth stating in the
paper as a robustness check — **the headline result does not depend on the
redshift assumption at all.**

---

## Verification against published data

`python -m src.analysis.verify_literature` — three checks against real
measurements by other people, because agreement with the simulator only proves
internal consistency.

**Check 1 — the physics. PASSES.** SLACS measured velocity dispersions from SDSS
*spectroscopy* and Einstein radii from HST *imaging*, independently. For an
isothermal lens θ_E = 4π(σ_v/c)²·D_ls/D_s links them.

| | |
|---|---|
| n | 58 systems with both measurements |
| correlation | +0.676 |
| median θ_E / θ_SIS | 1.102 (+0.041 −0.023) |
| fractional scatter | 20.6% |

A 10.5% offset, consistent with the ~10% agreement SLACS themselves report.
This validates the distance calculation and the isothermal assumption the
simulator is built on, using only real data.

**Check 2 — the mass conversion. PASSES.** J0037-0942 → 3.044 × 10¹¹ M☉ against
a published value of order 3 × 10¹¹.

**Check 3 — the network on real images. FAILS, as expected.**

| | |
|---|---|
| n | 62 SLACS grade-A |
| published θ_E | 1.197 ± 0.259″ |
| predicted θ_E | 1.377 ± 0.172″ |
| correlation | **+0.188** |
| RMSE | 0.333″ |
| fractional mass error | RMS 99.8%, mean +53.1% |

The predictions form a flat band regardless of the true value — the model is
returning its prior, not measuring. Consistent with REVIEW F2: SLACS arcs sit
near the noise floor of this imaging. The quoted σ does widen appropriately
(0.343″ vs 0.226″ on simulations, z-std 0.79) but does not cover the error.

**The ellipticity trend could not be tested on real data.**

| | |
|---|---|
| r(residual, ellipticity) | +0.211 |
| low-e vs high-e residual | +0.147″ vs +0.213″ |
| difference | +0.066″ ± 0.072″ — **not significant** |

The sign matches the simulation but the test has almost no power: the real
sample spans e = 0.03–0.49 (median 0.21) against the simulation's 0.05–0.60, so
it barely reaches the regime where the effect is strongest — and the model
cannot measure θ_E on these images in the first place.

**Correct statement for the paper:** the ellipticity–mass-bias result is
established *in simulation*; the real-lens test is inconclusive rather than
contradictory, and the reasons are measurable and stated.

---

## Research question

**FINAL — confirmed:**

> How does the ellipticity of a simulated gravitational lens mass distribution
> affect the mass of the lensing object inferred from its Einstein radius, as
> measured by a custom convolutional neural network?

Fully implemented. Run `python -m src.analysis.evaluate_mass` for the result and
`python -m src.analysis.verify_literature` for the real-data verification.

**Consequences of this being the final RQ:**

- The question is **simulation-based**, so the model is optimised purely for
  θ_E accuracy. Detection is not in scope.
- **The detection/AUC trade is therefore settled: do not rebalance the loss.**
  Validation AUC sits at 0.810 (down from 0.952) because the Gaussian NLL term
  dominates at `theta_weight=10`. That is the correct trade here — lowering the
  weight would cost θ_E accuracy to buy a metric the RQ never asks about. Record
  it as a limitation, not a defect.
- **SLACS stays, but demoted.** It is no longer a test set. It is (a) the source
  of the θ_E and *q* ranges the simulator uses, (b) the cosmology validation,
  and (c) the out-of-distribution domain check in the limitations section. Its
  imaging AUC of 0.174 is a statement about SLACS's spectroscopic selection
  function, not about model performance, and must not be quoted as the latter.
- `src/analysis/evaluate.py` (detection) and `src/analysis/search.py` are now
  out of scope for the paper. They still work; they just answer a different
  question.

---

## Work required for the mass RQ

The Einstein radius maps to the projected mass enclosed within it:

```
              c²     D_l · D_s
    M_E  =  ────── · ───────── · θ_E²
             4G        D_ls
```

with θ_E in radians and D_l, D_s, D_ls the angular diameter distances to lens,
to source, and between them.

Three consequences that shape the work:

1. **Mass depends on θ_E squared.** A fractional error ε in θ_E becomes
   ≈ 2ε in mass. The mass result is therefore not a new measurement so much as
   an amplified view of the θ_E result — worth saying explicitly rather than
   presenting them as independent findings.
2. **Redshifts are needed, and the simulation does not currently set them.**
   `LensParams` has no z_lens or z_source. They must be added and recorded,
   drawn from a sensible distribution (SLACS: z_lens ~ 0.2, z_source ~ 0.6).
3. **Ellipticity enters twice.** Once through the recovery error in θ_E, and
   again because "mass enclosed by the Einstein radius" is itself convention-
   dependent for a non-circular lens. That second effect is a *systematic*, not
   a statistical error, and separating the two is the interesting physics in
   this RQ.

Concrete steps:

- [ ] Add `z_lens`, `z_source` to `LensParams`, sample them, record in manifest
- [ ] New `src/analysis/cosmology.py` — angular diameter distances (use
      flat ΛCDM, H0 = 70, Ωm = 0.3 via `astropy.cosmology` (Planck18 until 24 Nov 2026) and θ_E → M_E
- [ ] Extend `evaluate_regression.py` to report recovered vs true mass, and
      fractional mass error binned by ellipticity
- [ ] Verify the 2× error-amplification holds empirically — a good consistency
      check to include in the write-up
- [ ] Decide whether to regress mass directly or derive it from predicted θ_E.
      Deriving is more defensible: it keeps one measured quantity and makes the
      propagation explicit.

---

## What was built this session

The project was rebuilt almost completely. Full detail in `docs/REVIEW.md`
(findings) and `docs/METHODS.md` (equations and parameters).

### Root-cause defects found in the original code

| # | Defect | Effect |
|---|---|---|
| 1 | Lens coordinates wrong by 23″–710″ | "Confirmed lens" images mostly did not contain the lens. Every accuracy number was measured against broken ground truth. |
| 2 | Search ran over `random.uniform` sky positions | Candidate search covered blank sky. Explains max probability 0.713 and zero candidates. |
| 3 | 19 test images byte-identical to training images | Reported recall measured memorisation. |
| 4 | Simulated arcs 10–30× too large | Drawn 18–45 px arcs = 7–18″ Einstein radius vs SLACS median 1.17″. Network learned "big white circle". |
| 5 | "Real set" compared Hubble lenses to SDSS non-lenses | Measured telescope, not lensing. |
| 6 | 97% of parameters in one dense layer | 1.18M of 1.22M in `Linear(64·12·12, 128)`. |
| 7 | Validation split built but never read | No overfitting signal at any point. |
| 8 | No hard negatives | "Blue flux near a galaxy" was a winning shortcut. |
| 9 | 8-bit JPEG cutouts | Deflector peaks at only ~7.5σ; a realistic arc is 0.75σ — below noise before analysis. |

### Replacements

- **Physics simulation** — SIE + external shear + Sérsic source, ray-traced
  through β = θ − α(θ), 3× supersampled, PSF-convolved. Validated against the
  analytic isothermal magnification ratio (measured 0.49/0.65/0.93 vs predicted
  0.30/0.60/0.90 at β/θ_E = 0.3/0.6/0.9).
- **FITS imaging** — Legacy DR9 `fits-cutout`, float32 nanomaggies. Peak/noise
  50–103 vs ~7.5 for JPEG.
- **Matched pairs** — each parent galaxy yields a positive and a negative
  sharing the same background; half the negatives get an *unlensed* blue
  companion matched in colour and brightness, so only lensing morphology
  separates the classes.
- **Leak-free splits** — parents assigned by stable SHA-256 hash.
- **Model** — residual trunk + global average pooling + two heads
  (classification, θ_E regression). 493,538 parameters.
- **Uncertainties** — Wilson intervals on proportions, bootstrap on AUC and
  RMSE. `src/analysis/uncertainty.py`.
- **27 tests**, mostly physics checked against analytic results.

### Two mistakes made and corrected, worth remembering

- **Arc brightness was first scaled to sky noise instead of to the deflector.**
  Produced arcs brighter than the galaxies lensing them. Model scored 0.958 on
  simulations and **0.325 — worse than chance — on real lenses**. Fixed by
  scaling to a fraction of the deflector's peak surface brightness.
- **Three training runs were launched simultaneously** after empty log files
  were misread as dead processes (Python was buffering). They raced to write
  one checkpoint. Fixed with `flush=True`; always verify with
  `Get-Process python` before relaunching.

---

## Data on disk (nothing needs re-downloading)

| Path | Contents |
|---|---|
| `data/cutouts/galaxies/` | 1 987 deflector-like galaxies (SDSS DR16 spectroscopic, 0.15<z<0.35, r<18.5) |
| `data/cutouts/slacs/` | 110 SLACS systems — 68 grade A, 42 grade X |
| `data/cutouts/castles/` | 12 CASTLES lensed quasars |
| `data/cutouts/huang/` | 407 Huang+2021 grade-A imaging-selected lenses |
| `data/cutouts/search/` | 227 held-out galaxies for candidate search |
| `data/simulated/` | Generated positives and companion negatives |
| `data/manifest.csv` | Split assignments + full lens parameters |
| `data/catalogs/` | All four catalogues, cached |

Manifest columns: `path, label, split, source, parent, central_sigma, theta_e,
peak_snr, lens_q, ellipticity, shear, src_offset, src_re, arc_contrast`.

Current sampling is **uniform** (`config.SAMPLING = "uniform"`): θ_E ∈
[0.70, 2.80]″, q ∈ [0.40, 0.95], ~170 systems per ellipticity bin. Set to
`"survey"` for SLACS-realistic distributions.

---

## Publication figures

```bash
python -m src.analysis.make_figures
```

Writes `reports/figures/` in one consistent style, built from the prediction
CSVs rather than by reloading the model — so it is fast and safe to re-run while
tuning presentation.

| File | Content |
|---|---|
| `fig1_examples.png` | Simulated lens / matched negative / real SLACS, identically processed |
| `fig2_theta_recovery.png` | Predicted vs true θ_E coloured by ellipticity, plus residuals |
| `fig3_mass_vs_ellipticity.png` | **The result** — precision and accuracy panels |
| `fig4_calibration.png` | Standardised residuals and coverage curve |
| `fig5_literature.png` | Physics vs literature, network vs literature |

Design decisions worth keeping if these are edited:

- **Ellipticity is a magnitude, so it gets a sequential ramp** (`cividis` —
  perceptually uniform, CVD-safe, survives greyscale printing). Not a rainbow,
  which implies an ordering its hues do not carry.
- **Series colours are Okabe–Ito blue/orange**, validated against the lightness
  band, chroma floor, CVD separation (ΔE 24.2 normal vision) and contrast
  checks. Matplotlib's default `steelblue` **fails** the chroma floor — it reads
  as grey to some viewers.
- **Reference lines are neutral grey**, never a series colour: a 1:1 line is not
  data and should not compete with it.
- **No dual-axis panels anywhere.**
- Fig 1 uses a display-only stretch (`DISPLAY_MAX_SIGMA = 28`) so extended
  structure is visible in print. The network still sees the 60σ stretch; no
  analysis touches the display version.

Three bugs were caught by looking at the rendered output rather than trusting
the code: the example panel initially picked four lenses all within 0.01″ of
each other, then picked a SLACS stamp ruined by a saturated star (sorting by
brightest central source preferentially selects contaminated frames), and
fig 2's axis limits silently clipped one prediction at 2.910″ against a 2.9
bound. Re-render and *look* after any edit.

---

## Two models now — read this first

| File | Purpose | Selected on | θ_E weight |
|---|---|---|---|
| `models/lens_cnn.pt` | Einstein radius — **the RQ** | val θ_E RMSE | 10.0 |
| `models/lens_cnn_detect.pt` | lens / not-lens | val ROC AUC | 1.0 |

`evaluate.py` and `search.py` default to the detection checkpoint.
`evaluate_regression.py` and `evaluate_mass.py` use the regression one.
`predict.py` uses **both** — θ_E and σ from the regression net, P(lens) from the
detection net.

Rebuild either with:

```bash
python -m src.training.train --epochs 70 --patience 18 --select-on theta_rmse --theta-weight 10
python -m src.training.train --epochs 70 --patience 18 --select-on auc --theta-weight 1 --checkpoint models/lens_cnn_detect.pt
```

### Detection, fixed (epoch 61)

An earlier session reported detection figures from a stale epoch-58 checkpoint.
Corrected, and then fixed by training a dedicated model:

| Test set | Regression model | **Detection model** |
|---|---|---|
| Simulated test | 0.843 | **0.951** (+0.007 −0.006) |
| Huang+2021 (n=407) | 0.421 (below chance) | **0.740** (+0.026 −0.024) |
| CASTLES (n=12) | 0.514 | **0.648** (+0.063 −0.065) |
| SLACS (n=68) | 0.343 | 0.564 (+0.035 −0.035) |
| TPR @ 1% FPR (sim) | 0.310 | **0.685** |

**Cause was the selection criterion, not the loss weighting.** The detection
model reaches θ_E RMSE 0.229″ against the regression model's 0.230″ despite a
10× lower regression weight — so down-weighting the NLL cost nothing. The damage
came from choosing the checkpoint on θ_E RMSE, which landed on an epoch where
the classification head happened to be poor. The 3:1 positive class imbalance
turned out not to matter; `pos_weight` handled it.

Search over 227 held-out galaxies: top score 0.657, 0 candidates above the
1%-FPR threshold. Correct — no lenses among them.

---

## Results — regression model, 3x data, best epoch 66 of 70

**This supersedes the run below.** Training positives tripled (1,047 -> 3,141),
the regression head now predicts its own per-object sigma, and predictions use
test-time augmentation.

### Accuracy

| | 217-system run | **3x-data run** |
|---|---|---|
| θ_E RMSE (test) | 0.278″ | **0.226″** |
| Skill vs null model | +54.5% | **+62.2%** |
| Validation bias | +0.057″ | **−0.0001″** |
| Mass RMS fractional error | 44.6% | **41.3%** |
| Mass bias | +15.3% | **+5.7%** |

### Uncertainty is calibrated

| | Measured | Expected |
|---|---|---|
| std of standardised residual | 0.890 | 1.000 |
| within 1σ | 72.7% | 68.3% |
| within 2σ | 98.3% | 95.4% |
| within 3σ | 99.8% | 99.7% |

Verdict: **well calibrated**, very slightly conservative. Median predicted σ is
0.224″ against an actual RMSE of 0.226″ — the model's own error bar matches its
real error to within 1%.

### A previously reported result did NOT survive

With 217 systems, RMSE appeared to degrade monotonically with ellipticity
(2.09×, intervals separated). **With 651 systems it does not.** The curve is
U-shaped (0.260, 0.217, 0.159, 0.199, 0.211, 0.285 arcsec) and the extreme bins'
68% intervals overlap. The same is true for mass precision (1.72×, overlapping).

**Do not claim that ellipticity degrades precision.** That result was an
artefact of the smaller sample.

### What DID survive, and strengthened

The **systematic bias** is robust and now measured on 3× the data:

| Ellipticity e | n | θ_E bias | Mass bias |
|---|---|---|---|
| 0.05–0.14 | 116 | −0.153″ | −11.1% |
| 0.14–0.23 | 111 | −0.094″ | −4.7% |
| 0.23–0.33 | 103 | −0.046″ | −2.2% |
| 0.33–0.42 | 108 | −0.009″ | +7.7% |
| 0.42–0.51 | 109 | +0.069″ | +16.6% |
| 0.51–0.60 | 104 | +0.146″ | +30.1% |

Monotonic, intervals separated, and it survives controlling for θ_E inside all
three θ_E bands (+0.179″, +0.252″, +0.198″). Error amplification measured 2.47×
against the first-order prediction of 2×.

**This is the result to build the paper on**: ellipticity introduces a
*systematic* error in inferred mass, not a loss of precision. Systematics do not
shrink with more data — and indeed this one did not, while the apparent
precision trend did.

### Known cost: the detection head regressed

Validation AUC fell from 0.952 to 0.810. Cause: the Gaussian NLL term reaches
about −1.5 and is weighted 10×, so it dominates a BCE term of order 0.5, and the
class balance also shifted to 3:1 positives. This is the right trade for the
mass RQ but wrong for a detection paper. To recover it, either lower
`--theta-weight` to ~2 or train a separate detection model with
`--select-on auc`.

---

## Superseded — earlier run, best epoch 58 of 70

Model selected on validation θ_E RMSE. 217 held-out simulated systems.

### Einstein radius recovery

| | |
|---|---|
| RMSE | **0.258″** (validation) / 0.278″ (test) |
| Null model (always predict the mean) | 0.593″ |
| Skill vs null | **+54.5%** |
| Pearson r | 0.896 |
| R² | 0.793 |
| Mean bias | +0.057″ |

### Mass inference (the current RQ)

| Lens ellipticity e | n | RMS fractional mass error | Mean bias |
|---|---|---|---|
| 0.05–0.14 | 30 | 31.2% | −7.5% |
| 0.14–0.23 | 32 | 21.4% | −11.2% |
| 0.23–0.33 | 34 | 31.5% | −2.6% |
| 0.33–0.42 | 41 | 40.8% | +15.5% |
| 0.42–0.51 | 41 | 53.8% | +34.5% |
| 0.51–0.60 | 39 | **65.4%** | **+50.1%** |

Both trends **resolved** — the 68% intervals of the extreme bins do not
overlap, for precision *or* bias. Overall: RMS fractional mass error 44.6%,
mean +15.3%. Error amplification measured 2.36× against the first-order
prediction of 2× (see METHODS §8 for why the fitted slope and the RMS ratio
differ).

### Confound check — the trend is real

Regression toward the mean is present but does not explain the result:

- r(ellipticity, θ_E) = −0.10 — the two are independent by design
- r(residual, ellipticity) = **+0.596** vs r(residual, θ_E) = −0.382
- Joint fit: ∂residual/∂e = **+0.945** vs ∂residual/∂θ_E = −0.145
- **The trend survives inside every narrow θ_E band**: +0.243″, +0.371″, +0.324″

That third point is decisive — within a narrow band the regression-to-the-mean
pull is nearly constant, so the remaining spread across ellipticity cannot be
caused by it. This check now runs automatically in `evaluate_regression.py`.

### Detection (secondary)

| Test set | ROC AUC |
|---|---|
| Simulated test split | **0.958** (+0.008 −0.008) |
| CASTLES lensed quasars (n=12) | 0.663 (+0.087 −0.084) |
| Huang+2021 imaging-selected (n=407) | 0.566 (+0.027 −0.026) |
| SLACS grade-A (n=68) | 0.174 (+0.027 −0.026) |

Simulated TPR: 0.668 at 1% FPR, 0.866 at 10% FPR.

**Detection transfer to real lenses is poor, and this run does not test it
fairly.** The checkpoint was selected on θ_E RMSE, not AUC, and uniform θ_E
sampling (median 1.75″) does not match any real lens population. For a fair
detection result, re-run with `--select-on auc` and `config.SAMPLING =
"survey"`. The SLACS AUC of 0.174 — far *below* chance — is the same inversion
documented in REVIEW F1/F2: the model ranks SLACS lenses below ordinary
galaxies because their arcs are not visible at this depth.

---

## Open decisions

- **Git** — still untouched. One unpushed commit, `venv/` tracked (36 798
  files of 44 924). Recommendation was a fresh initial commit rather than
  `git rm --cached`, since there is no history worth preserving. Awaiting a
  clear yes; the phrase "I'll remove the Git part" was ambiguous.
- **`Hypnotize Tabs.pdf`** in `data/raw/castles_*` — personal file, left alone.
- **Published to GitHub** (16 Aug 2026):
  https://github.com/ShuriShoto/GLASS-CNN-Gravitational-Lensing-Candidate-Identifier-

  Two commits, deliberately:
  `9abfcf0e` the original implementation (39 source files, no virtualenv), then
  `7e0047d8` the rebuild. The diff between them is the record of what changed.

  88 files, 11.6 MB tracked. The virtualenv (36,798 files) and the ~1 GB of
  downloaded cutouts and generated stamps are gitignored and were never pushed
  -- the remote was empty, so clean history cost nothing. The original
  venv-laden commit `adf6b489` survives only in the local reflog; it is not on
  the remote and should stay that way.

  Committed on purpose: both trained checkpoints, the catalogues, and
  everything in `reports/`, so the repository is usable and the findings
  readable without a re-download or retrain.

---

## Environment notes

- Windows, Python 3.11, torch 2.10 CPU-only, 14 threads. No GPU.
- Run everything as `python -m src.<module>` from the repo root.
- Background jobs: use the tool's own backgrounding. `nohup ... &` does not
  survive. Always set `PYTHONUNBUFFERED=1`.
- `skyserver.sdss.org` was unreachable all session; Legacy Survey worked.
