# Methods reference

Precise record of what the code does, with equations, parameter values and
sources. This is reference material for the implementation — it documents the
method so it can be reproduced or written up, and it is not itself a write-up.

---

## 1. Imaging data

| Property | Value |
|---|---|
| Survey | DESI Legacy Imaging Surveys, Data Release 9 |
| Bands | *g*, *r*, *z* |
| Format | FITS, float32, linear surface brightness (nanomaggies) |
| Pixel scale | 0.262 arcsec px⁻¹ (native — stamps are never resampled) |
| Stored stamp | 96 × 96 px = 25.2 × 25.2 arcsec |
| Network input | central 64 × 64 px = 16.8 × 16.8 arcsec |
| Typical seeing | ≈ 1.2 arcsec FWHM |

Bands are mapped *z* → R, *r* → G, *g* → B, so channel index 2 is the bluest.

**Why FITS rather than JPEG.** The service also offers 8-bit RGB cutouts, which
it has already asinh-stretched. In those, sky sits near 55 DN with a median
absolute deviation of ≈ 20 DN, so a deflector peaks at only ≈ 7.5σ above sky and
an arc at a realistic 10 % of that is ≈ 0.75σ — below the noise before any
analysis begins. Measured on SLACS J0946+1006, the same field in FITS:

| Band | Sky | Noise (σ) | Peak | Peak/σ |
|---|---|---|---|---|
| g | +0.00163 | 0.00349 | 0.175 | 50 |
| r | +0.00416 | 0.00794 | 0.801 | 100 |
| z | +0.00882 | 0.01712 | 1.766 | 103 |

**Quality gating.** A stamp is kept only if a source is detected within 2 arcsec
of the centre at ≥ 8σ (≥ 5σ for confirmed lenses, which are few and precious),
fewer than 20 % of pixels are exactly zero (Legacy returns exact zeros for sky
outside its footprint; in linear units this is unambiguous, since real sky always
carries noise), and — for the galaxy sample — the central significance is
≤ 800σ, which excludes saturated stars.

---

## 2. Catalogues

| Catalogue | Use | n retained | Source |
|---|---|---|---|
| SDSS DR16 spectroscopic galaxies, 0.15 < z < 0.35, r < 18.5 | Backgrounds and negatives | 1 987 | VizieR `V/154/sdss16` |
| SLACS grade A | Real-lens test (spectroscopically selected) | 68 | Bolton et al. 2008, VizieR `J/ApJ/682/964` |
| SLACS grade X | Hard negatives (candidates imaging refuted) | 42 | same |
| CASTLES lensed quasars | Real-lens test (bright, point-source) | 12 | names resolved via Sesame |
| Huang et al. 2021, human score ≥ 3.0 | Real-lens test (imaging-selected) | 407 | NeuraLens, USF |

The galaxy sample is deliberately matched to the SLACS deflector population —
massive, intermediate-redshift early types — so that the classifier cannot
separate the classes on host-galaxy properties alone.

---

## 3. Lens simulation

Each positive is produced by ray-tracing a background source through a mass
model and adding the result to a real galaxy stamp.

### 3.1 Deflection

Singular isothermal ellipsoid (Kormann, Schneider & Bartelmann 1994; Keeton
2001), in the lens frame with the major axis along *x*, axis ratio *q*, Einstein
radius *b*, core radius *s* = 0.01 arcsec for numerical regularisation:

```
ψ   = √( q²(s² + x²) + y² )

α_x = (b / √(1−q²)) · arctan(  √(1−q²) · x / (ψ + s)     )
α_y = (b / √(1−q²)) · arctanh( √(1−q²) · y / (ψ + q²s)   )
```

As *q* → 1 this reduces to the circular case |α| = *b*. External shear
(γ₁, γ₂) is added in the image frame:

```
α_x += γ₁x + γ₂y
α_y += γ₂x − γ₁y
```

### 3.2 Source

Elliptical Sérsic profile, with the Ciotti & Bertin (1999) expansion for *bₙ*:

```
I(R) = exp{ −bₙ [ (R/Rₑ)^(1/n) − 1 ] }
bₙ   ≈ 2n − 1/3 + 4/(405n) + 46/(25515n²)
```

### 3.3 Ray tracing

The lens equation **β** = **θ** − **α**(**θ**) is solved forward: for each
image-plane position the source-plane position is computed and the Sérsic
profile evaluated there. Surface brightness is conserved by lensing, so this
directly gives the lensed image.

Tracing is done on a grid supersampled 3× and then block-averaged. Without it a
one-pixel-wide arc aliases badly. The result is convolved with a Gaussian PSF of
σ = FWHM / 2.3548 / 0.262 px.

### 3.4 Brightness

Arc peak surface brightness is set as a fraction of the **deflector's** peak, not
of the sky noise:

```
A = max( C · I_deflector,peak ,  S · σ_sky )
```

with contrast *C* log-uniform in [0.05, 0.60] and a detectability floor *S*
log-uniform in [1.5, 6.0]. `I_deflector,peak` is the 99.5th percentile within
1.5 arcsec of centre — a percentile rather than the maximum, so a single hot
pixel cannot set the scale.

Scaling to the sky instead of the deflector was an error worth recording: since
the deflector peaks at only ≈ 7.5σ in 8-bit data, arcs requested at 4–40σ came
out several times brighter than the galaxy lensing them. The resulting model
scored 0.958 on simulations and **0.325 — worse than chance — on real lenses**,
having learned "conspicuous blue excess ⇒ lens".

### 3.5 Parameter distributions

| Parameter | Distribution | Justification |
|---|---|---|
| θ_E | lognormal, median 1.35″, σ_log 0.35, clipped [0.70, 2.80]″ | Covers the measured SLACS range (median 1.17″) and extends to systems an imaging search can resolve |
| Lens axis ratio *q* | 𝒩(0.78, 0.11), clipped [0.50, 0.97] | SLACS `qSIE`, median 0.79 |
| External shear \|γ\| | \|𝒩(0, 0.045)\| | Typical for SLACS-like environments |
| Source offset | U(0, 0.85) × θ_E | Spans rings, arcs + counter-image, and single images |
| Source Rₑ | U(0.10, 0.45)″ | Compact star-forming background sources |
| Sérsic *n* | 𝒩(1.0, 0.25), clipped [0.5, 2.0] | Disc-like |
| Colour | blue-weighted, randomised | Background sources are star-forming; deflectors are red |

SLACS measured values (Bolton et al. 2008, table 5, n = 63): θ_E mean 1.20″,
median 1.17″, σ 0.26″, range 0.69–1.78″; *q* median 0.79.

---

## 4. Class construction

Every parent galaxy is assigned to exactly one split by a stable SHA-256 hash of
its name (70 / 15 / 15). Hashing rather than shuffling means adding data never
reassigns existing objects.

Within its split each parent contributes a **matched pair**:

- **Positive** — the stamp with a ray-traced arc injected.
- **Negative** — the same stamp, half of them with an *unlensed* blue companion
  injected instead, drawn from the identical colour, brightness and radial-offset
  distributions as the arcs.

Because a pair shares its background, noise realisation, neighbours and
deflector, the only difference is the arc. The companion negatives further
remove colour and brightness as usable cues, leaving lensing *morphology* —
tangential elongation, curvature centred on the deflector, a counter-image
opposite — as the only signal.

The SLACS grade-A, CASTLES and Huang sets are held out entirely: never trained
on, never validated on, never used to select a threshold.

---

## 5. Preprocessing

Per stamp, per channel, with sky and noise estimated from the stamp itself
(median and 1.4826 × MAD):

```
z   = (x − sky) / σ
out = arcsinh(z / Q) / arcsinh(z_max / Q),    Q = 3,  z_max = 60
```

clipped to [−0.25, 1.25]. This maps 1σ → 0.089, 3σ → 0.24, 10σ → 0.52, so the
faint regime where arcs live occupies most of the dynamic range.

**Augmentation** (training only): a uniformly random element of the dihedral
group D4 — four rotations × optional reflection. Lensing has no preferred
orientation or handedness, so the label is *exactly* invariant under D4; this is
a correct 8× multiplier rather than a plausible one. Plus translation of up to
±4 px and additive Gaussian noise up to 0.05 in stretched units.

---

## 6. Network

| Stage | Output |
|---|---|
| Conv 3×3, 32 ch, BN, ReLU | 64² |
| Residual block 32 → 32, max-pool 2 | 32² |
| Residual block 32 → 64, max-pool 2 | 16² |
| Residual block 64 → 96, max-pool 2 | 8² |
| Residual block 96 → 128, max-pool 2 | 4² |
| Dropout2d(0.3), global average pool | 128 |
| Linear 128 → 1 | logit |

493 409 trainable parameters. Each residual block is two 3×3 convolutions with
batch normalisation and a projection shortcut.

Global average pooling replaces a flatten-and-dense head. In the original
network a single `Linear(64·12·12, 128)` held 1.18 M of 1.22 M parameters — 97 %
of capacity in one layer, on a few thousand images — and hard-coded the input
size into the architecture.

**Training.** BCEWithLogitsLoss with positive-class weighting; AdamW,
lr 3 × 10⁻⁴, weight decay 10⁻⁴; cosine annealing over 70 epochs; batch size 64;
gradient-norm clipping at 5.0; early stopping on validation ROC AUC with
patience 15; the best checkpoint is retained, not the last. Python, NumPy and
Torch seeds are all fixed.

---

## 7. Metrics

**Completeness at fixed false-positive rate.** The operating threshold is the
(1 − f) quantile of the negative scores, fixed on the *validation* split and then
applied unchanged to the test sets. For a search over millions of galaxies, a
10 % false-positive rate yields an unreviewable candidate list, so completeness
at 1 % FPR is the operationally meaningful figure.

**Counting uncertainty.** Completeness in a bin is *k* detections from *n*
injected lenses. The Wilson score interval is used:

```
            p̂ + z²/2n  ±  z √( p̂(1−p̂)/n + z²/4n² )
    CI  =   ───────────────────────────────────────
                        1 + z²/n
```

with z = 1 for a ≈ 68 % ("one sigma") interval. The naive √(p̂(1−p̂)/n) is not
used because it collapses to zero at p̂ = 0 or 1, claiming perfect knowledge from
a handful of trials — at 18/18 it gives ±0.000, where Wilson gives
1.000 (+0.000 −0.053).

**Resampling uncertainty.** ROC AUC has no closed-form error, so a bootstrap
over 2 000 resamples is used, drawing positives and negatives independently to
preserve class balance.

**What these do not capture.** Both are *statistical* uncertainties — they
describe how much a result would move given a different sample of the same kind.
Neither bounds the *systematic* error, which here is the possibility that
simulated arcs differ consistently from real ones. Only the three independent
real-lens test sets bound that, and the spread between them is the honest
estimate of its size.

---

## 8. Lens mass from the Einstein radius

The projected mass enclosed within the Einstein radius is

```
              c²     D_l · D_s
    M_E  =  ────── · ───────── · θ_E²
             4G        D_ls
```

with θ_E in radians and D_l, D_s, D_ls the angular diameter distances to lens,
to source, and between them (flat ΛCDM with H0 = 70 and Ωm = 0.3, via `astropy.cosmology`).

**Validation.** For SLACS J0037-0942 (θ_E = 1.53″, z_l = 0.1955, z_s = 0.6322)
this gives **M_E = 3.04 × 10¹¹ M☉**, consistent with the published lensing mass
for that system. A factor-of-two slip in the constants, or an arcsec/radian
error, would miss by orders of magnitude.

**Redshifts are an analysis-time parameter, not a simulation input.** The
simulation produces an angular configuration; θ_E is the only lensing quantity
the pixels encode. Redshifts enter solely in converting that angle to a mass, so
they are assigned per system deterministically (SHA-256 of the system name) from
z_lens ∈ [0.10, 0.45] and z_source = z_lens + [0.20, 0.90], capped at 1.30 —
SLACS-like ranges. Stated plainly: **the network never sees a redshift and is
not inferring one.**

**Lensing efficiency.** At fixed θ_E, a more distant source implies a *smaller*
mass, because D_s/D_ls falls as the source recedes. From z_s = 0.3 to 4.0 at
z_lens = 0.2, the implied mass drops from 6.2 to 2.2 × 10¹¹ M☉, most of it
before z_s ≈ 1.

### Error propagation

Since M ∝ θ_E², writing the fractional Einstein-radius error as ε:

```
    ΔM/M  =  (1 + ε)² − 1  =  2ε + ε²
```

Two consequences that are easy to conflate, and which the tests pin down:

- A least-squares slope of ΔM/M against ε through the origin gives
  2 + E[ε³]/E[ε²]. For a **symmetric** error distribution E[ε³] = 0, so the
  **slope stays at 2 regardless of how large the errors are.**
- The **RMS ratio** does grow: E[(2ε + ε²)²] = 4σ² + 3σ⁴, so the ratio is
  √(4 + 3σ²). At σ = 0.30 that is 2.07.

Quoting the fitted slope as evidence of "more than 2× amplification" would be
wrong; the RMS ratio is the honest statement. Both are reported.

### Two effects of ellipticity, kept separate

| Effect | Signature | Nature |
|---|---|---|
| Scatter in recovered θ_E propagating into mass | RMS fractional mass error rising with e | Statistical — shrinks with more data |
| Convention-dependence of "the Einstein radius" for a non-circular lens (intermediate-axis vs major-axis normalisations differ by √q) | **Bias** in mass growing with e | Systematic — does not shrink with more data |

Separating these is the substance of the mass research question. `evaluate_mass.py`
reports precision and accuracy in adjacent panels for exactly this reason, and
states whether each trend is resolved at the available sample size rather than
leaving it to be eyeballed.

---

## 9. Reproducibility

```bash
python -m src.dataset.catalogs
python -m src.dataset.download_cutouts --galaxies 1600 --search-set 250
python -m src.dataset.build_dataset
python -m src.training.train
python -m src.analysis.evaluate
```

Seeds are fixed (`config.RANDOM_SEED = 1234`); catalogues are cached to
`data/catalogs/` so a run is reproducible even if VizieR is unavailable; split
assignment is content-based rather than random; and each checkpoint stores the
geometry and stretch parameters it was trained under, so inference cannot
silently use different preprocessing.

---

## References

- Bolton, A. S., et al. 2008, *ApJ* **682**, 964 — SLACS V. VizieR `J/ApJ/682/964`
- Ciotti, L., & Bertin, G. 1999, *A&A* **352**, 447 — Sérsic *bₙ*
- Huang, X., et al. 2021, *ApJ* **909**, 27 — lenses in the Legacy Surveys
- Keeton, C. R. 2001, astro-ph/0102341 — softened isothermal ellipsoid
- Kormann, R., Schneider, P., & Bartelmann, M. 1994, *A&A* **284**, 285 — SIE
- Wilson, E. B. 1927, *JASA* **22**, 209 — score interval
