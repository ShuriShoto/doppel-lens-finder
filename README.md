# Gravitational lens finder

A convolutional classifier that searches wide-field survey imaging for strong
gravitational lenses — foreground galaxies massive enough to bend light from a
background galaxy into arcs, rings or multiple images.

Trained on ray-traced simulations injected into real sky cutouts, and evaluated
against the confirmed SLACS lens sample.

---

## Pipeline

```
catalogs.py          VizieR: SLACS lens catalogue + matched galaxy sample
        |
download_cutouts.py  Legacy Survey cutouts, rejected unless a source is
        |            actually detected at the centre
        |
lens_simulation.py   SIE + external shear + Sersic source, ray-traced,
        |            PSF-convolved, injected into real stamps
        |
build_dataset.py     Grouped split by parent object; matched positive /
        |            negative pairs; SLACS grade-A held out entirely
        |
train.py             AdamW + cosine, early stopping on validation AUC
        |
evaluate.py          Simulated test set, real lenses, completeness curves
        |
search.py            Rank new cutouts at a calibrated false-positive rate
        |
followup.py          Spectroscopic cross-match of surviving candidates
```

### Running it

```bash
pip install -r requirements.txt
```

```bash
python -m src.dataset.catalogs
```

```bash
python -m src.dataset.download_cutouts --galaxies 2600
```

```bash
python -m src.dataset.build_dataset
```

```bash
python -m src.training.train
```

```bash
python -m src.analysis.evaluate
```

Score a single position on the sky:

```bash
python -m src.training.predict --ra 9.47171 --dec -9.70558
```

---

## Design decisions that matter

**Imaging comes from the DESI Legacy Imaging Surveys, not SDSS.** SDSS seeing
is ~1.4" FWHM while the SLACS lenses have a median Einstein radius of 1.17",
so the entire lensed image sits inside one seeing disc — unresolvable in
principle. Legacy DR9 is ~1.1–1.2" at 0.262"/px and about two magnitudes
deeper. `config.CUTOUT_LAYER` can be set back to `"sdss"` for a like-for-like
comparison.

**Stamps are never resampled.** Cutouts are requested at the native pixel
scale and cropped, not resized. Interpolating an already-lossy 8-bit JPEG
destroys exactly the low-surface-brightness structure the search depends on.

**Positives are ray-traced, not drawn.** A Sersic source is propagated through
a singular isothermal ellipsoid with external shear via the lens equation
`β = θ − α(θ)`, supersampled 3×, then convolved with the survey PSF. Arc
curvature, thickness, parity and counter-image geometry all fall out of the
physics. Einstein radii follow a lognormal covering the measured SLACS range
and extending to 2.8", since a spectroscopically selected sample is biased
toward systems too small for an imaging search to resolve.

**Negatives are matched to positives.** Every parent galaxy contributes a pair:
the same stamp with and without an injected arc, so background, noise,
neighbours and deflector are identical and only the arc differs. Half the
negatives additionally receive an *unlensed* blue companion drawn from the same
colour and brightness distributions as the arcs — the confuser that dominates
real false-positive lists. This leaves lensing morphology as the only usable
signal.

**Splits are grouped and hash-assigned.** A parent object lands in exactly one
split, determined by a stable hash of its name, so adding data does not reshuffle
existing assignments. The 57 SLACS grade-A lenses are held out completely and
never touched during training, validation, or threshold selection.

**Metrics are reported at a fixed false-positive rate.** Sweeping millions of
galaxies at 10% FPR yields an unreviewable candidate list. `TPR @ 1% FPR` is
the operationally meaningful number, and completeness is broken out against
Einstein radius and arc brightness so a single scalar cannot hide the fact that
0.8" and 1.7" systems behave completely differently.

---

## Known limitations

- **8-bit JPEG cutouts are the binding constraint.** Sky sits around 55 DN with
  a ~20 DN MAD, so the deflector's peak is only ~7.5 sigma above sky and an arc
  at a realistic 10% of that is ~0.75 sigma — below the noise. The service's own
  asinh stretch plus 8-bit quantisation has already thrown away the dynamic
  range a faint-arc search needs. Flux is also *added* in that stretched space,
  which is not exactly invertible.

  Switching to `fits-cutout` (same host, same parameters, float32 nanomaggies
  per band) is the single highest-value change remaining. See `docs/REVIEW.md`
  finding F2.

- **SLACS is the wrong real-world benchmark for an imaging search.** It was
  selected spectroscopically, from residual emission lines in SDSS fibre
  spectra, so its selection function is biased toward systems too small and
  faint to find in imaging — median Einstein radius 1.17" against ~1.2" seeing.
  Subtracting an axisymmetric model from the largest grade-A systems leaves
  residuals consistent with noise. An imaging-selected catalogue (Huang et al.
  2020/2021, Storfer et al. 2022) is the appropriate comparison.
- **The deflector's mass is not tied to its light.** Einstein radius is drawn
  independently of the host galaxy's luminosity, so a small number of
  simulations pair an implausibly large ring with a faint galaxy.
- **Simulated positives cannot capture every real morphology** — mergers in the
  source plane, multiple sources, and dust lanes in the deflector are all
  absent. The real-lens evaluation is what bounds this gap.
- **Legacy DR9 has coverage gaps.** About 19% of SLACS positions and 25% of
  galaxy targets are rejected by the central-detection test, mostly from
  uncovered sky rather than from genuinely absent sources.

---

## Data provenance

| Source | Use | Reference |
|---|---|---|
| SLACS grade A (57 systems) | Real-lens holdout test set | Bolton et al. 2008, VizieR `J/ApJ/682/964` |
| SLACS grade X (34 systems) | Hard negatives — candidates imaging refuted | same |
| SDSS DR16 spectroscopic galaxies, 0.15 < z < 0.35, r < 18.5 | Backgrounds and negatives | VizieR `V/154/sdss16` |
| Legacy Survey DR9 imagery | All cutouts | legacysurvey.org |

`data/processed/` and `data/unlabeled/` hold the previous dataset. They are
superseded — see `docs/REVIEW.md` — and nothing in the current pipeline reads
them.
