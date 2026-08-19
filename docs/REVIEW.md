# Code review — findings and remediation

Review of the repository at commit `adf6b489`. Findings are ordered by impact
on the scientific result, not by how much code they touch.

---

## Critical

### C1. The confirmed-lens coordinates were wrong

`data/real_lenses.csv` and `data/real_lenses_sdss.csv` gave positions for 20
SLACS lenses. Checked against Bolton et al. (2008) via VizieR `J/ApJ/682/964`:

| System | CSV RA | Catalogue RA | Offset |
|---|---|---|---|
| J0029−0055 | 7.4796 | 7.28237 | 710″ |
| J0029−0055 (sdss csv) | 7.4080 | 7.28237 | 457″ |
| J0037−0942 | 9.4328 | 9.47171 | 138″ |
| J0037−0942 (sdss csv) | 9.4780 | 9.47171 | 23″ |

Cutouts were 101″ across, so most "confirmed lens" images did not contain the
lens. Stacking all 19 shows **no central source whatsoever** — the radial
profile is flat, and lower at the centre than at r = 8–12 px. Every accuracy,
recall and AUC figure in the repository was computed against this.

`data/catalogs/real_lenses_slacs_bells.csv` and `data/lens_coords.csv` were
three rows each of placeholder values (`161.1234, 12.5678`).

**Fixed** — `src/dataset/catalogs.py` pulls the catalogue from VizieR. The
confirmed-lens sample went from 20 wrong positions to 57 verified ones, and the
same query supplies the measured Einstein radii used to calibrate the simulator.

### C2. The candidate search ran over blank sky

`data/unlabeled/` — the 1500 stamps the whole search was performed on — came
from `download_unlabeled.py`:

```python
ra  = random.uniform(120, 240)
dec = random.uniform(-1, 60)
```

The stored coordinates confirm it: perfectly flat histograms across the full
range, full `random.uniform` float precision. A sibling script,
`download_unlabeled_specobj.py`, did query real galaxy positions, but wrote to
the same directory with the same filename pattern and was evidently never run.

This is why `ranked_candidates.csv` tops out at 0.713, why `strong_candidates.csv`
and `weak_candidates.csv` are header-only, and why the spectroscopic follow-up
found no spectra for the top hits — there were no galaxies there.

The training negatives (`download_nonlenses.py`, random RA 150–230) had the same
problem, so the classifier was trained to separate *empty sky* from *empty sky
with a white arc*, then applied to... empty sky.

**Fixed** — `catalogs.fetch_deflector_like_galaxies()` draws a real galaxy
sample matched to the SLACS deflector population (0.15 < z < 0.35, r < 18.5),
and `download_cutouts.py` verifies a source is actually detected at the centre
before keeping a stamp.

### C3. Train/test leakage

`LensDataset` mapped the folder name `lens_real_sdss` to label 1. That folder
existed under both `data/processed/train/` and `data/processed/test_real/`, and
all 19 files were **byte-identical** between them (md5 verified). So
`evaluate_sdss_realset.py` scored the model on images it had trained on. Its
reported 11/19 recall is an upper bound on a number that was never measured.

**Fixed** — `build_dataset.py` assigns each parent object to exactly one split
via a stable hash and asserts no parent spans splits. Grade-A lenses are held
out entirely.

### C4. Simulated arcs were 10–30× too large, and not lensing

`simulate_lenses.py` drew a white `ImageDraw.arc` of radius 18–45 px on a 256 px
stamp. At 0.396″/px that is an Einstein radius of 7–18″ — larger than most
galaxy *clusters*, and 10–30× the SLACS median of 1.17″.

Combined with the 256 → 100 px resize in `preprocess.py`, the effect compounds:
a real 1.2″ ring shrinks to about two pixels and vanishes, while a drawn 15″ arc
survives easily. The network learned "find the big white circle".

**Fixed** — `lens_simulation.py` ray-traces a Sersic source through an SIE plus
external shear (`β = θ − α(θ)`), supersamples 3×, convolves with the survey PSF,
and injects into a real stamp. Verified against the lens equation: on-axis
sources give complete Einstein rings, offset sources give arc-plus-counter-image,
and external shear produces the expected brightness asymmetry.

### C5. The "real set" evaluation compared two telescopes

`evaluate_realset.py` compared `test_real/lens_real` (25 CASTLES images,
505–541 px, **Hubble**) against `test_real/non_lens` (25 SDSS cutouts, 256 px).
Different instrument, pixel scale, PSF, depth and noise. A classifier separates
those populations perfectly without ever looking at a lens; the number measured
telescope, not lensing.

**Fixed** — removed. All evaluation is now instrument-matched.

---

## High

### H1. 97% of model capacity sat in one fully connected layer

`nn.Linear(64*12*12, 128)` held 1.18M of 1.22M parameters, trained on a few
thousand images. It also hard-coded the input size into the architecture — the
`12*12` was only correct for a 100 px input, and nothing checked.

**Fixed** — global average pooling. 493k parameters, almost all convolutional,
and the architecture no longer depends on input size.

### H2. No validation set was ever used

`train.py` ran a fixed 15 epochs and saved the last one. `make_splits.py` built
a proper 70/15/15 split into `data/splits/` — 3150 images — that nothing ever
read. There was no signal at any point about overfitting.

**Fixed** — validation each epoch, model selection and early stopping on
validation ROC AUC, best checkpoint retained.

### H3. No hard negatives

Negatives were blank sky. At survey resolution a 1″ Einstein ring is comparable
to the seeing disc, so a real lens often presents as "blue flux beside a red
galaxy" — and so does a projected blue companion, a star-forming knot, or a
minor merger, which outnumber lenses by orders of magnitude. With only blank-sky
negatives, "detect blue flux near a galaxy" is a loss-minimising solution that
scores well in testing and floods a real search with false positives.

**Fixed** — half the negatives receive an unlensed blue companion drawn from the
same colour and brightness distributions as the arcs. The 34 SLACS grade-X
systems (spectroscopic candidates that imaging refuted) are also included.

### H4. `sigmoid` + `BCELoss` instead of `BCEWithLogitsLoss`

Computes `log(sigmoid(x))` in two steps and loses precision at the tails —
precisely where a rare-object search operates.

**Fixed.**

### H5. No augmentation

Lensing has no preferred orientation, so the label is exactly invariant under
the dihedral group D4 — a free, *correct* 8× multiplier that was unused.

**Fixed** — D4 plus bounded translation and mild noise.

### H6. Raw [0,1] pixels put the entire signal in the bottom 4% of the range

Typical sky is 2–3 DN with a ~1 DN MAD; an arc sits a few DN above it.
`preprocess.py` fed that to the network directly, competing with 8-bit
quantisation.

**Fixed** — per-stamp asinh stretch in units of local sky noise. 1σ → 0.09,
3σ → 0.24, 10σ → 0.52, so the faint regime gets most of the dynamic range.

---

## Medium

| # | Issue | Resolution |
|---|---|---|
| M1 | Dead quasar veto: `quasar_color_veto(None, None, None)` always returns `False`, so the branch was unreachable | Applied only when photometry exists; `None` distinguished from "not a quasar" |
| M2 | Two mutually exclusive import conventions — `from src.model...` (needs `python -m` from root) vs bare `from model...` with a `sys.path` hack (needs direct execution) | All modules use package-absolute imports |
| M3 | Saturation cut `tensor.max() > 0.98` fires on a single hot pixel, passes a stamp half-covered by a diffraction spike | Fraction-based saturation and dead-pixel tests |
| M4 | Thresholds 0.95 / 0.85 chosen by eye with no reference to any measured false-positive rate | Derived from the validation split at a stated FPR |
| M5 | Download acceptance test was `len(content) > 3000` — blank sky passes | Requires a detected source within 2″ of centre |
| M6 | Three evaluation scripts disagreeing; one reimplemented ROC/AUC by hand with a trapezoid over unsorted points | Single `evaluate.py` using sklearn |
| M7 | Image size hard-coded in four places with three different values (100, 128, `12*12`) | `src/config.py` |
| M8 | 302 `star_artifacts` downloaded but referenced by no class map; `lens_castles`, `lens_candidates`, `lens_real_castles` empty but mapped | Superseded |
| M9 | `split_train_test.py` moved files in place, so re-running it reshuffled an already-split dataset | Hash-based assignment, stable under re-runs |
| M10 | Spectroscopic follow-up recorded network failures as "no spectra found" and reported 0 matches as a measurement | Explicit `status` field separating errors from negatives |
| M11 | No `requirements.txt`, no `.gitignore`, `README.md` was an empty *directory* | Added |
| M12 | Eight near-duplicate `download_*.py` differing only in hard-coded paths | One parameterised downloader |

---

## Findings from the rebuilt evaluation

Two things only became visible once there was an honest held-out real-lens
test. Both are recorded here because they bound what this project can achieve,
and neither was detectable under the old setup — the old "real lens" images did
not contain lenses, so nothing could have surfaced them.

### F1. Arc brightness must scale with the deflector, not the sky

The first rebuilt simulator scaled arc peak surface brightness to a multiple of
the *sky noise* (4–40 sigma). In these stamps the deflector's own peak is only
about 7.5 sigma above sky, so that produced arcs several times brighter than the
galaxy lensing them — a bright blue blob smothering the centre, which is not
what a lens looks like.

The consequence was measurable and instructive: the model reached 0.958 AUC on
simulations and **0.325 on real lenses — worse than chance**, scoring real
lenses (median 0.009) *below* plain galaxies (median 0.032). It had learned
"conspicuous blue excess ⇒ lens", and since real lenses have no conspicuous blue
excess while some ordinary galaxies do, the ranking inverted.

An AUC below 0.5 on a held-out set is worth more than a mediocre one: it says
the simulation and the sky disagree systematically, which is a far more specific
diagnosis than "accuracy is low".

Arc brightness is now drawn as a fraction of the deflector's peak surface
brightness (5–60%, log-uniform), floored at 1.5–6 sigma above sky so faint
deflectors do not yield pure label noise. `inject_companion` uses the identical
scaling, so positives and hard negatives remain matched on contrast.

### F2. SLACS arcs are at or below the noise in Legacy DR9 JPEG cutouts

Subtracting an azimuthally-symmetric model from the 8 largest-Einstein-radius
grade-A systems (theta_E 1.41–1.71") leaves residuals consistent with noise. The
arcs are not recoverable from this imaging.

This is expected rather than alarming, and it is a statement about the data, not
the model:

- SLACS was selected **spectroscopically**, from residual emission lines in SDSS
  fibre spectra. Its selection function is biased precisely toward systems too
  small and too faint to be found in imaging — median theta_E 1.17" against
  ~1.2" seeing. Recovering them from imaging is not a task the sample was ever
  built to support.
- The 8-bit JPEG cutouts compound it. Sky sits around 55 DN with a ~20 DN MAD,
  so the deflector's peak is only ~7.5 sigma above sky and an arc at a realistic
  10% of that is ~0.75 sigma. The dynamic range needed simply is not present
  after the service's own asinh stretch and 8-bit quantisation.

Two things follow, and both are the natural next step rather than work this
review completed:

1. **Use FITS, not JPEG.** The Legacy viewer serves `fits-cutout` with the same
   parameters, giving float32 nanomaggies per band at full dynamic range. This
   is the single highest-value remaining change; a first attempt here was
   rate-limited (HTTP 429) by the concurrent JPEG download.
2. **Benchmark against an imaging-selected lens sample.** SLACS is the wrong
   yardstick for an imaging search. Catalogues from CNN searches over the Legacy
   Surveys (Huang et al. 2020/2021, Storfer et al. 2022) contain lenses that are
   by construction visible in exactly this data. They were not on VizieR under
   the queries tried here and would need fetching from the journals directly.

Until then, the simulated-test-split numbers measure arc sensitivity under
controlled conditions, and the real-lens number is a lower bound set largely by
the data rather than the architecture. Both are reported, and they should not be
conflated.

### Measured result after both fixes

Trained on 2,788 stamps (1,382 positive / 1,406 negative) from 1,987 galaxies,
70 epochs, best at epoch 67.

| Test set | ROC AUC | AP | TPR @ 1% FPR | TPR @ 10% FPR |
|---|---|---|---|---|
| Simulated, held-out parents, matched pairs | 0.947 | 0.948 | 0.463 | 0.836 |
| Real SLACS grade-A vs held-out real galaxies | 0.491 | 0.175 | — | 0.070 |

Completeness scales with arc brightness the way a working detector should:

| Arc peak (sky sigma) | Completeness | n |
|---|---|---|
| 4.8 | 0.70 | 90 |
| 6.6 | 0.82 | 51 |
| 9.2 | 1.00 | 17 |

Across Einstein radius it is roughly flat at 0.55–0.74 for theta_E > 0.9",
falling to 0.42 in the smallest bin (0.78") where the ring is well inside the
seeing disc.

The real-lens AUC moved from **0.325 (worse than chance) to 0.491 (chance)**
when the brightness scaling was corrected, and the median scores for lenses and
galaxies are now identical to three decimals (0.072 / 0.072). That is the
signature of a model seeing no difference because no difference is present in
the pixels — consistent with F2, and distinct from the earlier failure where the
model saw a difference and got its sign backwards.

Read together: the detector works on arcs it can see, and SLACS arcs are not
visible in this data. Those are separate statements and the fix for the second
one is data, not architecture.

---

## Repository hygiene

**The virtualenv is committed.** Of 44,924 tracked files, 36,798 are under
`venv/` and 11,645 are `__pycache__`. Roughly 2,500 are actual project files.
This bakes platform-specific binaries and absolute paths into history and makes
the repository slow to clone.

A `.gitignore` now prevents further growth. Untracking what is already in
(reversible, does not touch working files):

```bash
git rm -r --cached venv __pycache__
```

The blobs remain in history until it is rewritten, which is a separate decision.

**Unrelated files in `models/`.** `Poster.html`, `iwear_poster.html` and
`poster iwear.html` are a University of Manchester summer-school poster about
water stress in India. Left in place — not mine to delete — but they do not
belong in this repository.

**Superseded data.** `data/processed/` and `data/unlabeled/` are left on disk
but are no longer read by anything. They contain the drawn-arc positives, the
blank-sky negatives, and the mis-centred "real lens" stamps.
