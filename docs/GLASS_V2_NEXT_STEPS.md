# GLASS v2: status, how to use it, what is still open (updated 22 Nov 2026)

**Results:** `docs/GLASS_V2.md`, generated from `reports/glass/evaluation.json` by
`python -m src.glass.report`. Figures and galleries are in `reports/glass/`.

v2 lives in `src/glass/` beside v1. v1, its checkpoints and the IA's uncommitted
changes (`lens_simulation.py`, `cosmology.py`, `evaluate_mass.py`,
`controlled_run.py`) are untouched, apart from a label-only fix to three v1 plot
titles that the draft paper's notes asked for (§7.2.5). Tests:
`python -m pytest tests -q`, using the system Python 3.11, which has pytest.

## Versions

| | trained | parents | training stamps | where |
|---|---|---|---|---|
| **v2.3 (default since 22 Nov, evening)** | 22 Nov | 7,054 | 63,458 | `models/glass/ensemble.json` |
| v2.2 (better for lensed quasars) | 19 Nov | 7,054 | 63,458 | `models/glass/v2.2/ensemble.json` |
| v2.1 (in the v3 paper draft) | 23 Oct | 7,054 | 63,458 | `models/glass/v2.1/ensemble.json` |
| v2.0 | 18 Oct | 3,493 | 29,286 | `models/glass/v2.0/ensemble.json` |

The results of each archived version are in `reports/glass/<version>/`, with
the results doc as it stood (`GLASS_V2_<version>.md`).

**v2.3** is v2.2 with 90 epochs and point-source look-alikes sampled 3x. Both changes
were chosen on validation data. Against v2.2 on the same test stamps (paired 95%):
- **Gains beyond noise:** Huang matched AUC +0.007 (+0.001 to +0.014); SLACS matched AUC
  +0.017 (+0.003 to +0.031); point sources flagged -4.9 points (-10.8 to -1.8);
  simulated galaxy-galaxy lenses found +8.3 points (+5.0 to +10.7).
- **Cost:** lensed quasars. CASTLES plain AUC -0.076 (-0.163 to -0.005); the same 6 of 12
  are found at 1% FPR. Simple hand-crafted features now beat the CNN on quasars.
- **Also:** procedural spirals are now the most-flagged look-alike (6.2%); calibration
  error 0.017 -> 0.022.

**v2.2** is v2.1's recipe with every member trained for 60 epochs instead of 40
(see "Experiments" below). Scored on the same test split against v2.1, with
paired-bootstrap 95% intervals:
- **Gains beyond noise:**
  - Huang matched AUC 0.898 → 0.914 (+0.011 to +0.022).
  - Huang completeness at 1% FPR 58.5% → 64.4% (+1.7 to +11.1 points).
- **Probably real:** companions flagged 7.0% → 3.9% (94% of resamples).
- **Unchanged within noise:** CASTLES, SLACS, point sources (9.1% → 8.4%) and
  spirals.
- **Also changed:** Einstein-radius RMSE on simulations 0.419″ → 0.393″;
  calibration error on the test split 0.011 → 0.017 (validation: 0.012 vs
  0.013).

**v2.1** adds point-source negatives (single stars/quasars and differently coloured
pairs), companions whose blobs can differ in colour, more weight on companions,
2× the parent galaxies, 40 epochs, and model selection on deflector-matched
validation AUC.

Scored like for like on the same test split, v2.1 against v2.0:
- **Gains:** Huang completeness at 1% FPR 46.7% → 58.5%; matched AUC 0.884 → 0.898;
  point sources flagged 32% → 9%; companions 10.5% → 7.0%; calibration error
  0.035 → 0.011.
- **Losses:** CASTLES 7 → 6 of 12 found; spirals flagged 2.2% → 5.1%.

To use an earlier version: `--ensemble models/glass/v2.1/ensemble.json` (or
`v2.0`).

## Experiments for the paper's v3 draft (17-19 Nov 2026)

The full numbers are in `docs/GLASS_V2.md`, in the sections "Simulation-only variant" and "Convergence".

- **Simulation-only v2** (`train --sim-only`; `models/glass/simonly/`, 2 seeds). No
  real lens is used anywhere: not in training, deflector matching, checkpoint
  selection or calibration.
  - Huang matched AUC: 0.675, against v1's 0.50 and full v2.1's 0.898. It finds
    15% of Huang lenses at 1% FPR.
  - On CASTLES and SLACS it is within full v2's interval.
  - Its monitored real-lens AUC peaked at epoch 19, then fell slightly while
    simulation scores kept rising.
  - Both runs stopped at epoch 35 of 40 when the machine restarted; the
    checkpoints are used as they are.
- **40 vs 60 epochs** (seed 1234, a single model each):
  - Huang matched AUC: 0.889 → 0.911. Paired 95% interval +0.015 to +0.030.
  - Huang completeness at 1% FPR: 56.8% → 61.9% (borderline).
  - Companions flagged: 5.9% → 3.7%. Point sources flagged: 9.7% → 6.6%.
    Both are likely real, but neither interval excludes zero.
  - The single 60-epoch model already beats the 40-epoch three-model ensemble.
    This led to v2.2.
- **Paired comparisons:** `python -m src.glass.compare <evalA> <evalB>`. It
  bootstraps the difference between two evaluations of the same stamps; for
  example, `python -m src.glass.compare reports/glass/v2.1 reports/glass`.

## Using it

```
python -m src.glass surveys
python -m src.glass score --catalog targets.csv --out ranked.csv --top 50 --gallery top.png
python -m src.glass score --coords 150.1 2.2
python -m src.glass score --files some/folder
```

Any table with RA/Dec works: CSV, FITS, VOTable or Parquet, with column names
detected automatically. Add `--z-lens-col z --z-source 1.5` to get σ_v and the
Einstein mass. Add `--cache dir` to keep the downloaded stamps.

The columns to use are `score`, `band`, `fpr_plain`, `theta_e ± theta_e_sigma`,
`arc_snr`, `configuration`, and the `artefact`/`ood_flag` flags.
- `pa_deg` is the **deflector's light** orientation. It is measured to follow the
  light, not the mass.
- **Do not quote `q`, `ellipticity` or `shear`.** Ground-based imaging does not
  constrain them: r ≤ 0.35, and an RMSE barely better than always guessing the
  mean.

## Retraining from scratch

```
python -m src.glass.acquire          # resumable; skips stamps that already failed QC
python -m src.glass.bank --workers 14
python -m src.glass.train --seed 1234 --epochs 90 --patience 90 --threads 6 --resume --kind-weight pointsource=3 --out models/glass/glass_s1234_e90ps3.pt
python -m src.glass.train --seed 7    --epochs 90 --patience 90 --threads 6 --resume --kind-weight pointsource=3 --out models/glass/glass_s7_e90ps3.pt
python -m src.glass.train --seed 42   --epochs 90 --patience 90 --threads 6 --resume --kind-weight pointsource=3 --out models/glass/glass_s42_e90ps3.pt
python -m src.glass.calibrate models/glass/glass_s1234_e90ps3.pt models/glass/glass_s7_e90ps3.pt models/glass/glass_s42_e90ps3.pt
python -m src.glass realism && python -m src.glass.evaluate && python -m src.glass.diagnose
python -m src.glass.report
```

Run at most two `train` commands at the same time (about 4 GB each; three at once
blue-screened this 16 GB machine). The three take about 9-11 hours on this CPU. Keep the machine awake: sleep pauses training.

With `--resume`, the full training state is saved after every epoch
(`<out>.state.pt`). If a run is interrupted, rerun the identical command: it
continues after the last finished epoch and gives exactly the result an
uninterrupted run would (keep `--threads` the same for this).

To compare an archived model on the current test split:
`python -m src.glass.evaluate --ensemble models/glass/v2.0/ensemble.json --report-dir reports/glass/v2.0/current_split`

## For the paper (decisions for the authors)

1. **v1's published Huang AUC of 0.740 is mostly host-galaxy population.** It
   reproduces exactly on the paper's 226 negatives. On those same negatives, a
   classifier that sees only the deflector reaches 0.905. Against
   deflector-matched real galaxies, v1 scores 0.50.
2. **v2 is trained on real catalogue lenses** (Huang+20, Jacobs+19, Huang+21
   grade < 3). The claim "never saw a real lens" holds for v1 only, so present
   v2 as a separate model.
3. **v2.3's remaining false positives** at the plain 1% threshold are procedural
   spirals (6%), point sources (3.5%) and unlensed companions (3%), against 1% of
   plain galaxies.
4. **The research question has a measured answer:** simulations alone give
   matched AUC 0.675 on Huang (v1: 0.50). Adding real lenses with the same
   40-epoch recipe (v2.1) gives 0.898.
   - **Caveat:** v2's real training lenses and the Huang test lenses were both
     found by CNN searches of DECam imaging. Part of that gain may be learned
     selection rather than lens-finding.
   - On CASTLES and SLACS, which were selected in other ways, simulations alone
     match full v2.
5. **Check of the v3 draft:** `docs/paper_rev3/VERIFICATION_v3.md` lists 11
   corrections and the closed open items.
   - The catalogue run, invariance probes and calibration figures reproduce from this
     repository (`docs/paper_rev4/scripts/reproduce_model_s.py`).
   - The ablation runs, Grad-CAM maps and GPU timings have no code or records here. Before
     submission, find the records, regenerate or remove each one (paper item P16).
     `docs/paper_rev4/scripts/reproduce_ablation_g.py` re-runs baseline against model G.
6. **The paper (revision 4, `docs/paper_rev4/source/`) reports v2.3.** Every changed
   value is listed in `docs/paper_rev4/SECTION8_v2.3_CHANGES.md`. The quasar cost and
   the reuse of the test stamps across versions are stated in its section 8.

## Still open

- Human grading of the top candidates from a real search (the paper's §7.6.1 TODO).
- 403 parent downloads failed on the server side. Re-running `acquire` retries them.
- CASTLES is only 12 quasars. A larger lensed-quasar test set would settle the
  differences between versions on quasars: v2.0 scored 0.887, v2.1/v2.2 about
  0.84 and v2.3 0.781.
- The training bank (3.5 GB) sits in the OneDrive-synced folder. Move
  `data/glass/` outside OneDrive if the sync becomes a problem. `.gitignore`
  already excludes it.
- Nothing is committed.

## Model G re-run (22-23 Nov 2026)

`docs/paper_rev4/scripts/reproduce_ablation_g.py` retrains the paper's baseline and model G
(floor 0.5 vs 1e-6, nothing else changed; seeds 1234 and 7); results in `reports/reproduction/`.
- Simulated AUC 0.943 -> 0.988 (paper: 0.945 -> 0.989); G selects epoch 66 for both seeds.
- `evaluate_g_real_galaxies.py`: against deflector-matched plain galaxies, G ranks the Huang
  lenses with AUC 0.662 (SD 0.049; model S 0.500) and finds 14% at 1% FPR. Quasars 0.56, SLACS 0.55.
- The small real-sample AUCs move by up to 0.18 between runs of the same configuration.
