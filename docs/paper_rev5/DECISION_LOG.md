# Scientific decision log

Newest entries at the bottom. Each entry gives the decision, why, and what would reverse it.
Times are IST. Times up to D-10 were reconstructed approximately when the log was first
written (about 12:30); from D-11 onwards they are recorded as the events happen.

### D-01 (25 Nov, 11:40): the paper's contribution is methodological
The architecture is an ordinary compact residual CNN; nothing in it is new. What is
defensible and useful:
* the evaluation failure of model S (0.740 → 0.500 once negatives are ordinary and
  deflector-matched; deflector-only baseline 0.900);
* the probe-to-defect-to-fix chain for the normalisation;
* the measured effect of realistic simulations and negatives;
* operational (validation-fixed) performance with realised FPRs.

The manuscript will be organised around these. Reversal: none expected.

### D-02 (25 Nov, 11:45): no CNN improvement for this paper
Checked against the six-point decision rule of the completion prompt (§21). Each candidate
fails at least one test:
* Zoobot, ViT and larger ensembles: tests 1, 2, 6.
* A deflector-subtracted channel: test 6 within this paper's scope.
* The wide network was already tried and dropped.

v2.3 stays the principal model. The only new training is controlled re-training of the
**existing** v2 recipe to answer RQ-2 and RQ-3; it is not model development.
Reversal: an experiment shows that a narrow change answers a research question that the
existing models cannot.

### D-03 (25 Nov, 11:50): freeze before anything else
`FROZEN_MANIFEST.csv` holds SHA-256 hashes of 164 files, 25 of them checkpoints. Historical
outputs are never overwritten. New outputs go to `models/glass/exp_controlled/`,
`reports/glass/exp_controlled/` and `reports/paper_rev5/`.

### D-04 (25 Nov, 12:00): controlled experiment design
* 2×2 (real lenses × deflector re-weighting) plus a 20-epoch budget arm.
* Recipe of release v2.1, because that was the comparator of the historical sim-only experiment.
* 3 seeds per arm (1234, 7, 42), a 40-epoch budget, no early stopping.
* Every epoch saved, so the LAST, SIM, REAL and FIXED20 rules can be applied afterwards.

The real-trained arm is re-run, not borrowed from v2.1, so that both arms share device and
code. Rejected alternatives:
* Fewer seeds: the historical problem was two seeds.
* 90-epoch v2.3 recipe: about 2× the cost, and the comparator would no longer be the
  historical one.

Pre-registered in `PROTOCOL_controlled.md` before the first run.

### D-05 (25 Nov, 12:05): train on the GPU
GPU training takes 48 s per epoch against about 330 s on the CPU. The CPU releases are not
bit-identical to GPU runs, so every arm of the new experiment runs on the GPU and no
historical number enters a contrast.

### D-06 (25 Nov, 12:15): one run at a time
About 1.2 GB of RAM was available. Edge held 6.3 GB, and this machine bugchecked twice under
memory pressure on 22 Nov. The queue runs serially behind an available-memory guard of
800 MB. Seeds are ordered so that each seed completes the 2×2 before the next one starts.
Reversal: more free RAM (two lanes).

### D-07 (25 Nov, 12:20): the leakage found is real and will be corrected
J19_DESJ0138−2844 (training) and H21_024.5974−28.7358 (test) are the same group-scale
lens: visual check, and cross-correlation offset 5.56″. The 5″ exclusion radius is too small
for group-scale systems. The audit uses 20″, and headline metrics will be recomputed without
this lens. Expected effect: under 0.003 AUC.

### D-08 (25 Nov, ~12:22): the calibration population matters
Measured identically, the disjoint training lenses' excess light is bluer (g−r 0.82) than
that of the Huang evaluation lenses (1.11). The v2 simulations (1.10) match the evaluation
lenses, not an independent population. Re-tuning by the same procedure gives a prior g−r
mean of 0.196 (v2 used 0.75). The procedure is deterministic: 0.75 reproduces 1.099 exactly.

Added arm A_cal (protocol amendment, timestamped before any test evaluation). The shared
colour prior moves for arcs and colour-matched negatives together, so the design relation
"companions look like arcs in colour" is preserved.

### D-09 (25 Nov, 12:14): search protocol frozen before scoring
`PROTOCOL_search.md`:
* model v2.3 and its stored thresholds;
* review budget of 40 search galaxies plus 20 hidden checks;
* both authors must give A or B;
* cross-match catalogues listed.

Following review note 4, the cross-match list is extended to Storfer+24, Inchausti+25,
Stein+22 and DESI SLF I. These tables are not on VizieR and will be fetched from their
public releases before any candidate is called new.

### D-10 (25 Nov, 12:40): the spectroscopic check is supporting evidence only
It fires on SLACS grade X (34/42) as often as on grade A (59/70), as expected: SLACS chose
all of them by background emission lines. It measures "a second redshift in the fibre", not
lensing. False-alarm rates differ by spectrograph and are reported separately:
* BOSS: 9/243 (3.7%);
* SDSS: 2/257 (0.8%).

SLACS recovery is validated only on SDSS-I/II spectra (130 of 131).

### D-11 (25 Nov, 12:26): gate requested by the reviewer and Manan
No new training run until the register, blocker list, decision log and checklist exist.
The queue was stopped at 12:26 while ctl_A_s1234 was at epoch 22/40. That run was allowed
to finish, because stopping it would waste it without changing any decision. No test-set
evaluation of it is made before the gate is closed.

### D-12 (25 Nov, 12:28): working-tree line endings
Mixed LF/CRLF in edited files made git diffs look like whole-file rewrites. Files I edited
are now consistently CRLF (git stores LF, `core.autocrlf=true`). Shell scripts stay LF.
Untouched historical files and the reviewer's notes keep their original bytes.

### D-13 (25 Nov, 12:35): the gate is closed and the queue resumes
Register, blockers, decision log and checklist written. The register changes no experiment:
the controlled arms answer SB-1, SB-2 and MJ-8 directly. Queue resumed in the order of
`run_controlled.sh serial`, then `calbank`.

### D-14 (25 Nov, 14:12): five controlled runs quarantined and re-run
The 12:26 TaskStop ended the tool's wrapper shell but **not** the bash loop of the serial
queue on Windows, and the two lane queues of 12:14 were also still waiting on the memory
guard. When the queue was resumed at 12:35, two serial queues ran in lockstep. Runs
`B_s1234`, `AW_s1234`, `BnoW_s1234`, `A_s7` and `B_s7` were each trained by two processes
writing the same state, snapshot, history and log files. The evidence:
* a `_atomic_save` traceback in `B_s1234`;
* two different "best epoch" lines in `A_s7`;
* interleaved log lines.

Their provenance cannot be reconstructed. They are moved, not deleted, to
`*/_quarantine_concurrent/` and will **never be analysed**. `A_s1234` ran as a single
process (12:15–12:34, before the second queue existed) and is kept.

All queue and training processes were stopped by command-line match. `run_controlled.sh` now
takes a queue lock and a per-run lock (atomic `mkdir`); a stale lock after a kill must be
removed by hand after checking that no process is running. Cost: about 1.5 GPU-hours.
No test-set evaluation of any controlled run had been made.

### D-15 (25 Nov, 14:45): the authors' decisions on scope (relayed by Manan from round 2, section A)
1. Five-day deadline: ready for author review on 30 Nov 2026.
2. The paper reports only GLASS v2.3 as the GLASS model; historical models S and G stay as
   the narrative.
3. Development continues in isolation.

Consequences:
* The controlled experiment and A_cal are development. They are not scored on any paper
  evaluation set before the paper is frozen (protocol amended).
* SB-1 and SB-2 are resolved in the text: disclose the calibration exposure, call the
  historical simulation-only comparison confounded, withdraw the "simulations alone"
  conclusion.

The round-2 text itself had not reached this machine (file unchanged since 12:38), so the
working version of the isolation rules is in `AGENT_REPLY.md` until the reviewer's text arrives.

### D-16 (25 Nov, 14:40): search scored; a regional systematic is reported, not chased
Frozen v2.3 on 11,540 unseen galaxies:
* the overall flag rates match the test-set FPRs (high band 0.47% against 0.60%);
* one region (RA 50–64°, Dec −7.5° to +1.5°) is flagged at 3.1% against 0.31% elsewhere.

Depth, neighbour count, Galactic latitude, DES footprint, catalogue colour and per-band depth
ratio were each ruled out by stratification. With the deadline, the investigation stops here.
The paper reports the hotspot as an unexplained real-sky systematic, with the tests listed.
PSF size per region is future work. The grading selection was not altered after seeing this
(protocol): 18 of the 40 graded search objects lie in the hotspot.

### D-17 (25 Nov, 14:46): round-2 decisions as written; D-15 corrected
`REVIEW_NOTES_ROUND2.md` reached this machine at about 14:40, and Manan confirmed its §A.
* **Deadline: Sun 29 Nov 2026**, not 30 Nov.
* **The paper uses v2.3 as the principal model, with S, G and the pre-registered controlled
  arms (including A_cal).** D-15 had wrongly moved the controlled arms to development, and the
  14:43 protocol amendment is withdrawn (recorded in `PROTOCOL_controlled.md`). The arms are
  evaluated on the paper sets as pre-registered (Day 2). SB-1 and SB-2 are resolved by these
  experiments **and** the disclosure text.
* **Development is a separate track.** Outputs go only to `models/glass/dev/` and
  `reports/glass/dev/`; decisions are logged in `DEV_LOG.md`; nothing is scored on the paper
  sets before submission. Development gets the GPU and RAM only when the controlled queue,
  search scoring and independent-set scoring are idle, and it pauses whenever a Day item slips.
* **Guards** in `tests/test_frozen.py`: the manifest hash check and the v2.3 test-split
  regression. Run after every shared-code change and at the end of each day.
* **Accepted from §B:**
  * three research questions (RQ-A evaluation, RQ-B transfer, RQ-C limits);
  * independent set = DESI SLF I only, de-duplicated by radius and stamp cross-correlation
    (BELLS GALLERY only if its stamps arrive by Day 2);
  * no acronym in the title;
  * a Markdown copy of the Deep Review;
  * PSF injection only if it is inference-only and done by the end of Day 2.

### D-18 (25 Nov, 15:00): paper scoring on the GPU runs with TF32 off
The first full-split GPU regression differed from the stored CPU scores by up to 6.0e-4
(mean 4.8e-5). PyTorch's default TF32 convolutions explain it: with TF32 off, the GPU
matches the CPU to 3.3e-7 over all 8,379 test stamps. The 400-stamp CPU check passed at 1e-5
throughout, so no code had changed.

Scoring the search with TF32 had shifted scores by up to 3.5e-4. One galaxy sat 2e-5 below the
high threshold and moves into the high band (55, not 54). The grading top-40 set is
identical. Every paper GPU scoring now disables TF32: the search script, the test, and the
arm evaluation to come. The first pass is kept in `reports/search/_tf32_first_pass/`.
Training is unaffected; TF32 is acceptable there, and every arm trains the same way.

### D-19 (25 Nov, 15:07–15:20): the independent set is BELLS (24); SLF I is a confirmed benchmark subset
All 51 DESI SLF I systems are GLASS objects: 27 Huang test lenses, 23 v2 training lenses and
1 Huang+21 catalogue entry. None is independent. Before any scoring, `PROTOCOL_independent.md`
was amended (time-stamped) to the 25 HST-confirmed BELLS lenses. 24 survive every exclusion;
1 was a GLASS parent.

Scored once with v2.3 (TF32 off):
* recall at 0.895: 5/24 = 21% [9, 41];
* AUC: 0.913 plain, 0.883 matched (ESS 103), deflector-only 0.960.

The 27 SLF-confirmed Huang test lenses are recovered at 21/27 = 78% [59, 89] at 0.895, against
250/380 for the rest. They are reported as a confirmed subset of the reused benchmark, not
independent. The reviewer is asked to accept the substitution.

### D-20 (25 Nov, 15:10): negative-population contamination is measured and disclosed
6 of the 5,553 v2 parents (0.1%) lie within 5″ of a published lens or candidate: 5 in train,
1 in test. Two are HST-confirmed lenses (BELLS, S4TM). They stay as they are, because the
models are frozen. The paper states the rate.

### D-21 (25 Nov, 15:05): extra cross-match catalogues
* Obtained: Storfer+24 (project Drive CSV, 3,760), Inchausti+25 (946), Hsu+25 (2,306), all
  from the authors' NeuraLens site, and SLF I (51, from the arXiv source).
* Not obtainable: Stein+22.

None of the 40 graded search objects matches any of them within 20″, so the grading set is not
resent. Of the search targets, 4 match (1 high-band, already known).

### D-22 (25 Nov, 15:45): what the deflector matching does and does not do (MJ-1)
`matching_diagnostics.json` and `matching_followup.json`.

**Uncertainty.** Re-fitting the weights inside the bootstrap leaves every 95% interval
unchanged: Huang [0.901, 0.940] against [0.900, 0.940] with fixed weights.

**Robustness.** The matched AUC is stable across five matching variants: Huang 0.912–0.923,
SLACS 0.730–0.750, BELLS 0.862–0.884. The variants are trimming at p99 and p95, dropping each
descriptor, magnitude and significance only, and 5-nearest-neighbour matching.

**Balance is incomplete for Huang and BELLS.**
* Huang, after weighting: standardised mean differences 0.48 (core magnitude), 0.38 and
  0.67 (colours), −0.42 (significance). Nearest-neighbour matching: 0.23, 0.28, 0.62, −0.14.
* SLACS is well balanced: |SMD| ≤ 0.04.
* CASTLES (12) cannot be balanced.

**Arc light hardly reaches the descriptors.** Measured from pixels on 2,669 simulated test
lenses against their own parents:
* median shifts of 0.03 mag brighter and 0.035 mag bluer, rising to 0.09 for θE < 1″;
* a descriptor-only classifier separates a lens from its own parent with AUC 0.55.

So matching removes little genuine lens signal. (The bank's stored descriptors are the
parent's for every derived stamp, so this test had to be run on pixels.)

**Paper wording.** "Matched on four measurable deflector properties, with residual
differences reported" replaces "removes whatever separation comes from the population". The
balance table goes in an appendix.

The headline without the duplicate lens: Huang 406, matched AUC 0.922 [0.901, 0.940]
(unchanged), recall at 0.895 66.5% (was 66.6%).

### D-23 (25 Nov, 20:25): round-2 grading unblinded after both graders' files arrived
Inputs:
* Manan's export as attached, with R40 = C; the folder copy has R40 blank, and R40 is a search
  object graded C, so no result depends on it.
* Vihaan's file, with R33 (search) and R34 (hidden lens) blank. They are treated as missing,
  never imputed.

Hidden checks (10 Huang test lenses, 10 plain galaxies):
* Manan: AUC 0.94 [0.82, 1.00]; 9/10 lenses and 1/10 plain galaxies graded A/B.
* Vihaan: 0.89 [0.73, 1.00]; 6/9 lenses and 0/10 plain galaxies graded A/B.
* Mean grade: 0.99.
* Quadratic κ: 0.48 overall, 0.31 on search objects.

**Candidate rule (A/B from both): 3 search objects.**
* R32, Pp229.8140+11.8850, rank 6, B/B.
* R60, Pp205.5375+17.0537, rank 27, A/B.
* R13, Pp201.9019+53.4273, rank 41, B/B.

None is in the hotspot, and none is in any of the 24 catalogues within 20″. R33 (Manan B,
Vihaan blank, his note "No features") stays undecided until Vihaan grades it. 13 objects have
A/B from one grader only ("possible").

Hotspot: 18 of the 40 graded. A/B rate there was 17% against 55% elsewhere (Manan) and 0%
against 18% (Vihaan): the graders see fewer lens-like features there.

Archival spectra of all 40 graded objects: no second redshift in any, candidates included.
At the candidates' predicted θE (2.3–2.7″) most arc light would fall outside the fibre,
so this neither supports nor refutes them. The candidates are reported as **unconfirmed
candidates from non-expert grading**.

**Amendment, 26 Nov 2026, 06:20 IST (D-23 above is unchanged).** Vihaan's grades are now
complete: `grades_round2_vihaan_complete.csv` differs from `grades_round2_vihaan.csv` only in
R33 = X and R34 = A. Manan reports that both match the notes Vihaan wrote before any result was
shared, and his notes in the original file do read "No features" (R33) and "Thin blue arc on
the top right" (R34). The original file is kept unchanged. `grading_round2.py` now takes the
grader file as an argument; run on the original file it reproduces the D-23 numbers exactly
(kept as `reports/grading/round2_results_vihaan_incomplete.json`).

With the complete file (`reports/grading/round2_results.json`):
* Hidden checks: Manan AUC 0.94 [0.82, 1.00], 9/10 lenses and 1/10 plain graded A/B (unchanged);
  Vihaan 0.90 [0.75, 1.00], 7/10 and 0/10 (was 0.89, 6/9). Mean grade 0.99.
* Quadratic-weighted κ: 0.49 [0.29, 0.66] over all 60 pairs (was 0.48 over 58); 0.29
  [0.09, 0.49] over the 40 search objects (was 0.31 over 39). Unweighted κ: 0.24 and 0.17.
* Candidate rule (A/B from both): unchanged, R32, R60 and R13. R33 (Manan B, Vihaan X) is no
  longer undecided; it joins the 13 one-grader "possible" objects (the count stays 13 because
  R33 was already counted there with a blank).
* Hotspot rates unchanged: 18 of 40 graded objects; A/B 17% vs 55% (Manan), 0% vs 18% (Vihaan).

### D-24 (25 Nov, 20:35): journal and article type
Astronomy and Computing (the authors' choice). Recommendation: **Full Length Article**, with
the "lessons learned" framing kept in the Discussion; Note on Practice is the alternative.
Hard requirements are in `JOURNAL.md`:
* an abstract of at most 250 words (rev 4 has about 420);
* a generative-AI declaration section;
* a CRediT statement and a funding statement;
* Option C data (a repository link or a statement).

### D-25 (25 Nov, 20:40): name "Doppel" checked
* ASCL (ascl.net search, rendered in a browser, validated on "lenstronomy"): no entry for
  "Doppel" or "doppellens".
* ADS / Science Explorer, astronomy collection, title, abstract or keyword "Doppel": 18
  records, all German compound words for "double" (double stars, double radio sources, a
  1987 "Doppel-Quasar"), and no software, survey or method of that name. The whole database
  has 170 records, mostly German words and a biology protein named Doppel.

**No clash found.** The package name, if ever needed, is "doppellens" (the authors note
"doppel" is taken on PyPI). The paper and README use the new name from Day 4; code
identifiers get it after submission, with the old names kept as aliases (behind
`tests/test_frozen.py`).

### D-26 (25 Nov, 20:40): scope cuts for the deadline (authors)
* C-20 (morphology counterfactuals) and C-37 (roadmap): after submission.
* C-22: only if de-duplicated resolved lenses exist. BELLS has no θE in the reachable table,
  so not run.
* C-21 (PSF injection): only if Day 2 finishes early.
* The hotspot is reported as a finding (the FPR is not uniform across the sky), with no
  threshold changes.

### D-27 (25 Nov, 21:05): the recalibrated bank is what it should be
All 18 controlled runs are complete and clean: one start each, full snapshots, no repeated
epochs, no tracebacks.

**Bank check.** Aligned by parent, kind and order, `bank_cal_train` matches the frozen bank in
every structural and geometric column. The prior moves simulated arcs, companions, spirals and
rings; tidal features do not (correcting the 12:25 amendment). On the bank's own test
simulations the excess light moves from g−r 1.00 to 0.77; the targets are 0.82 (training
lenses) and 1.11 (evaluation lenses).

Row order differs because the builder writes in completion order, which is a minor
data-order confound. The controlled arms are being evaluated now (`eval_controlled.py`, TF32
off).

### D-28 (25 Nov, 21:40): controlled experiments evaluated as pre-registered (RQ-B answered)
`eval_controlled.py` → `reports/glass/exp_controlled/controlled_results.json`. Scoring on the
GPU with TF32 off; 3-seed ensembles; matched AUC against the 998 plain test galaxies;
paired-bootstrap 95% intervals; ±0.02 equivalence margin.

**Primary endpoint** (Huang matched AUC, LAST, seed range in brackets):

| Arm | Huang |
|---|---|
| A | 0.665 [0.644–0.689] |
| A_cal | 0.648 |
| A20 | 0.656 |
| AW | 0.668 |
| B | 0.900 [0.893–0.901] |
| BnoW | 0.913 |

Rev-4 equivalents: simulation-only 0.675, v2.1 0.898. Both are reproduced under control.

**P-R (real positives) is confirmed, but only on the CNN-selected sample.**
* Huang: B−AW +0.233 [+0.204, +0.264]; BnoW−A +0.248 [+0.215, +0.279].
* Independent BELLS: not resolved; +0.029 [−0.005, +0.068] and −0.022 [−0.076, +0.029].
* SLACS: +0.014 (not resolved) and +0.020 [+0.004, +0.039].
* CASTLES: not resolved.

The gain from real training positives is concentrated on the population that shares their
selection.

**P-W (re-weighting) is confirmed.** AW−A +0.003 [−0.013, +0.016] and B−BnoW −0.013
[−0.020, −0.006] are both equivalent within ±0.02.

**P-D (budget and stopping).**
* The SIM rule selects the last epoch in 8 of 9 sim-only runs, because the simulated score
  keeps rising: A's SIM and LAST are identical.
* REAL − LAST: +0.014 [+0.010, +0.018].
* The prospective 20-epoch budget does not help: −0.009 [−0.026, +0.007] on Huang and
  −0.056 [−0.116, −0.003] on BELLS.
* The epoch-20 snapshot of the 40-epoch runs (secondary) is higher on Huang (+0.043) but lower
  on SLACS (0.680 against 0.711) and BELLS (0.748 against 0.835).

So the real-validation peak is population-dependent, and no simulation-only stopping rule
recovers it.

**Calibration exposure (A_cal − A).** Huang −0.017 [−0.037, +0.003]; BELLS +0.027
[−0.006, +0.066]; neither resolved. Tuning the simulator to the evaluation lenses' colours
did not detectably inflate the simulation-only result; if it did, the 95% bound is about
0.04 on Huang.

**Operational recall** (validation-fixed 1%; Huang):

| Arm | Recall | v2.3 for comparison |
|---|---|---|
| A | 4.7% | 66.6% |
| AW | 10.1% | |
| B | 43% | |
| BnoW | 53% | |

Simulation-only models rank real lenses above matched galaxies (AUC about 0.65; 0.84–0.86 on
BELLS) but rarely put them at the very top.

**Day-1 guards:** `tests/test_frozen.py` passes (3/3), and the full-split GPU regression is
3.3e-7 with TF32 off.

### D-29 (26 Nov, 01:30): Day-3 blocker text fixes made in a rev-5 source folder
Started early: Day 2 finished on the evening of Day 1. `docs/paper_rev4/` is untouched; the
rev-5 source is `docs/paper_rev5/source/`, built to `docs/paper_rev5/paper_rev5_draft_day3.pdf`
(40 pages, no undefined references). Title, name and structure are unchanged until Day 4.

**What changed in the text** (each item listed as V1–V8 in the draft's revision record):
* **SB-3.** Abstract, discussion and conclusions quote validation-fixed numbers (66.6 / 5.9 / 50%
  at a realised 0.60% plain and 0.91% hard FPR, with Wilson 95% intervals). The headline table
  now has validation-fixed completeness for both models; every other ROC-read value is labelled.
* **SB-1, SB-2, MJ-7, MJ-8.** §8.5 is replaced by the controlled experiment (design, the four
  conditions, two tables, the trajectory figure). The rev-4 comparison is called confounded.
* **SB-4, MJ-9.** RQ-A/B/C replace the old RQ. §5 states five departures from its rule: release
  reuse, shared selection, the duplicate lens, lenses among negatives, the calibration
  population. BELLS is added to §3 and §8 as the only clean test.
* **MJ-1.** Matching wording, sensitivity, arc-light test; new Appendix C balance table.
* **MJ-2, MJ-3.** κ > 1 sufficient (Subramanian & Cowling 1986); critical curve an ellipse only
  without shear; the 1.3″ scale is a practical limit; λ is a phenomenological shrinkage
  coefficient; the TTA variance is a sensitivity term, not complete epistemic uncertainty.
* **MJ-4.** Interval levels stated; headline table at 95% for both models; stamp-level bootstrap
  caveat for simulated metrics; equivalence only with a margin.
* **MJ-6.** References added after checking each record: HOLISMOKES XI, Jacobs+22, Herle+24
  (MNRAS 534, 1093), More+24 (MNRAS 533, 525), González+25 (arXiv), LUMA (Astronomy and
  Computing 58, 101198, cited as 2027 because Crossref dates the volume 2027-01; online
  2026-09-21), Geirhos+20, Subramanian & Cowling 1986, SLF I (now ApJ 998, 69, 2026), SLF II
  (arXiv), Shu+18 (ApJ 864, 91). Petrillo+17 is cited for the arc-brightness scaling.
* **Minor.** Euclid Q1 "candidates"; "new" dropped for Jacobs+19; unlogged 0.958/0.325 labelled;
  matched negatives differ "mainly" in morphology; G re-run SLACS to four decimals; "LensCNN"
  removed (the figure itself has no label); SLACS θE compared with a constant.

**New numbers computed for the text, all from stored scores:**
* `headline_ci95.py`: 95% intervals for S and v2.3, plain and matched, on all four samples.
  Model S on BELLS (scored here, D4, its own preprocessing): AUC 0.362 plain, 0.409 matched;
  0/24 at its validation-fixed threshold 0.739. Model S at 0.739: Huang 7/407 (1.7%), realised
  plain FPR 0.70%.
* SLACS θE: the network's RMSE 0.333″; a constant at its median output (1.39″) gives 0.323″, the
  sample mean 0.257″ (`reports/literature_comparison.csv`).
* Negative contamination extended to all parents: none of the 1,501 parents inherited from
  model S lies within 5″ of a known lens, so the rate is 6 of 7,054 (D-20 had checked only the
  5,553 added for v2).

**Correction to my wording in D-28:** the real-validation peak replicates (arm A: epochs 14–18,
0.81–0.83, falling to 0.77–0.80 by epoch 40), but the REAL rule picks epochs 31–35, because its
score also includes completeness terms. The paper says exactly this.

**Abstract** rewritten to 249 words (journal limit 250), around RQ-A/B/C. Day 4 adds the search.

### D-30 (26 Nov, 06:20): cross-match extended (Master Lens via lenscat); SLED not reachable; matched AUCs judged against the deflector-only baseline
**Cross-match (Manan, round 4, item 3).** SLED and the Master Lens Database were not in the
cross-match. `PROTOCOL_search.md` had listed SLED as a by-hand check, and it was not done.
* **Master Lens Database:** `admin.masterlens.org` returns 403, from the shell and from the
  built-in browser. Its content is carried by lenscat (Vujeva et al. 2024; 32,838 entries, of
  which 5,720 cite Moustakas 2012, the MLD reference), read at a pinned commit
  (`crossmatch_lenscat.py`). lenscat also carries Stein+22 (1,180 entries), which D-21 could
  not obtain.
* **SLED:** every query page and the search API require a signed-in account. Not covered;
  needs the authors (a login in the built-in browser, or an export).
* **Result:** R32, R60 and R13 have no lenscat entry within 2,800″. One graded object,
  **R45** (rank 45, C/C, not a candidate), lies 5.0″ from CS82SL02:59:31+00:19:42 (Moraes et
  al. 2014, "probable"); the same system is search rank 64 (0.1″ from the catalogue position, 5.1″ from R45), ungraded. Under the rule
  of round 3 it is a recovered known candidate, never new. This corrects D-21's "none of the 40
  graded objects matches anything within 20″", which was true of the catalogues then used.
* Among all search targets, 21 lie within 10″ of a lenscat entry, 4 of them in the high band
  (ranks 5, 15, 42 as before, and 45). These go into the Day-4 search section.

**Matched AUCs against the deflector-only baseline (round 4, item 4; post hoc).** Writing the
BELLS sentence, I evaluated the deflector-only model against the matched galaxies too
(`deflector_only_matched.py`, `controlled_vs_deflector.py`). Matching leaves it at 0.661
[0.619, 0.703] on Huang and 0.783 [0.661, 0.895] on BELLS (0.528 SLACS, 0.515 CASTLES), so
0.5 is the wrong reference for a matched AUC on those samples. Paired differences:
* v2.3 − deflector-only, matched: Huang +0.26 [0.22, 0.30]; SLACS +0.22 [0.14, 0.30];
  CASTLES +0.27 [−0.03, +0.56]; **BELLS +0.10 [−0.02, +0.24], not resolved.**
* Simulation-only arms (A, AW, A20, A_cal): Huang −0.01 to +0.01, BELLS 0.00 to +0.08, none
  resolved; SLACS +0.15 to +0.19, resolved.
* Arms with real positives: Huang +0.24/+0.25, SLACS +0.20, CASTLES +0.35/+0.36, resolved;
  BELLS +0.03/+0.06, not resolved.

**Consequence for the paper.** Not only the BELLS sentence: the simulation-only matched AUCs on
Huang (0.665) and BELLS (0.835) cannot be credited to lens finding; only SLACS shows
simulation-only lens signal. Abstract (250 words), §8.2 (table with deflector-only and ESS
columns), §8.5, discussion, limitations, conclusions 1, 3 and 4, and Appendix C are changed,
and the comparison is labelled post hoc everywhere. The pre-registered contrasts between arms
are unaffected, because both arms in each contrast share the same weighted negatives.

### D-31 (26 Nov, 08:00–10:30): round 5; Day-4 build
**Arc light in the deflector descriptors (round 5, post hoc).** `deflector_arc_leakage.py`.
Every simulated test lens (2,994: 2,669 galaxy sources, 325 quasar sources) was scored by the
deflector-only model together with its own plain parent. Cluster bootstrap over 998 parents:
* the lens scores **lower** than its parent in 94% of pairs (P(lens > parent) = 0.064
  [0.052, 0.076]); the median difference is −0.007 against a parent-score SD of 0.21;
* by θE: < 1.3″ 0.067, 1.3–2″ 0.072, > 2″ 0.055 (all lens-lower);
* arc light lowers the deflector-only AUC of simulated lenses against plain galaxies by 0.035
  [0.030, 0.039].

The concern was the opposite: that arc light might inflate the matched baseline. It does not.
Leaked arc light makes the core brighter and bluer, unlike real-lens deflectors. The baseline
contains no lens signal through this route. If real arcs leak as simulated ones do, the
model-minus-baseline differences **overstate** the lens signal slightly; they do not understate
it. The paper says so (§6.3).

**Hotspot diagnosis (review round 3, A3).** `hotspot_diagnosis.py`; catalogue values only; no
model run.
* Data Lab TAP returned 502, so per-brick medians came from the official DR9 brick summaries.
  `survey-bricks-dr9-south.fits.gz` (55.4 MB) and `survey-bricks-dr9-north.fits.gz` (20.9 MB)
  were downloaded from portal.nersc.gov into `data/raw/ls_dr9_bricks/` (git-ignored).
* The box lies entirely in the south (DECaLS/DES). Box against the rest of the south:

  | | Box | Rest of south |
  |---|---|---|
  | PSF FWHM g / r / z | 1.36 / 1.34 / 1.06″ | 1.62 / 1.46 / 1.39″ |
  | 5σ depth g / r / z | 25.00 / 24.41 / 23.69 | 24.81 / 24.21 / 23.28 |
  | Exposures r / z | 4 / 5 | 3 / 3 |
  | E(B−V) | 0.098 | 0.061 |

  Brick-edge distances are similar (median 120″ against 131″).
* Logistic regression of the high-band flag: box odds ratio 10.0 [5.7, 17.4], falling to
  3.4 [1.2, 9.7] with PSF, depth, E(B−V) and exposures as covariates; r-band depth is the
  strongest predictor. Within quartiles of each property the box still flags 5–10× more.
  Outside-box galaxies with box-like imaging flag at 1.25% (4/319).
* Training lenses: 8 of 1,659 in the box (0.012 per search target, against 0.152 elsewhere),
  so there is no clustering of training positives.
* Conclusion: imaging sharper and deeper than most training data explains part of the excess.
  The rest is unexplained. Thresholds are unchanged.
* Correction: the outside-box high rate is 35/10,897 = 0.32% (D-16 and the review note said
  0.31%).

**Day-4 build.**
* The new source is `docs/paper_rev5/source/` (files `v5_*.tex`); the Day-3 version is kept in
  `source_day3/`. PDF: `paper_rev5_draft_day4.pdf`, 27 pages: about 18 of main text, 3 of
  declarations and references, 5 of appendices, 1 of revision record.
* Structure: RQ-A (§6), RQ-B (§7) and RQ-C (§8). Model S's regression, ablation, probes,
  saliency and pilot search are in Appendix A. The overview, parameter, architecture, seed-spread
  and catalogue-stamp figures are dropped. The overview figure named "LensCNN" and old section
  numbers.
* Name: Doppel in the paper and README; code keeps `glass`. The title is provisional (P15).
* Review round 3, A1–A10: all applied (see `AGENT_REPLY.md`, Round 5). A10: the register's
  Donatiello row is changed to 2027 (cell G51 and the journal cell, by editing the sheet XML;
  every other part of the workbook is copied byte for byte; backup in the scratchpad).
* Under decision A.2, the release paragraph no longer gives v2.1 or v2.2 numbers. The v2.1
  recipe of the controlled arms is still stated.
* References: new entries checked on Crossref or the publisher:
  * Muñoz+98 (CASTLES), Vujeva+25 (lenscat), Inchausti+26 (ApJ 1008, 102), Hsu+26 (ApJS 282, 41);
  * Moraes+14 (RMxAC 44, 202, read on Science Explorer).
  * SLED is cited by URL, because its paper record could not be retrieved.
  * Nine references no longer cited are removed; Hezaveh+17 is cited again.
  * `check_citations.py` finds no citation missing from the list.
* Journal items: keywords; `highlights.txt` (5 lines, at most 84 characters); CRediT, funding,
  competing interests, data availability and the generative-AI declaration as marked drafts.
  The abstract is 239 words.

### D-32 (26 Nov, 23:20): Day 5 — number check, referee pass, approval build
* `number_check.py` recomputes 123 numbers from the stored outputs and checks that each occurs
  in the TeX as printed. The first run had 120 of 124 passing; the failures:
  * Huang matching sensitivity 0.010 → 0.009 (corrected);
  * BELLS Wilson upper bound 41 → 40% (corrected);
  * hotspot z-band PSF 1.07 → 1.06″ (corrected);
  * one check of a sentence no longer in the paper (dropped).

  Now 123 of 123 pass. Two missing "read on the test set" labels were added: the feature
  baseline's quasar recall and Doppel's simulated completeness by θE.
* `check_citations.py` (robust matching): 0 cited works missing. The one "unused" entry,
  Jørgensen et al. 1995, is cited in Appendix A.3 with a TeX accent that the checker does not
  parse. Kormann and Keeton citations now use the paper's comma style.
* `REFEREE_REPORT.md` raises six major and eight minor points. Three sentences were added:
  * §6.3: the deflector-only model is a simple population model, so margins over it are upper
    bounds;
  * §7: the result as pre-registered, against 0.5, with the range 0.648–0.862;
  * §5: multiplicity.

  The stronger-baseline test (Doppel on azimuthally symmetrised stamps) is not run, because it
  would be new post hoc analysis. It is left to the authors.
* `READINESS.md`: scientifically ready for author approval; submission waits on the authors'
  items (P14, P15).
* Builds:
  * `paper_rev5_draft_day5.pdf`: approval copy with the revision record and markers, 27 pages;
  * `paper_rev5_clean_preview.pdf`: preview without the record and markers, 26 pages. The red
    author placeholders stay until the authors fill them.
* Guards: `tests/test_frozen.py` 3/3.

### D-33 (27 Nov, 16:30–18:20): round 6 — commit identity, history rewrite, first commit, D-items
**Decisions (Manan, this session):**
* commit e-mail: the GitHub no-reply `309096330+ShuriShoto@users.noreply.github.com`;
* `.claude/` left untracked and git-ignored;
* licence MIT, with both authors as copyright holders;
* corresponding author Manan (manan.m.chakravarthy@gmail.com);
* the title stays provisional ([P15]).

**History rewrite.**
* **Backups:** `.git` zipped to `C:\Users\Manan Mathur.000\repo_backups\` (551 MB, testzip
  clean), with a patch of the uncommitted tracked changes.
* **Method:** `git filter-repo` 2.47.0 (PyPI), run with a one-line mailmap on a fresh
  `--no-local` mirror clone outside OneDrive. It was not run in place, because it ends with a
  hard reset that would have discarded this week's uncommitted edits.
* **What was rewritten:** all 20 commits on `main` and `glass-v2` and all four annotated tags
  (v2.0–v2.3), including the taggers. Every tree hash is unchanged.
* **Brought back:** the rewritten refs were fetched into the working repository. The status of
  all 60 changed files was unchanged.
* **Remote:** `origin` was removed and re-added (same URL, not fetched).
* **Clean-up:** reflogs expired and gc pruned, so `.git` went from 532 MB to 150 MB.
* **Check:** `git log --all --format='%ae %ce' | sort -u` returns only the no-reply address. No
  commit or tag object contains the personal address, and no tracked file ever did.
* **Local identity:** `user.email` set locally to the no-reply; the global setting is unchanged.

**First commit.**
* `161ac6f` on the new branch `paper-rev5`: this week's work, 458 files, 145 MB, no file over
  7.7 MB, text stored with LF endings.
* The large data stays ignored. Scanned before staging: no personal address, no credentials.
* Nothing pushed.

**D-items (left uncommitted until Manan says):**
* **D2:** a Methods subsection "Software and AI assistance" (§5.x). It names the models recorded
  in this project's session logs: Claude Opus 5 (`claude-opus-5`), sessions from 7 to 18 August
  2026, and Claude Opus 5.5 (`claude-opus-5-5`), November 2026. The declaration points to it.
  The logs do not cover the October v2 releases, so the extent of earlier AI use is a [P15]
  item.
* **D3:** highlight 5 replaced (82 characters).
* **D4:** `src/glass/figures.py` gains a label switch (`set_labels`) and
  `--paper-figures <dir>`.
  * The default labels reproduce `v2_auc.png` and `v2_fp.png` pixel for pixel.
  * The paper now uses `figs/paper_labels/` ("Doppel (v2.3)", "model S"; "companion negatives
    (226)").
  * The ROC figure is also drawn, but the paper no longer includes it.
* **D6:** "pre-registered" becomes "pre-specified" in 11 places, plus a §5 paragraph saying the
  protocols were not deposited with a timestamping registry. **Session logs (an external
  record, local to this machine)** show the order (IST):
  * `PROTOCOL_controlled.md` first written at 12:13:53 on 25 Nov; the queue launched at
    12:14:10; the first run's history file appeared at 12:16:40.
  * `PROTOCOL_search.md` written at 12:14:32; the search was scored at about 14:13. The 24 Nov
    runs only built targets and downloaded cutouts.
  * `PROTOCOL_independent.md` written at 15:05; BELLS scored at 15:09.

  File-system creation times are not usable: a rewrite resets them (14:46 for the controlled
  protocol). The authors decide whether to cite the logs.
* **D7:** Gunn+06, Eisenstein+11, Dawson+13 and Smee+13 checked on Crossref and cited for the
  targets, BELLS and the candidates' spectra.
* **D8:**
  * `LICENSE` (MIT), `CITATION.cff` and `.zenodo.json`, all with the byline spelling; the name
    split in CITATION.cff is to be confirmed;
  * a README section on how to cite and reproduce, naming the v2.3 checkpoint;
  * `.gitignore` confirmed for `.claude/`, `data/raw/` and the cutouts;
  * data availability with red URL and DOI placeholders;
  * PDF metadata (title, authors).
* **Backlog:** `REVISION_BACKLOG.md` holds the symmetrised-stamp test (not run), the outside
  grader, the hotspot injection, SLED, `elsarticle`, and C-20/C-21.
* **D10:** `paper_rev5_draft_round6.pdf` (30 pages) and `paper_rev5_clean_preview.pdf`
  (28 pages). `number_check` 123/123; `check_citations` 0 missing; `test_frozen` 3/3.

### D-34 (27 Nov, 19:30): reviewer's AI texts kept; backups moved; push verified
* The reviewer's rewrites of §5.1 and the AI declaration are kept word for word. They name only
  Claude Opus 5.5 and drop the [P15] marker. The CITATION.cff name split is confirmed.
* The five `*.before_*.tex` backups were moved to
  `C:\Users\Manan Mathur.000\repo_backups\reviewer_tex_backups\`. Each copy was checked byte for
  byte before the original was deleted. `*.before_*.tex` is now git-ignored.
* Both PDFs rebuilt with no errors and no undefined references (30 and 28 pages).
  number_check 123/123; check_citations 0 missing.
* Commit `83b9790` on `paper-rev5`.
* **Push, as instructed by Manan:**
  * force-pushed `main` (3ce07ee), `glass-v2` (f6a21ab) and tags v2.0–v2.3;
  * pushed `paper-rev5` (83b9790) normally, with upstream set.
* **Verification:**
  * `git ls-remote` matches local for every branch and tag, peeled tag targets included, and the
    remote has no other branch or tag;
  * after a fetch, every commit and tag across all refs uses the no-reply address;
  * `gh` reports the repository PRIVATE.
* **Open privacy point:** GitHub still serves the pre-rewrite commits by hash (e.g. `ff68831`,
  author at gmail.com), reachable through PR #1 (`glass-v2` → `main`, open), whose timeline
  records the force-push. This is harmless while the repository is private. Before making it
  public, the authors should either ask GitHub Support to remove the cached views and the PR
  references to the old commits (GitHub's documented step after a history rewrite), or publish a
  fresh repository containing only the rewritten history. Their decision.

### D-35 (27 Nov, 21:00): round 7 — new repository, final title, URL, AI wording
* **Commit and push of D-34:** `4c01119` on `paper-rev5`, pushed to the old repository.
* **New repository:** `ShuriShoto/doppel-lens-finder`, created with `gh` as PRIVATE and empty
  (no README, no licence).
  * `main`, `glass-v2`, `paper-rev5` and tags v2.0–v2.3 pushed to it.
  * It is now `origin`. The old repository is the remote `old-private`, kept as it was
    (PRIVATE, not deleted).
  * The upstream of every branch is the new origin.
* **Verification of the new repository:**
  * no pull requests;
  * every commit and tag uses only the no-reply address;
  * PRIVATE;
  * `ls-remote` matches local, peeled tags included;
  * the pre-rewrite commit `ff68831` is not found there.
* **Title final** (reviewer's addendum): "Doppel: how CNN strong-lens finders are fooled by
  look-alikes and lens galaxies, and how to test for it". The reviewer set it in both main files,
  in `CITATION.cff` (preferred-citation) and in `.zenodo.json`. It is kept word for word.
  * Matched in the PDF metadata (`pdftitle`) of both main files and in the README's "How to
    cite".
  * Revision record: V14 now says the title is final; new items V24–V26 cover round 7.
  * The clean preview's date line lost its leftover "(title provisional)".
* **Repository URL** `https://github.com/ShuriShoto/doppel-lens-finder`, used in:
  * the data-availability statement, where `[repository URL]` becomes `\url{...}`; the
    `[Zenodo DOI]` placeholder stays red, and so does the P15 marker;
  * the README;
  * `CITATION.cff` (`repository-code`, `url`; header comments updated, with the name split
    confirmed);
  * `.zenodo.json` (`related_identifiers`, `isSupplementTo`; titles unchanged).
* **P15 reduced** to two items: the Zenodo DOI and making the repository public, and Vihaan's
  blind grading of R33/R34. The title is removed from P15. So is approval of the AI texts: the
  reviewer rewrote them, dropped their P15 marker, and set the model wording in round 7.
* **AI wording:** in §5.1 and the declaration, "model Claude Opus~5.5" becomes "Claude Opus
  models, mainly Claude Opus~5.5". Nothing else in either text changed (checked by word diff).
* **Rebuilt:** `paper_rev5_draft_round7.pdf` (30 pages) and `paper_rev5_clean_preview.pdf`
  (28 pages), with no errors and no undefined references.
* **Checks:** number_check 123/123; check_citations 0 missing (the one "unused" entry is the
  Jørgensen accent artefact); test_frozen 3/3.
* **Commit `4512792`**, pushed to the new origin. The repository is still PRIVATE, with no PRs
  and no releases.

### D-36 (27 Nov): Vihaan's grading of R33 and R34 confirmed blind
* Vihaan has confirmed (relayed by Manan) that he graded R33 and R34 himself, blind, without
  seeing any results. The item is removed from P15.
* The approval of the AI declaration stays out of P15, as decided in D-35.
* P15 now holds only the Zenodo DOI and making the repository public.

### D-37 (27 Nov): SLED checked for the three candidates; P14 closed
* **Check** (`REVIEW_NOTES_ROUND7_SLED.md`): the reviewer searched SLED (19,431 entries) on
  27 Nov in Manan's signed-in session. Entries private to other users are not visible.
  * The cone radius is in degrees, verified on a known entry.
  * No lens, candidate or contaminant lies within 20″ or 5′ of ranks 6, 27 or 41.
  * Only these three were searched; the other graded galaxies were not.
* **Paper:**
  * §6.4: the "requires a login and was not checked [P14]" sentence is removed from "Known
    lenses". The result is stated in "Candidates", right after "none is within 20″ of any
    catalogue we checked", in the reviewer's wording ("Nor does the Strong Lens Database …
    within 5′ of any of the three"). It sits there because "the three" are defined in that
    paragraph.
  * The SLED clause is removed from the discussion's grading paragraph. Conclusion 7 now says
    "none in any catalogue we checked, SLED included".
  * Revision record: V12 points to the new V27; P14 is removed.
  * The "Known lenses" list for the 11,540 galaxies is unchanged, because SLED was not searched
    for them.
* **Citation not added:** Crossref has no record of a SLED paper by Vernardos et al. (2024) in
  MNRAS. Searches covered the title, "SLED", and all 36 Vernardos records since mid-2023; arXiv
  has none either. The SLED site asks for no citation. SLED stays cited by its URL.
* **Trackers:** REVISION_BACKLOG B4 is marked done for the three candidates. CHECKLIST C-50 is
  updated. PROTOCOL_search.md gets a dated amendment, with no rule changes.
* **Vihaan's R33/R34 confirmation** was already handled in D-36 (`1429eae`); nothing more was
  needed.
* **Rebuilt:** draft 30 pages, clean preview 28 pages, with no errors.
* **Checks:** number_check 123/123; check_citations 0 missing; test_frozen 3/3.

### D-38 (28 Nov): round 8 final read, F1–F13
All 13 items applied (`REVIEW_NOTES_ROUND8_FINAL_READ.md`); none changes a result. Commit
`0973748` on `paper-rev5`, pushed to the private origin.

**F6, 1,645 against 1,659.** `calibration_population.json` gives `train_all` n_total 1,659 and
n_measured 1,645. `excess_light` returns nothing when fewer than 4 pixels in the 1–4″ ring
exceed 3σ after the azimuthal median is subtracted, or when the excess flux is not positive in
every band.
* Re-running the rule on all 1,659 shows that **all 14 fail the first condition**: 0–3 pixels
  above 3σ, no detectable non-axisymmetric excess. They are 7 Huang+20, 5 Huang+21 and
  2 Jacobs+19. All the stamps are finite.
* §3.4 now reads "the 1,645 of the 1,659 real training lenses (§3.5) that have a detectable
  excess (at least four pixels above 3σ)".
* `number_check.py`'s count check follows the new wording, still taking both numbers from the
  JSON.
* The same rule leaves 404 of the 407 Huang test candidates measured. §3.4 still says "the 407";
  this is unchanged and offered to the authors.

**F8, quasar contrasts.** The stored paired intervals (`controlled_vs_deflector.json`, 2,000
resamples, seed 7) reproduce exactly from the cached logits:

| Model | Lead over the deflector-only baseline | Paired 95% interval | Resolved? |
|---|---|---|---|
| Arm B | +0.363 | 0.070 to 0.622 | yes |
| Arm BnoW | +0.350 | 0.030 to 0.633 | yes |
| Arm A | +0.309 | −0.060 to +0.628 | no |
| Doppel v2.3 | +0.266 | −0.029 to +0.555 | no |

* The Doppel v2.3 row comes from `deflector_only_matched.json`, which uses the same paired
  bootstrap with seed 5.
* Over ten other bootstrap seeds, the lower bound stays above zero for B (+0.077 to +0.109) and
  BnoW (+0.036 to +0.072), and below zero for A (−0.046 to −0.015).
* So "resolved" is correct for B and BnoW but narrow, and all of these quasar differences agree
  within their intervals.
* §7 now gives both intervals, calls the result "resolved only narrowly", and notes that
  Doppel's +0.27 and arm A's +0.31 are not resolved.

**Other verifications:**
* **F7:** ranks 1–45 contain 5 galaxies excluded before review: known lenses at ranks 5, 15
  and 42, and artefacts at ranks 30 and 33. The clause says "five of the top 45".
* **F10:** the bank builder writes rows in completion order (`Pool.imap_unordered`;
  `check_cal_bank.py`, PROTOCOL_controlled.md). This is now explained in the text.
* **F11:** the SIM rule chose epoch 40 in 8 of the 9 forty-epoch runs of A, AW and A_cal. A_cal
  seed 42 chose epoch 37. A20 runs only 20 epochs.

**Wording:**
* **F9:** "not resolvably higher" in conclusion 4 and §9.1. I made the same change to the §7
  paragraph heading ("do not resolvably beat the deflector"), which had the same issue.
* **F1–F5, F12** applied as written.

**F13:** Manan recalls only an RTX 4060; the summary of the original ablation run records says
RTX 4050. This cannot be reconciled, and the GPU affects no result.
* Appendix A.2 now reads "on a laptop GPU with PyTorch 2.11".
* §9.3 keeps the RTX 4060 on which the timing was measured this month.
* No other file in the build names the 4050. The leftover Day-3 files in `source/` (`back.tex`,
  `s3.tex`, `s4.tex`, `s5b.tex`; not compiled; also archived in `source_day3/`) still do. They
  are left as historical text.

**Build and checks:**
* Revision record V28–V32 added. README points to `paper_rev5_draft_round8.pdf`.
* `paper_rev5_draft_round8.pdf` (30 pages) and `paper_rev5_clean_preview.pdf` (28 pages), with
  no errors, no undefined references and no overfull boxes.
* number_check 123/123; check_citations 0 missing; test_frozen 3/3.

### D-39 (28 Nov): 404 of 407; teacher's name removed from history
* **§3.4:** "the 404 of the 407 Huang et al. (2021) candidates that have a detectable excess
  (at least four pixels above 3σ)", in the F6 wording.
  * The three unmeasured candidates have 0–2 ring pixels above 3σ, the same rule as the 14
    training lenses.
  * `number_check.py` has no check on this phrase and is unchanged (123/123).
  * Both PDFs rebuilt (30 and 28 pages); check_citations 0 missing; test_frozen 3/3.
* **History rewrite (authors' decision not to name their teacher):**
  * **Backup:** `.git` zipped to
    `repo_backups\gravitational_lensing_cnn_dotgit_20261128_before_teacher_rewrite.zip`
    (283 MB, testzip OK), with the old refs and tree listing.
  * **Method:** `git filter-repo --replace-text` on a fresh `--no-local` mirror outside
    OneDrive, holding branches and tags only. There were two literal rules, applied in order:
    the phrase "physics teacher, [name]," → "physics teacher,", so that line does not read
    "the authors' physics teacher, the authors' physics teacher"; then "[name]" → "the authors'
    physics teacher".
  * **Where the name was:** only in two lines of `REVIEW_NOTES_ROUND6.md`, added in the first
    `paper-rev5` commit. It was in no commit or tag message.
  * **Compressed files:** a scan of all 85 in history (24 PDFs via pdftotext and their inflated
    streams, 6 zips, 1 xlsx, 54 npz) found no occurrence.
* **Result:**
  * The 11 `paper-rev5` commits were rewritten; `main`, `glass-v2` and tags v2.0–v2.3 keep
    their hashes.
  * Of 1,433 files, only `REVIEW_NOTES_ROUND6.md` differs.
  * `git log --all -S` and `-G` (any case) find nothing, and neither does `git grep -a -i`
    over all 31 commits. Every commit and tag carries only the no-reply address.
* **Push:**
  * Rewritten refs fetched back and the working tree synced; nothing was uncommitted.
  * `origin` removed and re-added; all branches and tags force-pushed to `doppel-lens-finder`.
    `ls-remote` matches local for every ref.
  * The repository is PRIVATE, with no PRs and no releases. `old-private` was not touched; it
    still holds the old history, name included.
* **Commit hashes quoted in these logs:** six quoted hashes (D-33 to D-38, the Round 6–8
  replies and CHECKLIST C-60) are replaced by their rewritten equivalents. The old→new map is in
  `repo_backups\teacher_rewrite_commit_map.txt`.
* **Not yet clean to publish:** GitHub still serves the pre-rewrite commits of
  `doppel-lens-finder` by hash, including the one with the name. Before the repository is made
  public, either ask GitHub Support to remove the cached views and dereference those commits, or
  publish a fresh repository containing only the rewritten history.

### D-40 (28 Nov): fresh repository; clean to publish
D-39's force-push left the pre-rewrite commits reachable by hash on GitHub. The authors chose a
fresh repository under the same name, so the URL cited everywhere stays the same.
* **Rename:** the repository D-39 force-pushed to is now `ShuriShoto/doppel-lens-finder-stale`,
  still PRIVATE. Its local remote is `stale-private`. Neither it nor `old-private` was deleted.
* **New repository:** `ShuriShoto/doppel-lens-finder`, created on 28 Nov, empty and PRIVATE (no
  README, no licence). It is now `origin`. `main`, `glass-v2`, `paper-rev5` and tags v2.0–v2.3
  are pushed, and the default branch is `main`.
* **Checks on the new repository:**
  * **Refs:** `ls-remote` matches local for every branch and tag, peeled tags included, and holds
    nothing else. No PRs, no releases; PRIVATE.
  * **Fresh mirror clone at `83c2714` (32 commits):**
    * Every commit and tag carries only the no-reply address.
    * `log -S` and `-G` (any case), and `git grep -a -i` over every commit, find no occurrence of
      the teacher's name. It is in no commit or tag message.
    * The personal e-mail appears nowhere, and a scan for access tokens and private keys finds
      nothing.
  * **Old hashes:** all 11 old commits in `teacher_rewrite_commit_map.txt` return "No commit
    found" on the new repository, by full or short hash. The stale repository still serves 10 of
    them; the eleventh was never pushed.
* **URL:** `https://github.com/ShuriShoto/doppel-lens-finder` resolves to the new repository. The
  paper source, both PDFs, the README, `CITATION.cff` and `.zenodo.json` need no change.
* **Clean to publish**, on one condition: `doppel-lens-finder-stale` and `old-private` must stay
  private. Both still hold the name, and `old-private` also has the old personal e-mail.
  * Push only to `origin`.
  * Never push `--all` or `--mirror` from this clone, because its remote-tracking refs for
    `stale-private` and `old-private` carry the old history.
* **Not changed (authors' decision):** the revision-4 paper, the Day-3 draft files and
  `docs/HANDOFF.md` still link to the old GLASS repository. They are historical text and stay as
  they are.

### D-41 (28 Nov): round 9, final draft in the journal's format
The reviewer restructured the paper and built the Elsevier manuscript
(`REVIEW_NOTES_ROUND9_FINAL_DRAFT.md`). I checked the changes and committed them with the
corrections below. No analysis and no number changed.

**The reviewer's changes, kept:**
* The research questions are now RQ1 (the score), RQ2 (the training data) and RQ3 (the sky).
* The search is its own section (`v5_s8_sky.tex`). The old RQ-C is a plain "Limits" section
  (`v5_s9_limits.tex`) with unchanged text.
* New material: the headline figure (`fig_headline_baseline.py`, stored outputs only); §10.2,
  "Three checks for a lens finder"; and a new abstract (247 words).
* Moves: §2.3 to Appendix A.3, and the model-S ROC figure to A.1.
* Figure fixes: Fig. 1 without its footer, and the trajectory labels changed to "earlier".
* The `elsarticle` build `doppel_els.tex` (class 3.3) and the `submission/` package.

**Item 8, the two references:**
* **Pearce-Casey et al.** The first author is R. Pearce-Casey.
  * The paper is published as A&A 696, A214 (2025), DOI 10.1051/0004-6361/202453152
    (INSPIRE and Crossref). It is now cited in that version, as 2025.
  * The full text confirms 20 networks and a highest purity of 11 per cent on real ERO imaging.
* **Fogliardi et al.** (arXiv:2611.17420, 12 Nov 2026; no journal version yet). The arXiv title
  begins "Euclid Data Release 1 (DR1).", which the reference now includes. Against the full text:
  * "Hard negatives may matter as much as the architecture" holds as "argues". Their introduction
    says it ("may be as important as the choice of network architecture itself"). Their
    ablations keep the architecture fixed.
  * "Measures precision at high recall rather than ROC AUC" was wrong. They report ROC AUC as one
    of their ablation metrics, but rank models by weighted precision at high recall. They argue
    that ROC curves are too optimistic when non-lenses vastly outnumber lenses. The sentence now
    says this.

**Item 2, the new passages against the stored results.** The passages are the abstract, the end
of §1, the RQ3 opening, the headline caption, §10.2 and the last sentence of the conclusions.
* **Headline figure:**
  * The values and intervals come from `headline_ci95.json` and `deflector_only_matched.json`.
  * Model S and the deflector-only model use the same weights (the same Kish ESS per sample).
  * Paired differences, Doppel minus the deflector-only model:
    * Huang: +0.26 (0.22 to 0.30), resolved;
    * SLACS: +0.22 (0.14 to 0.30), resolved;
    * quasars: +0.27 (−0.03 to +0.55), not resolved;
    * BELLS: +0.10 (−0.02 to +0.24), not resolved.

    The caption says exactly this.
* **Abstract:** "that threshold" is correct. The 66.6 per cent and the 0.48 per cent are both at
  the high threshold (0.895). The abstract's 0.90 is the deflector-only AUC against the companion
  negatives (§6).
* **§10.2:**
  * "At most 0.02 on SLACS" and "nothing resolved on BELLS" match §7.
  * "About ten times" is 3.11 against 0.32 per cent.
  * The deflector-only model uses four descriptors from the stamp's central 7×7 pixels, so
    "measured from the test stamps themselves" holds.
* **Two changes:**
  * The headline figure was cited only from Fig. 1's caption. §6 now cites it where the paired
    differences are given.
  * The third sentence of RQ3 called the search "the first measurement of Doppel's false-positive
    rate on ordinary galaxies", but the same section gives 0.60 per cent on the 998 plain test
    galaxies. It now says "on ordinary galaxies outside its own data splits".

**Other items:**
* **Protocol files:** none of the `PROTOCOL_*.md` files uses the RQ-A/B/C labels, so no mapping
  line was added. The mapping is recorded here and in revision-record item V33.
* **Item 4:** `source_superseded/v5_s8_rqc.tex` was identical, apart from line endings, to the
  committed `v5_s8_rqc.tex`. I deleted it; git history keeps it.
* **Records:**
  * revision record V33–V38;
  * CHECKLIST C-63–C-67, with six stale statuses brought up to date;
  * READINESS rewritten for 28 Nov;
  * README: points to the round-9 and submission PDFs, and lists `fig_headline_baseline.py`.

**Build and checks:**
* PDFs, with no errors and no undefined references:
  * `paper_rev5_draft_round9.pdf` (30 pages);
  * `paper_rev5_clean_preview.pdf` (28 pages);
  * `submission/Doppel_manuscript.pdf` (30 pages, three passes). One 1.9 pt overfull box remains
    in the page-1 footer of `elsarticle`.
* `number_check.py` passes 123/123.
* `check_citations.py` finds 0 missing. Its one "unused" entry, Jørgensen et al. (1995), is
  cited in Appendix A.3, but the checker cannot parse `J\o rgensen`; it reported the same at
  HEAD.
* `test_frozen.py` passes 3/3, before and after the edits.

### D-42 (28 Nov): abstract wording (authors)
The authors revised the abstract (`v5_abstract.tex`). No number and no analysis changed.
* **Their five edits:**
  * Doppel's training data is now "realistic simulations, real galaxies and real lens
    candidates".
  * The resolution limit is back in the abstract. It now reads "…at a validation-fixed threshold,
    though lenses with Einstein radii below about 1.3 arcsec are largely missed."
  * "add about 0.24 in AUC only" became "add about 0.24 only".
  * "In a blind search" became "In a search".
  * "three checks for any lens finder:" became "three checks:".
* **Two further changes,** made because the five edits came to 252 words, over the 250 limit:
  * "a classifier that sees only the deflector scores 0.90" became "a deflector-only classifier
    scores 0.90". The abstract already uses that name twice afterwards.
  * The limit clause first read "lenses smaller than the seeing disc (about 1.3 arcsec)". The
    authors chose the Einstein-radius wording above, because the paper gives 1.2″ as the seeing
    and uses 1.3″ as the Einstein-radius limit (§9, §10).
* **Checked:** the abstract is 247 words, counted the same way as before (limit 250), so the
  "247 words" in `READINESS.md`, `submission/README_submission.md` and revision-record item V35
  still holds. "Largely missed" matches §9: at the high threshold Doppel recovers 5.9 per cent
  of SLACS (median θE 1.17″) and 21 per cent of BELLS.
* **Not changed:** the first paragraph of the conclusions still says "a blind search of 11,540
  unseen galaxies". The introduction calls it a search with blind grading.
* **Build and checks:**
  * `paper_rev5_draft_round9.pdf` (30 pages), `paper_rev5_clean_preview.pdf` (28) and
    `submission/Doppel_manuscript.pdf` (30) were rebuilt with three passes each. No errors and
    no undefined references. The same 1.9 pt overfull box remains in the `elsarticle` page-1
    footer.
  * `number_check.py` passes 123/123.
  * `check_citations.py` finds 0 missing. Its one "unused" entry is the Jørgensen false
    positive (D-41).
  * `test_frozen.py` passes 3/3.

### D-43 (28 Nov): "blind" belongs to the grading (authors)
* The first paragraph of the conclusions said "a blind search of 11,540 unseen galaxies". It now
  says "a search of 11,540 unseen galaxies with blind grading", matching the introduction and the
  abstract (D-42).
* Two places were not changed, because the authors asked only for the conclusions:
  * the search row of the data table in §3 ("blind search and grading");
  * `submission/cover_letter.txt` ("blind search of 11,540 unseen galaxies").
* The three PDFs were rebuilt: 30, 28 and 30 pages, with no errors and no undefined references.
  `number_check.py` passes 123/123. `check_citations.py` finds 0 missing; its one "unused" entry
  is the known Jørgensen false positive (D-41). `test_frozen.py` passes 3/3.

### D-44 (28 Nov): public repository; release v2.3-paper on Zenodo; the DOI in place
The authors made `ShuriShoto/doppel-lens-finder` public. They published GitHub release
`v2.3-paper` at commit `99f8726` on `main`, which Zenodo archived.
* **Zenodo, checked through the public API and doi.org:**
  * Version DOI 10.5281/zenodo.24632994 is record 24632994. Concept DOI 10.5281/zenodo.24632993
    resolves to it. It is the only version; status is published; date 2026-11-28.
  * The metadata matches `.zenodo.json`:
    * title;
    * creators, in order: "Chakravarthy, Manan Mathur", then "Kshirsagar, Vihaan", with the
      school affiliation;
    * licence `mit-license`, which is MIT;
    * version 2.3, keywords and related identifier;
    * a description that names the paper word for word.
  * The archived file is `ShuriShoto/doppel-lens-finder-v2.3-paper.zip` (310,127,811 bytes). Only
    its last 64 kB was read, by an HTTP range request:
    * its zip comment is `99f872633f98b69aea6ef2bb058e7b1ae9fce4a5`;
    * its top folder is `ShuriShoto-doppel-lens-finder-99f8726`;
    * it has 1,528 entries, the number of files and folders at `99f8726` plus the root.
  * The tag `v2.3-paper` points to `99f8726`.
* **On the public GitHub page, not signed in:**
  * "Cite this repository" and "MIT license" are shown.
  * None of the 11 rewritten pre-D-39 commits in `teacher_rewrite_commit_map.txt` is reachable.
    The commit page, short hash, tree and `.patch` give 404, and the API returns 422. The
    current commit gives 200.
  * `doppel-lens-finder-stale` and `old-private` are still PRIVATE.
* **The DOI, in five places:**
  * Data availability now ends "…; the version used here is archived on Zenodo as release
    v2.3-paper (https://doi.org/10.5281/zenodo.24632994)". The red placeholder and the [P15]
    marker are gone, and P15 in the record build reads "Resolved".
  * `submission/cover_letter.txt`: the DOI URL.
  * `CITATION.cff`: `doi`, `date-released: 2026-11-28`, and `identifiers` with both DOIs. The
    to-do comment is removed. `version` stays "2.3", as in the Zenodo record.
  * `.zenodo.json`: the DOI is added to the description. There is deliberately no `doi` key,
    because Zenodo would try to reuse that DOI for the next release.
  * README:
    * the badge, which points to the concept DOI;
    * "How to cite" names release v2.3-paper and gives both DOIs;
    * "Reproducing the paper" names the GitHub release `v2.3-paper` (commit `99f8726`). "Release
      v2.3" still names the model release (`models/glass/ensemble.json`), as in the paper.
* **"Blind" belongs to the grading:**
  * the §3 data table now says "search and blind grading";
  * the cover letter now says "a search of 11,540 unseen galaxies with blind grading".
* **Records:** CHECKLIST C-66 done; READINESS lists two remaining items for the authors (the
  cover-letter date and optional sentence, and proofreading); `submission/README_submission.md`
  updated.
* **Line endings:** `test_frozen.py` failed once after the build. When `main` was
  fast-forwarded (D-43 session), the checkout recreated `reports/grading/grades_manan_final.csv`
  and `grades_vihaan_final.csv` with CRLF endings (`core.autocrlf=true`). The committed blobs
  match the manifest. The two files were restored from git, and the test passes. A fresh clone
  on Windows with Git's default settings would hit the same failure on every frozen text file.
* **Build and checks:**
  * The three PDFs were rebuilt: 30, 28 and 30 pages, with no errors and no undefined
    references. The same 1.9 pt footer box remains.
  * `number_check.py` passes 123/123.
  * `check_citations.py` finds 0 missing; its one "unused" entry is the Jørgensen false
    positive.
  * `test_frozen.py` passes 3/3.

### D-45 (28 Nov): the frozen-file test works on a fresh clone; dataset manifest committed; ready for v2.3-paper.1
**Why.** `test_frozen.py` failed after `main` was fast-forwarded (D-44). Checking every frozen
file's committed copy against `FROZEN_MANIFEST.csv` found:
* **Line endings:**
  * 129 of the 164 hashes were recorded from Windows copies with CRLF line endings, while Git
    stores those files with LF. Converted back to CRLF, all 129 match.
  * Two files, the grading CSVs, were hashed with LF.
  * So a Windows clone failed on 2 files, while a Linux or Mac clone, or the v2.3-paper zip on
    Zenodo, failed on 129.
* **Missing file:** `data/manifest.csv` was listed in the manifest but excluded by `.gitignore`
  and never committed, so every clone failed on it as "missing".
* **No stamp bank:** the re-scoring check needs the 3.3 GB stamp bank, which is not distributed.
* A `.gitattributes` with `* -text` was considered and rejected. Checkouts would then be LF
  everywhere, so the 129 would fail on every platform, including this working tree.

**Changes:**
* **`tests/test_frozen.py`:**
  * A text file (.csv, .json, .txt, .md, .tex, .py, .yaml, .yml, .cff) passes if its bytes, or
    the same bytes with the other line ending, have the recorded hash. Any other file
    (checkpoints, .npy/.npz, images, PDFs) must match byte for byte.
  * The re-scoring check is skipped, with a message, when `data/glass/bank/X.npy` or
    `meta.csv` is absent.
  * The manifest is unchanged, and so is every stored file.
* **Checking the rule on all 164 frozen files,** using temporary copies:
  * The 132 text files pass in their stored form and in both line-ending forms, and fail with
    one byte changed.
  * The 32 binary files pass only byte for byte. One changed byte, or LF converted to CRLF,
    makes them fail.
* **`data/manifest.csv`** (model S's dataset manifest, 6,114 rows) is now committed, and its
  `.gitignore` line removed. It was checked first:
  * all paths are relative (`data/simulated/…`, `data/cutouts/…`);
  * the parameter columns are numeric;
  * the parents are galaxy or SLACS identifiers;
  * there are no absolute paths, user names, e-mail or web addresses, and no non-ASCII bytes.
* **`data/glass/bank/meta.csv`** (23 MB) is not committed. Every paper script that uses it
  calls `load_bank()`, which also opens the 3.5 GB `X.npy`, so without the stamp bank no script
  can use the table alone. The scripts are nine in `docs/paper_rev5/scripts/` and three in
  `docs/paper_rev4/scripts/`. The README now says the bank commands regenerate both files.
* **Data availability** now names "the dataset manifest of model S (`data/manifest.csv`)". It
  lists "Doppel's training stamp bank and its table (`data/glass/bank/`)" among the files not
  included.
* **README:**
  * the manuscript source is called "the source of the submitted manuscript";
  * the test paragraph explains the line-ending rule and the skip.
* **`.zenodo.json`,** for the next release:
  * `version` is "v2.3-paper.1";
  * the description says this release is the one the paper cites, and what it adds to
    v2.3-paper.
* **Grading CSVs:** both were re-checked out from Git, so `git status` shows no changes.

**Checks:** the three PDFs were rebuilt, with no errors and no undefined references. The record
build is now 31 pages and the clean preview 29, because Data availability is longer; the
submission PDF is still 30. `number_check.py` passes 123/123, `check_citations.py` finds 0
missing, and `test_frozen.py` passes 3/3 in this working tree, with the stamp bank present.

The `v2.3-paper` tag and its release are unchanged. The authors will create release
v2.3-paper.1 from `main`. Its DOI then replaces 10.5281/zenodo.24632994 in Data availability, the
cover letter, `CITATION.cff` and the README.

**Fresh-clone and archive tests (29 Nov).** These were run on commit `8229984`, taken from the
public repository into a temporary folder outside OneDrive.
* **Two fresh clones,** one with `core.autocrlf=true` (text files checked out with CRLF) and one
  with `false` (LF). In both, `git status` is clean and the code is imported from the clone
  itself.
  * `test_frozen.py`: 2 passed and 1 skipped, because there is no stamp bank.
  * With the re-scoring check pointed at the authors' stamp bank (read only, nothing copied):
    3 passed in each.
  * `number_check.py` in the LF clone: 123/123.
* **GitHub's source zip of `main`:** 310,251,789 bytes, zip comment `8229984…`, 1,529 entries,
  no `.git`, with `data/manifest.csv` included. `test_frozen.py`: 2 passed and 1 skipped.

### D-46 (29 Nov): the paper cites release v2.3-paper.1
The authors published GitHub release `v2.3-paper.1` from `main` (tag at `23dce50`, published
2026-11-28T18:47Z), and Zenodo archived it. The `v2.3-paper` tag still points to `99f8726`.
* **Zenodo, checked through the public API and doi.org:**
  * Record 24634626 has DOI 10.5281/zenodo.24634626 and version "v2.3-paper.1", and it is
    published.
  * The authors are "Chakravarthy, Manan Mathur", then "Kshirsagar, Vihaan". The licence is
    `mit-license`, which is MIT.
  * The description is the one D-45 set.
  * The all-versions DOI, 10.5281/zenodo.24632993, now resolves to this record. It lists two
    versions: v2.3-paper.1 and 2.3, the latter being v2.3-paper.
  * The archive is `ShuriShoto/doppel-lens-finder-v2.3-paper.1.zip` (310,294,871 bytes). Its
    file list was read by two HTTP range requests:
    * the zip comment is `23dce50f…`, and the top folder is
      `ShuriShoto-doppel-lens-finder-23dce50`;
    * it has 1,529 entries, among them `data/manifest.csv` (664,433 bytes, the committed copy
      with LF), `tests/test_frozen.py` and `FROZEN_MANIFEST.csv`.
* **New DOI:** 10.5281/zenodo.24634626 replaces 10.5281/zenodo.24632994, naming release
  v2.3-paper.1, in:
  * Data availability;
  * `submission/cover_letter.txt`;
  * `CITATION.cff` (`doi`, `identifiers`, and `version: "v2.3-paper.1"`; `date-released` stays
    2026-11-28, the release date in UTC);
  * the README ("How to cite", and "Reproducing the paper", which now gives commit `23dce50`).
* **Kept as they are:** the all-versions DOI, 10.5281/zenodo.24632993, and the README badge.
* **Old DOI kept on purpose in two places:**
  * `.zenodo.json`, whose description says v2.3-paper.1 adds to release v2.3-paper;
  * P15 in the record build, which now says v2.3-paper.1 replaces v2.3-paper, because v2.3-paper
    lacked model S's dataset manifest.
* **Records:** READINESS and CHECKLIST C-66 now give the v2.3-paper.1 DOI.
* **Build and checks:**
  * The three PDFs were rebuilt: 31, 29 and 30 pages, with no errors and no undefined
    references. The same 1.9 pt footer box remains.
  * The submission PDF and the clean preview each link only the new DOI.
  * `number_check.py` passes 123/123. `check_citations.py` finds 0 missing; its one "unused"
    entry is the Jørgensen false positive. `test_frozen.py` passes 3/3.

### D-47 (6 Dec): the submitted package; the graphical abstract's numbers checked
The authors submitted on 6 Dec from `submission_dec6/`, which is committed as submitted.
* **The submitted text** is `submission_dec6/manuscript/doppel.tex` (4 Dec). Vihaan Kshirsagar
  is the corresponding author, and the AI statement covers the graphical abstract.
  `source/` still holds the 28 Nov text, and its changes were not carried back into the
  `v5_*.tex` files. `submission/README_submission.md` now says so.
* **Not committed:** `submission/Doppel_source.zip`, built from the 28 Nov text, and
  `Doppel_AstronComput_submission.zip`, which duplicates `submission_dec6/`. Both are in
  `.git/info/exclude`. Two empty leftover lock files in `.git/` were deleted.
* **Graphical abstract** (`submission/graphical_abstract.{png,pdf,tiff}`, 3070 x 1227 px,
  600 dpi; its script is `scripts/fig_graphical_abstract.py`):
  * Model S's AUC against its own negatives is read from `reports/reproduction/headline.json`
    (0.7399), no longer typed by hand. The script stops if it does not round to 0.74.
  * The script records the texts it draws in `reports/paper_rev5/graphical_abstract_text.json`.
  * `number_check.py` computes each number the graphic prints and checks it against that file.
    It also checks model S's own-negatives AUC in the text (0.740 in Section 6.1, 0.74 in the
    abstract). That adds 20 checks, so the total is 143.
  * `submission_dec6/graphical_abstract/` holds a different version (3070 x 1559 px) made by
    its own script.
* **`number_check.py` on a single file:** given the path of a .tex file, it checks that file
  and writes `reports/paper_rev5/number_check_<name>.json`, leaving `number_check.json`
  alone.
  * On `submission_dec6/manuscript/doppel.tex` it passes 143/143. That is the reviewer's
    123/123 plus the 20 new checks.
  * On the 28 Nov source it also passes 143/143.
  * Changing one number in a copy of `doppel.tex` gave the expected FAIL.
* **DOIs in the reference list of `doppel.tex`:** it has 93 references, 83 of them with a DOI.
  * All 83 resolve at doi.org. 75 were checked in Crossref and 8 (the arXiv ones) in DataCite.
  * Every title matches its registry record: 75 exactly, and 8 with differences of typography
    only (Unicode hyphens and dashes, $z\approx1$, $5.3\sigma$).
  * Every first author matches. Six needed a look by hand:
    * Astropy is "The Astropy Collaboration" in Crossref.
    * The three Euclid DR1 preprints list "Euclid Collaboration" first in DataCite, then the
      named author.
    * Crossref has no authors for Jørgensen et al. (1995); its title, year and page match.
    * Crossref lists Kendall et al. (2018) in reverse order, Cipolla first; the paper itself
      lists Kendall first.
  * The 10 references without a DOI were not checked.
  * The title of Rojas et al. (2022) in `doppel.tex` matches Crossref. The 28 Nov
    `v5_references.tex` gives a different title, which is wrong; it was left as it is.
* **Checks:** `test_frozen.py` passes 3/3.
  * On the source, `check_citations.py` finds 0 missing, with the Jørgensen false positive as
    its one "unused" entry.
  * On a copy of `doppel.tex` split into text and reference list, it finds 92 distinct
    citations and 93 references, with 0 missing and the same one "unused" entry.
  * A scan of every committed file, including PDF text and streams and the docx, finds no
    teacher's name and no personal e-mail.
* **After review:**
  * The reviewer corrected the upload table in `submission/SUBMISSION_SHEET.md`. It now points
    to `submission_dec6/` and offers both graphical abstracts as a choice. The changes to the
    graphic files at 19:14 were also the reviewer's.
  * The graphic's +0.25 for Huang stays. It is the BnoW-A contrast (0.248), within the 0.23-0.25
    the paper states.
