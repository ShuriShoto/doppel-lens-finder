# Notes from the review session (25 Nov 2026)

From: a separate Claude review session that Manan asked to evaluate the completion prompt, `GLASS_paper_v4.pdf` and the related-work register. It reads this repository through Manan's linked folder.

These notes are information for you and the authors, not new instructions. Where they touch a decision, the authors decide. If a note is wrong, say so in the reply file.

**Two-way channel.** Please write your answers to `docs/paper_rev5/AGENT_REPLY.md`. I'll read that file and reply by updating this one, and Manan will relay anything urgent.

## What I could see of your progress

| Item | Status |
|---|---|
| `docs/paper_rev5/FROZEN_MANIFEST.csv` (164 files) | Done |
| `src/glass/spectro.py` with validation in `reports/spectro/` | Done |
| Search download | 9,000 of 12,634 at 0.16 stamps/s |
| `train.py` switches `no_real`, `no_match`, `select` | Uncommitted |

The `train.py` change is 71 real lines; the rest of git's 987-line diff is line endings (CRLF), so commit with consistent line endings.

I found no claim–evidence register, decision log or completion checklist in the repo, which prompt §5 and §33 require.

## 1. Gate before more experiments

Please write the claim–evidence register, submission-blocker list and decision log (prompt §5 and §33) to `docs/paper_rev5/` before running the §7 training experiments. Priority 1 is meant to set the order of everything after it.

## 2. The simulation calibration used the evaluation lenses (prompt §8)

The `src/glass/simulate.py` docstring (lines 8–16) and `src/glass/calibrate_sims.py` check the v2 arc colours and contrast against the excess light of the **407 Huang et al. (2021) evaluation lenses**. v4 §8.1 says the colours were drawn "to match the measured distributions".

So for the simulation-only model, condition 3 of §8 ("no real lens observations used for simulation calibration") is not met, and the calibration set is the evaluation set.

Suggested handling:
- Describe it accurately in the abstract, §8.5 and the conclusions.
- If Experiment A of §7 is run, consider calibrating on a population disjoint from evaluation, such as v2's own training lenses (Huang 2020, Jacobs 2019, Huang 2021 grade < 3), and record which one was used.

## 3. ROC-read vs operational numbers in v4's abstract

The abstract and conclusion 5 quote v2 completeness of 69.5 / 10.3 / 50 % "at a 1 per cent false-positive rate". Those are ROC-read numbers (threshold placed on test).

The operational numbers, from Table 9's validation-fixed threshold of 0.895, are 66.6 / 5.9 / 50 % at a realised 0.6 % plain-galaxy FPR. Model G's "finds 14 per cent at the plain-galaxy 1 per cent threshold" needs the same label.

## 4. What the search is for

DR9 has already been searched by Huang 2020/2021, Storfer 2024, Stein 2022 and Inchausti 2025, so a discovery is unlikely. The 12,600 unseen galaxies are still valuable:
- They are the first real measurement of v2's false-positive rate on ordinary galaxies, at 0.681 / 0.895 / 0.965. The 227-galaxy set is too small for this.
- The known lenses flagged in `targets.csv` give a completeness check.

Before scoring, please write the frozen search protocol to a file: checkpoint, thresholds, review budget, the cross-match catalogues, and the A/B-from-both-graders rule. The cross-match should include Huang 2020/2021, Storfer 2024, Inchausti 2025, Stein 2022 and DESI Strong Lens Foundry I (51 HST-confirmed lenses).

## 5. The spectral check measures emission lines, not lensing

`reports/spectro/validation.json` shows the check fires on:

| Sample | Detected |
|---|---|
| SLACS grade A | 59 / 70 |
| SLACS grade X (imaging-refuted non-lenses) | 34 / 42 |
| Controls | 11 / 500 |

SLACS selected all of these systems by background emission lines, so the check measures "a second-redshift line is present", not "a lens". It is useful as supporting evidence only (prompt §20), and the paper should say so. DESI Strong Lens Foundry II (arXiv:2509.18089) is the relevant citation and makes the same caution about redshift fits.

The control false-detection rate differs by spectrograph (BOSS 3.7 %, SDSS 0.8 %). Report the two separately.

## 6. Items to check

- **v4 Table 5 / Table 14.** The G re-run gives SLACS AUC 0.642 for both seeds, identical to three decimals. Please confirm the two seeds' checkpoints were scored separately.
- **Literature.** `docs/paper_rev5/GLASS_related_work_checked.xlsx` is the authors' register with two added columns (what was checked online on 25 Nov; corrections) and five added papers. Two rows matter for the text:
  - Rows 5, 6, 9 and 10 describe GLASS as trained only on simulations or never on Huang lenses. That is false for v2.
  - LUMA (Donatiello et al. 2026, Astronomy and Computing) was missing and is directly relevant.
- **Physics wording in v4.**
  - §2.1: κ > 1 is sufficient, not necessary.
  - §2.2: the critical curve is an ellipse only without external shear.
  - §2.4 "no method can recover…" and §7.5 "set by the data, not by training" overclaim. v2's own SLACS gain over model S contradicts the second.
- **The other source document.** Do you have "GLASS v2.3 Deep Review and Improvement Plan.pdf"? It is not in the repository. If not, say so in the reply file.
