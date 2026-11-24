# Paper v3, §8: numbers that change if the paper moves from v2.1 to v2.2 (22 Nov 2026)

> **Superseded on the evening of 22 Nov:** the paper moved to v2.3 instead. See
> `docs/paper_rev4/SECTION8_v2.3_CHANGES.md`.

The v3 draft's §8 (and the abstract and conclusions) quotes **GLASS v2.1**: three members
trained for 40 epochs each. All its v2 numbers were checked against v2.1; see
`VERIFICATION_v3.md`. Since 22 Nov 2026 the repository's default is **v2.2**: the same recipe
with each member trained for 60 epochs.
- **v2.1:** archived in `models/glass/v2.1/`, results in `reports/glass/v2.1/`.
- **v2.2:** `models/glass/`, results in `reports/glass/`.

There are two ways to keep the paper and the repository consistent:

1. **Keep v2.1 in the paper.** No number changes. State in §8 that the paper reports v2.1, and
   give its archive path.
2. **Move the paper to v2.2.** Update the numbers below. Every value is read from the files named
   above. `docs/GLASS_V2.md` holds them all, generated from the same files.

How the list was made: the same 117 checks that verified §8 against v2.1 were rerun on v2.2. 57
values are identical, including every v1 / model-S number, all data counts and the
simulation-realism figures. The 60 that differ are listed here. Values are fractions unless
marked otherwise.

## Changes that alter a statement, not only a digit

These are what v2.2 changes in the text, beyond the digits:

- **Huang completeness at 1% FPR:** 58.5% → 64.4%.
- **Look-alikes:** companions flagged 7.0% → 3.9%. "Lens beats its companion twin": 70.4% → 74.4%.
- **Very-high operating point (0.1% FPR):** Huang completeness 23.1% → 40.5%. SLACS goes from
  none found to one lens (1.5%).
- **The paper's own 226 negatives:** v2's Huang AUC on them is 0.678 → 0.777. The v1-companion
  diagnostic shifts too: median score 0.69 → 0.62, and 116 → 108 classed as point sources.
- **Simulated lenses vs hard negatives:** AUC 0.820 → 0.845; completeness 14.4% → 19.8%.
- **Calibration error:** 0.011 → 0.017. Both versions remain well calibrated; on validation the
  figures are 0.012 vs 0.013.
- **Mass axis ratio q:** correlation 0.29 → 0.33. Any wording such as "r < 0.3" must become
  "r ≤ 0.33"; the conclusion is unchanged, so still do not quote q.
- **Held-out search:** 8 → 9 candidates above the candidate threshold.
- **Selected epochs:** 39/36/40 of 40 → 59/60/60 of 60.

v2.2 against v2.1, paired bootstrap on the same stamps (95% intervals):
- Huang matched AUC: +0.016 (+0.011 to +0.022).
- Huang completeness at 1% FPR: +5.9 points (+1.7 to +11.1).
- Everything else is within noise.

The comparison file is `reports/glass/paired_vs_v2.1.json`.

## Every changed value

| Where | Quantity | Paper (v2.1) | v2.1 repo | **v2.2 repo** |
|---|---|---|---|---|
| abs/8.2 | Huang v2 matched AUC | 0.898 | 0.8982 | **0.9144** |
| abs/8.2 | CASTLES v2 matched AUC | 0.837 | 0.8371 | **0.8408** |
| abs/8.2 | SLACS v2 matched AUC | 0.724 | 0.7238 | **0.7329** |
| abs | Huang compl @1% plain v2 | 0.585 | 0.5848 | **0.6437** |
| abs | SLACS compl @1% plain v2 | 0.029 | 0.0294 | **0.0441** |
| Tab9 | v2 Huang plain | 0.913 | 0.9127 | **0.9254** |
| Tab9 | v2 Huang matched +- | 0.012 | 0.0122 | **0.0109** |
| Tab9 | v2 CASTLES plain | 0.863 | 0.8626 | **0.8702** |
| Tab9 | v2 SLACS plain | 0.704 | 0.7040 | **0.7086** |
| 8.2 | SLACS v2 compl @10% plain | 0.34 | 0.3382 | **0.3529** |
| 8.2 | member AUC 1 | 0.903 | 0.9025 | **0.9216** |
| 8.2 | member AUC 2 | 0.91 | 0.9098 | **0.9152** |
| 8.2 | member AUC 3 | 0.917 | 0.9165 | **0.9290** |
| 8.2 | seed SD | 0.007 | 0.0070 | **0.0069** |
| 8.2 | v2 Huang AUC on 226 | 0.678 | 0.6779 | **0.7769** |
| 8.2 | companion median score | 0.69 | 0.6851 | **0.6201** |
| 8.2 | companions as point | 116 | 116 | **108** |
| 8.2 | same parents median | 0.28 | 0.2847 | **0.2605** |
| Tab10 | candidate threshold | 0.687 | 0.6870 | **0.6883** |
| Tab10 | candidate fpr_plain | 0.042 | 0.0421 | **0.0481** |
| Tab10 | candidate fpr_hard | 0.094 | 0.0936 | **0.0908** |
| Tab10 | candidate huang | 0.717 | 0.7174 | **0.7641** |
| Tab10 | candidate castles | 0.583 | 0.5833 | **0.6667** |
| Tab10 | candidate slacs | 0.162 | 0.1618 | **0.1912** |
| Tab10 | high threshold | 0.89 | 0.8903 | **0.8947** |
| Tab10 | high fpr_hard | 0.01 | 0.0096 | **0.0091** |
| Tab10 | high huang | 0.43 | 0.4300 | **0.5577** |
| Tab10 | high castles | 0.417 | 0.4167 | **0.5000** |
| Tab10 | very_high threshold | 0.938 | 0.9385 | **0.9476** |
| Tab10 | very_high fpr_hard | 0.001 | 0.0013 | **0.0019** |
| Tab10 | very_high huang | 0.231 | 0.2310 | **0.4054** |
| Tab10 | very_high castles | 0.333 | 0.3333 | **0.4167** |
| Tab10 | very_high slacs | 0.0 | 0.0000 | **0.0147** |
| 8.3 | ECE v2 | 0.011 | 0.0106 | **0.0171** |
| 8.3 | v2 flags ring | 0.011 | 0.0115 | **0.0046** |
| 8.3 | v2 flags pointsource | 0.091 | 0.0907 | **0.0841** |
| 8.3 | v2 flags companion | 0.07 | 0.0698 | **0.0388** |
| 8.3 | v2 lens>plain | 0.924 | 0.9242 | **0.9235** |
| 8.3 | v2 lens>companion | 0.704 | 0.7038 | **0.7439** |
| 8.3 | sim compl @1% hard | 0.144 | 0.1435 | **0.1982** |
| 8.3 | sim AUC hard | 0.82 | 0.8204 | **0.8448** |
| 8.3 | compl by theta (lo,hi,n,c) | 7%->20% | [(0.5, 0.9, 530, 0.07), (0.9, 1.2, 560, 0.171), (1.2, 1.5, 456, 0.138), (1.5, 2.0, 610, 0.123), (2.0, 2.5, 432, 0.171), (2.5, 3.5, 505, 0.196)] | **[(0.5, 0.9, 530, 0.087), (0.9, 1.2, 560, 0.234), (1.2, 1.5, 456, 0.186), (1.5, 2.0, 610, 0.167), (2.0, 2.5, 432, 0.245), (2.5, 3.5, 505, 0.283)]** |
| 8.3 | compl by snr (lo,hi,n,c) | 2%->34% | [(1, 5, 522, 0.017), (5, 10, 781, 0.061), (10, 20, 553, 0.157), (20, 40, 563, 0.197), (40, 80, 365, 0.227), (80, 10000.0, 309, 0.343)] | **[(1, 5, 522, 0.027), (5, 10, 781, 0.092), (10, 20, 553, 0.208), (20, 40, 563, 0.279), (40, 80, 365, 0.299), (80, 10000.0, 309, 0.472)]** |
| 8.3 | quasar compl | 0.406 | 0.4060 | **0.5045** |
| 8.3 | galaxy compl | 0.112 | 0.1117 | **0.1610** |
| 8.3 | S probe change 0.08-0.11; v2 exactly 0 | 0.08-0.11 / 0 | S 0.080-0.107; v2 max 2.10e-06 | **S 0.080-0.107; v2 max 4.20e-07** |
| 8.4 | theta RMSE | 0.418 | 0.4185 | **0.3926** |
| 8.4 | theta r | 0.816 | 0.8165 | **0.8405** |
| 8.4 | z std | 0.91 | 0.9097 | **0.9019** |
| 8.4 | cov 1s | 0.765 | 0.7646 | **0.7643** |
| 8.4 | cov 2s | 0.963 | 0.9631 | **0.9664** |
| 8.4 | snr dex | 0.2 | 0.2029 | **0.1849** |
| 8.4 | snr r | 0.92 | 0.9226 | **0.9365** |
| 8.4 | q r | 0.29 | 0.2933 | **0.3262** |
| 8.4 | q rmse | 0.161 | 0.1613 | **0.1594** |
| 8.4 | SLACS r v2 | 0.12 | 0.1227 | **0.1134** |
| 8.5 | search candidates | 8 | 8 | **9** |
| 8.1 | selected epoch s1234 | 39/36/40 | 39 | **59** |
| 8.1 | selected epoch s7 | 39/36/40 | 36 | **60** |
| 8.1 | selected epoch s42 | 39/36/40 | 40 | **60** |
