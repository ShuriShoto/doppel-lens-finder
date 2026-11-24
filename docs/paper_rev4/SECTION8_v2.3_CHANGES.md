# Paper revision 4: numbers changed by moving from v2.1 to v2.3 (22 Nov 2026)

63 of the 117 checked values in section 8, the abstract and the conclusions change. Values are fractions unless marked otherwise. The paper text was updated with them.

| Where | Quantity | Paper | v2.1 | **v2.3** |
|---|---|---|---|---|
| abs/8.2 | Huang v2 matched AUC | 0.898 | 0.8982 | **0.9217** |
| abs/8.2 | CASTLES v2 matched AUC | 0.837 | 0.8371 | **0.7811** |
| abs/8.2 | SLACS v2 matched AUC | 0.724 | 0.7238 | **0.7498** |
| abs | Huang compl @1% plain v2 | 0.585 | 0.5848 | **0.6953** |
| abs | SLACS compl @1% plain v2 | 0.029 | 0.0294 | **0.1029** |
| Tab9 | v2 Huang plain | 0.913 | 0.9127 | **0.9304** |
| Tab9 | v2 Huang matched +- | 0.012 | 0.0122 | **0.0098** |
| Tab9 | v2 CASTLES plain | 0.863 | 0.8626 | **0.7943** |
| Tab9 | v2 SLACS plain | 0.704 | 0.7040 | **0.7245** |
| 8.2 | SLACS v2 compl @10% plain | 0.34 | 0.3382 | **0.3676** |
| 8.2 | member AUC 1 | 0.903 | 0.9025 | **0.9288** |
| 8.2 | member AUC 2 | 0.91 | 0.9098 | **0.9226** |
| 8.2 | member AUC 3 | 0.917 | 0.9165 | **0.9310** |
| 8.2 | seed SD | 0.007 | 0.0070 | **0.0043** |
| 8.2 | v2 Huang AUC on 226 | 0.678 | 0.6779 | **0.8594** |
| 8.2 | companion median score | 0.69 | 0.6851 | **0.4617** |
| 8.2 | companions as point | 116 | 116 | **144** |
| 8.2 | same parents median | 0.28 | 0.2847 | **0.2235** |
| Tab10 | candidate threshold | 0.687 | 0.6870 | **0.6812** |
| Tab10 | candidate fpr_plain | 0.042 | 0.0421 | **0.0491** |
| Tab10 | candidate fpr_hard | 0.094 | 0.0936 | **0.0861** |
| Tab10 | candidate huang | 0.717 | 0.7174 | **0.8084** |
| Tab10 | candidate castles | 0.583 | 0.5833 | **0.6667** |
| Tab10 | candidate slacs | 0.162 | 0.1618 | **0.2206** |
| Tab10 | high threshold | 0.89 | 0.8903 | **0.8955** |
| Tab10 | high fpr_plain | 0.004 | 0.0040 | **0.0060** |
| Tab10 | high fpr_hard | 0.01 | 0.0096 | **0.0091** |
| Tab10 | high huang | 0.43 | 0.4300 | **0.6658** |
| Tab10 | high castles | 0.417 | 0.4167 | **0.5000** |
| Tab10 | high slacs | 0.015 | 0.0147 | **0.0588** |
| Tab10 | very_high threshold | 0.938 | 0.9385 | **0.9648** |
| Tab10 | very_high fpr_plain | 0.001 | 0.0010 | **0.0020** |
| Tab10 | very_high fpr_hard | 0.001 | 0.0013 | **0.0019** |
| Tab10 | very_high huang | 0.231 | 0.2310 | **0.4914** |
| Tab10 | very_high castles | 0.333 | 0.3333 | **0.2500** |
| Tab10 | very_high slacs | 0.0 | 0.0000 | **0.0294** |
| 8.3 | ECE v2 | 0.011 | 0.0106 | **0.0220** |
| 8.3 | v2 flags ring | 0.011 | 0.0115 | **0.0092** |
| 8.3 | v2 flags contaminants:merger | 0.031 | 0.0312 | **0.0000** |
| 8.3 | v2 flags pointsource | 0.091 | 0.0907 | **0.0354** |
| 8.3 | v2 flags companion | 0.07 | 0.0698 | **0.0291** |
| 8.3 | v2 lens>plain | 0.924 | 0.9242 | **0.9282** |
| 8.3 | v2 lens>companion | 0.704 | 0.7038 | **0.7827** |
| 8.3 | sim compl @1% hard | 0.144 | 0.1435 | **0.2690** |
| 8.3 | sim AUC hard | 0.82 | 0.8204 | **0.8677** |
| 8.3 | compl by theta (lo,hi,n,c) | 7%->20% | [(0.5, 0.9, 530, 0.07), (0.9, 1.2, 560, 0.171), (1.2, 1.5, 456, 0.138), (1.5, 2.0, 610, 0.123), (2.0, 2.5, 432, 0.171), (2.5, 3.5, 505, 0.196)] | **[(0.5, 0.9, 530, 0.128), (0.9, 1.2, 560, 0.28), (1.2, 1.5, 456, 0.248), (1.5, 2.0, 610, 0.233), (2.0, 2.5, 432, 0.329), (2.5, 3.5, 505, 0.416)]** |
| 8.3 | compl by snr (lo,hi,n,c) | 2%->34% | [(1, 5, 522, 0.017), (5, 10, 781, 0.061), (10, 20, 553, 0.157), (20, 40, 563, 0.197), (40, 80, 365, 0.227), (80, 10000.0, 309, 0.343)] | **[(1, 5, 522, 0.059), (5, 10, 781, 0.151), (10, 20, 553, 0.284), (20, 40, 563, 0.369), (40, 80, 365, 0.425), (80, 10000.0, 309, 0.528)]** |
| 8.3 | quasar compl | 0.406 | 0.4060 | **0.4716** |
| 8.3 | galaxy compl | 0.112 | 0.1117 | **0.2444** |
| 8.3 | S probe change 0.08-0.11; v2 exactly 0 | 0.08-0.11 / 0 | S 0.080-0.107; v2 max 2.10e-06 | **S 0.080-0.107; v2 max 5.16e-06** |
| 8.4 | theta RMSE | 0.418 | 0.4185 | **0.3727** |
| 8.4 | theta r | 0.816 | 0.8165 | **0.8570** |
| 8.4 | z std | 0.91 | 0.9097 | **0.9025** |
| 8.4 | cov 2s | 0.963 | 0.9631 | **0.9703** |
| 8.4 | snr dex | 0.2 | 0.2029 | **0.1711** |
| 8.4 | snr r | 0.92 | 0.9226 | **0.9458** |
| 8.4 | q r | 0.29 | 0.2933 | **0.3439** |
| 8.4 | q rmse | 0.161 | 0.1613 | **0.1583** |
| 8.4 | SLACS r v2 | 0.12 | 0.1227 | **0.2038** |
| 8.5 | search candidates | 8 | 8 | **11** |
| 8.1 | selected epoch s1234 | 39/36/40 | 39 | **89** |
| 8.1 | selected epoch s7 | 39/36/40 | 36 | **76** |
| 8.1 | selected epoch s42 | 39/36/40 | 40 | **89** |
