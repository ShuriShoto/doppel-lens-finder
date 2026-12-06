"""Graphical abstract for the Doppel paper. Every number is taken from the manuscript
(abstract; Table 4 "tab:v2head"; Section 8). Designed for 13 cm display width."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

DOPPEL, MODEL_S, DEFL, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7, "axes.edgecolor": GRID,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": True, "axes.grid.axis": "x", "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.labelsize": 6.3, "ytick.labelsize": 6.8, "ytick.major.size": 0,
    "figure.facecolor": SURF, "axes.facecolor": SURF})

CM = 1 / 2.54
fig = plt.figure(figsize=(13 * CM, 6.6 * CM))
fig.text(0.5, 0.965, "Is a CNN lens finder finding lenses? Three checks", fontsize=9.5,
         fontweight="bold", va="top", ha="center")
COLX = [0.012, 0.345, 0.678]
AX_L, AX_W, AX_B, AX_H = 0.135, 0.165, 0.265, 0.5

def panel(i, n, text):
    x = COLX[i]
    fig.text(x + 0.012, 0.835, f"{n}", fontsize=8, fontweight="bold", color=SURF, va="center",
             ha="center", bbox=dict(boxstyle="circle,pad=0.22", fc=INK, ec="none"))
    fig.text(x + 0.034, 0.835, text, fontsize=6.6, fontweight="bold", va="center")
    ax = fig.add_axes([x + AX_L, AX_B, AX_W, AX_H])
    ax.set_axisbelow(True)
    return ax

# 1. A score against simulated negatives can come from the deflector alone
a = panel(0, 1, "A high AUC can come from\nthe lens galaxy alone")
labels = ["model S vs\nsimulated\nnegatives", "model S vs\nmatched real\ngalaxies",
          "deflector only\n(no arc), same\nnegatives"]
vals, cols = [0.74, 0.50, 0.90], [MODEL_S, MODEL_S, DEFL]
y = [2, 1, 0]
a.barh(y, vals, color=cols, height=0.62)
for yi, v in zip(y, vals):
    a.text(v + 0.03, yi, f"{v:.2f}", va="center", fontsize=6.4, color=INK)
a.axvline(0.5, color=INK2, lw=0.7, ls=":")
a.set_yticks(y)
a.set_yticklabels(labels, fontsize=5.6)
a.set_xlim(0, 1.15)
a.set_xticks([0, 0.5, 1])
a.set_xlabel("AUC, 407 lens candidates", fontsize=5.8)

# 2. Judge a matched AUC against a deflector-only baseline
b = panel(1, 2, "Compare with a\ndeflector-only baseline")
samples = ["Huang\n(407)", "quasars\n(12)", "SLACS\n(68)", "BELLS (24)\nindependent"]
dop = [0.922, 0.781, 0.750, 0.883]
lo = [0.020, 0.196, 0.066, 0.082]
hi = [0.019, 0.161, 0.060, 0.066]
dfl = [0.661, 0.515, 0.528, 0.783]
yy = [3, 2, 1, 0]
b.errorbar(dop, yy, xerr=[lo, hi], fmt="o", color=DOPPEL, ms=3.6, elinewidth=1.0, capsize=1.4)
b.plot(dfl, yy, "D", color=DEFL, ms=3.2, ls="none")
b.text(0.922, 3.42, "Doppel", color=INK, fontsize=5.4, ha="center", va="bottom")
b.text(0.661, 3.42, "deflector\nonly", color=INK, fontsize=5.4, ha="center", va="bottom")
b.axvline(0.5, color=INK2, lw=0.7, ls=":")
b.set_yticks(yy)
b.set_yticklabels(samples, fontsize=5.6)
b.set_xlim(0.45, 1.02)
b.set_ylim(-0.55, 4.25)
b.set_xticks([0.5, 0.75, 1.0])
b.set_xlabel("AUC vs matched real galaxies", fontsize=5.8)
fig.text(COLX[1] + 0.03, 0.02, "Bars: 95% intervals. On the independent\nBELLS lenses the lead is not resolved.",
         fontsize=5.2, color=INK2, va="bottom")

# 3. Check realised flag rates on unseen sky
c = panel(2, 3, "Measure flag rates\non unseen sky")
lab3 = ["predicted\nfrom test", "realised,\n11,540\ngalaxies", "realised,\none deeper\nsky region"]
v3, c3, y3 = [0.60, 0.48, 3.1], [GREY, DOPPEL, DOPPEL], [2, 1, 0]
c.barh(y3, v3, color=c3, height=0.62)
for yi, v in zip(y3, v3):
    c.text(v + 0.1, yi, f"{v:.2f}%" if v < 1 else f"{v:.1f}%", va="center", fontsize=6.4)
c.set_yticks(y3)
c.set_yticklabels(lab3, fontsize=5.6)
c.set_xlim(0, 4.3)
c.set_xticks([0, 1, 2, 3])
c.set_xlabel("galaxies flagged (%)", fontsize=5.8)
fig.text(COLX[2] + 0.03, 0.02, "Blind grading of the 40 top-ranked\ngalaxies: 3 unconfirmed candidates.",
         fontsize=5.2, color=INK2, va="bottom")
fig.text(COLX[0] + 0.03, 0.02, "Dotted lines: chance (AUC 0.5).", fontsize=5.2, color=INK2, va="bottom")

fig.savefig("graphical_abstract.pdf")
fig.savefig("graphical_abstract.png", dpi=600)
Image.open("graphical_abstract.png").convert("RGB").save("graphical_abstract.tif",
                                                         compression="tiff_lzw", dpi=(600, 600))
print(Image.open("graphical_abstract.png").size)
