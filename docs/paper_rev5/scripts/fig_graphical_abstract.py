"""Graphical abstract: the paper's three checks, one panel each.

Reads only stored outputs (no model is run):
    reports/paper_rev5/headline_ci95.json            model S, and the test-split flag rate
    reports/paper_rev5/deflector_only_matched.json   deflector-only model and Doppel
    reports/glass/exp_controlled/controlled_results.json   gain from real training lenses
    reports/paper_rev5/hotspot_diagnosis.json        realised flag rates in the search
    reports/reproduction/headline.json               model S against its own negatives
Writes docs/paper_rev5/submission/graphical_abstract.{png,pdf,tiff}
(3070 x 1227 px, 600 dpi; the journal asks for at least 1328 x 531, landscape), and the texts it draws
to reports/paper_rev5/graphical_abstract_text.json, which number_check.py checks.

    python docs/paper_rev5/scripts/fig_graphical_abstract.py
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.path.join("reports", "paper_rev5")
H = json.load(open(os.path.join(R, "headline_ci95.json")))
D = json.load(open(os.path.join(R, "deflector_only_matched.json")))
C = json.load(open(os.path.join("reports", "glass", "exp_controlled", "controlled_results.json")))["contrasts"]
F = json.load(open(os.path.join(R, "hotspot_diagnosis.json")))["flag_rates"]
# Model S against its own 226 companion negatives (Table A.1 / Section 6.1 of the paper).
MODEL_S_AUC_OWN_NEGATIVES = json.load(open(os.path.join("reports", "reproduction", "headline.json")))[
    "S_shipped"]["huang"]["auc"]
if round(MODEL_S_AUC_OWN_NEGATIVES, 2) != 0.74:
    sys.exit(f"model S's stored AUC against its own negatives is {MODEL_S_AUC_OWN_NEGATIVES:.4f}, "
             "which does not round to the 0.74 the paper states; nothing drawn")

BLUE, ORANGE, GREEN, GREY = "#2b78d8", "#ec6a35", "#12a66a", "#8d8d86"
INK, INK2, GRID, BG = "#1c1c1c", "#555555", "#e3e3df", "#ffffff"
FS_TITLE, FS_PANEL, FS_LAB, FS_VAL, FS_NOTE = 27, 19, 16, 17, 13.5

fig = plt.figure(figsize=(13.28, 5.31), facecolor=BG)
fig.text(0.5, 0.945, "Is a CNN lens finder finding lenses? Three checks", ha="center", va="center",
         fontsize=FS_TITLE, fontweight="bold", color=INK)
LEFT = [0.150, 0.490, 0.815]
WIDTH = [0.165, 0.170, 0.150]
BOTTOM, HEIGHT = 0.255, 0.415
HEAD_X = [0.012, 0.345, 0.672]
HEADS = ["Compare with a\ndeflector-only baseline", "Test on lenses found\na different way",
         "Measure flag rates\non unseen sky"]
axes = []
for i in range(3):
    ax = fig.add_axes([LEFT[i], BOTTOM, WIDTH[i], HEIGHT], facecolor=BG)
    axes.append(ax)
    cx, cy = HEAD_X[i] + 0.016, 0.800
    fig.text(cx, cy, str(i + 1), ha="center", va="center", fontsize=17, fontweight="bold", color="white",
             bbox=dict(boxstyle="circle,pad=0.28", fc=INK, ec=INK))
    fig.text(HEAD_X[i] + 0.040, cy, HEADS[i], ha="left", va="center", fontsize=FS_PANEL, fontweight="bold",
             color=INK, linespacing=1.05)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color("#bdbdb8")
    ax.tick_params(axis="x", labelsize=FS_LAB - 1, colors=INK2, length=4, color="#bdbdb8")
    ax.tick_params(axis="y", labelsize=FS_LAB, colors=INK, length=0, pad=8)
    ax.grid(axis="x", color=GRID, lw=1.0)
    ax.set_axisbelow(True)


def dot(ax, y, v, ci, col, marker, label, dx=0.0):
    ax.plot(ci, [y, y], color=col, lw=2.6, solid_capstyle="round", zorder=3)
    ax.plot([v], [y], marker=marker, ms=13, color=col, mec="white", mew=1.6, zorder=4)
    ax.text(max(ci[1], v) + dx, y, label, ha="left", va="center", fontsize=FS_VAL, color=INK)


# ---- 1. deflector-only baseline (407 Huang candidates against matched real galaxies) ----
ax = axes[0]
h, d = H["huang"], D["huang"]
rows = [("model S", h["v1_auc_matched"], h["v1_auc_matched_ci95"], ORANGE, "o"),
        ("deflector only\n(no arc)", d["deflector_only_auc_matched"], d["deflector_only_auc_matched_ci95"], GREEN, "D"),
        ("Doppel", d["v2_auc_matched"], d["v2_auc_matched_ci95"], BLUE, "s")]
ax.axvline(0.5, color=INK2, lw=1.3, ls=":", zorder=2)
for y, (name, v, ci, col, mk) in zip([2.2, 1.2, 0], rows):
    dot(ax, y, v, ci, col, mk, f"{v:.2f}", dx=0.022)
dv, bv = d["v2_auc_matched"], d["deflector_only_auc_matched"]
ax.annotate("", xy=(dv, 0.66), xytext=(bv, 0.66), arrowprops=dict(arrowstyle="<->", color=INK, lw=1.5), zorder=5)
ax.text((dv + bv) / 2, 0.58, f"lens signal +{d['matched_diff_v2_minus_deflector']:.2f}", ha="center", va="top",
        fontsize=FS_NOTE + 0.5, color=INK)
ax.set_yticks([2.2, 1.2, 0]); ax.set_yticklabels([r[0] for r in rows], linespacing=1.0)
ax.set_ylim(-0.50, 2.75); ax.set_xlim(0.40, 1.06); ax.set_xticks([0.5, 0.75, 1.0])
ax.set_xlabel("AUC vs matched real galaxies", fontsize=FS_LAB - 1, color=INK2, labelpad=6)
ax.text(0.5, 2.80, "chance", ha="center", va="bottom", fontsize=FS_NOTE - 1, color=INK2)

# ---- 2. a sample that does not share the training selection (gain from real training lenses) ----
ax = axes[1]
samples = [("Huang (407)\nsame selection", "huang"), ("SLACS (68)", "slacs_a"), ("quasars (12)", "castles"),
           ("BELLS (24)\nindependent", "bells")]
ax.axvline(0.0, color=INK2, lw=1.3, ls=":", zorder=2)
for y, (name, key) in zip([3, 2, 1, 0], samples):
    c = C[f"BnoW-A|LAST|{key}"]
    v = c["diff"]
    lab = ("+" if v >= 0 else "−") + f"{abs(v):.2f}"
    dot(ax, y, v, c["ci95"], BLUE, "s", lab, dx=0.018)
ax.set_yticks([3, 2, 1, 0]); ax.set_yticklabels([s[0] for s in samples], linespacing=1.0)
ax.set_ylim(-0.6, 3.6); ax.set_xlim(-0.11, 0.40); ax.set_xticks([0.0, 0.1, 0.2, 0.3]); ax.set_xticklabels(["0", "0.1", "0.2", "0.3"])
ax.set_xlabel("AUC gain from real training lenses", fontsize=FS_LAB - 1, color=INK2, labelpad=6)

# ---- 3. realised flag rates on unseen sky (high threshold) ----
ax = axes[2]
bars = [("predicted\nfrom test", 100 * H["v2_plain_fpr_at_high"], GREY),
        (f"search, {F['high|all']['n']:,}\ngalaxies", 100 * F["high|all"]["rate"], BLUE),
        ("one deeper\nsky region", 100 * F["high|box"]["rate"], BLUE)]
for y, (name, v, col) in zip([2, 1, 0], bars):
    ax.barh(y, v, height=0.56, color=col, zorder=3)
    ax.text(v + 0.09, y, f"{v:.2f}%" if v < 1 else f"{v:.1f}%", ha="left", va="center", fontsize=FS_VAL, color=INK)
ax.set_yticks([2, 1, 0]); ax.set_yticklabels([b[0] for b in bars], linespacing=1.0)
ax.set_ylim(-0.55, 2.55); ax.set_xlim(0, 4.3); ax.set_xticks([0, 1, 2, 3, 4])
ax.set_xlabel("galaxies flagged (%)", fontsize=FS_LAB - 1, color=INK2, labelpad=6)

NOTES = [f"Against simulated negatives\nmodel S scored {MODEL_S_AUC_OWN_NEGATIVES:.2f}.",
         "Real training lenses help mainly\nwhere the test shares their selection.",
         "Blind grading of the search:\n3 unconfirmed candidates."]
for i in range(3):
    fig.text(HEAD_X[i] + 0.012, 0.065, NOTES[i], ha="left", va="center", fontsize=FS_NOTE, color=INK2, linespacing=1.15)

# The texts drawn (without the numeric x-axis ticks), for number_check.py.
drawn = [t.get_text() for t in fig.texts]
for a in axes:
    drawn += [t.get_text() for t in a.texts] + [t.get_text() for t in a.get_yticklabels()]
with open(os.path.join(R, "graphical_abstract_text.json"), "w", encoding="utf-8") as f:
    json.dump({"written_by": "docs/paper_rev5/scripts/fig_graphical_abstract.py",
               "texts": [s for s in drawn if s.strip()]}, f, indent=1, ensure_ascii=False)

out = os.path.join("docs", "paper_rev5", "submission", "graphical_abstract")
fig.savefig(out + ".png", dpi=3070 / 13.28)  # 3070 px wide: 13 cm at 600 dpi
fig.savefig(out + ".pdf")
try:
    from PIL import Image
    Image.open(out + ".png").convert("RGB").save(out + ".tiff", compression="tiff_lzw", dpi=(600, 600))
except Exception as e:  # the PNG and PDF are enough if Pillow is missing
    print("no TIFF:", e)
print("wrote", out + ".png")
print("panel 1:", [round(x, 3) for x in (h["v1_auc_matched"], bv, dv, d["matched_diff_v2_minus_deflector"])])
print("panel 2:", {k: round(C[f"BnoW-A|LAST|{k}"]["diff"], 3) for _, k in samples})
print("panel 3:", [round(b[1], 2) for b in bars])
