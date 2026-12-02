"""Figures from outputs/: Pakistan IoU by method, example chips, per-country IoU.

Run: .venv/Scripts/python.exe scripts/03_figures.py
"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from skimage.filters import threshold_otsu
import figstyle
from figstyle import C, SINGLE

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT, FIG = os.path.join(ROOT, "outputs"), os.path.join(ROOT, "figures")
DATA = os.path.join(ROOT, "data", "data", "flood_events", "HandLabeled")
os.makedirs(FIG, exist_ok=True)
figstyle.apply()
res = json.load(open(os.path.join(OUT, "results.json")))

# (a) IoU by method on the 28 Pakistan chips, pooled over chips, 95% bootstrap interval
rows = [("Fixed VV < -18 dB", res["fixed_vv_minus18"]), ("Otsu per chip", res["otsu_per_chip"]),
        ("Tuned VV < %g dB" % res["tuned_vv"]["threshold_db"], res["tuned_vv"]), ("Tuned VH < %g dB" % res["tuned_vh"]["threshold_db"], res["tuned_vh"])]
rows += [(f"U-Net seed {u['seed']}", u) for u in res["unet"]]
fig, ax = plt.subplots(figsize=(SINGLE, 2.6), layout="constrained")
for i, (name, r) in enumerate(rows):
    lo, hi = r["iou_95ci"]
    col = C["grey"] if i < 4 else C["blue"]
    ax.errorbar(r["iou"], i, xerr=[[r["iou"] - lo], [hi - r["iou"]]], fmt="o", color=col, capsize=2, ms=4, lw=0.9)
ax.set_yticks(range(len(rows)), [n for n, _ in rows])
ax.invert_yaxis()
ax.set_xlabel("Water IoU on held-out Pakistan chips (n = %d)" % res["n_test"])
v = np.mean([u["val_iou"] for u in res["unet"]])
ax.axvline(v, color=C["blue"], lw=0.8, ls=":")
ax.text(v + 0.02, 0.3, "U-Net on validation\nchips (training\ncountries)", fontsize=6.5, color=C["blue"], va="center")
ax.set_xlim(0, 1)
fig.savefig(os.path.join(FIG, "fig_a_pakistan_iou.png"))
plt.close(fig)

# (b) example Pakistan chips: VV, label, Otsu, U-Net (seed 0)
pred = np.load(os.path.join(OUT, "main_pred_seed0.npz"))
chips = ["Pakistan_849790", "Pakistan_94095", "Pakistan_35915", "Pakistan_132143"]
cols = ["VV (dB)", "Hand label", "Otsu", "U-Net"]
fig, axs = plt.subplots(len(chips), 4, figsize=(5.2, 5.6), layout="constrained")
for r_, s in enumerate(chips):
    with rasterio.open(f"{DATA}/S1Hand/{s}_S1Hand.tif") as src:
        vv = np.nan_to_num(src.read(1).astype("float32"), nan=-30.0)
    with rasterio.open(f"{DATA}/LabelHand/{s}_LabelHand.tif") as src:
        y = src.read(1)
    otsu = vv < threshold_otsu(vv[vv > -29.9])
    lab = np.where(y < 0, 0.5, y.astype(float))  # grey where no label
    imgs = [vv, lab, otsu, pred[s]]
    for c_, im in enumerate(imgs):
        a = axs[r_, c_]
        if c_ == 0:
            a.imshow(im, cmap="gray", vmin=-25, vmax=0)
        else:
            a.imshow(im, cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
        a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(c_ > 0); sp.set_color("0.7")
        if r_ == 0:
            a.set_title(cols[c_], loc="center")
        if c_ == 2:
            a.set_xlabel("IoU %.2f" % res["otsu_per_chip"]["per_chip_iou"][s], fontsize=7, labelpad=2)
        if c_ == 3:
            a.set_xlabel("IoU %.2f" % res["unet"][0]["per_chip_iou"][s], fontsize=7, labelpad=2)
    axs[r_, 0].set_ylabel("Chip " + s.split("_")[1], fontsize=7)
fig.supxlabel("Dark blue: water. White: dry. Mid blue: no label. Each chip is 512 x 512 pixels of 10 m.", fontsize=6.5)
fig.savefig(os.path.join(FIG, "fig_b_pakistan_chips.png"))
plt.close(fig)

# (c) leave-one-country-out IoU, U-Net vs the better threshold chosen on the training countries
p = os.path.join(OUT, "loco_summary.json")
if os.path.exists(p):
    rows = sorted(json.load(open(p)), key=lambda r: r["unet_iou"])
    fig, ax = plt.subplots(figsize=(SINGLE, 3.9), layout="constrained")
    for i, r in enumerate(rows):
        u, (lo, hi) = r["unet_iou"], r["unet_ci"]
        ax.errorbar(u, i, xerr=[[u - lo], [hi - u]], fmt="o", color=C["blue"], ms=4.5, capsize=2, lw=0.9,
                    label="U-Net, country held out" if i == 0 else None, zorder=2)
        for key, mk, col, lb in (("tuned_vv_iou", "s", C["black"], "VV threshold, other countries"),
                                 ("tuned_vh_iou", "D", C["vermilion"], "VH threshold, other countries"),
                                 ("otsu_iou", "x", C["grey"], "Otsu per chip")):
            ax.plot(r[key], i, mk, color=col, ms=3.5, mfc=col if mk == "x" else "none", mew=0.9,
                    label=lb if i == 0 else None, zorder=3)
    ax.set_yticks(range(len(rows)), [f"{r['country'].replace('-', ' ')} ({r['n_test']})" for r in rows])
    ax.set_xlim(0, 1)
    ax.set_xlabel("Water IoU on the held-out country")
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.13), ncol=2, handletextpad=0.3, columnspacing=0.8)
    fig.savefig(os.path.join(FIG, "fig_c_loco_iou.png"))
    plt.close(fig)
print("figures written to", FIG)
