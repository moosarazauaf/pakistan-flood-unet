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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT, FIG = os.path.join(ROOT, "outputs"), os.path.join(ROOT, "figures")
DATA = os.path.join(ROOT, "data", "data", "flood_events", "HandLabeled")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})
res = json.load(open(os.path.join(OUT, "results.json")))

# (a) IoU by method on the 28 Pakistan chips, pooled over chips, 95% bootstrap interval
rows = [("Fixed VV < -18 dB", res["fixed_vv_minus18"]), ("Otsu per chip", res["otsu_per_chip"]),
        ("Tuned VV < %g dB" % res["tuned_vv"]["threshold_db"], res["tuned_vv"]), ("Tuned VH < %g dB" % res["tuned_vh"]["threshold_db"], res["tuned_vh"])]
rows += [(f"U-Net seed {u['seed']}", u) for u in res["unet"]]
fig, ax = plt.subplots(figsize=(4.6, 2.9))
for i, (name, r) in enumerate(rows):
    lo, hi = r["iou_95ci"]
    col = "0.45" if i < 4 else "#1f5f8b"
    ax.errorbar(r["iou"], i, xerr=[[r["iou"] - lo], [hi - r["iou"]]], fmt="o", color=col, capsize=3, ms=5)
ax.set_yticks(range(len(rows)), [n for n, _ in rows])
ax.invert_yaxis()
ax.set_xlabel("Water IoU on held-out Pakistan chips (n = %d)" % res["n_test"])
ax.axvline(np.mean([u["val_iou"] for u in res["unet"]]), color="#1f5f8b", lw=1, ls=":")
ax.text(np.mean([u["val_iou"] for u in res["unet"]]) + 0.015, 0.2, "U-Net on validation\nchips, training countries", fontsize=7, color="#1f5f8b", va="center")
ax.set_xlim(0, 1)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_a_pakistan_iou.png"))
plt.close(fig)

# (b) example Pakistan chips: VV, label, Otsu, U-Net (seed 0)
pred = np.load(os.path.join(OUT, "main_pred_seed0.npz"))
chips = ["Pakistan_849790", "Pakistan_94095", "Pakistan_35915", "Pakistan_132143"]
cols = ["VV (dB)", "Hand label", "Otsu", "U-Net"]
fig, axs = plt.subplots(len(chips), 4, figsize=(6.4, 1.65 * len(chips)))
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
            a.set_title(cols[c_])
        if c_ == 2:
            a.set_xlabel("IoU %.2f" % res["otsu_per_chip"]["per_chip_iou"][s], fontsize=8)
        if c_ == 3:
            a.set_xlabel("IoU %.2f" % res["unet"][0]["per_chip_iou"][s], fontsize=8)
    axs[r_, 0].set_ylabel(s.split("_")[1], fontsize=8)
fig.text(0.01, 0.005, "Label: dark blue water, white dry, mid blue no label.", fontsize=6.5)
fig.tight_layout(rect=(0, 0.02, 1, 1))
fig.savefig(os.path.join(FIG, "fig_b_pakistan_chips.png"))
plt.close(fig)

# (c) leave-one-country-out IoU, U-Net vs the better threshold chosen on the training countries
p = os.path.join(OUT, "loco_summary.json")
if os.path.exists(p):
    rows = sorted(json.load(open(p)), key=lambda r: r["unet_iou"])
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    for i, r in enumerate(rows):
        u, (lo, hi) = r["unet_iou"], r["unet_ci"]
        ax.errorbar(u, i, xerr=[[u - lo], [hi - u]], fmt="o", color="#1f5f8b", ms=6, capsize=2,
                    label="U-Net, country held out" if i == 0 else None, zorder=2)
        for key, mk, col, lb in (("tuned_vv_iou", "s", "0.35", "VV threshold from the other countries"),
                                 ("tuned_vh_iou", "D", "#c2702b", "VH threshold from the other countries"),
                                 ("otsu_iou", "x", "0.6", "Otsu per chip")):
            ax.plot(r[key], i, mk, color=col, ms=4.5, label=lb if i == 0 else None, zorder=3)
    ax.set_yticks(range(len(rows)), [f"{r['country'].replace('-', ' ')} ({r['n_test']})" for r in rows])
    ax.set_xlim(0, 1)
    ax.set_xlabel("Water IoU on the held-out country")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 1.2), ncol=2, fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_c_loco_iou.png"))
    plt.close(fig)
print("figures written to", FIG)
