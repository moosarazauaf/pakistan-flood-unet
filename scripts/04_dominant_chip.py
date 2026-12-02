"""Pakistan scores with and without the one chip (849790) that holds 43% of all labelled water.

Reads the U-Net counts saved by 01_train_eval.py and recomputes the threshold baselines from the chips.
Run after 01: .venv/Scripts/python.exe scripts/04_dominant_chip.py
"""
import glob, json, os
import numpy as np
import rasterio
from skimage.filters import threshold_otsu

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA, OUT = os.path.join(ROOT, "data", "data", "flood_events", "HandLabeled"), os.path.join(ROOT, "outputs")
res = json.load(open(f"{OUT}/results.json"))
stems = sorted(os.path.basename(p).replace("_LabelHand.tif", "") for p in glob.glob(f"{DATA}/LabelHand/Pakistan_*.tif"))
drop = stems.index("Pakistan_849790")
rules = {"fixed_vv_minus18": lambda x: x[0] < -18, "otsu_per_chip": lambda x: x[0] < threshold_otsu(x[0][x[0] > -29.9]),
         "tuned_vv": lambda x: x[0] < res["tuned_vv"]["threshold_db"], "tuned_vh": lambda x: x[1] < res["tuned_vh"]["threshold_db"]}
pc = {k: [] for k in rules}
for s in stems:
    x = rasterio.open(f"{DATA}/S1Hand/{s}_S1Hand.tif").read().astype("float32")
    y = rasterio.open(f"{DATA}/LabelHand/{s}_LabelHand.tif").read(1).astype("int8")
    y[np.isnan(x).any(0)] = -1
    x, m = np.nan_to_num(x, nan=-30.0), y >= 0
    for k, rule in rules.items():
        p, t = rule(x)[m], y[m] == 1
        pc[k].append([(p & t).sum(), (p & ~t).sum(), (~p & t).sum()])
for seed in (0, 1, 2):
    pc[f"unet_seed{seed}"] = np.load(f"{OUT}/main_chip_counts_seed{seed}.npy")[:, :3]

iou = lambda a: round(float(a[0] / a.sum()), 4)
out = {k: {"all_28": iou(np.array(v).sum(0)), "without_849790": iou(np.delete(np.array(v), drop, 0).sum(0)),
           "recall_849790": round(float(v[drop][0] / (v[drop][0] + v[drop][2])), 4)} for k, v in pc.items()}
for k in rules:  # must reproduce the scores 01 wrote
    assert out[k]["all_28"] == res[k]["iou"], k
water = np.array([c[0] + c[2] for c in pc["tuned_vv"]])
out["share_of_labelled_water_in_849790"] = round(float(water[drop] / water.sum()), 3)
out["chips_without_water"] = int((water == 0).sum())
json.dump(out, open(f"{OUT}/dominant_chip.json", "w"), indent=1)
print(json.dumps(out, indent=1))
