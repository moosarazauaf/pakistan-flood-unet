"""Count hand-labelled pixels that have no Sentinel-1 value behind them, per country and for the worst chip.

Run: .venv/Scripts/python.exe scripts/05_labels_without_radar.py
"""
import collections, glob, json, os
import numpy as np
import rasterio

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "data", "flood_events", "HandLabeled")
bad, water, labelled, chips = collections.Counter(), collections.Counter(), 0, {}
for p in sorted(glob.glob(f"{DATA}/LabelHand/*.tif")):
    s = os.path.basename(p).replace("_LabelHand.tif", "")
    x, y = rasterio.open(f"{DATA}/S1Hand/{s}_S1Hand.tif").read(), rasterio.open(p).read(1)
    m = np.isnan(x).any(0) & (y >= 0)
    c = s.split("_")[0]
    bad[c] += int(m.sum()); water[c] += int((m & (y == 1)).sum()); labelled += int((y >= 0).sum())
    chips[s] = {"labelled_no_radar": int(m.sum()), "water": int((m & (y == 1)).sum()), "radar_missing_share": round(float(np.isnan(x).any(0).mean()), 3)}
worst = max(chips, key=lambda s: chips[s]["labelled_no_radar"])
out = {"total": sum(bad.values()), "water": sum(water.values()), "labelled_pixels": labelled, "share": round(sum(bad.values()) / labelled, 5),
       "by_country": dict(bad), "chips_affected": sum(v["labelled_no_radar"] > 0 for v in chips.values()), "worst_chip": {worst: chips[worst]}}
json.dump(out, open(os.path.join(ROOT, "outputs", "labels_without_radar.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
