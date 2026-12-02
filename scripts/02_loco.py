"""Leave-one-country-out: retrain the U-Net 11 times, each time holding out one country.

Shorter schedule than the main run (30 epochs, one seed) to keep GPU time reasonable.
Writes outputs/loco_<Country>.json per country and outputs/loco_summary.json.
Run: .venv/Scripts/python.exe scripts/02_loco.py
"""
import glob, json, os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
names = glob.glob(os.path.join(ROOT, "data", "data", "flood_events", "HandLabeled", "LabelHand", "*.tif"))
countries = sorted({os.path.basename(p).split("_")[0] for p in names})
assert len(countries) == 11, countries

rows = []
for c in countries:
    path = os.path.join(OUT, f"loco_{c}.json")
    if not os.path.exists(path):  # resumable
        subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "01_train_eval.py"), c, "30", "0", f"loco_{c}"], check=True)
    r = json.load(open(path))
    u = r["unet"][0]
    rows.append({"country": c, "n_test": r["n_test"], "unet_iou": u["iou"], "unet_ci": u["iou_95ci"],
                 "otsu_iou": r["otsu_per_chip"]["iou"], "otsu_ci": r["otsu_per_chip"]["iou_95ci"],
                 "fixed_iou": r["fixed_vv_minus18"]["iou"], "tuned_vv_iou": r["tuned_vv"]["iou"], "tuned_vh_iou": r["tuned_vh"]["iou"],
                 "unet_minus_tuned_vv_ci": u["minus_tuned_vv"]["ci95"], "unet_minus_tuned_vh_ci": u["minus_tuned_vh"]["ci95"], "unet_minus_otsu_ci": u["minus_otsu"]["ci95"]})
    print(rows[-1], flush=True)
json.dump(rows, open(os.path.join(OUT, "loco_summary.json"), "w"), indent=1)
