"""U-Net flood segmentation from Sentinel-1, tested on a country it never saw.

Training uses every hand-labelled Sen1Floods11 chip except Pakistan's; the 28
Pakistan chips are held out entirely and scored at the end, against two
thresholds that need no training and two tuned on the training countries. Three seeds, so the spread of the
network is reported, not one lucky run.

Run: .venv/Scripts/python.exe scripts/01_train_eval.py [COUNTRY EPOCHS SEEDS TAG]
Defaults: Pakistan 60 0,1,2 main. Leave-one-country-out uses e.g. "India 30 0 loco_India".
"""
import glob, json, os, random, sys, time
import numpy as np
import rasterio
import torch
import torch.nn as nn
import torch.nn.functional as F
from skimage.filters import threshold_otsu

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "data", "flood_events", "HandLabeled")
OUT = os.path.join(ROOT, "outputs")
a = sys.argv[1:] + ["Pakistan", "60", "0,1,2", "main"][len(sys.argv) - 1:]
HELD_OUT, EPOCHS, SEEDS, TAG = a[0], int(a[1]), tuple(int(v) for v in a[2].split(",")), a[3]
DEV = "cuda" if torch.cuda.is_available() else "cpu"
CROP, BATCH = 256, 16
torch.backends.cudnn.benchmark = True
# Typical Sentinel-1 dB ranges, used to scale the inputs to about -1..1
MEAN, STD = np.array([-10.4, -17.1], "float32"), np.array([4.1, 4.6], "float32")


def load(stem):
    with rasterio.open(f"{DATA}/S1Hand/{stem}_S1Hand.tif") as r:
        x = r.read().astype("float32")
    with rasterio.open(f"{DATA}/LabelHand/{stem}_LabelHand.tif") as r:
        y = r.read(1).astype("int8")
    y[np.isnan(x).any(0)] = -1  # about 161,000 labelled pixels in the dataset have no radar value
    x = np.nan_to_num(x, nan=-30.0)
    return x, y  # y: 1 water, 0 dry, -1 no label


stems = sorted(os.path.basename(p).replace("_LabelHand.tif", "") for p in glob.glob(f"{DATA}/LabelHand/*.tif"))
test = [s for s in stems if s.startswith(HELD_OUT)]
rest = [s for s in stems if not s.startswith(HELD_OUT)]
rng = random.Random(42)
rng.shuffle(rest)
val, train = rest[: len(rest) // 8], rest[len(rest) // 8:]
print(f"train {len(train)}  val {len(val)}  test ({HELD_OUT}) {len(test)}  device {DEV}", flush=True)
cache = {s: load(s) for s in stems}
assert all(not ((y >= 0) & (x[0] == -30)).any() for x, y in cache.values())  # no score without radar


class Chips(torch.utils.data.Dataset):
    def __init__(self, names, aug):
        self.names, self.aug = names, aug

    def __len__(self):
        return len(self.names) * (4 if self.aug else 1)

    def __getitem__(self, i):
        x, y = cache[self.names[i % len(self.names)]]
        x = (x - MEAN[:, None, None]) / STD[:, None, None]
        if self.aug:
            r, c = np.random.randint(0, 512 - CROP + 1, 2)
            x, y = x[:, r:r + CROP, c:c + CROP], y[r:r + CROP, c:c + CROP]
            if np.random.rand() < 0.5:
                x, y = x[:, :, ::-1], y[:, ::-1]
            k = np.random.randint(4)
            x, y = np.rot90(x, k, (1, 2)), np.rot90(y, k)
        return torch.from_numpy(x.copy()), torch.from_numpy(y.astype("int64"))


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, c=32):
        super().__init__()
        self.d = nn.ModuleList([block(2, c), block(c, 2 * c), block(2 * c, 4 * c), block(4 * c, 8 * c)])
        self.mid = block(8 * c, 16 * c)
        self.up = nn.ModuleList([nn.ConvTranspose2d(16 * c, 8 * c, 2, 2), nn.ConvTranspose2d(8 * c, 4 * c, 2, 2),
                                 nn.ConvTranspose2d(4 * c, 2 * c, 2, 2), nn.ConvTranspose2d(2 * c, c, 2, 2)])
        self.u = nn.ModuleList([block(16 * c, 8 * c), block(8 * c, 4 * c), block(4 * c, 2 * c), block(2 * c, c)])
        self.head = nn.Conv2d(c, 1, 1)

    def forward(self, x):
        skips = []
        for d in self.d:
            x = d(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.mid(x)
        for up, u, s in zip(self.up, self.u, reversed(skips)):
            x = u(torch.cat([up(x), s], 1))
        return self.head(x)[:, 0]


def loss_fn(logit, y):
    m = y >= 0
    if not m.any():  # a batch of all-unlabelled crops would give a NaN mean
        return logit.sum() * 0
    t = y.clamp(min=0).float()
    bce = F.binary_cross_entropy_with_logits(logit[m], t[m])
    p = torch.sigmoid(logit)[m]
    dice = 1 - (2 * (p * t[m]).sum() + 1) / (p.sum() + t[m].sum() + 1)
    return bce + dice


def counts(pred, y):
    m = y >= 0
    p, t = pred[m].astype(bool), y[m].astype(bool)
    return np.array([(p & t).sum(), (p & ~t).sum(), (~p & t).sum(), (~p & ~t).sum()], "int64")  # tp fp fn tn


def scores(c):
    tp, fp, fn, tn = c
    iou = tp / max(tp + fp + fn, 1)
    return {"iou": round(float(iou), 4), "f1": round(float(2 * tp / max(2 * tp + fp + fn, 1)), 4),
            "precision": round(float(tp / max(tp + fp, 1)), 4), "recall": round(float(tp / max(tp + fn, 1)), 4),
            "accuracy": round(float((tp + tn) / max(c.sum(), 1)), 4)}


def boot_iou(per_chip, n=2000, seed=0):
    r = np.random.default_rng(seed)
    a = np.array(per_chip)
    vals = [scores(a[r.integers(0, len(a), len(a))].sum(0))["iou"] for _ in range(n)]
    return [round(float(v), 4) for v in np.quantile(vals, [0.025, 0.975])]


def boot_diff(pc_a, pc_b, n=2000, seed=0):
    """Paired bootstrap over chips of IoU(a) - IoU(b): same resampled chips for both methods."""
    r = np.random.default_rng(seed)
    a, b = np.array(pc_a), np.array(pc_b)
    iou = lambda c: c[0] / max(c[0] + c[1] + c[2], 1)
    d = []
    for _ in range(n):
        i = r.integers(0, len(a), len(a))
        d.append(iou(a[i].sum(0)) - iou(b[i].sum(0)))
    d = np.array(d)
    return {"ci95": [round(float(v), 4) for v in np.quantile(d, [0.025, 0.975])], "p_a_not_better": round(float((d <= 0).mean()), 4)}


@torch.no_grad()
def predict(model, names):
    model.eval()
    out = {}
    for s in names:
        x, _ = cache[s]
        x = torch.from_numpy(((x - MEAN[:, None, None]) / STD[:, None, None])[None]).to(DEV)
        with torch.autocast(DEV, torch.bfloat16):
            z = model(x)
        out[s] = (torch.sigmoid(z.float())[0].cpu().numpy() > 0.5)
    return out


def train_one(seed):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    model = UNet().to(DEV, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    dl = torch.utils.data.DataLoader(Chips(train, True), BATCH, shuffle=True, num_workers=0, drop_last=True)
    best, best_state = -1, None
    for ep in range(EPOCHS):
        model.train()
        for x, y in dl:
            x, y = x.to(DEV, memory_format=torch.channels_last), y.to(DEV)
            opt.zero_grad()
            with torch.autocast(DEV, torch.bfloat16):
                logit = model(x)
            loss_fn(logit.float(), y).backward()
            opt.step()
        sched.step()
        pv = predict(model, val)
        v = scores(sum(counts(pv[s], cache[s][1]) for s in val))["iou"]
        if v > best:
            best, best_state = v, {k: t.detach().clone() for k, t in model.state_dict().items()}
        if ep % 5 == 4:
            print(f"  seed {seed} epoch {ep + 1}: val IoU {v:.3f} (best {best:.3f})", flush=True)
    model.load_state_dict(best_state)
    torch.save(best_state, f"{OUT}/{TAG}_unet_seed{seed}.pt")
    return model, best


os.makedirs(OUT, exist_ok=True)
res = {"held_out_country": HELD_OUT, "n_train": len(train), "n_val": len(val), "n_test": len(test), "epochs": EPOCHS}

base_pc = {}
def otsu_mask(x):
    v = x[0][x[0] > -29.9]
    return x[0] < threshold_otsu(v) if v.size else np.zeros(x[0].shape, bool)


# Baselines, no training: a fixed VV threshold and Otsu's threshold fitted on each chip's own VV histogram.
for name, rule in (("fixed_vv_minus18", lambda x: x[0] < -18),
                   ("otsu_per_chip", otsu_mask)):
    pc = [counts(rule(cache[s][0]), cache[s][1]) for s in test]
    base_pc[name] = pc
    res[name] = {**scores(sum(pc)), "iou_95ci": boot_iou(pc), "per_chip_iou": {s: scores(c)["iou"] for s, c in zip(test, pc)}}
    print(name, res[name], flush=True)

# Fairer baseline: one VV or VH threshold, chosen on the same training chips the network sees.
GRID = np.arange(-30, -5, 0.25)
for k, band in enumerate(("vv", "vh")):
    tot = {t: sum(counts(cache[s][0][k] < t, cache[s][1]) for s in train) for t in GRID}
    t = max(GRID, key=lambda v: scores(tot[v])["iou"])
    pc = [counts(cache[s][0][k] < t, cache[s][1]) for s in test]
    base_pc[f"tuned_{band}"] = pc
    res[f"tuned_{band}"] = {"threshold_db": float(t), "train_iou": scores(tot[t])["iou"], **scores(sum(pc)),
                            "iou_95ci": boot_iou(pc), "per_chip_iou": {s: scores(c)["iou"] for s, c in zip(test, pc)}}
    print(f"tuned_{band}", {k2: v for k2, v in res[f"tuned_{band}"].items() if k2 != "per_chip_iou"}, flush=True)

res["unet"] = []
for seed in SEEDS:
    t0 = time.time()
    model, vbest = train_one(seed)
    pt = predict(model, test)
    pc = [counts(pt[s], cache[s][1]) for s in test]
    r = {"seed": seed, "val_iou": vbest, **scores(sum(pc)), "iou_95ci": boot_iou(pc),
         "minus_otsu": boot_diff(pc, base_pc["otsu_per_chip"]), "minus_fixed": boot_diff(pc, base_pc["fixed_vv_minus18"]),
         "minus_tuned_vv": boot_diff(pc, base_pc["tuned_vv"]), "minus_tuned_vh": boot_diff(pc, base_pc["tuned_vh"]),
         "per_chip_iou": {s: scores(c)["iou"] for s, c in zip(test, pc)}, "minutes": round((time.time() - t0) / 60, 1)}
    res["unet"].append(r)
    print("unet", r, flush=True)
    np.save(f"{OUT}/{TAG}_chip_counts_seed{seed}.npy", np.array(pc))
    if seed == SEEDS[0]:
        np.savez_compressed(f"{OUT}/{TAG}_pred_seed{seed}.npz", **pt)
res["unet_mean_iou"] = round(float(np.mean([r["iou"] for r in res["unet"]])), 4)
res["unet_iou_range"] = [min(r["iou"] for r in res["unet"]), max(r["iou"] for r in res["unet"])]
json.dump(res, open(f"{OUT}/{'results' if TAG == 'main' else TAG}.json", "w"), indent=1)
print(json.dumps(res, indent=1))
