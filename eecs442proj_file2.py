import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1" # needs to come before torch
import json, pickle, random, time
import numpy as np
import pandas as pd
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

from eecs442proj_file1 import (load_category, render, drop_strokes, truncate, break_lines,
                         random_pixel_erase, block_erase, DeepSketchNet, device)

# config
CLASSES = ["house", "bicycle", "car", "flower", "tree", "cat", "dog", "sun", "apple", "fish"]
N_CLASSES = len(CLASSES)
N_PER_CLASS = 3000
EPOCHS = 15
SEEDS = [0]
MODELS = ["deep"]
CONDITIONS = ["clean", "stroke", "pixel", "mixed"]
FRACS = [0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0]
LR = {"deep": 2e-3, "simple": 2e-3, "resnet18": 1e-3}
RESULTS_PATH = "results.json"
CACHE_PATH = "strokes_cache.pkl"


# models
class SimpleCNN(nn.Module):
    def __init__(self, n_classes=10):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o),
                                 nn.ReLU(), nn.MaxPool2d(2))
        self.features = nn.Sequential(block(1, 32), block(32, 64), block(64, 128))
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3),
                                  nn.Linear(128*8*8, 256), nn.ReLU(), nn.Linear(256, n_classes))

    def forward(self, x):
        return self.head(self.features(x))


class ResNet18Gray(nn.Module):
    """ImageNet-pretrained ResNet18; grayscale is repeated to 3 channels and ImageNet-normalized"""
    def __init__(self, n_classes=10):
        super().__init__()
        self.m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.m.fc = nn.Linear(self.m.fc.in_features, n_classes)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = (x.repeat(1, 3, 1, 1) - self.mean) / self.std
        return self.m(x)


def make_model(name):
    if name == "deep":
        return DeepSketchNet(N_CLASSES)
    if name == "simple":
        return SimpleCNN(N_CLASSES)
    if name == "resnet18":
        return ResNet18Gray(N_CLASSES)
    raise ValueError(name)


# data
def get_data():
    """returns [(strokes, labels)] for train / val / test, using a fixed split."""
    if os.path.exists(CACHE_PATH):
        with open(CACHE_PATH, "rb") as f:
            strokes, y = pickle.load(f)
    else:
        strokes, y = [], []
        for k, c in enumerate(CLASSES):
            for s in load_category(f"data/{c}.ndjson", n=N_PER_CLASS):
                strokes.append(s)
                y.append(k)
        y = np.array(y, dtype=np.int64)
        with open(CACHE_PATH, "wb") as f:
            pickle.dump((strokes, y), f)
    idx = np.random.RandomState(0).permutation(len(y))
    n_tr, n_va = int(0.8*len(y)), int(0.9*len(y))
    parts = [idx[:n_tr], idx[n_tr:n_va], idx[n_va:]]
    return [([strokes[i] for i in p], y[p]) for p in parts]


# corruptions
def corrupted_image(strokes, cond, p_corrupt=0.5):
    """training-time image: with prob p_corrupt apply one random corruption from the condition's family."""
    if cond == "clean" or random.random() > p_corrupt:
        return render(strokes)
    kinds = {"stroke": ["drop", "truncate", "break"],
             "pixel": ["pixel", "block"],
             "mixed": ["drop", "truncate", "break", "pixel", "block", "thick"]}[cond]
    k = random.choice(kinds)
    width = 2
    if k == "drop":
        strokes = drop_strokes(strokes, random.uniform(0.1, 0.5))
    elif k == "truncate":
        strokes = truncate(strokes, random.uniform(0.3, 1.0))
    elif k == "break":
        strokes = break_lines(strokes, random.uniform(0.05, 0.25))
    elif k == "thick":
        width = random.choice([1, 3, 4])
    img = render(strokes, width=width)
    if k == "pixel":
        img = random_pixel_erase(img, random.uniform(0.05, 0.3))
    elif k == "block":
        img = block_erase(img, 0.4)
    return img.astype(np.float32)


# fixed test conditions (same corrupted images for every model; truncation by fraction is added below)
TEST_SETS = {
    "clean":    lambda s: render(s),
    "drop_30":  lambda s: render(drop_strokes(s, 0.3)),
    "drop_50":  lambda s: render(drop_strokes(s, 0.5)),
    "break_15": lambda s: render(break_lines(s, 0.15)),
    "pixel_20": lambda s: random_pixel_erase(render(s), 0.2),
    "block_30": lambda s: block_erase(render(s), 0.3),
    "thick_4":  lambda s: render(s, width=4),
}
for _f in FRACS:
    TEST_SETS[f"frac_{_f}"] = (lambda f: (lambda s: render(truncate(s, f))))(_f)


def build_test_sets(strokes_te):
    sets = {}
    for name, fn in TEST_SETS.items():
        random.seed(1234)
        np.random.seed(1234)
        sets[name] = np.stack([fn(s) for s in strokes_te]).astype(np.float32)
    return sets


class CorruptDS(Dataset):
    def __init__(self, strokes, y, cond):
        self.strokes, self.y, self.cond = strokes, y, cond

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        img = corrupted_image(self.strokes[i], self.cond)
        return torch.from_numpy(img).unsqueeze(0), int(self.y[i])


# train / eval
def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def train(model, cond, strokes_tr, y_tr, mname):
    loader = DataLoader(CorruptDS(strokes_tr, y_tr, cond), batch_size=256, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=LR[mname], weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR[mname],
                steps_per_epoch=len(loader), epochs=EPOCHS)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    for epoch in range(EPOCHS):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            loss = loss_fn(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        print(f"    epoch {epoch+1}/{EPOCHS}  last-batch loss {loss.item():.3f}", flush=True)


@torch.no_grad()
def predict_array(model, X):
    model.eval()
    out = []
    for i in range(0, len(X), 512):
        xb = torch.from_numpy(X[i:i+512]).unsqueeze(1).to(device)
        out.append(model(xb).argmax(1).cpu())
    return torch.cat(out).numpy()


def evaluate(model, test_sets, y_te):
    rec = {"test": {}, "cm": {}}
    preds = {}
    for name, X in test_sets.items():
        p = predict_array(model, X)
        preds[name] = p
        rec["test"][name] = float((p == y_te).mean())
        rec["cm"][name] = confusion_matrix(y_te, p, labels=list(range(N_CLASSES))).tolist()
    rec["curve"] = [rec["test"][f"frac_{f}"] for f in FRACS]
    return rec, preds


# reporting
def print_report(y_true, y_pred, classes):
    """Like sklearn's classification_report, but without the 'support' column."""
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(classes))), zero_division=0)
    print(f"{'':>12}{'precision':>10}{'recall':>10}{'f1-score':>10}")
    for i, c in enumerate(classes):
        print(f"{c:>12}{p[i]:>10.2f}{r[i]:>10.2f}{f[i]:>10.2f}")
    print(f"{'macro avg':>12}{p.mean():>10.2f}{r.mean():>10.2f}{f.mean():>10.2f}")
    print(f"{'accuracy':>12}{(np.asarray(y_true) == np.asarray(y_pred)).mean():>30.2f}")


def summarize(results):
    groups = {}
    for key, r in results.items():
        m, c, _ = key.split("|")
        groups.setdefault((m, c), []).append(r["test"])
    mean = pd.DataFrame({k: pd.DataFrame(v).mean() for k, v in groups.items()}).T
    std = pd.DataFrame({k: pd.DataFrame(v).std() for k, v in groups.items()}).T
    mean.to_csv("results_mean.csv")
    std.to_csv("results_std.csv")
    cols = [c for c in mean.columns if not c.startswith("frac_")]
    print("\nTest accuracy (rows: model, training condition; columns: test set)")
    print(mean[cols].round(3).to_string())


def plot_curves(results):
    groups = {}
    for key, r in results.items():
        m, c, _ = key.split("|")
        groups.setdefault((m, c), []).append(r["curve"])
    plt.figure(figsize=(7, 5))
    for (m, c), v in groups.items():
        plt.plot(FRACS, np.mean(v, axis=0), marker="o", label=f"{m} / trained on {c}")
    plt.xlabel("fraction of drawing completed (by points)")
    plt.ylabel("test accuracy")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("completion_curve.png", dpi=150)
    plt.close()


def plot_cm(results, key, test_name, fname):
    cm = np.array(results[key]["cm"][test_name])
    ConfusionMatrixDisplay(cm, display_labels=CLASSES).plot(xticks_rotation=45)
    plt.title(f"{key} on {test_name}")
    plt.tight_layout()
    plt.savefig(fname, dpi=150)
    plt.close()


# main
if __name__ == "__main__":
    print("device:", device)
    (s_tr, y_tr), (s_va, y_va), (s_te, y_te) = get_data()
    print(f"train {len(y_tr)} / val {len(y_va)} / test {len(y_te)}")
    test_sets = build_test_sets(s_te)

    results = json.load(open(RESULTS_PATH)) if os.path.exists(RESULTS_PATH) else {}

    for seed in SEEDS:
        for mname in MODELS:
            for cond in CONDITIONS:
                key = f"{mname}|{cond}|{seed}"
                if key in results:
                    continue
                print(f"\n=== {key} ===", flush=True)
                t0 = time.time()
                set_seed(seed)
                model = make_model(mname).to(device)
                train(model, cond, s_tr, y_tr, mname)
                rec, preds = evaluate(model, test_sets, y_te)
                results[key] = rec
                with open(RESULTS_PATH, "w") as f:
                    json.dump(results, f)
                t = rec["test"]
                print(f"[{key}] {time.time()-t0:.0f}s | clean {t['clean']:.3f} | "
                      f"drop_50 {t['drop_50']:.3f} | frac_0.5 {t['frac_0.5']:.3f} | "
                      f"pixel_20 {t['pixel_20']:.3f} | thick_4 {t['thick_4']:.3f}")
                print("Per-class report on half-completed drawings (frac_0.5):")
                print_report(y_te, preds["frac_0.5"], CLASSES)

    summarize(results)
    plot_curves(results)
    for key in ["deep|clean|0", "deep|mixed|0"]:
        if key in results:
            plot_cm(results, key, "frac_0.5", f"cm_{key.replace('|', '_')}_frac0.5.png")
    print("\nSaved: results.json, results_mean.csv, results_std.csv, completion_curve.png, cm_*.png")