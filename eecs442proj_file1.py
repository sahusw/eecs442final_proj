import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1" # needs to come before torch is imported
import json, random
import numpy as np
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image, ImageDraw
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


# data loading
def load_category(path, n=6000):
    """read up to n recognized drawings from a Quick, Draw! simplified .ndjson file"""
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError: # last line of a partially downloaded file
                break
            if d["recognized"]:
                out.append(d["drawing"])
            if len(out) >= n:
                break
    return out


def render(strokes, size=64, width=2):
    img = Image.new("L", (256, 256), 0)
    draw = ImageDraw.Draw(img)
    for xs, ys in strokes:
        pts = list(zip(xs, ys))
        if len(pts) == 1:
            x, y = pts[0]
            draw.ellipse([x-width, y-width, x+width, y+width], fill=255)
        else:
            draw.line(pts, fill=255, width=width)
    return np.array(img.resize((size, size), Image.BILINEAR), dtype=np.float32) / 255.0


# corruptions
def drop_strokes(strokes, p=0.3):
    kept = [s for s in strokes if random.random() > p]
    return kept if kept else [random.choice(strokes)]


def truncate(strokes, frac=0.5):
    """simulate an unfinished drawing: keep first frac of total points, in drawing order"""
    total = sum(len(s[0]) for s in strokes)
    budget, out = int(total * frac), []
    for xs, ys in strokes:
        if budget <= 0:
            break
        k = min(len(xs), budget)
        out.append([xs[:k], ys[:k]])
        budget -= k
    return out or [[strokes[0][0][:2], strokes[0][1][:2]]]


def break_lines(strokes, gap=0.15):
    """rand cut gaps into strokes by splitting them"""
    out = []
    for xs, ys in strokes:
        cut = [i for i in range(1, len(xs)-1) if random.random() < gap]
        prev = 0
        for c in cut + [len(xs)]:
            if c - prev >= 2:
                out.append([xs[prev:c], ys[prev:c]])
            prev = c
    return out or strokes


def random_pixel_erase(img, p=0.2):
    mask = np.random.rand(*img.shape) > p
    return img * mask


def block_erase(img, max_frac=0.3):
    h, w = img.shape
    bh, bw = int(h*random.uniform(0.1, max_frac)), int(w*random.uniform(0.1, max_frac))
    y, x = random.randint(0, h-bh), random.randint(0, w-bw)
    img = img.copy()
    img[y:y+bh, x:x+bw] = 0
    return img


def batch_pixel_erase(x, p=0.2):
    """batch-level pixel erasing, runs on-device (for use inside the training loop)"""
    return x * (torch.rand_like(x) > p)


# model
class SE(nn.Module):
    """squeeze-and-excitation: learns which channels matter for this image"""
    def __init__(self, c, r=8):
        super().__init__()
        self.fc = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                nn.Linear(c, c // r), nn.ReLU(),
                                nn.Linear(c // r, c), nn.Sigmoid())

    def forward(self, x):
        return x * self.fc(x)[:, :, None, None]


class ResBlock(nn.Module):
    def __init__(self, i, o, stride=1, use_se=True):
        super().__init__()
        self.conv1 = nn.Conv2d(i, o, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(o)
        self.conv2 = nn.Conv2d(o, o, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(o)
        self.se = SE(o) if use_se else nn.Identity()
        self.skip = nn.Identity() if (i == o and stride == 1) else nn.Sequential(
            nn.Conv2d(i, o, 1, stride, bias=False), nn.BatchNorm2d(o))
        self.act = nn.ReLU()

    def forward(self, x):
        out = self.act(self.bn1(self.conv1(x)))
        out = self.se(self.bn2(self.conv2(out)))
        return self.act(out + self.skip(x))


class DeepSketchNet(nn.Module):
    def __init__(self, n_classes=10, widths=(32, 64, 128, 256), use_se=True):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(1, widths[0], 3, 2, 1, bias=False),  # stride 2 -> 32x32
                                  nn.BatchNorm2d(widths[0]), nn.ReLU())
        layers, in_c = [], widths[0]
        for k, w in enumerate(widths):
            stride = 1 if k == 0 else 2
            layers += [ResBlock(in_c, w, stride, use_se), ResBlock(w, w, 1, use_se)]
            in_c = w
        self.body = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Dropout(0.3), nn.Linear(widths[-1], n_classes))

    def forward(self, x):
        return self.head(self.body(self.stem(x)))


# dataset / eval
class SketchDS(Dataset):
    def __init__(self, X, y): # X: (N,64,64) float32, y: (N,) int64
        self.X = torch.from_numpy(X).unsqueeze(1)
        self.y = torch.from_numpy(y)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.X[i], self.y[i]


@torch.no_grad()
def predict(model, loader):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        ps.append(model(x.to(device)).argmax(1).cpu())
        ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


# main
if __name__ == "__main__":
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    print("device:", device)

    classes = ["house", "bicycle", "car", "flower", "tree", "cat", "dog", "sun", "apple", "fish"]

    # keep the raw strokes too so stroke-level corruptions can be applied to the test split later
    strokes_all, y = [], []
    for k, c in enumerate(classes):
        for s in load_category(f"data/{c}.ndjson", n=3000):
            strokes_all.append(s)
            y.append(k)
    y = np.array(y, dtype=np.int64)
    X = np.stack([render(s) for s in strokes_all]).astype(np.float32)

    idx = np.random.permutation(len(y))
    X, y = X[idx], y[idx]
    strokes_all = [strokes_all[i] for i in idx]

    n_tr, n_va = int(0.8*len(y)), int(0.9*len(y))
    train_loader = DataLoader(SketchDS(X[:n_tr], y[:n_tr]), batch_size=256, shuffle=True)
    val_loader   = DataLoader(SketchDS(X[n_tr:n_va], y[n_tr:n_va]), batch_size=256)
    test_loader  = DataLoader(SketchDS(X[n_va:], y[n_va:]), batch_size=256)
    print(f"train {n_tr} / val {n_va - n_tr} / test {len(y) - n_va}")

    EPOCHS = 15
    model = DeepSketchNet(n_classes=len(classes)).to(device)
    print("parameters:", sum(p.numel() for p in model.parameters()))
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3,
                steps_per_epoch=len(train_loader), epochs=EPOCHS)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

    for epoch in range(EPOCHS):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            loss = loss_fn(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        yt, yp = predict(model, val_loader)
        print(f"epoch {epoch+1}/{EPOCHS}: last-batch loss {loss.item():.3f}, val acc {(yt == yp).mean():.3f}")

    y_true, y_pred = predict(model, test_loader)
    print(classification_report(y_true, y_pred, target_names=classes))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, display_labels=classes, xticks_rotation=45)
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    plt.show()