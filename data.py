"""Dataset access, image rendering and metrics. No PyTorch in here."""
import os

import numpy as np
from PIL import Image

DATASET_DIR = os.environ.get("DATASET_PATH", "dataset_split")
SPLITS = ["test", "val", "train"]
SPLIT_LABELS = {"test": "Test (Bangalore)", "val": "Validation (Jaipur)", "train": "Training"}

RED = (224, 50, 43)      # built-up / missed
GREEN = (38, 166, 91)    # correct built-up
BLUE = (45, 108, 223)    # false alarm


def path(split, folder, tile, ext):
    return os.path.join(DATASET_DIR, split, folder, tile + ext)


def list_tiles():
    out = {}
    for s in SPLITS:
        d = os.path.join(DATASET_DIR, s, "sar")
        if os.path.isdir(d):
            names = sorted(f[:-4] for f in os.listdir(d) if f.endswith(".npy"))
            if names:
                out[s] = names
    return out


def load_sar(split, tile):
    """Same scaling as the training scripts: VV, VH, VV/VH scaled together to 0-1."""
    arr = np.load(path(split, "sar", tile, ".npy"))
    vv, vh = arr[:, :, 0], arr[:, :, 1]
    arr3 = np.stack([vv, vh, vv / (vh + 1e-5)], axis=-1)
    lo, hi = np.percentile(arr3, 2), np.percentile(arr3, 98)
    return np.clip((arr3 - lo) / (hi - lo + 1e-8), 0.0, 1.0).astype(np.float32)


def load_optical(split, tile):
    with Image.open(path(split, "optical", tile, ".png")) as im:
        return np.asarray(im.convert("RGB"))


def load_probmap(split, tile):
    arr = np.load(path(split, "sar_probmaps", tile, ".npy"))
    return (np.moveaxis(arr, 0, -1) if arr.shape[0] == 2 else arr).astype(np.float32)


def load_mask(split, tile):
    p = path(split, "masks", tile, ".png")
    if not os.path.exists(p):
        return None
    with Image.open(p) as im:
        return np.asarray(im.convert("L")) > 0


def load_inputs(mode, split, tile):
    """Only the inputs the chosen use case is allowed to see."""
    item = {"sar": load_sar(split, tile)}
    if mode in ("2", "3"):
        item["prob"] = load_probmap(split, tile)
    if mode == "2":
        item["optical"] = load_optical(split, tile)
    return item


def to_rgb(x):
    return (np.clip(x, 0, 1) * 255).round().astype(np.uint8)


def overlay(base, mask, color=RED, alpha=0.5):
    out = base.astype(np.float32).copy()
    out[mask] = out[mask] * (1 - alpha) + np.array(color, np.float32) * alpha
    return out.round().astype(np.uint8)


def mask_image(mask):
    out = np.full(mask.shape + (3,), 255, np.uint8)
    out[mask] = RED
    return out


def error_map(pred, truth):
    out = np.zeros(pred.shape + (3,), np.uint8)
    out[pred & truth] = GREEN
    out[~pred & truth] = RED
    out[pred & ~truth] = BLUE
    return out


def counts(pred, truth):
    return np.array([(pred & truth).sum(), (pred & ~truth).sum(),
                     (~pred & truth).sum(), (~pred & ~truth).sum()], dtype=np.int64)


def scores(c):
    tp, fp, fn, tn = (int(v) for v in c)
    div = lambda a, b: a / b if b else None
    iou, bg = div(tp, tp + fp + fn), div(tn, tn + fp + fn)
    return {"iou": iou, "f1": div(2 * tp, 2 * tp + fp + fn),
            "miou": None if iou is None or bg is None else (iou + bg) / 2,
            "precision": div(tp, tp + fp), "recall": div(tp, tp + fn)}
## code for loading tiles, drawing masks and error maps, and calculating metrics 
