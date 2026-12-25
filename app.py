"""Dashboard for SAR / optical / synthetic-optical built-up segmentation. Inference only."""
import base64
import csv
import io
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import Image

import data
from engine import Engine

RESULTS_DIR = os.environ.get("RESULTS_DIR", "results")
BATCH = int(os.environ.get("BATCH_SIZE", "4"))
MODES = {"1": {"key": "sar_only", "name": "SAR only"},
         "2": {"key": "sar_optical", "name": "SAR + optical"},
         "3": {"key": "sar_synthetic", "name": "SAR + synthetic optical"}}
PAPER = {"1": {"iou": 0.6133, "f1": 0.7603, "miou": 0.7611},
         "2": {"iou": 0.6995, "f1": 0.8232, "miou": 0.8151},
         "3": {"iou": 0.6214, "f1": 0.7665, "miou": 0.7638}}

app = Flask(__name__)
engine = None
tiles = {}
status = {"running": False, "mode": None, "done": 0, "total": 0, "error": None}
start_lock = threading.Lock()


def saved_path(mode, split, tile, kind):
    return os.path.join(RESULTS_DIR, MODES[mode]["key"], split, kind, tile + ".png")


def write_png(p, arr):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = f"{p}.{threading.get_ident()}.tmp"
    Image.fromarray(arr).save(tmp, format="PNG")
    os.replace(tmp, p)


def read_png(p, mode="RGB"):
    with Image.open(p) as im:
        return np.asarray(im.convert(mode))


def load_saved(mode, split, tile):
    """A saved result counts only if it is newer than the weights that made it."""
    p = saved_path(mode, split, tile, "mask")
    s = saved_path(mode, split, tile, "synthetic_optical")
    if not os.path.exists(p) or os.path.getmtime(p) < engine.weights_time(mode):
        return None
    if mode == "3" and not os.path.exists(s):
        return None
    return read_png(p, "L") > 0, read_png(s) if mode == "3" else None


def view_base(mode, split, tile, synth):
    if mode == "1":
        return data.to_rgb(data.load_sar(split, tile))
    return data.load_optical(split, tile) if mode == "2" else synth


def save_result(mode, split, tile, mask, synth):
    if synth is not None:
        write_png(saved_path(mode, split, tile, "synthetic_optical"), synth)
    write_png(saved_path(mode, split, tile, "overlay"),
              data.overlay(view_base(mode, split, tile, synth), mask))
    write_png(saved_path(mode, split, tile, "mask"), mask.astype(np.uint8) * 255)


def summary_path(mode):
    return os.path.join(RESULTS_DIR, MODES[mode]["key"], "test_scores.json")


def load_summary(mode):
    p = summary_path(mode)
    if engine.missing(mode) or not os.path.exists(p) or os.path.getmtime(p) < engine.weights_time(mode):
        return None
    with open(p) as f:
        s = json.load(f)
    return s if s["tiles"] == len(tiles.get("test", [])) else None


def evaluate(mode):
    names, total = tiles["test"], np.zeros(4, np.int64)
    status.update(mode=mode, done=0, total=len(names))
    with ThreadPoolExecutor(4) as pool:
        for i in range(0, len(names), BATCH):
            chunk = names[i:i + BATCH]
            got = dict(zip(chunk, pool.map(lambda t: load_saved(mode, "test", t), chunk)))
            todo = [t for t in chunk if got[t] is None]
            if todo:
                items = list(pool.map(lambda t: data.load_inputs(mode, "test", t), todo))
                masks, synth = engine.predict(mode, items)
                for k, t in enumerate(todo):
                    got[t] = (masks[k], None if synth is None else synth[k])
                list(pool.map(lambda t: save_result(mode, "test", t, *got[t]), todo))
            for t in chunk:
                truth = data.load_mask("test", t)
                if truth is None:
                    raise FileNotFoundError(f"No ground-truth mask for {t}, so the scores can't be calculated.")
                total += data.counts(got[t][0], truth)
            status["done"] += len(chunk)
    result = {"use_case": MODES[mode]["name"], "tiles": len(names), **data.scores(total)}
    with open(summary_path(mode), "w") as f:
        json.dump(result, f, indent=2)


def write_csv():
    rows = [s for s in (load_summary(m) for m in MODES) if s]
    if not rows:
        return
    try:
        with open(os.path.join(RESULTS_DIR, "test_scores.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    except OSError as e:   # e.g. the file is open in Excel: keep scoring, write it next time
        print(f"Could not update test_scores.csv ({e}). Close it if it is open; "
              "it is written again when the app restarts.", flush=True)


def evaluate_pending():
    try:
        for m in MODES:
            if not engine.missing(m) and load_summary(m) is None:
                evaluate(m)
                write_csv()
    except Exception as e:
        status["error"] = f"{type(e).__name__}: {e}"
        print("Test-set scoring stopped:", status["error"], flush=True)
    finally:
        status.update(running=False, mode=None)


def start_evaluation():
    with start_lock:
        pending = [m for m in MODES if not engine.missing(m) and load_summary(m) is None]
        if status["running"] or not tiles.get("test") or not pending:
            return False
        status.update(running=True, error=None, mode=pending[0], done=0, total=len(tiles["test"]))
        threading.Thread(target=evaluate_pending, daemon=True).start()
        return True


def data_uri(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/info")
def info():
    return jsonify(device=engine.device_name, tiles=tiles, split_labels=data.SPLIT_LABELS,
                   missing={m: engine.missing(m) for m in MODES})


@app.get("/api/scores")
def get_scores():
    return jsonify(status=status, rows=[{"mode": m, "name": MODES[m]["name"], "paper": PAPER[m],
                                         "measured": load_summary(m)} for m in MODES])


@app.post("/api/scores")
def run_scores():
    return jsonify(started=start_evaluation())


@app.get("/api/segment")
def segment():
    mode, split, tile = (request.args.get(k, "") for k in ("mode", "split", "tile"))
    if mode not in MODES or tile not in tiles.get(split, []):
        return jsonify(error="Choose a use case and a tile from the list."), 400
    if engine.missing(mode):
        return jsonify(error="Missing from the weights folder: " + ", ".join(engine.missing(mode))), 409
    try:
        t0 = time.time()
        got = load_saved(mode, split, tile)
        saved = got is not None
        if not saved:
            masks, synth = engine.predict(mode, [data.load_inputs(mode, split, tile)])
            got = (masks[0], None if synth is None else synth[0])
            save_result(mode, split, tile, *got)
        mask, synth = got
        truth = data.load_mask(split, tile)
        base = view_base(mode, split, tile, synth)
        images = {"overlay": data.overlay(base, mask), "mask": data.mask_image(mask),
                  "sar": data.to_rgb(data.load_sar(split, tile))}
        if os.path.exists(data.path(split, "optical", tile, ".png")):
            images["optical"] = data.load_optical(split, tile)
        if synth is not None:
            images["synthetic"] = synth
        if truth is not None:
            images["truth"], images["errors"] = data.mask_image(truth), data.error_map(mask, truth)
        return jsonify(images={k: data_uri(v) for k, v in images.items()}, saved=saved,
                       seconds=round(time.time() - t0, 2), built_up=float(mask.mean()),
                       scores=None if truth is None else data.scores(data.counts(mask, truth)))
    except Exception as e:
        app.logger.exception("Segmentation failed")
        return jsonify(error=f"{type(e).__name__}: {e}"), 500


def setup():
    global engine, tiles
    os.makedirs(RESULTS_DIR, exist_ok=True)
    engine, tiles = Engine(), data.list_tiles()
    print("Device:", engine.device_name, "| Tiles:", {k: len(v) for k, v in tiles.items()} or "none found", flush=True)
    write_csv()
    if os.environ.get("AUTO_SCORE", "1") == "1":
        start_evaluation()


if __name__ == "__main__":
    setup()
    print("\nOpen http://localhost:7860\n", flush=True)
    app.run(host="0.0.0.0", port=7860, threaded=True)
