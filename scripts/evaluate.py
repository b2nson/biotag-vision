#!/usr/bin/env python3
"""
Evaluate the BioTag models the way a machine learning report expects.

Runs the current models (models/biotag_det.pt, biotag_cls.pt, biotag_item.pt) on
every real photo, keeping apart the photos each model trained on from the ones
it never saw, and writes a report:

  1. Train / validation / test gap: the same scores on synthetic images, real
     training photos, real validation photos and held-out real test photos.
     A small drop from training to test is normal; a big drop means the model
     learned something that doesn't carry over to real photos.
  2. Detector (finding the sticker): 2x2 confusion matrix (TP/FP/FN/TN),
     precision, recall, F1, mAP50 and mAP50-95, and a confusion matrix for the
     sticker's condition (clean / occluded / stained / damaged).
  3. Sticker classifier (which bin the sticker means): confusion matrix and
     per-bin precision, recall and F1, plus how often the QR code can be read.
  4. Full pipeline (photo in, bin out, the same steps as app/run_bin.py):
     confusion matrix, per-bin precision / recall / F1, and accuracy by decision
     source (QR code, AI, item classifier, unsure), by sticker condition and by item.
  5. Item classifier (items with no BioTag): confusion matrix, split into photos
     it trained on and photos it didn't (when data/items/val/ shows which).
  6. Response time of each step (detect, QR read, classify, item classifier,
     total): mean, median, 95th percentile and worst, in milliseconds.
  7. Training curves from runs/*/results.csv: loss and accuracy per epoch for
     training and validation, the best epoch, and whether training had leveled off.

Every percentage comes with its sample size and a 95% confidence interval, because
with a few dozen photos a single mistake moves accuracy by several points.

Output: reports/eval_<date>_<time>/report.html (open in a browser, prints well),
metrics.json, per_photo.csv, and one line added to reports/history.csv so runs
can be compared over time.

On the Jetson (Orin Nano) it scores the TensorRT engines the bin really runs
(models/*.engine, used automatically when they exist; --pt for the .pt files),
reads the phone app's photos from ~/biotag-data/real (or $BIOTAG_REAL_DIR), and
records the Jetson model, power mode and JetPack version, so the response times
are the bin's own. The phone app shows the reports to the admin at /reports.

Examples:
  python scripts/evaluate.py                  # all real photos, auto device
  python scripts/evaluate.py --pt             # the .pt models even where engines exist
  python scripts/evaluate.py --device 0       # on the GPU
  python scripts/evaluate.py --synthetic 300  # also score 300 synthetic images (needs data/det, data/cls)
  python scripts/evaluate.py --no-item        # skip the item classifier
"""
import argparse
import base64
import csv
import datetime as dt
import hashlib
import html
import io
import json
import math
import random
import os
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "scripts"))
from prepare_real import split_of  # noqa: E402  which no-tag photos the detector trains on

BINS = ["compost", "landfill", "recycle"]
CONDITIONS = ["biotag_clean", "biotag_occluded", "biotag_stained", "biotag_damaged"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
NONE = "none"  # the pipeline made no decision (nothing seen)

# What each group of photos is, and which models trained on it.
GROUPS = {
    "real_train": "Real photos the detector and sticker classifier trained on",
    "real_val": "Real photos used to pick the best epoch (not trained on directly)",
    "real_test": "Held-out real test photos: never trained on",
    "needs_box": "Held-out real photos with a sticker but no box drawn yet",
    "no_tag": "Real photos of items with no BioTag",
}
HELD_OUT = ("real_test", "needs_box")


# ================================================================ metrics
def wilson(k, n, z=1.96):
    """95% confidence interval for k successes out of n (Wilson score)."""
    if not n:
        return None, None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def rate(k, n):
    lo, hi = wilson(k, n)
    return {"value": k / n if n else None, "k": k, "n": n, "ci95": [lo, hi]}


def per_class(cm, labels):
    """Precision / recall / F1 per class from cm[(truth, pred)], plus macro averages and accuracy.
    Predictions outside `labels` (e.g. 'none') count as misses for recall."""
    out, f1s, ps, rs = {}, [], [], []
    for c in labels:
        tp = cm.get((c, c), 0)
        pred_c = sum(v for (t, p), v in cm.items() if p == c)
        true_c = sum(v for (t, p), v in cm.items() if t == c)
        p = tp / pred_c if pred_c else None
        r = tp / true_c if true_c else None
        f1 = 2 * p * r / (p + r) if p and r else (0.0 if (p is not None and r is not None) else None)
        out[c] = {"precision": p, "recall": r, "f1": f1, "support": true_c, "predicted": pred_c}
        if true_c:
            rs.append(r)
            f1s.append(f1 if f1 is not None else 0.0)
            ps.append(p if p is not None else 0.0)
    total = sum(v for (t, _), v in cm.items() if t in labels)
    right = sum(cm.get((c, c), 0) for c in labels)
    return {"classes": out, "accuracy": rate(right, total),
            "macro_precision": sum(ps) / len(ps) if ps else None,
            "macro_recall": sum(rs) / len(rs) if rs else None,
            "macro_f1": sum(f1s) / len(f1s) if f1s else None}


def binary(tp, fp, fn, tn=None):
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f1 = 2 * p * r / (p + r) if p and r else (0.0 if p is not None and r is not None else None)
    d = {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": f1,
         "precision_ci95": list(wilson(tp, tp + fp)), "recall_ci95": list(wilson(tp, tp + fn))}
    if tn is not None:
        d["tn"] = tn
        n = tp + fp + fn + tn
        d["accuracy"] = (tp + tn) / n if n else None
        d["specificity"] = tn / (tn + fp) if tn + fp else None
    return d


def timing(ms):
    if not ms:
        return None
    s = sorted(ms)
    return {"n": len(s), "mean": statistics.fmean(s), "median": statistics.median(s),
            "p95": s[min(len(s) - 1, int(math.ceil(0.95 * len(s))) - 1)], "max": s[-1]}


def iou(a, b):
    """IoU of two normalized (x, y, w, h) boxes."""
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw, ih = max(0.0, min(ax2, bx2) - max(ax1, bx1)), max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def match(gts, preds, thr=0.5):
    """Greedy one-to-one matching by IoU. gts/preds: [(cls, (x, y, w, h))] (preds sorted by confidence).
    Returns [(gt index, pred index)], unmatched gt indexes, unmatched pred indexes."""
    pairs, used = [], set()
    for pi, (_, pb) in enumerate(preds):
        best, bi = thr, None
        for gi, (_, gb) in enumerate(gts):
            if gi not in used and iou(gb, pb) >= best:
                best, bi = iou(gb, pb), gi
        if bi is not None:
            used.add(bi)
            pairs.append((bi, pi))
    matched_p = {p for _, p in pairs}
    return pairs, [g for g in range(len(gts)) if g not in used], [p for p in range(len(preds)) if p not in matched_p]


# ================================================================ data
def images(d: Path):
    return sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXTS) if d.exists() else []


def read_boxes(lbl: Path):
    out = []
    if lbl.exists():
        for line in lbl.read_text().splitlines():
            p = line.split()
            if len(p) == 5:
                out.append((int(float(p[0])), tuple(float(v) for v in p[1:])))
    return out


def load_photos(real: Path, items_val: set):
    """One dict per real photo that has a known bin."""
    rows = {}
    if (real / "photos.csv").exists():
        with (real / "photos.csv").open(newline="", encoding="utf-8") as f:
            rows = {r["file"]: r for r in csv.DictReader(f)}

    def bin_of(p: Path, default=None):
        b = rows.get(p.name, {}).get("bin")
        if b in BINS:
            return b
        return next((x for x in BINS if p.name.lower().startswith(x + "_")), default)

    def info(p, group, bin_, boxes, has_sticker, item_trained=""):
        r = rows.get(p.name, {})
        return {"file": p.name, "path": p, "group": group, "bin": bin_, "boxes": boxes,
                "has_sticker": has_sticker, "condition": r.get("condition", ""),
                "item": r.get("item", "") or "", "label_source": r.get("source", ""), "item_trained": item_trained,
                # no-tag photos in prepare_real.py's train/val split are detector negatives in training
                "det_trained": group in ("real_train", "real_val") or (group == "no_tag" and split_of(p.name) != "test")}

    photos, skipped = [], Counter()
    for split, group in (("train", "real_train"), ("val", "real_val"), ("test", "real_test")):
        for p in images(real / "images" / split):
            boxes = read_boxes(real / "labels" / split / (p.stem + ".txt"))
            b = bin_of(p)
            if p.name.startswith("unlabeled_") or b is None:
                skipped["unlabeled"] += 1
                continue
            if not boxes:
                skipped["no sticker box"] += 1
                continue
            photos.append(info(p, group, b, boxes, True))
    for p in images(real / "needs_box"):
        b = bin_of(p)
        if b is None:
            skipped["unlabeled"] += 1
            continue
        photos.append(info(p, "needs_box", b, None, True))
    for b in BINS:
        for p in images(real / "no_tag" / b):
            key = f"{b}_{p.stem}"  # how train_items.py names its links: <parent folder>_<stem>
            trained = ("unknown" if not items_val else "held_out" if key in items_val else "trained")
            photos.append(info(p, "no_tag", b, [], False, trained))
    return photos, skipped


def items_val_set(items_dir: Path):
    """Names of the photos train_items.py put in its validation split, if data/items/val/ is still there."""
    d = items_dir / "val"
    if not d.exists():
        return set()
    return {p.stem.split("_r")[0] if "_r" in p.stem[-4:] else p.stem for p in d.rglob("*") if p.suffix.lower() in IMG_EXTS}


def default_model(stem, pt_only=False):
    """The TensorRT engine when there is one (the Jetson builds them), else the .pt file. Same rule as the apps."""
    engine = ROOT / "models" / f"{stem}.engine"
    return str(engine if engine.exists() and not pt_only else ROOT / "models" / f"{stem}.pt")


def default_real():
    """Where the photos are: $BIOTAG_REAL_DIR, the phone app's folder on the Jetson, or data/real."""
    env = os.environ.get("BIOTAG_REAL_DIR")
    phone = Path.home() / "biotag-data" / "real"  # the biotag-capture service on the Jetson saves here
    return env or str(phone if phone.exists() else ROOT / "data" / "real")


def _read(path):
    try:
        return Path(path).read_text(errors="replace").strip("\x00 \n")
    except OSError:
        return ""


def hardware_info():
    """Jetson model, power mode and L4T release; empty on a PC."""
    info = {}
    model = _read("/proc/device-tree/model")
    if "jetson" in model.lower() or "orin" in model.lower():
        info["jetson"] = model
        rel = _read("/etc/nv_tegra_release").split("\n")[0]
        if rel:  # "# R36 (release), REVISION: 4.3, ..." -> "L4T R36.4.3"
            parts = rel.replace("#", "").split(",")
            major = parts[0].split()[0] if parts and parts[0].split() else ""
            rev = next((x.split(":")[1].strip() for x in parts if "REVISION" in x), "")
            info["l4t"] = f"L4T {major}.{rev}".rstrip(".")
        try:
            q = subprocess.run(["nvpmodel", "-q"], capture_output=True, text=True, timeout=5).stdout
            mode = next((ln.split(":", 1)[1].strip() for ln in q.splitlines() if "Power Mode" in ln), "")
            if mode:
                info["power_mode"] = mode
        except (OSError, subprocess.SubprocessError):
            pass
    return info


def bin_running():
    """True when the bin (user service biotag-bin) is running: it shares the GPU and slows the timings."""
    try:
        return subprocess.run(["systemctl", "--user", "is-active", "--quiet", "biotag-bin"], timeout=5).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def model_id(p: Path):
    if not p.exists():
        return None
    h = hashlib.sha1()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return {"file": str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p), "sha1": h.hexdigest()[:10],
            "format": "TensorRT engine" if p.suffix == ".engine" else "PyTorch" if p.suffix == ".pt" else p.suffix,
            "modified": dt.datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="minutes")}


# ================================================================ the models
class Models:
    def __init__(self, args):
        from ultralytics import YOLO
        from run_bin import bin_from_payload, decode_tag

        self.decode_tag, self.bin_from_payload = decode_tag, bin_from_payload
        self.args, self.device = args, args.device
        self.det = YOLO(args.det, task="detect")
        self.cls = YOLO(args.cls, task="classify") if Path(args.cls).exists() else None
        self.item = None
        if not args.no_item and Path(args.item).exists():
            self.item = YOLO(args.item, task="classify")
        self.qr = cv2.QRCodeDetector()
        bins_txt = Path(args.bins)
        self.bins = bins_txt.read_text().split() if bins_txt.exists() else BINS
        self.warm_up()

    def warm_up(self):
        """The first call to a model is slow (loading, memory); don't count it in the timings."""
        import numpy as np
        dummy = np.zeros((480, 640, 3), np.uint8)
        for m, sz in ((self.det, self.args.det_imgsz), (self.cls, self.args.cls_imgsz), (self.item, self.args.cls_imgsz)):
            if m is not None:
                for _ in range(2):
                    m.predict(dummy, imgsz=sz, device=self.device, verbose=False)

    def classify(self, model, img):
        p = model.predict(img, imgsz=self.args.cls_imgsz, device=self.device, verbose=False)[0].probs
        return {model.names[i]: float(v) for i, v in enumerate(p.data.tolist())}

    def detect(self, img):
        """Sticker boxes like run_bin.py: [(cls, (x, y, w, h) normalized, conf)], best first."""
        r = self.det.predict(img, imgsz=self.args.det_imgsz, conf=self.args.det_conf, device=self.device, verbose=False)[0]
        out = []
        for b, c, k in zip(r.boxes.xywhn.cpu().tolist(), r.boxes.conf.cpu().tolist(), r.boxes.cls.cpu().tolist()):
            if self.args.max_box > 0 and b[2] * b[3] > self.args.max_box:  # a box over most of the frame isn't a sticker
                continue
            out.append((int(k), tuple(b), float(c)))
        return sorted(out, key=lambda d: -d[2])


def crop(img, box, pad_frac):
    h, w = img.shape[:2]
    x, y, bw, bh = box
    x1, y1, x2, y2 = (x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h
    pad = pad_frac * max(x2 - x1, y2 - y1)
    return img[max(0, int(y1 - pad)):min(h, int(y2 + pad)), max(0, int(x1 - pad)):min(w, int(x2 + pad))]


def run_photo(M: Models, ph: dict):
    """Everything about one photo: detector boxes, sticker reading on the true boxes, and the full
    run_bin.py decision, with the time each step took."""
    a = M.args
    img = cv2.imread(str(ph["path"]))
    if img is None:
        return None
    rec = {"file": ph["file"], "group": ph["group"], "true_bin": ph["bin"], "has_sticker": ph["has_sticker"],
           "condition": ph["condition"], "item": ph["item"], "label_source": ph["label_source"],
           "item_trained": ph["item_trained"], "det_trained": ph["det_trained"], "t": {}}
    T = rec["t"]

    t0 = time.perf_counter()
    dets = M.detect(img)
    T["detect"] = (time.perf_counter() - t0) * 1000
    rec["dets"] = dets
    rec["found"] = bool(dets)
    rec["det_conf"] = dets[0][2] if dets else 0.0

    # ---- full pipeline, same order as run_bin.py: QR code -> sticker classifier -> item classifier
    decision, src, conf = NONE, "NO_TAG", 0.0
    if dets:
        c = crop(img, dets[0][1], 0.15)  # run_bin.py keeps the QR quiet zone with 15% padding
        t = time.perf_counter()
        payload = M.decode_tag(c, M.qr)
        tag_bin = M.bin_from_payload(payload, M.bins) if payload else None
        T["qr"] = (time.perf_counter() - t) * 1000
        if tag_bin:
            decision, src, conf = tag_bin, "TAG", 1.0
        elif M.cls is not None:
            t = time.perf_counter()
            probs = M.classify(M.cls, c)
            T["classify"] = (time.perf_counter() - t) * 1000
            name, conf = max(probs.items(), key=lambda kv: kv[1])
            decision, src = (name, "AI") if conf >= a.cls_conf else ("landfill", "UNSURE")
    elif M.item is not None:
        t = time.perf_counter()
        probs = M.classify(M.item, img)
        T["item"] = (time.perf_counter() - t) * 1000
        empty = probs.pop("empty", 0.0)
        rec["item_probs"] = probs
        if probs and empty < a.item_empty:
            b, p = max(probs.items(), key=lambda kv: kv[1])
            conf = p / max(1e-6, 1.0 - empty)
            if conf >= a.item_conf:
                decision, src = b, "ITEM"
            elif empty < 0.2:
                decision, src = "landfill", "UNSURE"
    T["total"] = sum(T.values())
    rec.update(pred_bin=decision, pred_src=src, pred_conf=conf)

    # ---- the sticker classifier and QR reader on the TRUE sticker boxes (so a detector miss doesn't count
    # against them). 8% padding, the same crop prepare_real.py trains the classifier on.
    rec["gt_reads"] = []
    for k, box in ph["boxes"] or []:
        c = crop(img, box, 0.08)
        if c.size == 0:
            continue
        payload = M.decode_tag(crop(img, box, 0.15), M.qr)
        qr_bin = M.bin_from_payload(payload, M.bins) if payload else None
        cls_bin = None
        if M.cls is not None:
            probs = M.classify(M.cls, c)
            cls_bin = max(probs, key=probs.get)
        rec["gt_reads"].append({"cond": CONDITIONS[k] if k < len(CONDITIONS) else str(k),
                                "qr_bin": qr_bin, "cls_bin": cls_bin})

    # ---- item classifier on its own, for every no-tag photo (even when the detector fires by mistake)
    if not ph["has_sticker"] and M.item is not None:
        probs = rec.get("item_probs")
        if probs is None:
            probs = M.classify(M.item, img)
            probs.pop("empty", None)
        rec["item_top"] = max(probs, key=probs.get) if probs else None

    rec["gt_boxes"] = ph["boxes"]
    return rec


# ================================================================ scoring
def score_detector(recs):
    """Photo level (is there a sticker / did it find one) and box level (IoU >= 0.5)."""
    tp = fp = fn = tn = 0
    btp = bfp = bfn = 0
    cond_cm = Counter()
    for r in recs:
        if r["has_sticker"]:
            tp += r["found"]
            fn += not r["found"]
        else:
            fp += r["found"]
            tn += not r["found"]
        if r["gt_boxes"] is None:  # needs_box: sticker there but no box to compare with
            continue
        gts = [(k, b) for k, b in r["gt_boxes"]]
        preds = [(k, b) for k, b, _ in r["dets"]]
        pairs, miss, extra = match(gts, preds)
        btp, bfn, bfp = btp + len(pairs), bfn + len(miss), bfp + len(extra)
        for gi, pi in pairs:
            cond_cm[(CONDITIONS[gts[gi][0]], CONDITIONS[preds[pi][0]])] += 1
        for gi in miss:
            cond_cm[(CONDITIONS[gts[gi][0]], "missed")] += 1
    return {"photo": binary(tp, fp, fn, tn), "box": binary(btp, bfp, bfn), "condition_cm": cond_cm}


def score_sticker_reader(recs):
    cm, qr_ok, n = Counter(), 0, 0
    by_cond = defaultdict(lambda: [0, 0, 0])  # cond -> [n, qr read, classifier right]
    for r in recs:
        for g in r["gt_reads"]:
            n += 1
            qr_ok += g["qr_bin"] == r["true_bin"]
            if g["cls_bin"]:
                cm[(r["true_bin"], g["cls_bin"])] += 1
            c = by_cond[g["cond"]]
            c[0] += 1
            c[1] += g["qr_bin"] == r["true_bin"]
            c[2] += g["cls_bin"] == r["true_bin"]
    return {"cm": cm, "metrics": per_class(cm, BINS), "qr_read": rate(qr_ok, n),
            "by_condition": {k: {"n": v[0], "qr": rate(v[1], v[0]), "classifier": rate(v[2], v[0])}
                             for k, v in sorted(by_cond.items())}}


def score_pipeline(recs):
    cm = Counter((r["true_bin"], r["pred_bin"]) for r in recs)
    groups = {}
    for key in ("pred_src", "condition", "item"):
        g = defaultdict(lambda: [0, 0])
        for r in recs:
            name = r[key] or "(none)"
            g[name][0] += 1
            g[name][1] += r["pred_bin"] == r["true_bin"]
        groups[key] = {k: rate(v[1], v[0]) for k, v in sorted(g.items(), key=lambda kv: (-kv[1][0], kv[0]))}
    return {"cm": cm, "metrics": per_class(cm, BINS), "by": groups}


def score_items(recs):
    out = {}
    for name, sel in (("all", lambda r: True), ("trained", lambda r: r["item_trained"] == "trained"),
                      ("held_out", lambda r: r["item_trained"] == "held_out")):
        rs = [r for r in recs if r.get("item_top") is not None and sel(r)]
        if rs:
            cm = Counter((r["true_bin"], r["item_top"]) for r in rs)
            out[name] = {"cm": cm, "metrics": per_class(cm, BINS)}
    out["label_sources"] = dict(Counter(r["label_source"] or "(none)" for r in recs))
    return out


def ultra_map(det_path, files, imgsz, device, tmp: Path, tag):
    """mAP50 / mAP50-95 from ultralytics' own validator on a list of labeled images."""
    if not files:
        return None
    from ultralytics import YOLO
    tmp.mkdir(parents=True, exist_ok=True)
    lst = tmp / f"{tag}.txt"
    lst.write_text("\n".join(str(Path(f).resolve()) for f in files) + "\n")
    yml = tmp / f"{tag}.yaml"
    yml.write_text(f"path: {tmp.resolve()}\ntrain: {lst.resolve()}\nval: {lst.resolve()}\nnames:\n"
                   + "".join(f"  {i}: {n}\n" for i, n in enumerate(CONDITIONS)))
    try:
        m = YOLO(str(det_path), task="detect").val(data=str(yml), imgsz=imgsz, device=device, plots=False,
                                                   verbose=False, project=str(tmp), name=tag, exist_ok=True)
        return {"map50": float(m.box.map50), "map50_95": float(m.box.map), "images": len(files)}
    except Exception as e:  # never lose the whole report over this
        print(f"  mAP on {tag} failed: {e}")
        return None


def synthetic_scores(M: Models, data: Path, n, seed=0):
    """Detector recall/precision on synthetic val images and classifier accuracy on synthetic val crops."""
    rng = random.Random(seed)
    out = {}
    det_imgs = images(data / "det" / "images" / "val")
    if det_imgs:
        det_imgs = rng.sample(det_imgs, min(n, len(det_imgs)))
        tp = fp = fn = 0
        files = []
        for p in det_imgs:
            img = cv2.imread(str(p))
            gts = read_boxes(data / "det" / "labels" / "val" / (p.stem + ".txt"))
            if img is None:
                continue
            files.append(p)
            preds = [(k, b) for k, b, _ in M.detect(img)]
            pairs, miss, extra = match(gts, preds)
            tp, fn, fp = tp + len(pairs), fn + len(miss), fp + len(extra)
        out["det_box"] = binary(tp, fp, fn)
        out["det_files"] = files
    cls_dir = data / "cls" / "val"
    if M.cls is not None and cls_dir.exists():
        cm = Counter()
        for b in BINS:
            crops = [p for p in images(cls_dir / b) if not p.name.startswith("real_")]
            for p in rng.sample(crops, min(max(1, n // len(BINS)), len(crops))):
                img = cv2.imread(str(p))
                if img is not None:
                    probs = M.classify(M.cls, img)
                    cm[(b, max(probs, key=probs.get))] += 1
        out["cls"] = per_class(cm, BINS)
    return out


def training_curves(runs: Path):
    """Per model: epochs, best epoch, final train/val loss, and whether the main metric had leveled off."""
    specs = {
        "detector": ("biotag_det", ["train/box_loss", "train/cls_loss", "train/dfl_loss"],
                     ["val/box_loss", "val/cls_loss", "val/dfl_loss"], "metrics/mAP50(B)", "mAP50"),
        "sticker classifier": ("biotag_cls", ["train/loss"], ["val/loss"], "metrics/accuracy_top1", "top-1 accuracy"),
        "item classifier": ("biotag_item", ["train/loss"], ["val/loss"], "metrics/accuracy_top1", "top-1 accuracy"),
    }
    out = {}
    for name, (folder, tr_cols, va_cols, metric, mlabel) in specs.items():
        f = runs / folder / "results.csv"
        if not f.exists():
            continue
        with f.open(newline="") as fh:
            rows = [{k.strip(): v.strip() for k, v in r.items() if k} for r in csv.DictReader(fh)]
        num = lambda r, c: float(r[c]) if r.get(c) not in (None, "", "nan") else None
        ep = [int(float(r["epoch"])) for r in rows]
        tr = [sum(num(r, c) or 0 for c in tr_cols) for r in rows]
        va = [sum(num(r, c) or 0 for c in va_cols) if all(c in r for c in va_cols) else None for r in rows]
        me = [num(r, metric) for r in rows]
        if not ep or all(m is None for m in me):
            continue
        best_i = max(range(len(me)), key=lambda i: me[i] if me[i] is not None else -1)
        tail = max(1, len(me) // 5)  # last 20% of epochs
        gain = (me[-1] - me[-tail - 1]) if len(me) > tail else None
        out[name] = {"epochs": ep, "train_loss": tr, "val_loss": va, "metric": me, "metric_name": mlabel,
                     "best_epoch": ep[best_i], "best_metric": me[best_i], "final_metric": me[-1],
                     "gain_last_20pct": gain, "leveled_off": gain is not None and abs(gain) < 0.01,
                     "overfit_sign": (va[-1] is not None and va[best_i] is not None and va[-1] > 1.1 * min(v for v in va if v is not None))}
    return out


# ================================================================ report
def pct(v, digits=0):
    return "–" if v is None else f"{100 * v:.{digits}f}%"


def pct_ci(r):
    if not r or r.get("n") in (0, None):
        return "–"
    lo, hi = r["ci95"]
    return f"{pct(r['value'])} <span class=ci>({r['k']}/{r['n']}, 95% CI {pct(lo)}–{pct(hi)})</span>"


def esc(s):
    return html.escape(str(s))


def cm_table(cm, rows, cols, row_label="truth", col_label="prediction"):
    mx = max(cm.values(), default=1) or 1
    h = [f"<table class=cm><tr><th class=corner>{esc(row_label)} ↓ / {esc(col_label)} →</th>"
         + "".join(f"<th>{esc(c)}</th>" for c in cols) + "<th>total</th><th>recall</th></tr>"]
    for r in rows:
        tot = sum(cm.get((r, c), 0) for c in cols)
        if not tot:
            continue
        cells = []
        for c in cols:
            v = cm.get((r, c), 0)
            a = 0.12 + 0.75 * v / mx if v else 0
            color = "46,160,67" if r == c else "220,60,60"
            cells.append(f"<td style='background:rgba({color},{a:.2f})'>{v or ''}</td>")
        right = cm.get((r, r), 0)
        h.append(f"<tr><th>{esc(r)}</th>{''.join(cells)}<td class=tot>{tot}</td><td class=tot>{pct(right / tot)}</td></tr>")
    h.append("</table>")
    return "".join(h)


def prf_table(m):
    h = ["<table><tr><th>class</th><th>precision</th><th>recall</th><th>F1</th><th>photos</th></tr>"]
    for c, v in m["classes"].items():
        if v["support"] or v["predicted"]:
            h.append(f"<tr><td>{esc(c)}</td><td>{pct(v['precision'])}</td><td>{pct(v['recall'])}</td>"
                     f"<td>{pct(v['f1'])}</td><td>{v['support']}</td></tr>")
    h.append(f"<tr class=avg><td>macro average</td><td>{pct(m['macro_precision'])}</td><td>{pct(m['macro_recall'])}</td>"
             f"<td>{pct(m['macro_f1'])}</td><td>{m['accuracy']['n']}</td></tr></table>")
    h.append(f"<p>Accuracy: {pct_ci(m['accuracy'])}</p>")
    return "".join(h)


def binary_table(d, pos="sticker", neg="no sticker"):
    h = ["<table class=cm><tr><th class=corner>truth ↓ / model →</th>"
         f"<th>found {esc(pos)}</th><th>found nothing</th></tr>",
         f"<tr><th>{esc(pos)}</th><td class=good>TP {d['tp']}</td><td class=bad>FN {d['fn']}</td></tr>"]
    if "tn" in d:
        h.append(f"<tr><th>{esc(neg)}</th><td class=bad>FP {d['fp']}</td><td class=good>TN {d['tn']}</td></tr>")
    h.append("</table>")
    h.append(f"<p>Precision {pct(d['precision'])} · Recall {pct(d['recall'])} · F1 {pct(d['f1'])}"
             + (f" · Accuracy {pct(d.get('accuracy'))} · Specificity {pct(d.get('specificity'))}" if "tn" in d else "")
             + ("" if "tn" in d else f" · {d['fp']} extra boxes") + "</p>")
    return "".join(h)


def rate_table(by, label):
    if not by:
        return ""
    h = [f"<table><tr><th>{esc(label)}</th><th>photos</th><th>right bin</th></tr>"]
    for k, r in by.items():
        h.append(f"<tr><td>{esc(k)}</td><td>{r['n']}</td><td>{pct_ci(r)}</td></tr>")
    return "".join(h) + "</table>"


def curves_png(c):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.4))
    a1.plot(c["epochs"], c["train_loss"], label="training loss", color="#1f77b4")
    if any(v is not None for v in c["val_loss"]):
        a1.plot(c["epochs"], c["val_loss"], label="validation loss", color="#ff7f0e")
    a1.set_xlabel("epoch"), a1.set_ylabel("loss"), a1.legend(), a1.grid(alpha=.3)
    a2.plot(c["epochs"], [m if m is not None else float("nan") for m in c["metric"]], color="#2ca02c")
    a2.axvline(c["best_epoch"], ls="--", color="#999", lw=1)
    a2.set_xlabel("epoch"), a2.set_ylabel(f"validation {c['metric_name']}"), a2.grid(alpha=.3)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    plt.close(fig)
    return buf.getvalue()


def gap_word(train, test, n=None):
    if train is None or test is None:
        return ""
    d = train - test
    few = n is not None and n < 10
    if few and abs(d) > 0.05:
        return f"<span class=warn>{'large' if d > 0.15 else 'moderate' if d > 0 else 'reversed'} gap</span> " \
               f"<span class=ci>(only {n} held-out, could be chance)</span>"
    if d < -0.05:
        return "<span class=bad>test is higher than training: check the split</span>"
    if d <= 0.05:
        return "<span class=good>small gap</span>"
    if d <= 0.15:
        return "<span class=warn>moderate gap</span>"
    return "<span class=bad>large gap</span>"


CSS = """
body{font:14px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;max-width:1050px;margin:24px auto;padding:0 18px;color:#1d2125}
h1{font-size:24px;margin-bottom:2px}h2{margin-top:34px;border-bottom:2px solid #e3e6ea;padding-bottom:4px}h3{margin-top:22px}
.sub{color:#68707a}table{border-collapse:collapse;margin:8px 0 6px}th,td{border:1px solid #d9dde1;padding:5px 10px;text-align:left}th{background:#f5f7f9;font-weight:600}.cm td{min-width:58px;text-align:center}
.cm th.corner{font-weight:400;color:#68707a;font-size:12px}.tot{color:#68707a}.avg td{font-weight:600;background:#fafbfc}
.ci{color:#68707a;font-size:12px}.good{color:#1a7f37;font-weight:600}.warn{color:#b26b00;font-weight:600}.bad{color:#cf222e;font-weight:600}
td.good{background:rgba(46,160,67,.12)}td.bad{background:rgba(220,60,60,.10)}.note{background:#fff8e6;border-left:4px solid #e5a000;padding:8px 12px;margin:10px 0}
.kpis{display:flex;gap:12px;flex-wrap:wrap}.kpi{border:1px solid #d9dde1;border-radius:8px;padding:10px 14px;min-width:150px}
.kpi b{display:block;font-size:22px}.kpi span{color:#68707a;font-size:12px}img{max-width:100%}code{background:#f2f4f6;padding:1px 4px;border-radius:4px}
@media print{h2{page-break-before:auto}.kpi{break-inside:avoid}}
"""


# scores whose sample size is stored under another key of the gap table
PAIR_N = {"det_precision": "det_recall", "det_f1": "det_recall", "map50_95": "map50", "pipe_f1": "pipe_acc"}


def write_report(out: Path, R: dict):
    h = [f"<!doctype html><html><head><meta charset=utf-8><title>BioTag evaluation {esc(R['when'])}</title>"
         f"<style>{CSS}</style></head><body>",
         f"<h1>BioTag model evaluation</h1><div class=sub>{esc(R['when'])} · "
         + (f"{esc(R['hardware']['jetson'])}" + (f" ({esc(R['hardware']['power_mode'])} power mode)" if R['hardware'].get('power_mode') else "")
            + (f" · {esc(R['hardware']['l4t'])}" if R['hardware'].get('l4t') else "") + " · "
            if R.get("hardware", {}).get("jetson") else "")
         + f"device {esc(R['device'])} · {esc(R['model_format'])} · "
         f"detector confidence ≥ {R['settings']['det_conf']} · sticker classifier ≥ {R['settings']['cls_conf']} · "
         f"item classifier ≥ {R['settings']['item_conf']}</div>"]

    # ---- headline numbers (held-out photos only)
    P, held = R["pipeline"].get("held_out"), R["counts"]
    t = R["timing"].get("total")
    kp = []
    if P:
        kp.append(("Held-out bin accuracy", pct(P["metrics"]["accuracy"]["value"]), f"{P['metrics']['accuracy']['k']}/{P['metrics']['accuracy']['n']} photos"))
        kp.append(("Held-out macro F1", pct(P["metrics"]["macro_f1"]), "average over bins"))
    d = R["detector"].get("held_out")
    if d:
        ph = d["photo"]
        kp.append(("Sticker found (held-out)", pct(ph["recall"]), f"{ph['tp']} of {ph['tp'] + ph['fn']} photos with a sticker"))
    if t:
        kp.append(("Response time", f"{t['median']:.0f} ms", f"median · 95% under {t['p95']:.0f} ms"))
    h.append("<div class=kpis>" + "".join(f"<div class=kpi><span>{esc(a)}</span><b>{b}</b><span>{esc(c)}</span></div>"
                                          for a, b, c in kp) + "</div>")
    h.append("<h3>Photos used</h3><table><tr><th>group</th><th>what it is</th><th>photos</th></tr>"
             + "".join(f"<tr><td>{g}</td><td>{esc(GROUPS[g])}</td><td>{held.get(g, 0)}</td></tr>" for g in GROUPS)
             + "</table>")
    if R["skipped"]:
        h.append("<p class=sub>Left out: " + ", ".join(f"{v} {esc(k)}" for k, v in R["skipped"].items())
                 + " (they have no bin or no sticker box yet; label them in the phone app's History).</p>")
    for n in R["notes"]:
        h.append(f"<div class=note>{n}</div>")

    # ---- 1. gap table
    h.append("<h2>1. Training vs validation vs test</h2><p>The same scores on each set of images. Scores on "
             "photos the model trained on are expected to be highest; held-out photos show how it will do in "
             "real use. The gap column compares the training photos with the held-out photos.</p>")
    G = R["gap"]
    cols = [c for c in ("synthetic", "real_train", "real_val", "held_out") if c in G["columns"]]
    names = {"synthetic": "Synthetic (val)", "real_train": "Real train", "real_val": "Real val", "held_out": "Real held-out"}
    h.append("<table><tr><th>score</th>" + "".join(f"<th>{names[c]}</th>" for c in cols) + "<th>gap</th></tr>")
    for label, key in (("Detector recall (boxes, IoU ≥ 0.5)", "det_recall"), ("Detector precision", "det_precision"),
                       ("Detector F1", "det_f1"), ("Detector mAP50", "map50"), ("Detector mAP50-95", "map50_95"),
                       ("Sticker classifier accuracy (true boxes)", "cls_acc"), ("QR code read rate (true boxes)", "qr_rate"),
                       ("Full pipeline: right bin", "pipe_acc"), ("Full pipeline: macro F1", "pipe_f1")):
        vals = [G["values"].get(c, {}).get(key) for c in cols]
        if all(v is None for v in vals):
            continue
        ns = [G["n"].get(c, {}).get(key) for c in cols]
        cells = "".join(f"<td>{pct(v, 1)}{f' <span class=ci>n={n}</span>' if n else ''}</td>" for v, n in zip(vals, ns))
        ref = G["values"].get("real_train", {}).get(key)
        if ref is None:
            ref = G["values"].get("synthetic", {}).get(key)
        n_held = G["n"].get("held_out", {}).get(key) or G["n"].get("held_out", {}).get(PAIR_N.get(key))
        h.append(f"<tr><td>{label}</td>{cells}<td>{gap_word(ref, G['values'].get('held_out', {}).get(key), n_held)}</td></tr>")
    h.append("</table><p class=sub>Gap: up to 5 points = small, 5–15 = moderate, over 15 = large. "
             "With few held-out photos, read the gap together with the confidence intervals below.</p>")

    # ---- 2. detector
    h.append("<h2>2. Detector: finding the sticker</h2>")
    for key, title in (("held_out", "Held-out photos (+ held-out no-tag photos as negatives)"),
                       ("trained", "Photos it trained on (+ no-tag photos it trained on as negatives)")):
        d = R["detector"].get(key)
        if not d:
            continue
        h.append(f"<h3>{title}</h3><p>Per photo: was there a sticker, and did the detector find one?</p>")
        h.append(binary_table(d["photo"]))
        h.append("<p>Per box (a found box counts only if it overlaps the true box by IoU ≥ 0.5):</p>")
        h.append(binary_table(d["box"], "true box"))
        if d["condition_cm"]:
            h.append("<p>Sticker condition (rows = labeled condition, columns = detector's answer):</p>")
            cols_c = [c for c in CONDITIONS + ["missed"] if any(k[1] == c for k in d["condition_cm"])]
            h.append(cm_table(d["condition_cm"], CONDITIONS, cols_c, "labeled", "detector"))
    if R["maps"]:
        h.append("<h3>mAP (ultralytics validator)</h3><table><tr><th>set</th><th>images</th><th>mAP50</th><th>mAP50-95</th></tr>"
                 + "".join(f"<tr><td>{names.get(k, k)}</td><td>{v['images']}</td><td>{pct(v['map50'], 1)}</td>"
                           f"<td>{pct(v['map50_95'], 1)}</td></tr>" for k, v in R["maps"].items() if v) + "</table>")

    # ---- 3. sticker reader
    h.append("<h2>3. Sticker classifier: which bin the sticker means</h2><p>Run on the <b>true</b> sticker boxes, so "
             "detector misses don't count here. The QR code is tried first in the real pipeline; the classifier "
             "is the backup for stickers whose code can't be read.</p>")
    for key, title in (("held_out", "Held-out photos"), ("trained", "Photos it trained on")):
        s = R["sticker"].get(key)
        if not s or not s["qr_read"]["n"]:
            continue
        h.append(f"<h3>{title}</h3>")
        h.append(cm_table(s["cm"], BINS, BINS))
        h.append(prf_table(s["metrics"]))
        h.append(f"<p>QR code read and mapped to the right bin: {pct_ci(s['qr_read'])}</p>")
        if s["by_condition"]:
            h.append("<table><tr><th>condition</th><th>stickers</th><th>QR read</th><th>classifier right</th></tr>"
                     + "".join(f"<tr><td>{esc(k)}</td><td>{v['n']}</td><td>{pct(v['qr']['value'])}</td>"
                               f"<td>{pct(v['classifier']['value'])}</td></tr>" for k, v in s["by_condition"].items())
                     + "</table>")

    # ---- 4. pipeline
    h.append("<h2>4. Full pipeline: photo in, bin out</h2><p>The same steps as the bin (<code>app/run_bin.py</code>): "
             "detect the sticker → read the QR code → sticker classifier if the code can't be read → item classifier "
             "if there is no sticker. When the bin is unsure it goes to landfill. <i>none</i> = nothing was seen.</p>")
    for key, title in (("held_out", "Held-out photos with a sticker"), ("trained", "Photos the sticker models trained on"),
                       ("no_tag", "Photos with no BioTag")):
        p = R["pipeline"].get(key)
        if not p:
            continue
        h.append(f"<h3>{title}</h3>")
        cols_p = BINS + ([NONE] if any(k[1] == NONE for k in p["cm"]) else [])
        h.append(cm_table(p["cm"], BINS, cols_p))
        h.append(prf_table(p["metrics"]))
        h.append(rate_table(p["by"]["pred_src"], "decided by"))
        if key != "no_tag":
            h.append(rate_table(p["by"]["condition"], "sticker condition"))
        h.append("<details><summary>By item</summary>" + rate_table(p["by"]["item"], "item") + "</details>")

    # ---- 5. item classifier
    I = R["items"]
    if any(k in I for k in ("all", "trained", "held_out")):
        h.append("<h2>5. Item classifier: items with no BioTag</h2><p>Whole-photo guess of the bin, on every no-tag photo.</p>")
        for key, title in (("held_out", "Photos it did not train on"), ("trained", "Photos it trained on"),
                           ("all", "All no-tag photos")):
            if key in I:
                h.append(f"<h3>{title}</h3>" + cm_table(I[key]["cm"], BINS, BINS) + prf_table(I[key]["metrics"]))

    # ---- 6. timing
    on_jetson = bool(R.get("hardware", {}).get("jetson"))
    h.append("<h2>6. Response time</h2><p>Milliseconds per photo on " + (esc(R["hardware"]["jetson"]) if on_jetson else
             "this computer (" + esc(R["device"]) + ")") + f" with the {esc(R['model_format'])} models, after a warm-up. "
             + ("These are the bin's own times." if on_jetson and "TensorRT" in R["model_format"] else
                "The bin's Jetson will differ; run this script there for its numbers.") + "</p>"
             "<table><tr><th>step</th><th>runs</th><th>mean</th><th>median</th><th>95th pct</th><th>worst</th></tr>")
    for k, label in (("detect", "detect sticker"), ("qr", "read QR code"), ("classify", "sticker classifier"),
                     ("item", "item classifier"), ("total", "total per photo")):
        v = R["timing"].get(k)
        if v:
            h.append(f"<tr><td>{label}</td><td>{v['n']}</td><td>{v['mean']:.1f}</td><td>{v['median']:.1f}</td>"
                     f"<td>{v['p95']:.1f}</td><td>{v['max']:.1f}</td></tr>")
    h.append("</table>")
    if t:
        h.append(f"<p>About {1000 / t['mean']:.1f} photos per second.</p>")

    # ---- 7. curves
    h.append("<h2>7. Training curves</h2>")
    if not R["curves"]:
        h.append("<p class=sub>No <code>runs/*/results.csv</code> on this computer: run this on the PC that trains "
                 "(train_overnight.py does) to include loss and accuracy per epoch.</p>")
    for name, c in R["curves"].items():
        h.append(f"<h3>{esc(name.capitalize())}</h3><p>{len(c['epochs'])} epochs · best {esc(c['metric_name'])} "
                 f"{pct(c['best_metric'], 1)} at epoch {c['best_epoch']} · last epoch {pct(c['final_metric'], 1)} · "
                 + ("<span class=good>leveled off</span>" if c["leveled_off"] else
                    f"<span class=warn>still changing ({'+' if (c['gain_last_20pct'] or 0) >= 0 else ''}{pct(c['gain_last_20pct'], 1)} over the last 20% of epochs)</span>")
                 + (" · <span class=warn>validation loss rose after its low point (overfitting sign)</span>" if c["overfit_sign"] else "")
                 + "</p>")
        png = curves_png(c)
        if png:
            (out / f"curves_{name.split()[0]}.png").write_bytes(png)
            h.append(f"<img alt='{esc(name)} curves' src='data:image/png;base64,{base64.b64encode(png).decode()}'>")

    h.append("<h2>Models</h2><table><tr><th>model</th><th>file</th><th>format</th><th>sha1</th><th>modified</th></tr>"
             + "".join(f"<tr><td>{k}</td><td>{esc(v['file'])}</td><td>{esc(v['format'])}</td><td><code>{v['sha1']}</code></td>"
                       f"<td>{v['modified']}</td></tr>"
                       for k, v in R["models"].items() if v) + "</table>")
    h.append("<p class=sub>Made by <code>scripts/evaluate.py</code>. Per-photo results: <code>per_photo.csv</code>; "
             "all numbers: <code>metrics.json</code>.</p></body></html>")
    (out / "report.html").write_text("".join(h), encoding="utf-8")


def append_history(path: Path, row: dict):
    """Add a row to history.csv. If this version has columns an older file lacks, rewrite it with all of them."""
    old_rows, fields = [], list(row)
    if path.exists():
        with path.open(newline="", encoding="utf-8") as f:
            r = csv.DictReader(f)
            old_rows, old_fields = list(r), r.fieldnames or []
        if old_fields == fields:
            with path.open("a", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=fields).writerow(row)
            return
        fields = old_fields + [k for k in row if k not in old_fields]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(old_rows + [row])


def jsonable(o):
    if isinstance(o, Counter) or (isinstance(o, dict) and o and isinstance(next(iter(o)), tuple)):
        return {f"{a}->{b}": v for (a, b), v in o.items()}
    if isinstance(o, dict):
        return {k: jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, Path):
        return str(o)
    return o


# ================================================================ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--det", default=None, help="default: models/biotag_det.engine if there is one, else .pt")
    ap.add_argument("--cls", default=None, help="default: models/biotag_cls.engine if there is one, else .pt")
    ap.add_argument("--item", default=None, help="default: models/biotag_item.engine if there is one, else .pt")
    ap.add_argument("--pt", action="store_true", help="use the .pt models even where TensorRT engines exist")
    ap.add_argument("--bins", default=str(ROOT / "models" / "bins.txt"))
    ap.add_argument("--no-item", action="store_true", help="skip the item classifier")
    ap.add_argument("--real", default=None, help="default: $BIOTAG_REAL_DIR, ~/biotag-data/real (Jetson) or data/real")
    ap.add_argument("--data", default=str(ROOT / "data"), help="synthetic data (det/, cls/) and items/")
    ap.add_argument("--runs", default=str(ROOT / "runs"), help="training runs with results.csv")
    ap.add_argument("--synthetic", type=int, default=200, help="synthetic images to score if data/det exists, 0 = none")
    ap.add_argument("--out", default=str(ROOT / "reports"))
    ap.add_argument("--device", default=None, help="0 for GPU, cpu, or leave empty for auto")
    # the bin's own settings (app/run_bin.py defaults)
    ap.add_argument("--det-imgsz", type=int, default=640)
    ap.add_argument("--cls-imgsz", type=int, default=224)
    ap.add_argument("--det-conf", type=float, default=0.40)
    ap.add_argument("--cls-conf", type=float, default=0.65)
    ap.add_argument("--item-conf", type=float, default=0.70)
    ap.add_argument("--item-empty", type=float, default=0.50)
    ap.add_argument("--max-box", type=float, default=0.40)
    ap.add_argument("--no-map", action="store_true", help="skip the mAP runs (faster)")
    args = ap.parse_args()

    args.det = args.det or default_model("biotag_det", args.pt)
    args.cls = args.cls or default_model("biotag_cls", args.pt)
    args.item = args.item or default_model("biotag_item", args.pt)
    args.real = args.real or default_real()
    print(f"models: {Path(args.det).name}, {Path(args.cls).name}"
          + ("" if args.no_item or not Path(args.item).exists() else f", {Path(args.item).name}") + f"   photos: {args.real}")
    if not Path(args.det).exists():
        raise SystemExit(f"detector {args.det} not found")
    real, data = Path(args.real), Path(args.data)
    when = dt.datetime.now()
    out = Path(args.out) / f"eval_{when:%Y%m%d_%H%M}"
    out.mkdir(parents=True, exist_ok=True)

    items_val = items_val_set(data / "items")
    photos, skipped = load_photos(real, items_val)
    counts = Counter(p["group"] for p in photos)
    print("photos: " + ", ".join(f"{g} {counts.get(g, 0)}" for g in GROUPS)
          + (f"   (left out: {dict(skipped)})" if skipped else ""))
    if not photos:
        raise SystemExit("no labeled real photos to evaluate")

    print("loading models ...")
    M = Models(args)
    try:
        import torch
        device = (args.device if args.device not in (None, "") else ("0" if torch.cuda.is_available() else "cpu"))
        device = torch.cuda.get_device_name(int(device)) if device.isdigit() and torch.cuda.is_available() else "CPU"
    except Exception:
        device = str(args.device or "auto")

    recs = []
    for i, ph in enumerate(photos, 1):
        r = run_photo(M, ph)
        if r:
            recs.append(r)
        if i % 25 == 0 or i == len(photos):
            print(f"  {i}/{len(photos)} photos")

    held = [r for r in recs if r["group"] in HELD_OUT]
    trained = [r for r in recs if r["group"] in ("real_train", "real_val")]
    no_tag = [r for r in recs if r["group"] == "no_tag"]
    by_group = {g: [r for r in recs if r["group"] == g] for g in GROUPS}

    hw = hardware_info()
    fmt = sorted({Path(p).suffix for p in (args.det, args.cls) if Path(p).exists()})
    R = {"when": when.isoformat(timespec="minutes"), "device": device, "counts": dict(counts), "hardware": hw,
         "model_format": " + ".join("TensorRT" if f == ".engine" else "PyTorch" if f == ".pt" else f for f in fmt),
         "skipped": dict(skipped), "notes": [],
         "settings": {k: getattr(args, k) for k in ("det_conf", "cls_conf", "item_conf", "item_empty", "max_box",
                                                     "det_imgsz", "cls_imgsz")},
         "models": {"detector": model_id(Path(args.det)), "sticker classifier": model_id(Path(args.cls)),
                    "item classifier": None if args.no_item else model_id(Path(args.item))}}

    neg_held = [r for r in no_tag if not r["det_trained"]]
    neg_trained = [r for r in no_tag if r["det_trained"]]
    R["detector"] = {"held_out": score_detector(held + neg_held) if held + neg_held else None,
                     "trained": score_detector(trained + neg_trained) if trained + neg_trained else None}
    R["sticker"] = {"held_out": score_sticker_reader(held), "trained": score_sticker_reader(trained)}
    R["pipeline"] = {k: score_pipeline(v) for k, v in
                     (("held_out", held), ("trained", trained), ("no_tag", no_tag)) if v}
    R["items"] = score_items(no_tag)

    stages = defaultdict(list)
    for r in recs:
        for k, v in r["t"].items():
            stages[k].append(v)
    R["timing"] = {k: timing(v) for k, v in stages.items()}

    # ---- mAP and synthetic scores
    R["maps"] = {}
    if not args.no_map:
        tmp = out / "_map"
        for g in ("real_train", "real_val"):
            files = [real / "images" / g.split("_")[1] / r["file"] for r in by_group[g] if r["gt_boxes"]]
            R["maps"][g] = ultra_map(args.det, files, args.det_imgsz, args.device, tmp, g)
        files = [real / "images" / "test" / r["file"] for r in by_group["real_test"] if r["gt_boxes"]]
        R["maps"]["held_out"] = ultra_map(args.det, files, args.det_imgsz, args.device, tmp, "held_out")
    syn = synthetic_scores(M, data, args.synthetic) if args.synthetic else {}
    if syn.get("det_files") and not args.no_map:
        R["maps"]["synthetic"] = ultra_map(args.det, syn["det_files"], args.det_imgsz, args.device, out / "_map", "synthetic")
    syn.pop("det_files", None)
    R["synthetic"] = syn
    import shutil
    shutil.rmtree(out / "_map", ignore_errors=True)

    # ---- the gap table: same numbers for each set
    G = {"columns": [], "values": {}, "n": {}}

    def put(col, key, val, n=None):
        if val is None:
            return
        G["values"].setdefault(col, {})[key] = val
        if n:
            G["n"].setdefault(col, {})[key] = n
        if col not in G["columns"]:
            G["columns"].append(col)

    if syn.get("det_box"):
        b = syn["det_box"]
        put("synthetic", "det_recall", b["recall"], b["tp"] + b["fn"])
        put("synthetic", "det_precision", b["precision"])
        put("synthetic", "det_f1", b["f1"])
    if syn.get("cls"):
        put("synthetic", "cls_acc", syn["cls"]["accuracy"]["value"], syn["cls"]["accuracy"]["n"])
    for col, rs in (("real_train", by_group["real_train"]), ("real_val", by_group["real_val"]), ("held_out", held)):
        if not rs:
            continue
        boxed = [r for r in rs if r["gt_boxes"]]
        if boxed:
            b = score_detector(boxed)["box"]
            put(col, "det_recall", b["recall"], b["tp"] + b["fn"])
            put(col, "det_precision", b["precision"])
            put(col, "det_f1", b["f1"])
        s = score_sticker_reader(rs)
        put(col, "cls_acc", s["metrics"]["accuracy"]["value"], s["metrics"]["accuracy"]["n"])
        put(col, "qr_rate", s["qr_read"]["value"], s["qr_read"]["n"])
        p = score_pipeline(rs)
        put(col, "pipe_acc", p["metrics"]["accuracy"]["value"], p["metrics"]["accuracy"]["n"])
        put(col, "pipe_f1", p["metrics"]["macro_f1"])
    for col, m in R["maps"].items():
        if m:
            put(col, "map50", m["map50"], m["images"])
            put(col, "map50_95", m["map50_95"])
    R["gap"] = G
    R["curves"] = training_curves(Path(args.runs))

    # ---- caveats the reader should know
    if bin_running():
        R["notes"].append("The bin (biotag-bin) was running during this evaluation and shares the GPU, so the "
                          "response times are slower than the bin alone. For clean timings: "
                          "<code>systemctl --user stop biotag-bin</code>, run this, then start it again.")
    n_held = len(held)
    if n_held < 30:
        R["notes"].append(f"Only <b>{n_held}</b> held-out photos with a sticker. One photo moves the accuracy by about "
                          f"{100 / max(1, n_held):.0f} points, so treat these numbers as early. Aim for 30+ per bin "
                          "(take photos in the phone app; prepare_real.py keeps ~20% of them as test).")
    gpt = R["items"].get("label_sources", {}).get("greenpt", 0)
    if gpt:
        R["notes"].append(f"{gpt} of the no-tag photos were labeled by GreenPT and not checked by a person, so their "
                          "\"true\" bin may itself be wrong. Check them in the phone app's History.")
    if no_tag and not items_val:
        R["notes"].append("Couldn't tell which no-tag photos the item classifier trained on (data/items/val/ is "
                          "missing), so its scores may include training photos and look better than real use.")
    elif no_tag:
        R["notes"].append("About 85% of the no-tag photos are in the item classifier's training set; only the "
                          "\"did not train on\" table in section 5 is a fair test.")

    # ---- write everything
    write_report(out, R)
    (out / "metrics.json").write_text(json.dumps(jsonable(R), indent=1, default=str), encoding="utf-8")
    fields = ["file", "group", "true_bin", "pred_bin", "pred_src", "pred_conf", "correct", "has_sticker", "found",
              "det_conf", "condition", "item", "label_source", "item_trained", "item_top",
              "t_detect_ms", "t_qr_ms", "t_classify_ms", "t_item_ms", "t_total_ms"]
    with (out / "per_photo.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in recs:
            w.writerow({**r, "correct": r["pred_bin"] == r["true_bin"], "pred_conf": f"{r['pred_conf']:.3f}",
                        "det_conf": f"{r['det_conf']:.3f}",
                        **{f"t_{k}_ms": f"{v:.1f}" for k, v in r["t"].items()}})

    hist = Path(args.out) / "history.csv"
    hp = R["pipeline"].get("held_out", {}).get("metrics", {})
    row = {"when": R["when"], "device": device, "jetson": hw.get("jetson", ""), "power_mode": hw.get("power_mode", ""),
           "model_format": R["model_format"],
           "det_sha1": (R["models"]["detector"] or {}).get("sha1"), "cls_sha1": (R["models"]["sticker classifier"] or {}).get("sha1"),
           "item_sha1": (R["models"]["item classifier"] or {}).get("sha1"),
           "held_out_photos": n_held,
           "held_out_bin_acc": hp.get("accuracy", {}).get("value"), "held_out_macro_f1": hp.get("macro_f1"),
           "held_out_det_recall": (R["detector"]["held_out"] or {}).get("photo", {}).get("recall"),
           "held_out_cls_acc": G["values"].get("held_out", {}).get("cls_acc"),
           "train_bin_acc": G["values"].get("real_train", {}).get("pipe_acc"),
           "held_out_map50": (R["maps"].get("held_out") or {}).get("map50"),
           "no_tag_bin_acc": R["pipeline"].get("no_tag", {}).get("metrics", {}).get("accuracy", {}).get("value"),
           "median_ms": (R["timing"].get("total") or {}).get("median"), "report": str(out.name)}
    append_history(hist, {k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in row.items()})

    # ---- console summary
    print()
    for col in G["columns"]:
        v = G["values"][col]
        print(f"{col:>11}: " + "  ".join(f"{k} {pct(x, 1)}" for k, x in v.items()))
    if R["timing"].get("total"):
        t = R["timing"]["total"]
        print(f"time per photo: median {t['median']:.0f} ms, 95% under {t['p95']:.0f} ms")
    for n in R["notes"]:
        print("note:", html.unescape(n.replace("<b>", "").replace("</b>", "")))
    print(f"\nreport: {out / 'report.html'}")


if __name__ == "__main__":
    main()
