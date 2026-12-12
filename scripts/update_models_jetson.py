#!/usr/bin/env python3
"""
RUN ON THE JETSON. Turn freshly trained models into TensorRT engines and switch
the bin to them, but only if they do at least as well on the real test photos.

The 3070 PC's overnight run copies biotag_det.pt and biotag_cls.pt into
models/incoming/ (scripts/send_to_jetson.py) and then runs this. Steps:

  1. Build FP16 TensorRT engines from models/incoming/*.pt (10-20 min).
  2. Score the new engines and the current ones (models/biotag_det.engine,
     models/biotag_cls.engine) on data/real/images/test:
       detector   = share of labeled stickers found (IoU >= 0.5)
       classifier = share of sticker crops read as the right bin
     plus detector speed on this Jetson.
  3. Keep the new engines if their score is >= the current score (or there are
     no current engines). The old ones are kept in models/previous/.
  4. If models/incoming/biotag_item.pt came too, build models/biotag_item.engine
     (the item classifier for items with no BioTag). There are no labeled
     no-tag test photos on the Jetson yet, so it is swapped in without scoring;
     the old engine is kept in models/previous/.
  5. Restart the bin if it runs as the user service biotag-bin, and the
     phone app if it runs as the user service biotag-capture.
  6. Write the full evaluation report with the engines now in use
     (scripts/evaluate.py: confusion matrices, precision / recall / F1,
     response times on this Jetson). The phone app shows it to the admin at
     /reports. --no-report skips it.

Every run appends a line to logs/model_updates.log. Engines are not tracked
by git, so git pull keeps working.

  python scripts/update_models_jetson.py              # normal run
  python scripts/update_models_jetson.py --force      # keep new engines even if worse
  python scripts/update_models_jetson.py --eval-only  # just score the current engines (and write the report)
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
INCOMING = MODELS / "incoming"
PREVIOUS = MODELS / "previous"
PHONE_REAL = Path.home() / "biotag-data" / "real"  # where the phone app on the Jetson saves photos
REAL = Path(os.environ.get("BIOTAG_REAL_DIR") or (PHONE_REAL if PHONE_REAL.exists() else ROOT / "data" / "real"))
LOG = ROOT / "logs" / "model_updates.log"
NAMES = {"det": "biotag_det", "cls": "biotag_cls"}
BINS = ("recycle", "compost", "landfill")


def say(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


# ------------------------------------------------------------------ export
def export(pt: Path, imgsz: int) -> Path:
    from ultralytics import YOLO
    say(f"building TensorRT engine from {pt.name} (imgsz {imgsz}) ...")
    t = time.time()
    out = Path(YOLO(str(pt)).export(format="engine", device=0, half=True, imgsz=imgsz, workspace=2, verbose=False))
    say(f"  {out.name} built in {(time.time() - t) / 60:.1f} min")
    return out


# --------------------------------------------------------------- test set
def test_set():
    """[(image path, [(x, y, w, h) normalized], bin or None)] for labeled real test photos."""
    rows = {}
    csv_path = REAL / "photos.csv"
    if csv_path.exists():
        with csv_path.open(newline="") as f:
            rows = {r["file"]: r for r in csv.DictReader(f)}
    items = []
    img_dir, lbl_dir = REAL / "images" / "test", REAL / "labels" / "test"
    for img in sorted(img_dir.glob("*.jpg")) if img_dir.exists() else []:
        lbl = lbl_dir / (img.stem + ".txt")
        if not lbl.exists():
            continue
        boxes = [tuple(map(float, l.split()[1:5])) for l in lbl.read_text().splitlines() if len(l.split()) == 5]
        if not boxes:
            continue
        b = rows.get(img.name, {}).get("bin")
        if b not in BINS:
            b = next((x for x in BINS if img.name.startswith(x + "_")), None)
        items.append((img, boxes, b))
    return items


def iou(a, b):
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw, ih = max(0.0, min(ax2, bx2) - max(ax1, bx1)), max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def evaluate(det_path: Path, cls_path: Path, items, det_conf=0.40) -> dict:
    """Score a detector + classifier pair on the real test photos."""
    from ultralytics import YOLO
    det = YOLO(str(det_path), task="detect")
    cls = YOLO(str(cls_path), task="classify")
    found = total = right = read = 0
    times = []
    for i, (img_path, boxes, bin_) in enumerate(items):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        t = time.time()
        r = det.predict(img, imgsz=640, conf=det_conf, verbose=False)[0]
        if i:  # skip the first, warm-up call
            times.append(time.time() - t)
        preds = [tuple(v) for v in r.boxes.xywhn.tolist()]
        for gt in boxes:
            total += 1
            found += any(iou(gt, p) >= 0.5 for p in preds)
            if bin_ is None:
                continue
            x, y, bw, bh = gt
            x1, y1, x2, y2 = (x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h
            pad = 0.08 * max(x2 - x1, y2 - y1)
            crop = img[max(0, int(y1 - pad)):min(h, int(y2 + pad)), max(0, int(x1 - pad)):min(w, int(x2 + pad))]
            if crop.size == 0:
                continue
            p = cls.predict(crop, imgsz=224, verbose=False)[0].probs
            read += 1
            right += cls.names[int(p.top1)] == bin_
    det_recall = found / total if total else None
    cls_acc = right / read if read else None
    parts = [v for v in (det_recall, cls_acc) if v is not None]
    return {"det_recall": det_recall, "cls_acc": cls_acc, "stickers": total, "crops": read,
            "score": sum(parts) / len(parts) if parts else None,
            "det_ms": round(1000 * sum(times) / len(times), 1) if times else None}


def fmt(s):
    if not s:
        return "none"
    pct = lambda v: "n/a" if v is None else f"{v:.0%}"
    return (f"score {pct(s['score'])} (detector {pct(s['det_recall'])} of {s['stickers']} stickers, "
            f"classifier {pct(s['cls_acc'])} of {s['crops']} crops, {s['det_ms']} ms/frame)")


# ----------------------------------------------------------------- restart
def restart_bin():
    notes = []
    if subprocess.run(["systemctl", "--user", "cat", "biotag-capture"], capture_output=True).returncode == 0:
        r = subprocess.run(["systemctl", "--user", "restart", "biotag-capture"], capture_output=True, text=True)
        notes.append("restarted the phone app" if r.returncode == 0 else f"could not restart the phone app: {r.stderr.strip()}")
    if subprocess.run(["systemctl", "--user", "cat", "biotag-bin"], capture_output=True).returncode != 0:
        notes.append("no biotag-bin service: restart the bin by hand to use the new engines")
    elif subprocess.run(["systemctl", "--user", "is-active", "--quiet", "biotag-bin"]).returncode != 0:
        notes.append("biotag-bin not running (desktop not logged in?): it uses the new engines when it starts")
    else:
        r = subprocess.run(["systemctl", "--user", "restart", "biotag-bin"], capture_output=True, text=True)
        notes.append("restarted the bin" if r.returncode == 0 else f"could not restart the bin: {r.stderr.strip()}")
    return "; ".join(notes)


def write_report():
    """Full evaluation of the engines now in models/ (scripts/evaluate.py). Never fails the update."""
    say("writing the evaluation report (scripts/evaluate.py, a few minutes) ...")
    try:
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "evaluate.py"), "--real", str(REAL), "--synthetic", "0"],
                           cwd=ROOT, capture_output=True, text=True, timeout=3600)
    except (OSError, subprocess.SubprocessError) as e:
        return f"report: failed ({e})"
    line = next((ln for ln in r.stdout.splitlines() if ln.startswith("report:")), None)
    if r.returncode or not line:
        tail = (r.stderr or r.stdout).strip().splitlines()[-1:] or ["no output"]
        return f"report: failed (exit {r.returncode}: {tail[0]})"
    return line + "  (phone app: /reports)"


def deploy_item():
    """Build and install the item classifier engine if one was sent. Returns a note for the log."""
    pt = INCOMING / "biotag_item.pt"
    if not pt.exists():
        return "no item classifier sent"
    try:
        eng = export(pt, 224)
    except Exception as e:  # never block the sticker models
        say(f"item classifier engine failed: {e}")
        return f"item classifier engine failed: {e}"
    cur = MODELS / "biotag_item.engine"
    if cur.exists():
        PREVIOUS.mkdir(exist_ok=True)
        shutil.copy2(cur, PREVIOUS / cur.name)
    shutil.move(str(eng), cur)
    (MODELS / "deployed").mkdir(exist_ok=True)
    shutil.copy2(pt, MODELS / "deployed" / pt.name)
    say("item classifier updated: models/biotag_item.engine")
    return "item classifier updated"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="keep the new engines even if they score lower")
    ap.add_argument("--eval-only", action="store_true", help="only score the current engines")
    ap.add_argument("--keep-incoming", action="store_true", help="don't delete models/incoming/ afterwards")
    ap.add_argument("--no-report", action="store_true", help="don't write the evaluation report at the end")
    args = ap.parse_args()

    items = test_set()
    say(f"real test photos with a sticker box: {len(items)}")
    cur = {k: MODELS / f"{n}.engine" for k, n in NAMES.items()}
    have_cur = all(p.exists() for p in cur.values())

    if args.eval_only:
        if not have_cur:
            raise SystemExit("no current engines in models/")
        say("current engines: " + fmt(evaluate(cur["det"], cur["cls"], items) if items else None))
        if not args.no_report:
            say(write_report())
        return

    pts = {k: INCOMING / f"{n}.pt" for k, n in NAMES.items()}
    missing = [p.name for p in pts.values() if not p.exists()]
    if missing:
        raise SystemExit(f"nothing to do: models/incoming/ is missing {', '.join(missing)}")

    item_note = deploy_item()
    new = {"det": export(pts["det"], 640), "cls": export(pts["cls"], 224)}
    new_s = evaluate(new["det"], new["cls"], items) if items else None
    old_s = evaluate(cur["det"], cur["cls"], items) if (items and have_cur) else None
    say("new engines:     " + fmt(new_s))
    say("current engines: " + (fmt(old_s) if have_cur else "none installed"))

    if not have_cur:
        keep, why = True, "no engines installed yet"
    elif args.force:
        keep, why = True, "--force"
    elif new_s is None or old_s is None or new_s["score"] is None or old_s["score"] is None:
        keep, why = True, "no labeled test photos to compare on"
    else:
        keep = new_s["score"] >= old_s["score"]
        why = f"new {new_s['score']:.0%} vs current {old_s['score']:.0%}"

    restart = ""
    if keep:
        PREVIOUS.mkdir(exist_ok=True)
        for k, n in NAMES.items():
            if cur[k].exists():
                shutil.copy2(cur[k], PREVIOUS / cur[k].name)
            shutil.move(str(new[k]), cur[k])
        deployed = MODELS / "deployed"
        deployed.mkdir(exist_ok=True)
        for p in pts.values():  # the .pt files the live engines came from
            shutil.copy2(p, deployed / p.name)
        say(f"SWITCHED to the new engines ({why}); old ones are in models/previous/")
        restart = restart_bin()
        say(restart)
    else:
        say(f"KEPT the current engines ({why}); the new models scored lower")
        if item_note.startswith("item classifier updated"):
            restart = restart_bin()
            say(restart)
        for p in new.values():
            p.unlink(missing_ok=True)

    if not args.keep_incoming:
        shutil.rmtree(INCOMING, ignore_errors=True)
    LOG.parent.mkdir(exist_ok=True)
    entry = {"time": datetime.now().isoformat(timespec="seconds"), "switched": keep, "why": why,
             "new": new_s, "current": old_s, "test_photos": len(items), "restart": restart,
             "item": item_note}
    with LOG.open("a") as f:
        f.write(json.dumps(entry) + "\n")
    if not args.no_report:
        entry["report"] = write_report()
        say(entry["report"])
    print("RESULT " + json.dumps(entry), flush=True)


if __name__ == "__main__":
    main()
