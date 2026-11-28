#!/usr/bin/env python3
"""
Draft YOLO label files for real photos using the current detector.

For every image in data/real/images/{train,val,test} that has no matching
data/real/labels/{train,val,test}/<name>.txt, run models/biotag_det.pt and write
its boxes as a label file. With --watch it keeps running and labels new
photos as soon as you paste them in.

These are DRAFTS from the model you are trying to improve. Check each one
(especially the class number) before training:
  0 biotag_clean   1 biotag_occluded   2 biotag_stained   3 biotag_damaged

Photos where nothing is found get no label file and are listed so you can
label them by hand. Existing label files are never touched unless --overwrite.

Examples:
  python scripts/autolabel.py             # label what's there now, then exit
  python scripts/autolabel.py --watch     # keep watching for new photos
  python scripts/autolabel.py --conf 0.4  # stricter
"""
import argparse
import time
from pathlib import Path

from ultralytics import YOLO

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")


def label_path(img: Path, real: Path) -> Path:
    split = img.parent.name
    return real / "labels" / split / (img.stem + ".txt")


def pending(real: Path, overwrite: bool):
    for split in SPLITS:
        d = real / "images" / split
        if not d.exists():
            continue
        for img in sorted(d.iterdir()):
            if img.suffix.lower() in IMG_EXTS and (overwrite or not label_path(img, real).exists()):
                yield img


def is_settled(img: Path, wait: float = 0.5) -> bool:
    """Skip files that are still being copied in."""
    try:
        a = img.stat().st_size
        time.sleep(wait)
        return a > 0 and a == img.stat().st_size
    except FileNotFoundError:
        return False


def label_one(model, img: Path, real: Path, conf: float, imgsz: int, device) -> str:
    r = model(str(img), conf=conf, imgsz=imgsz, device=device, verbose=False)[0]
    names = r.names
    if len(r.boxes) == 0:
        return f"  ??  {img.name}: nothing found, label by hand"
    lines, desc = [], []
    for b in r.boxes:
        c = int(b.cls)
        x, y, w, h = b.xywhn[0].tolist()
        lines.append(f"{c} {x:.4f} {y:.4f} {w:.4f} {h:.4f}")
        desc.append(f"{names[c]} {float(b.conf):.2f}")
    out = label_path(img, real)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    return f"  ok  {img.name} -> {out.name}: {', '.join(desc)}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", default="data/real")
    ap.add_argument("--model", default="models/biotag_det.pt")
    ap.add_argument("--conf", type=float, default=0.25, help="minimum confidence to keep a box")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None, help="0 for GPU, cpu, or empty for auto")
    ap.add_argument("--watch", action="store_true", help="keep running and label new photos")
    ap.add_argument("--interval", type=float, default=2.0, help="seconds between checks in --watch")
    ap.add_argument("--overwrite", action="store_true", help="replace existing label files")
    args = ap.parse_args()

    real = Path(args.real)
    for split in SPLITS:
        (real / "images" / split).mkdir(parents=True, exist_ok=True)
        (real / "labels" / split).mkdir(parents=True, exist_ok=True)

    model = YOLO(args.model)
    tried = set()  # images with no detection, so --watch doesn't retry them forever
    if args.watch:
        print(f"watching {real / 'images'}/{{train,val,test}}  (Ctrl+C to stop)")
    try:
        while True:
            for img in pending(real, args.overwrite):
                if img in tried or not is_settled(img):
                    continue
                msg = label_one(model, img, real, args.conf, args.imgsz, args.device)
                print(msg)
                if msg.lstrip().startswith("??") or args.overwrite:
                    tried.add(img)
            if not args.watch:
                break
            time.sleep(args.interval)
    except KeyboardInterrupt:
        pass
    print("done - review the drafts before training")


if __name__ == "__main__":
    main()
