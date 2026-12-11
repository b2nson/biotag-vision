#!/usr/bin/env python3
"""
Get real photos ready for training. Run it before training (train_overnight.py
does it for you).

1. Split: labeled photos in data/real/images/test/ (from the phone app) are
   moved to train/ or val/, about 65% / 15%; the other ~20% stay as test.
   Which photo goes where comes from a hash of its file name, so running this
   again never moves a photo twice and the test set stays the same photos.
   Photos without a label file (no sticker box) are left alone.

2. Detector negatives: photos marked "No tag" (data/real/no_tag/<bin>/) are
   linked into data/det_neg/images/{train,val}/ with empty label files, so the
   detector also learns from real photos of things that are NOT BioTags (green
   packaging, other labels, ...). They are split by the same file-name hash as
   above; the ~20% that land in "test" are kept out, so scripts/evaluate.py can
   still score false alarms on photos the detector never saw.

3. Classifier crops: every sticker box in data/real/images/{train,val} is
   cropped (same padding as the bin's app) and written into data/cls/<split>/<bin>/
   as real_*.jpg, repeated --repeat times so a few real photos still count next
   to thousands of synthetic crops. Test crops go to data/cls_real_test/<bin>/
   and are only used for scoring by train_classifier.py.

The bin of each photo comes from data/real/photos.csv, or else from the start of
its file name (recycle_..., compost_..., landfill_...).

Examples:
  python scripts/prepare_real.py             # split + crops
  python scripts/prepare_real.py --dry-run   # show what would happen
  python scripts/prepare_real.py --no-split  # only rebuild the crops and negatives
"""
import argparse
import csv
import hashlib
import os
import shutil
from collections import Counter
from pathlib import Path

import cv2

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def bucket(name: str) -> float:
    """Stable number in [0, 1) from a file name."""
    return int(hashlib.sha1(name.encode()).hexdigest()[:8], 16) / 0x100000000


def read_rows(path: Path):
    if not path.exists():
        return [], []
    with path.open(newline="") as f:
        r = csv.DictReader(f)
        return list(r), r.fieldnames or []


def write_rows(path: Path, rows, fields):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", restval="")
        w.writeheader()
        w.writerows(rows)


def images(d: Path):
    return sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXTS) if d.exists() else []


def split_test(real: Path, rows, train_frac, val_frac, dry):
    moved = Counter()
    by_file = {r["file"]: r for r in rows if r.get("split") == "test"}
    for img in images(real / "images" / "test"):
        lbl = real / "labels" / "test" / (img.stem + ".txt")
        if not lbl.exists() or img.name.startswith("unlabeled_"):
            continue
        to = split_of(img.name, train_frac, val_frac)
        if to == "test":
            continue
        moved[to] += 1
        if dry:
            continue
        for kind, src in (("labels", lbl), ("images", img)):  # label first: autolabel --watch never races
            dst = real / kind / to / src.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            src.replace(dst)
        if img.name in by_file:
            by_file[img.name]["split"] = to
    return moved


def split_of(name: str, train_frac=0.65, val_frac=0.15):
    """train / val / test for a photo, from its file name. Same rule as split_test()."""
    b = bucket(name)
    return "train" if b < train_frac else "val" if b < train_frac + val_frac else "test"


def link(src: Path, dst: Path):
    """Hard link (no extra disk space), copy if the file system can't."""
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def make_negatives(real: Path, out: Path, by_file, train_frac, val_frac, repeat, human_only):
    """Link no-tag photos into a detector dataset with empty labels (background images)."""
    shutil.rmtree(out, ignore_errors=True)
    made, skipped = Counter(), 0
    for img in sorted((real / "no_tag").rglob("*")):
        if img.suffix.lower() not in IMG_EXTS:
            continue
        if human_only and by_file.get(img.name, {}).get("source") == "greenpt":
            skipped += 1
            continue
        split = split_of(img.name, train_frac, val_frac)
        made[split] += 1
        if split == "test":
            continue
        for r in range(repeat if split == "train" else 1):
            stem = f"neg_{img.stem}_{r}"
            for kind in ("images", "labels"):
                (out / kind / split).mkdir(parents=True, exist_ok=True)
            link(img, out / "images" / split / f"{stem}{img.suffix.lower()}")
            (out / "labels" / split / f"{stem}.txt").write_text("")
    return made, skipped


def bin_of(img: Path, bins, by_file):
    row = by_file.get(img.name)
    if row and row.get("bin") in bins:
        return row["bin"]
    for b in bins:
        if img.name.lower().startswith(b + "_"):
            return b
    return None


def make_crops(real: Path, cls: Path, test_out: Path, bins, by_file, repeat, dry):
    made, skipped = Counter(), []
    if not dry:
        for split in ("train", "val"):
            for b in bins:
                d = cls / split / b
                d.mkdir(parents=True, exist_ok=True)
                for old in d.glob("real_*.jpg"):
                    old.unlink()
        shutil.rmtree(test_out, ignore_errors=True)

    for split in ("train", "val", "test"):
        for img_path in images(real / "images" / split):
            lbl = real / "labels" / split / (img_path.stem + ".txt")
            b = bin_of(img_path, bins, by_file)
            if not lbl.exists() or b is None:
                if b is None and lbl.exists():
                    skipped.append(img_path.name)
                continue
            img = None if dry else cv2.imread(str(img_path))
            for k, line in enumerate(lbl.read_text().split("\n")):
                parts = line.split()
                if len(parts) != 5:
                    continue
                made[(split, b)] += 1
                if dry:
                    continue
                h, w = img.shape[:2]
                x, y, bw, bh = (float(v) for v in parts[1:])
                x1, y1, x2, y2 = (x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h
                pad = 0.08 * max(x2 - x1, y2 - y1)
                crop = img[max(0, int(y1 - pad)):min(h, int(y2 + pad)), max(0, int(x1 - pad)):min(w, int(x2 + pad))]
                if crop.size == 0:
                    continue
                if split == "test":
                    d = test_out / b
                    d.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(d / f"{img_path.stem}_{k}.jpg"), crop)
                else:
                    for r in range(repeat):
                        cv2.imwrite(str(cls / split / b / f"real_{img_path.stem}_{k}_{r}.jpg"), crop)
    return made, skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", default="data/real")
    ap.add_argument("--cls", default="data/cls", help="classifier dataset from make_synthetic.py")
    ap.add_argument("--test-out", default="data/cls_real_test")
    ap.add_argument("--train", type=float, default=0.65, help="share of labeled test photos moved to train")
    ap.add_argument("--val", type=float, default=0.15, help="share moved to val (the rest stay test)")
    ap.add_argument("--repeat", type=int, default=10, help="copies of each real crop in the classifier data")
    ap.add_argument("--neg-out", default="data/det_neg", help="detector negatives (no-tag photos, empty labels)")
    ap.add_argument("--neg-repeat", type=int, default=3, help="copies of each no-tag photo in the detector's train set")
    ap.add_argument("--neg-human-only", action="store_true",
                    help="leave out no-tag photos labeled only by GreenPT (in case one hides a missed sticker)")
    ap.add_argument("--no-split", action="store_true", help="don't move photos, only rebuild the crops")
    ap.add_argument("--split-only", action="store_true",
                    help="only move photos, no crops (the Jetson runs this on the phone app's photos)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    real, cls = Path(args.real), Path(args.cls)
    csv_path = real / "photos.csv"
    rows, fields = read_rows(csv_path)
    bins_txt = cls / "bins.txt"
    bins = bins_txt.read_text().split() if bins_txt.exists() else ["compost", "landfill", "recycle"]

    if not args.no_split:
        moved = split_test(real, rows, args.train, args.val, args.dry_run)
        print(f"split: {moved['train']} test photos -> train, {moved['val']} -> val")
        if rows and not args.dry_run and (moved["train"] or moved["val"]):
            write_rows(csv_path, rows, fields)

    if args.split_only:
        return
    if args.dry_run:
        print("dry run: nothing was changed (classifier crops are rebuilt after the split on a real run)")
        return
    by_file = {r["file"]: r for r in rows}
    neg, neg_skipped = make_negatives(real, Path(args.neg_out), by_file, args.train, args.val,
                                      args.neg_repeat, args.neg_human_only)
    print(f"detector negatives (no-tag photos): train {neg['train']} (x{args.neg_repeat} copies each), "
          f"val {neg['val']}, held out for testing {neg['test']}"
          + (f", {neg_skipped} GreenPT-only left out" if neg_skipped else ""))
    made, skipped = make_crops(real, cls, Path(args.test_out), bins, by_file, args.repeat, args.dry_run)
    for split in ("train", "val", "test"):
        line = "  ".join(f"{b} {made[(split, b)]}" for b in bins)
        extra = f"  (x{args.repeat} copies each)" if split != "test" else "  (scored only)"
        print(f"real sticker crops, {split:<5}: {line}{extra}")
    if skipped:
        print(f"skipped {len(skipped)} photo(s) with no known bin: {', '.join(skipped[:5])}"
              + (" ..." if len(skipped) > 5 else ""))


if __name__ == "__main__":
    main()
