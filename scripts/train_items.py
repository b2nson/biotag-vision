#!/usr/bin/env python3
"""
Train the ITEM classifier: looks at the whole camera frame (no BioTag needed)
and says which bin the item belongs in, or "empty" when no item is there.

run_bin.py uses it only when the detector finds no BioTag:
  QR code -> sticker classifier -> ITEM classifier -> landfill if unsure.

Photos it trains on (all optional, but it needs at least two bins):
  data/no_tag_public/<bin>/   public datasets (scripts/sort_public_datasets.py)
  data/real/no_tag/<bin>/     phone app photos marked "No tag"   (weighted up: same cameras as the bin)
  data/real/empty/            empty scan area (scripts/capture_empty.py) -> class "empty"

The public photos are unbalanced (about 2/3 recycle), so each class is capped
at --max-per-class and smaller classes are repeated up to --min-per-class.
Classes: compost, landfill, recycle, empty.

  python scripts/train_items.py                       # 40 epochs
  python scripts/train_items.py --hours 0.5 --device 0
  python scripts/train_items.py --prepare-only        # just build data/items/

Writes models/biotag_item.pt. data/items/ is rebuilt each run (gitignored).
"""
import argparse
import os
import random
import shutil
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BINS = ("compost", "landfill", "recycle")
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def images(d: Path):
    return sorted(p for p in d.rglob("*") if p.suffix.lower() in EXTS) if d.exists() else []


def link(src: Path, dst: Path):
    """Hard link (no extra disk space), copy if the file system can't."""
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def gather(public: Path, real: Path):
    """class -> list of (path, is_real_photo)"""
    pools = {}
    for b in BINS:
        pools[b] = [(p, False) for p in images(public / b)] + [(p, True) for p in images(real / "no_tag" / b)]
    pools["empty"] = [(p, True) for p in images(real / "empty")]
    return {k: v for k, v in pools.items() if v}


def build(pools, out: Path, val_frac, max_per, min_per, real_weight, seed):
    rng = random.Random(seed)
    if out.exists():
        shutil.rmtree(out)
    counts = {}
    for cls, items in pools.items():
        items = items[:]
        rng.shuffle(items)
        n_val = min(150, max(1, int(len(items) * val_frac))) if len(items) > 1 else 0
        val, train = items[:n_val], items[n_val:]
        # cap the big public classes; real photos are always kept
        real_t = [p for p, r in train if r]
        pub_t = [p for p, r in train if not r][:max(0, max_per - len(real_t) * real_weight)]
        train_list = real_t * real_weight + pub_t
        while train_list and len(train_list) < min_per:  # repeat small classes (augmentation varies them)
            train_list += train_list[:min_per - len(train_list)]
        for split, lst in (("train", train_list), ("val", [p for p, _ in val])):
            d = out / split / cls
            d.mkdir(parents=True, exist_ok=True)
            seen = Counter()
            for p in lst:
                seen[p] += 1
                rep = f"_r{seen[p]}" if seen[p] > 1 else ""
                link(p, d / f"{p.parent.name}_{p.stem}{rep}{p.suffix.lower()}")
        counts[cls] = (len(train_list), len(val), sum(r for _, r in items))
    return counts


def score(model_path: Path, val_dir: Path, imgsz, device):
    from ultralytics import YOLO
    m = YOLO(str(model_path))
    conf = {}
    files = [(p, p.parent.name) for p in images(val_dir)]
    for i in range(0, len(files), 64):
        batch = files[i:i + 64]
        for (p, truth), r in zip(batch, m.predict([str(p) for p, _ in batch], imgsz=imgsz,
                                                  device=device, verbose=False)):
            conf[(truth, m.names[int(r.probs.top1)])] = conf.get((truth, m.names[int(r.probs.top1)]), 0) + 1
    names = [m.names[i] for i in sorted(m.names)]
    print("\nvalidation photos (rows = truth, columns = model's answer):")
    print(f"{'':>10}" + "".join(f"{n:>10}" for n in names) + "   accuracy")
    for t in names:
        row = [conf.get((t, g), 0) for g in names]
        tot = sum(row)
        acc = f"{row[names.index(t)] / tot:.0%}" if tot else "-"
        print(f"{t:>10}" + "".join(f"{v:>10}" for v in row) + f"   {acc}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--public", default=str(ROOT / "data" / "no_tag_public"))
    ap.add_argument("--real", default=str(ROOT / "data" / "real"))
    ap.add_argument("--out", default=str(ROOT / "data" / "items"))
    ap.add_argument("--model", default="yolo26n-cls.pt", help="yolo26n-cls.pt (small) or yolo26s-cls.pt (medium)")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--hours", type=float, default=None, help="train for this long (overrides --epochs)")
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--max-per-class", type=int, default=900)
    ap.add_argument("--min-per-class", type=int, default=400)
    ap.add_argument("--real-weight", type=int, default=5, help="each phone/camera photo counts this many times")
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prepare-only", action="store_true")
    args = ap.parse_args()

    pools = gather(Path(args.public), Path(args.real))
    bins_found = [b for b in BINS if b in pools]
    if len(bins_found) < 2:
        print("item classifier: not enough no-tag photos (need at least two bins). "
              "Run scripts/sort_public_datasets.py or take 'No tag' photos in the phone app. Skipping.")
        return
    if "empty" not in pools:
        print("WARNING: no data/real/empty/ frames. Without an 'empty' class run_bin.py only uses the "
              "item classifier with --trigger (break-beam). Run scripts/capture_empty.py to fix.")
    out = Path(args.out)
    lock = out.with_name(out.name + ".lock")
    if lock.exists():
        try:
            pid = int(lock.read_text())
            os.kill(pid, 0)  # still running?
            raise SystemExit(f"another train_items.py (pid {pid}) is using {out}/; wait for it or stop it first")
        except (ValueError, ProcessLookupError, PermissionError, OSError):
            pass  # stale lock from a run that died
    lock.write_text(str(os.getpid()))
    try:
        run(args, pools, out)
    finally:
        lock.unlink(missing_ok=True)


def run(args, pools, out):
    counts = build(pools, out, args.val, args.max_per_class, args.min_per_class, args.real_weight, args.seed)
    print(f"built {out}/")
    print(f"{'class':>10} {'train':>7} {'val':>6} {'own photos':>11}")
    for c, (t, v, r) in counts.items():
        print(f"{c:>10} {t:>7} {v:>6} {r:>11}")
    if args.prepare_only:
        return

    from ultralytics import YOLO
    model = YOLO(args.model)
    model.train(
        data=str(out.resolve()), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, device=args.device,
        workers=args.workers, project=str(ROOT / "runs"), name="biotag_item", exist_ok=True, time=args.hours,
        patience=args.patience, fliplr=0.5, degrees=15, hsv_v=0.4, scale=0.5, erasing=0.25,
    )
    dst = ROOT / "models" / "biotag_item.pt"
    dst.parent.mkdir(exist_ok=True)
    shutil.copy(Path(model.trainer.save_dir) / "weights" / "best.pt", dst)
    print(f"saved {dst.relative_to(ROOT)}")
    score(dst, out / "val", args.imgsz, args.device)


if __name__ == "__main__":
    main()
