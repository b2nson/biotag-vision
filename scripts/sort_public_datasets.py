#!/usr/bin/env python3
"""
Sort public waste datasets (photos with no BioTag) into bin folders.

    data/no_tag_public/<bin>/<dataset>_<class>_<file>

That's the same <bin>/ layout as data/real/no_tag/ from the phone app, so an item
classifier can train on either or both. The sticker models never use these photos.
The folder is gitignored (data/*), so the images stay out of the repo.

Download and unzip a dataset first, then point --src at the unzipped folder:
  python scripts/sort_public_datasets.py realwaste --src data/downloads/realwaste
  python scripts/sort_public_datasets.py trashnet  --src data/downloads/trashnet

Class folders are found anywhere under --src by name (case and spaces/_/- don't
matter). Every copied image is logged in data/no_tag_public/sources.csv.
Re-running skips files already copied.
"""
import argparse
import csv
import re
import shutil
import sys
from pathlib import Path

# dataset -> {class folder name: bin}
MAPS = {
    # RealWaste (UCI #908): 9 classes
    "realwaste": {
        "cardboard": "recycle", "glass": "recycle", "metal": "recycle",
        "paper": "recycle", "plastic": "recycle",
        "food organics": "compost", "vegetation": "compost",
        "miscellaneous trash": "landfill", "textile trash": "landfill",
    },
    # TrashNet (garythung/trashnet, dataset-resized): 6 classes
    "trashnet": {
        "cardboard": "recycle", "glass": "recycle", "metal": "recycle",
        "paper": "recycle", "plastic": "recycle",
        "trash": "landfill",
    },
}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def norm(name: str) -> str:
    return re.sub(r"[\s_\-]+", " ", name).strip().lower()


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=sorted(MAPS))
    ap.add_argument("--src", required=True, help="unzipped dataset folder")
    ap.add_argument("--out", default="data/no_tag_public")
    args = ap.parse_args()

    mapping, src, out = MAPS[args.dataset], Path(args.src), Path(args.out)
    found = {}  # class -> folder
    for d in sorted(p for p in src.rglob("*") if p.is_dir()):
        key = norm(d.name)
        if key in mapping and key not in found and any(f.suffix.lower() in IMAGE_EXT for f in d.iterdir()):
            found[key] = d
    missing = sorted(set(mapping) - set(found))
    if not found:
        print(f"no {args.dataset} class folders under {src}")
        return 1
    if missing:
        print("warning: class folders not found:", ", ".join(missing))

    log = out / "sources.csv"
    out.mkdir(parents=True, exist_ok=True)
    new_log = not log.exists()
    counts = {}
    with open(log, "a", newline="") as fh:
        w = csv.writer(fh)
        if new_log:
            w.writerow(["file", "bin", "dataset", "class", "source_path"])
        for key, d in sorted(found.items()):
            bin_ = mapping[key]
            (out / bin_).mkdir(exist_ok=True)
            n = 0
            for f in sorted(d.iterdir()):
                if f.suffix.lower() not in IMAGE_EXT or not f.is_file():
                    continue
                name = f"{args.dataset}_{slug(key)}_{f.name}"
                dst = out / bin_ / name
                if dst.exists():
                    continue
                shutil.copy2(f, dst)
                w.writerow([f"{bin_}/{name}", bin_, args.dataset, key, str(f.relative_to(src))])
                n += 1
            counts[(bin_, key)] = n
            print(f"{key:22s} -> {bin_:9s} {n:5d} new")

    print("\nimages per bin in", out)
    for b in sorted({p.name for p in out.iterdir() if p.is_dir()}):
        print(f"  {b:9s} {sum(1 for f in (out / b).iterdir() if f.suffix.lower() in IMAGE_EXT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
