#!/usr/bin/env python3
"""
RUN ON THE 3070 PC. Bring the phone app's photos from the Jetson into data/real/.

The phone app runs on the Jetson (systemd user service biotag-capture) and saves
to ~/biotag-data/real there. train_overnight.py runs this first, so every night's
training sees the day's photos.

  1. On the Jetson, prepare_real.py --split-only moves labeled test photos to
     train/val. The split comes from a hash of each file name, so the Jetson and
     this PC always agree and a photo never ends up in two splits.
  2. The Jetson's folder is copied here. Its version of a photo wins: if the same
     file name sits in a different folder here (say needs_box/ here, but labeled
     on the Jetson into test/), the copy here is removed.
  3. photos.csv rows are merged by file name (Jetson rows win; rows only on this
     PC are kept). Photos deleted in the app on the Jetson are not deleted here.

  python scripts/pull_photos_jetson.py
  python scripts/pull_photos_jetson.py --seed   # one-time: copy this PC's data/real to the Jetson
"""
import argparse
import csv
import filecmp
import shutil
import subprocess
import tarfile
from pathlib import Path

from send_to_jetson import ssh_bin

ROOT = Path(__file__).resolve().parent.parent
REAL = ROOT / "data" / "real"
PULL = ROOT / "data" / ".jetson_pull"   # data/* is ignored by git
CSV_NAME = "photos.csv"


def read_csv(path: Path):
    if not path.exists():
        return [], []
    with path.open(newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        return list(r), list(r.fieldnames or [])


def merge_csv(jetson: Path, here: Path):
    j_rows, j_fields = read_csv(jetson)
    h_rows, h_fields = read_csv(here)
    names = {r["file"] for r in j_rows}
    rows = j_rows + [r for r in h_rows if r["file"] not in names]
    fields = j_fields + [f for f in h_fields if f not in j_fields]
    if not fields:
        return 0
    with here.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", restval="")
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def is_photo_file(p: Path):
    """Photos and label files; not photos.csv or placeholders like .keep."""
    return p.is_file() and p.name != CSV_NAME and not p.name.startswith(".")


def merge_files(src: Path, dst_root: Path):
    here = {}
    for p in dst_root.rglob("*"):
        if is_photo_file(p):
            here.setdefault(p.name, []).append(p)
    new = updated = moved = 0
    for p in sorted(src.rglob("*")):
        if not is_photo_file(p):
            continue
        dst = dst_root / p.relative_to(src)
        for other in here.get(p.name, []):
            if other != dst and other.exists():
                other.unlink()
                moved += 1
        if not dst.exists():
            new += 1
        elif filecmp.cmp(p, dst, shallow=False):
            continue
        else:
            updated += 1
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst)
    return new, updated, moved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="biotag")
    ap.add_argument("--user", default="biotag")
    ap.add_argument("--repo", default="~/repos/BioTag/biotag-vision", help="repo folder on the Jetson")
    ap.add_argument("--dir", default="~/biotag-data/real", help="the phone app's photo folder on the Jetson")
    ap.add_argument("--seed", action="store_true", help="copy this PC's data/real to the Jetson (only if it has none)")
    args = ap.parse_args()

    ssh = ssh_bin("ssh")
    target = f"{args.user}@{args.host}"
    opts = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=30"]

    if args.seed:
        check = subprocess.run([ssh, *opts, target, f"test -e {args.dir}/{CSV_NAME}"])
        if check.returncode == 0:
            raise SystemExit(f"{args.dir} on the Jetson already has photos; not overwriting them")
        print(f"copying {REAL} to {target}:{args.dir} ...", flush=True)
        recv = subprocess.Popen([ssh, *opts, target, f"mkdir -p {args.dir} && tar -C {args.dir} -xf -"],
                                stdin=subprocess.PIPE)
        with tarfile.open(fileobj=recv.stdin, mode="w|") as tar:
            for p in sorted(REAL.iterdir()):
                tar.add(p, arcname=p.name)
        recv.stdin.close()
        raise SystemExit(recv.wait())

    print(f"splitting labeled photos on {target} ...", flush=True)
    split = (f"cd {args.repo} && PY=.venv/bin/python; [ -x $PY ] || PY=python3; "
             f"$PY scripts/prepare_real.py --real {args.dir} --split-only")
    if subprocess.run([ssh, *opts, target, split]).returncode != 0:
        raise SystemExit("the split on the Jetson failed")

    print("copying photos from the Jetson ...", flush=True)
    shutil.rmtree(PULL, ignore_errors=True)
    PULL.mkdir(parents=True)
    send = subprocess.Popen([ssh, *opts, target, f"tar -C {args.dir} -cf - ."], stdout=subprocess.PIPE)
    with tarfile.open(fileobj=send.stdout, mode="r|") as tar:
        tar.extractall(PULL, filter="data")
    if send.wait() != 0:
        raise SystemExit("copying from the Jetson failed")

    REAL.mkdir(parents=True, exist_ok=True)
    new, updated, moved = merge_files(PULL, REAL)
    rows = merge_csv(PULL / CSV_NAME, REAL / CSV_NAME)
    shutil.rmtree(PULL, ignore_errors=True)
    print(f"photos from the Jetson: {new} new, {updated} updated, {moved} moved to a new folder; "
          f"photos.csv has {rows} rows")


if __name__ == "__main__":
    main()
