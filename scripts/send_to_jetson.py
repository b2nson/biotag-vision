#!/usr/bin/env python3
"""
RUN ON THE 3070 PC. Send freshly trained models to the Jetson and let it build
TensorRT engines, test them and switch the bin over (scripts/update_models_jetson.py).
train_overnight.py runs this after training; you can also run it by hand.

Needs: Tailscale up on both machines and this PC's SSH key in the Jetson's
~/.ssh/authorized_keys (no password prompt).

  python scripts/send_to_jetson.py
  python scripts/send_to_jetson.py --force      # switch even if the new models score lower
  python scripts/send_to_jetson.py --host biotag --user biotag --repo ~/repos/BioTag/biotag-vision
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = ["models/biotag_det.pt", "models/biotag_cls.pt", "models/bins.txt"]
OPTIONAL = ["models/biotag_item.pt"]  # item classifier, sent when it has been trained


def ssh_bin(name):
    p = shutil.which(name)
    win = Path(r"C:\Windows\System32\OpenSSH") / f"{name}.exe"  # uses C:\Users\<you>\.ssh\id_ed25519
    return str(win) if win.exists() else p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="biotag", help="the Jetson's Tailscale name")
    ap.add_argument("--user", default="biotag")
    ap.add_argument("--repo", default="~/repos/BioTag/biotag-vision", help="repo folder on the Jetson")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    ssh, scp = ssh_bin("ssh"), ssh_bin("scp")
    if not ssh or not scp:
        raise SystemExit("ssh/scp not found (install the Windows OpenSSH client)")
    target = f"{args.user}@{args.host}"
    opts = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=30"]

    missing = [f for f in FILES if not (ROOT / f).exists()]
    if missing:
        raise SystemExit(f"missing {', '.join(missing)}: train first")

    print(f"checking {target} ...", flush=True)
    if subprocess.run([ssh, *opts, target, "true"]).returncode != 0:
        raise SystemExit(f"cannot reach {target} without a password (is the Jetson on and on Tailscale?)")

    repo = args.repo
    subprocess.run([ssh, *opts, target, f"mkdir -p {repo}/models/incoming"], check=True)
    print("copying models ...", flush=True)
    subprocess.run([scp, *opts, "-q", *[str(ROOT / f) for f in FILES + OPTIONAL if (ROOT / f).exists()], f"{target}:{repo}/models/incoming/"], check=True)

    # Update the Jetson's code (and real test photos) if it can fast-forward; never touch its local edits.
    remote = (f"cd {repo} && (git pull --ff-only --autostash -q 2>&1 | tail -2 || true) && "
              f"PY=.venv/bin/python; [ -x $PY ] || PY=python3; "
              f"$PY scripts/update_models_jetson.py{' --force' if args.force else ''}")
    print("building and testing engines on the Jetson (10-20 min) ...", flush=True)
    r = subprocess.run([ssh, *opts, target, remote])
    sys.exit(r.returncode)


if __name__ == "__main__":
    main()
