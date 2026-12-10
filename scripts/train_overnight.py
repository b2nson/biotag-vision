#!/usr/bin/env python3
"""Make fresh synthetic data, add the real photos, then train detector, sticker classifier and item
classifier (items with no BioTag), finishing by 6 AM."""
import ctypes
import datetime as dt
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
Path("logs").mkdir(exist_ok=True)
LOG = open("logs/train_overnight.log", "a", encoding="utf-8")


def say(msg):
    line = f"[{dt.datetime.now():%H:%M:%S}] {msg}"
    print(line, flush=True)
    LOG.write(line + "\n")
    LOG.flush()


def run(*args):
    say("running: " + " ".join(args))
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    p = subprocess.Popen([sys.executable, *args], stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, env=env)
    for raw in p.stdout:
        text = raw.decode("utf-8", "replace")
        sys.stdout.buffer.write(raw)
        sys.stdout.flush()
        LOG.write(text)
        LOG.flush()
    if p.wait():
        say(f"FAILED (exit {p.returncode}): {args[0]}")
        sys.exit(p.returncode)


def run_soft(*args):
    """Like run(), but a failure is only logged: the night's training goes on."""
    say("running: " + " ".join(args))
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    p = subprocess.Popen([sys.executable, *args], stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, env=env)
    for raw in p.stdout:
        sys.stdout.buffer.write(raw)
        sys.stdout.flush()
        LOG.write(raw.decode("utf-8", "replace"))
        LOG.flush()
    return p.wait()


def hours_until(t):
    return (t - dt.datetime.now()).total_seconds() / 3600


if os.name == "nt":  # keep the PC awake while this runs
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)

import torch
if not torch.cuda.is_available():
    say("FAILED: PyTorch cannot see the GPU")
    sys.exit(1)
say(f"GPU: {torch.cuda.get_device_name(0)}")

now = dt.datetime.now()
end = now.replace(hour=6, minute=0, second=0, microsecond=0)
if end <= now:
    end += dt.timedelta(days=1)
if hours_until(end) > 8:
    say("FAILED: started too long before 6 AM (or just after it)")
    sys.exit(1)

run("scripts/make_synthetic.py", "--n", "20000")
# The phone app runs on the Jetson: bring today's photos over first.
if run_soft("scripts/pull_photos_jetson.py"):
    say("JETSON: could not pull the phone app's photos; training on the photos already here")
run("scripts/prepare_real.py")  # real phone photos -> train/val + classifier crops

# leave about 50 min for the sticker classifier, 30 for the item classifier and 10 of slack
det_hours = hours_until(end) - 1.5
if det_hours < 0.25:
    say("FAILED: not enough time left before 6 AM")
    sys.exit(1)
run("scripts/train_detector.py", "--device", "0", "--hours", f"{det_hours:.2f}", "--patience", "0")
cls_hours = max(0.1, min(0.75, hours_until(end) - 0.65))
run("scripts/train_classifier.py", "--device", "0", "--hours", f"{cls_hours:.2f}", "--patience", "0")
say("DONE: models/biotag_det.pt and models/biotag_cls.pt are ready")
# Item classifier (no BioTag): needs data/no_tag_public/ and/or the phone app's "No tag" photos.
# A failure here keeps the night's sticker models.
item_hours = max(0.1, min(0.5, hours_until(end) - 0.15))
if run_soft("scripts/train_items.py", "--device", "0", "--hours", f"{item_hours:.2f}", "--patience", "0"):
    say("ITEM: item classifier training failed; the sticker models above are fine")

# Score the new models on the real photos: report in reports/, one line in reports/history.csv.
if run_soft("scripts/evaluate.py", "--device", "0"):
    say("EVAL: evaluation failed; the models above are fine")

# Hand the new models to the Jetson: it builds TensorRT engines, tests them on the
# real test photos and only switches the bin over if they're at least as good.
# A failure here never undoes the training above.
rc = run_soft("scripts/send_to_jetson.py")
say("JETSON: updated" if rc == 0 else f"JETSON: hand-off failed (exit {rc}); models are still on this PC")
