#!/usr/bin/env python3
"""
Save frames of the scan area with NO item in it, for the item classifier's
"empty" class (scripts/train_items.py).

Without this class the item classifier would put every frame in some bin,
because it has never seen "nothing there". Capture on the camera the bin really
uses, mounted where it will be, and include what the camera sees between items:
the empty background, hands, arms, people walking past, lights on and off.
Vary it while this runs.

  python scripts/capture_empty.py                       # USB camera 0, 300 frames
  python scripts/capture_empty.py --source usb --count 400
  python scripts/capture_empty.py --every 0.3 --no-display

Saves data/real/empty/empty_<camera>_<time>.jpg (640 px wide, tracked by git so the
training PC gets them with git pull). Keys: q / Esc stop, space pause.
"""
import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
from run_bin import CSI_HELP, is_csi, open_source  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="usb (first USB webcam), USB camera index, csi / csi:<sensor-id>, or a video file")
    ap.add_argument("--flip", type=int, default=0, help="CSI only: 2 rotates 180 degrees")
    ap.add_argument("--count", type=int, default=300, help="frames to save")
    ap.add_argument("--every", type=float, default=0.5, help="seconds between saved frames")
    ap.add_argument("--out", default=str(ROOT / "data" / "real" / "empty"))
    ap.add_argument("--no-display", action="store_true")
    args = ap.parse_args()

    csi = is_csi(args.source)
    cap, still = open_source(args.source, 1280, 720, 30, args.flip)
    if still or not cap.isOpened():
        raise SystemExit(CSI_HELP if csi else f"could not open camera {args.source}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = "csi" if csi else f"cam{args.source}" if args.source.isdigit() else Path(args.source).stem
    print(f"saving {args.count} frames to {out}/ every {args.every}s. Keep items OUT of view.")

    saved, last, paused = 0, 0.0, False
    while saved < args.count:
        ok, frame = cap.read()
        if not ok:
            break
        now = time.time()
        if not paused and now - last >= args.every:
            h, w = frame.shape[:2]
            small = cv2.resize(frame, (640, int(h * 640 / w)), interpolation=cv2.INTER_AREA)
            name = f"empty_{tag}_{datetime.now():%Y%m%d_%H%M%S_%f}"[:-3] + ".jpg"
            cv2.imwrite(str(out / name), small, [cv2.IMWRITE_JPEG_QUALITY, 88])
            saved, last = saved + 1, now
        if not args.no_display:
            view = frame.copy()
            msg = "PAUSED (space)" if paused else f"EMPTY scene: {saved}/{args.count}  keep items out of view"
            cv2.putText(view, msg, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 3)
            cv2.imshow("capture empty", view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                paused = not paused
        elif saved and saved % 50 == 0 and now == last:
            print(f"  {saved}/{args.count}")
    cap.release()
    cv2.destroyAllWindows()
    total = len(list(out.glob("*.jpg")))
    print(f"saved {saved} frames this run; {total} empty frames in {out}/")


if __name__ == "__main__":
    main()
