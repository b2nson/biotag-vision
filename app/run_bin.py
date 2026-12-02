#!/usr/bin/env python3
"""
BioTag smart-bin runtime for the Jetson Orin Nano

Pipeline per frame:
  camera -> YOLO26 detector (find tag + condition)
         -> try to decode the tag (QR / Data Matrix)     -> "TAG" decision
         -> else small classifier reads the tag crop     -> "AI" decision
         -> no tag at all: item classifier looks at the whole frame -> "ITEM" decision
                                                         (or "empty": nothing to sort)
         -> else / low confidence                        -> LANDFILL ("when in doubt, throw it out")
  -> show everything on the screen
  -> send one byte to the ESP32 ('R' recycle, 'C' compost, 'T' trash/landfill) to open the lid
  -> append the event to logs/scan_events.csv

Run (on the Jetson, after export_trt.py):
  python app/run_bin.py --det models/biotag_det.engine --cls models/biotag_cls.engine --fullscreen
  python app/run_bin.py ... --serial /dev/ttyUSB0            # drive the ESP32
  python app/run_bin.py ... --serial /dev/ttyUSB0 --trigger  # only decide when the ESP32 says the beam broke
  python app/run_bin.py ... --source usb                     # first USB webcam, whatever /dev/videoN it got
  python app/run_bin.py ... --source csi                     # Pi Camera v2 (IMX219) on CAM0; csi:1 for CAM1
  python app/run_bin.py ... --source csi --flip 2            # camera mounted upside down
  python app/run_bin.py ... --source csi --servo             # recycle lid servo on Jetson pin 33, no ESP32
Test on a laptop with the .pt files and a video/image instead of a camera:
  python app/run_bin.py --det models/biotag_det.pt --cls models/biotag_cls.pt --source test.mp4
The item classifier (models/biotag_item.*, scripts/train_items.py) is picked up
automatically when it sits next to --cls with the same file type; --no-item turns it off.
--item-boxes yolo26s.pt draws a box around each item (with or without a BioTag) and picks a bin per box.
Keys: q / Esc quit, r reset counters, f toggle fullscreen.
"""
import argparse
import atexit
import csv
import json
import sys
import time
from collections import Counter, deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

try:  # second QR decoder, much better on blurry or stained tags (needs libzbar0)
    from pyzbar import pyzbar as _zbar
except Exception:
    _zbar = None

CONDITIONS = ["clean", "occluded", "stained", "damaged"]
# BGR colours for the screen
BIN_COLORS = {"recycle": (200, 120, 30), "compost": (60, 160, 60), "landfill": (110, 110, 110)}
BIN_BYTES = {"recycle": b"R", "compost": b"C", "landfill": b"T"}
# Rcycl product code -> bin. Same table the Jetson app uses, copied from the Rcycl phone app.
RCYCL_CODES = Path(__file__).resolve().parents[1] / "jetson" / "biotag" / "rcycl_codes.json"
LETTER_TO_BIN = {"R": "recycle", "C": "compost", "L": "landfill"}
BIN_TO_LETTER = {v: k for k, v in LETTER_TO_BIN.items()}
# --item-boxes with a stock COCO detector: the classes that can be trash. Furniture, people, screens etc. are ignored.
TRASH_LIKE = {"bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
              "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "book", "vase", "scissors", "toothbrush"}


def make_servo(args):
    """Lid servo on a Jetson PWM pin, reusing the Jetson app's ServoLid (90 -> 140 -> 90, reversed, by default)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "jetson"))
    from biotag.config import DEFAULTS
    from biotag.servo_lid import ServoLid
    bad = [b for b in args.servo_bins.split(",") if b not in BIN_TO_LETTER]
    if bad:
        raise SystemExit(f"--servo-bins: unknown bin {bad} (use recycle, compost, landfill)")
    cfg = dict(DEFAULTS["servo"], pin=args.servo_pin,
               bins=[BIN_TO_LETTER[b] for b in args.servo_bins.split(",")])
    lid = ServoLid(cfg).start()
    print(f"servo lid on pin {lid.pin} for {args.servo_bins}: {lid.rest:.0f} -> {lid.open:.0f} -> {lid.rest:.0f}")
    atexit.register(lid.stop)          # back to rest and release the pin, however we exit
    return lid


# ----------------------------------------------------------------- helpers
def csi_pipeline(sensor_id, width, height, fps, flip):
    """GStreamer pipeline for a Pi Camera on the Jetson's CSI connector (same as jetson/biotag/cameras/csi.py).

    The IMX219 (Pi Camera v2) has native modes 3280x2464@21, 3280x1848@28, 1920x1080@30,
    1640x1232@30 and 1280x720@60; nvarguscamerasrc picks the mode that fits the request.
    """
    return (
        f"nvarguscamerasrc sensor-id={sensor_id} ! "
        f"video/x-raw(memory:NVMM), width=(int){width}, height=(int){height}, framerate=(fraction){fps}/1 ! "
        f"nvvidconv flip-method={flip} ! video/x-raw, format=(string)BGRx ! "
        f"videoconvert ! video/x-raw, format=(string)BGR ! "
        f"appsink drop=true max-buffers=1 sync=false"
    )


CSI_HELP = ("CSI camera did not open. Check: (1) ribbon cable orientation and that the sensor is enabled with "
            "`sudo /opt/nvidia/jetson-io/jetson-io.py`, (2) `ls /dev/video*` shows it, (3) OpenCV has GStreamer: "
            "python3 -c \"import cv2; print(cv2.getBuildInformation())\" | grep GStreamer  "
            "(the JetPack OpenCV does; pip's opencv-python does not). See camera/README.md.")


def is_csi(src):
    return src.lower() == "csi" or src.lower().startswith("csi:")


def find_usb_camera():
    """First USB webcam's /dev/videoN. Its index moves (a CSI camera takes /dev/video0),
    so look it up by its USB id instead of guessing a number."""
    ids = sorted(Path("/dev/v4l/by-id").glob("usb-*-video-index0"))
    return str(ids[0].resolve()) if ids else None


def open_source(src, width, height, fps, flip=0):
    if is_csi(src):
        sensor_id = int(src.split(":", 1)[1]) if ":" in src else 0
        return cv2.VideoCapture(csi_pipeline(sensor_id, width, height, fps, flip), cv2.CAP_GSTREAMER), False
    if src.lower() == "usb":
        dev = find_usb_camera()
        if dev is None:
            raise SystemExit("no USB webcam found (/dev/v4l/by-id/ has no usb-*-video-index0). "
                             "Check the cable, then `v4l2-ctl --list-devices`.")
        print(f"USB webcam: {dev}")
        src = dev
    if src.isdigit() or src.startswith("/dev/video"):
        cap = cv2.VideoCapture(int(src) if src.isdigit() else src, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))  # Arducam USB: MJPG for full fps
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap, False
    p = Path(src)
    if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
        return cv2.imread(str(p)), True
    return cv2.VideoCapture(src), False


_CLAHE = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))


def _tag_variants(crop):
    """The crop, then cleaned-up copies for faded, small, soft or unevenly lit tags.
    Same idea as the Jetson app's TagReader."""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    h, w = gray.shape[:2]
    if max(h, w) < 400:  # small crops decode better when upscaled
        s = 400 / max(h, w)
        gray = cv2.resize(gray, (int(w * s), int(h * s)), interpolation=cv2.INTER_CUBIC)
    yield gray
    eq = _CLAHE.apply(gray)
    yield eq                                                             # faded print, glare
    blur = cv2.GaussianBlur(eq, (0, 0), 3)
    yield cv2.addWeighted(eq, 1.8, blur, -0.8, 0)                        # soft focus / motion
    yield cv2.adaptiveThreshold(eq, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY, 51, 10)               # stains, uneven light


def decode_tag(crop, qr):
    """Try to read the QR code on the tag. Returns the text or None.
    Tries OpenCV's reader and zbar (if installed) on each variant from _tag_variants."""
    if crop is None or crop.size == 0:
        return None
    for img in _tag_variants(crop):
        try:
            text = qr.detectAndDecode(img)[0]
        except cv2.error:
            text = ""
        if text:
            return text
        if _zbar is not None:
            for sym in _zbar.decode(img, symbols=[_zbar.ZBarSymbol.QRCODE]):
                try:
                    return sym.data.decode("utf-8")
                except UnicodeDecodeError:
                    continue
    return None


def load_rcycl_codes(path):
    """Rcycl product code (e.g. BT-BOTL-0101) -> bin name. Empty if the file is missing."""
    p = Path(path)
    if not p.exists():
        print(f"warning: {p} not found; Rcycl tags will go to the classifier")
        return {}
    data = json.loads(p.read_text(encoding="utf-8"))
    return {k.upper(): LETTER_TO_BIN[v["bin"].upper()] for k, v in data.items() if not k.startswith("_")}


_DEFAULT_CODES = None


def bin_from_payload(payload, bins, codes=None):
    """Map decoded tag text to a bin.

    Real stickers hold an Rcycl product code (BT-BOTL-0101), looked up the way the
    Rcycl app does it. The older BIOTAG:RECYCLE:<id> demo format still works.
    """
    up = payload.upper()
    if codes is None:  # callers like capture_app/server.py get the default table
        global _DEFAULT_CODES
        if _DEFAULT_CODES is None:
            _DEFAULT_CODES = load_rcycl_codes(RCYCL_CODES)
        codes = _DEFAULT_CODES
    hit = codes.get("".join(up.split()))
    if hit:
        return hit
    for b in bins:
        if b.upper() in up:
            return b
    for b in bins:  # single-letter form, e.g. BIOTAG:R:000123
        if f":{BIN_BYTES.get(b, b[:1].encode()).decode()}:" in up:
            return b
    return None


def bin_color(b):
    return BIN_COLORS.get(b, (180, 120, 200))


class Serial:
    def __init__(self, port, baud):
        self.s = None
        if port:
            import serial  # pyserial
            self.s = serial.Serial(port, baud, timeout=0)
            print(f"serial open: {port} @ {baud}")

    def send_bin(self, b, counts):
        if self.s:
            self.s.write(BIN_BYTES.get(b, b"T"))
            # stats line for the ESP32's TFT screen
            self.s.write(f"\nS,{counts.get('recycle', 0)},{counts.get('compost', 0)},{counts.get('landfill', 0)}\n".encode())

    def beam_broken(self):
        if not self.s:
            return False
        data = self.s.read(64)
        return b"B" in data


# ------------------------------------------------------------------ items with no BioTag
def load_item_model(args):
    """The item classifier, or None. Auto: biotag_item.<same type as --cls> next to --cls."""
    if args.no_item:
        return None
    path = Path(args.item) if args.item else Path(args.cls).with_name("biotag_item" + Path(args.cls).suffix)
    if not path.exists():
        if args.item:
            raise SystemExit(f"item classifier {path} not found")
        print(f"[item] no {path.name}: items without a BioTag are not sorted (scripts/train_items.py)")
        return None
    model = YOLO(str(path), task="classify")
    names = set(model.names.values())
    if "empty" not in names and not args.trigger:
        print(f"[item] {path.name} has no 'empty' class, so it can't tell when an item is there; "
              "using it only with --trigger. Run scripts/capture_empty.py and retrain.")
        return None
    print(f"[item] {path.name}: {', '.join(sorted(names))}")
    return model


def item_probs(item, img, args):
    """(bin -> probability, probability of "empty") from the item classifier."""
    p = item.predict(img, imgsz=args.cls_imgsz, verbose=False)[0].probs
    probs = {item.names[i]: float(v) for i, v in enumerate(p.data.tolist())}
    return probs, probs.pop("empty", 0.0)


def item_decision(item, frame, args):
    """Whole-frame guess for an item with no BioTag. None = nothing there (or not sure anything is)."""
    probs, empty = item_probs(item, frame, args)
    if empty >= args.item_empty or not probs:
        return None
    b, conf = max(probs.items(), key=lambda kv: kv[1])
    conf = conf / max(1e-6, 1.0 - empty)          # confidence among the bins
    if conf >= args.item_conf:
        return (b, "ITEM", conf, "no_tag", 0.0, "")
    if empty < 0.2:                                # clearly something there, unclear which bin
        return ("landfill", "UNSURE", conf, "no_tag", 0.0, "")
    return None


def load_item_boxes(args, item):
    """(detector, class ids to keep) for --item-boxes, or (None, None)."""
    if not args.item_boxes:
        return None, None
    if item is None:
        print("[boxes] --item-boxes needs the item classifier; no item boxes")
        return None, None
    if not Path(args.item_boxes).exists():
        raise SystemExit(f"--item-boxes {args.item_boxes} not found")
    model = YOLO(args.item_boxes, task="detect")
    keep = [i for i, n in model.names.items() if n in TRASH_LIKE] or None   # None = our own model: every class is an item
    print(f"[boxes] {args.item_boxes}: {'all classes' if keep is None else f'{len(keep)} trash-like classes'}")
    return model, keep


def find_items(model, keep, item, frame, tags, args):
    """One dict per item in view: box, bin, conf, src. A BioTag inside the box decides that item's bin.

    The item classifier learned from whole frames, so a lone item is judged by the whole frame (same answer
    as without boxes) and several items by wide crops: tight crops were right far less often.
    """
    r = model.predict(frame, imgsz=args.det_imgsz, conf=args.item_box_conf, classes=keep, agnostic_nms=True, verbose=False)[0]
    H, W = frame.shape[:2]
    out = []
    boxes = r.boxes.xyxy.tolist()
    for x1, y1, x2, y2 in boxes:
        it = {"box": [x1, y1, x2, y2]}
        tag = next((t for t in tags if t.get("bin") and x1 <= (t["box"][0] + t["box"][2]) / 2 <= x2
                    and y1 <= (t["box"][1] + t["box"][3]) / 2 <= y2), None)
        if tag:
            it.update(bin=tag["bin"], conf=tag["bin_conf"], src=tag["src"])
        elif len(boxes) == 1 and not tags:
            d = item_decision(item, frame, args)
            if d is None:                  # the classifier sees an empty bin: leave the box out
                continue
            it.update(bin=d[0], conf=d[2], src=d[1])
        else:
            pad = 0.7 * max(x2 - x1, y2 - y1)
            crop = frame[max(0, int(y1 - pad)):min(H, int(y2 + pad)), max(0, int(x1 - pad)):min(W, int(x2 + pad))]
            probs, empty = item_probs(item, crop, args)
            b, conf = max(probs.items(), key=lambda kv: kv[1])
            conf = conf / max(1e-6, 1.0 - empty)
            it.update(bin=b, conf=conf, src="ITEM") if conf >= args.item_conf else it.update(bin="landfill", conf=conf, src="UNSURE")
        out.append(it)
    return out


def boxed_decision(items, tag_decision):
    """(decision, mixed). Sort only if everything in view goes in the same bin; mixed = it doesn't."""
    bins = {i["bin"] for i in items} | ({tag_decision[0]} if tag_decision else set())
    if len(bins) > 1:
        return None, True
    if tag_decision:
        return tag_decision, False
    it = min(items, key=lambda i: i["conf"])      # the least certain item
    return (it["bin"], it["src"], it["conf"], "no_tag", 0.0, ""), False


# ------------------------------------------------------------------ screen
def draw(frame, dets, state, counts, fps, canvas_size=(1280, 720), items=()):
    W, H = canvas_size
    panel_w = 340
    vid_w = W - panel_w
    canvas = np.full((H, W, 3), 28, np.uint8)

    # video + boxes
    fh, fw = frame.shape[:2]
    s = min(vid_w / fw, H / fh)
    vw, vh = int(fw * s), int(fh * s)
    vid = cv2.resize(frame, (vw, vh))
    for it in items:
        x1, y1, x2, y2 = [int(v * s) for v in it["box"]]
        col = bin_color(it["bin"])
        cv2.rectangle(vid, (x1, y1), (x2, y2), col, 3)
        label = f"{it['bin'].upper()} {it['conf']:.0%}" + (" ?" if it["src"] == "UNSURE" else "")
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        tx, ty = max(0, min(x1, vw - tw - 8)), max(th + 8, y1)   # keep the label on screen
        cv2.rectangle(vid, (tx, ty - th - 8), (tx + tw + 8, ty), col, -1)
        cv2.putText(vid, label, (tx + 4, ty - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    for d in dets:
        x1, y1, x2, y2 = [int(v * s) for v in d["box"]]
        col = bin_color(d.get("bin", "landfill"))
        cv2.rectangle(vid, (x1, y1), (x2, y2), col, 3)
        label = f"{d['cond']} {d['conf']:.2f}"
        if d.get("bin"):
            label += f" -> {d['bin'].upper()} ({d['src']} {d['bin_conf']:.2f})"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(vid, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), col, -1)
        cv2.putText(vid, label, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    oy, ox = (H - vh) // 2, (vid_w - vw) // 2
    canvas[oy:oy + vh, ox:ox + vw] = vid

    # side panel
    x0 = vid_w + 20
    cv2.putText(canvas, "BioTag Smart Bin", (x0, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (240, 240, 240), 2)
    cur = state.get("banner_bin")
    box_col = bin_color(cur) if cur else (60, 60, 60)
    cv2.rectangle(canvas, (x0, 70), (W - 20, 230), box_col, -1)
    big = cur.upper() if cur else "READY"
    (tw, _), _ = cv2.getTextSize(big, cv2.FONT_HERSHEY_DUPLEX, 1.4, 3)
    cv2.putText(canvas, big, (x0 + (panel_w - 40 - tw) // 2, 150), cv2.FONT_HERSHEY_DUPLEX, 1.4, (255, 255, 255), 3)
    sub = state.get("banner_sub", "Place item under the camera")
    cv2.putText(canvas, sub, (x0 + 12, 205), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    y = 275
    for line in state.get("info", []):
        cv2.putText(canvas, line, (x0, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (210, 210, 210), 1)
        y += 26

    y = H - 150
    cv2.putText(canvas, "Sorted this session", (x0, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 1)
    for b in ("recycle", "compost", "landfill"):
        y += 32
        cv2.rectangle(canvas, (x0, y - 18), (x0 + 18, y), bin_color(b), -1)
        cv2.putText(canvas, f"{b.capitalize():<9} {counts.get(b, 0)}", (x0 + 30, y - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (240, 240, 240), 2)
    cv2.putText(canvas, f"{fps:4.1f} FPS", (W - 110, H - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
    return canvas


# -------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", default="models/biotag_det.engine")
    ap.add_argument("--cls", default="models/biotag_cls.engine")
    ap.add_argument("--bins", default="models/bins.txt")
    ap.add_argument("--codes", default=str(RCYCL_CODES), help="Rcycl product code table (JSON)")
    ap.add_argument("--source", default="0",
                    help="usb (first USB webcam), USB camera index or /dev/videoN, "
                         "csi / csi:<sensor-id> for a Pi Camera, video file, or image")
    ap.add_argument("--width", type=int, default=None, help="default 1280 (USB 1280x800, CSI 1280x720)")
    ap.add_argument("--height", type=int, default=None, help="default 800 for USB, 720 for CSI")
    ap.add_argument("--fps", type=int, default=None, help="default 60")
    ap.add_argument("--flip", type=int, default=0, help="CSI only: 0 none, 2 rotate 180, 4 mirror (nvvidconv flip-method)")
    ap.add_argument("--det-imgsz", type=int, default=640)
    ap.add_argument("--cls-imgsz", type=int, default=224)
    ap.add_argument("--det-conf", type=float, default=0.40)
    ap.add_argument("--cls-conf", type=float, default=0.65, help="below this the AI read is 'unsure' -> landfill")
    ap.add_argument("--max-box", type=float, default=0.40,
                    help="ignore tag boxes covering more than this fraction of the frame (false tags on people/rooms); 0 = off")
    ap.add_argument("--item", default=None,
                    help="item classifier for items with no BioTag (default: biotag_item next to --cls, if it exists)")
    ap.add_argument("--no-item", action="store_true", help="never use the item classifier")
    ap.add_argument("--item-conf", type=float, default=0.70, help="item classifier confidence needed to sort")
    ap.add_argument("--item-empty", type=float, default=0.50,
                    help="item classifier: 'empty' at or above this = nothing there")
    ap.add_argument("--item-boxes", default=None, metavar="MODEL",
                    help="also box each item with this detector (yolo26s.pt / .engine, or our own) and pick a bin per box; "
                         "sorts only when everything in view goes in the same bin")
    ap.add_argument("--item-box-conf", type=float, default=0.40, help="--item-boxes: confidence needed to box an item")
    ap.add_argument("--stable", type=int, default=5, help="frames a decision must hold before sorting")
    ap.add_argument("--no-decode", action="store_true", help="skip QR decoding, always use the classifier")
    ap.add_argument("--serial", default=None, help="ESP32 port, e.g. /dev/ttyUSB0 or /dev/ttyACM0")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--servo", action="store_true",
                    help="cycle a lid servo on a Jetson PWM pin (90 -> 140 -> 90) when an item is sorted")
    ap.add_argument("--servo-pin", type=int, default=33, help="BOARD pin with PWM enabled (15, 32 or 33)")
    ap.add_argument("--servo-bins", default="recycle", help="bins that cycle the servo, comma separated")
    ap.add_argument("--trigger", action="store_true", help="decide only after the ESP32 sends 'B' (beam broken)")
    ap.add_argument("--fullscreen", action="store_true")
    ap.add_argument("--no-display", action="store_true")
    ap.add_argument("--max-frames", type=int, default=0, help="stop after N frames (testing)")
    ap.add_argument("--log", default="logs/scan_events.csv")
    args = ap.parse_args()

    bins = Path(args.bins).read_text().split() if Path(args.bins).exists() else ["compost", "landfill", "recycle"]
    det = YOLO(args.det, task="detect")
    cls = YOLO(args.cls, task="classify")
    codes = load_rcycl_codes(args.codes)
    item = load_item_model(args)
    box_model, box_keep = load_item_boxes(args, item)
    qr = cv2.QRCodeDetector()
    ser = Serial(args.serial, args.baud)
    lid = make_servo(args) if args.servo else None

    Path(args.log).parent.mkdir(parents=True, exist_ok=True)
    new_log = not Path(args.log).exists()
    logf = open(args.log, "a", newline="")
    log = csv.writer(logf)
    if new_log:
        log.writerow(["timestamp", "bin", "source", "confidence", "tag_condition", "det_conf", "payload"])

    csi = is_csi(args.source)
    width = args.width or 1280
    height = args.height or (720 if csi else 800)   # 1280x720@60 is a native IMX219 mode; 1280x800 is not
    fps = args.fps or 60
    cap, still = open_source(args.source, width, height, fps, args.flip)
    if not still and not cap.isOpened():
        raise SystemExit(CSI_HELP if csi else f"Could not open source {args.source}")

    win = "BioTag"
    want_full = args.fullscreen and not args.no_display  # the f key flips it
    if not args.no_display:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        if args.fullscreen:
            cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    counts = Counter()
    history = deque(maxlen=args.stable)
    state = {}
    armed = True          # must see "no tag" before the next item is counted
    empty_frames = 0
    banner_until = 0.0
    trigger_until = 0.0
    trigger_votes = []
    t_prev, fps, n = time.time(), 0.0, 0

    while True:
        frame = cap.copy() if still else cap.read()[1]
        if frame is None:
            if isinstance(args.source, str) and Path(args.source).is_file():
                break  # end of a test video
            # A live camera that stops sending frames is a failure, not a clean exit, so the
            # biotag-bin service (Restart=on-failure) starts the bin again.
            raise SystemExit(f"camera {args.source} stopped sending frames after {n} frames")
        n += 1

        # ---- detect
        r = det.predict(frame, imgsz=args.det_imgsz, conf=args.det_conf, verbose=False)[0]
        dets = []
        for b, c, k in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()):
            dets.append({"box": b.tolist(), "conf": float(c), "cond": CONDITIONS[int(k)] if int(k) < 4 else str(int(k))})
        if args.max_box > 0:  # a box over most of the frame is the room or a person, not a sticker
            frame_area = frame.shape[0] * frame.shape[1]
            dets = [d for d in dets
                    if (d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1]) <= args.max_box * frame_area]
        dets.sort(key=lambda d: d["conf"], reverse=True)

        # ---- read the best tag
        decision = None
        if dets:
            d = dets[0]
            x1, y1, x2, y2 = map(int, d["box"])
            pad = int(0.15 * max(x2 - x1, y2 - y1))  # keep the QR quiet zone
            crop = frame[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad]
            payload = None if args.no_decode else decode_tag(crop, qr)
            tag_bin = bin_from_payload(payload, bins, codes) if payload else None
            if tag_bin:
                d.update(bin=tag_bin, src="TAG", bin_conf=1.0, payload=payload)
            else:
                p = cls.predict(crop, imgsz=args.cls_imgsz, verbose=False)[0].probs
                name = cls.names[int(p.top1)]
                conf = float(p.top1conf)
                if conf >= args.cls_conf:
                    d.update(bin=name, src="AI", bin_conf=conf, payload="")
                else:
                    d.update(bin="landfill", src="UNSURE", bin_conf=conf, payload="")
            decision = (d["bin"], d["src"], d["bin_conf"], d["cond"], d["conf"], d.get("payload", ""))
        items, mixed = [], False
        if box_model is not None:
            items = find_items(box_model, box_keep, item, frame, dets[:1], args)
            if items:
                decision, mixed = boxed_decision(items, decision)
        if not dets and not items and item is not None:   # nothing boxed: judge the whole frame
            decision = item_decision(item, frame, args)

        # ---- decide when to actually sort
        now = time.time()
        commit = None
        if args.trigger:
            if ser.beam_broken():
                trigger_until, trigger_votes = now + 0.6, []
            if trigger_until:
                if decision:
                    trigger_votes.append(decision)
                if now >= trigger_until:
                    if trigger_votes:
                        top = Counter(v[0] for v in trigger_votes).most_common(1)[0][0]
                        commit = max((v for v in trigger_votes if v[0] == top), key=lambda v: v[2])
                    else:
                        commit = ("landfill", "NO_TAG", 0.0, "-", 0.0, "")
                    trigger_until = 0.0
        else:
            if decision:
                empty_frames = 0
                history.append(decision[0])
                if armed and len(history) == args.stable and len(set(history)) == 1:
                    commit, armed = decision, False
            elif mixed:                    # items for different bins: not empty, but nothing to sort yet
                empty_frames = 0
                history.clear()
            else:
                empty_frames += 1
                history.clear()
                if empty_frames >= 8:
                    armed = True

        if commit:
            b, src, conf, cond, dconf, payload = commit
            counts[b] += 1
            ser.send_bin(b, counts)
            if lid is not None and b in args.servo_bins.split(","):
                if not lid.open_lid(BIN_TO_LETTER[b]):
                    print("[servo] lid still cycling, skipped")
            log.writerow([datetime.now().isoformat(timespec="seconds"), b, src, f"{conf:.3f}", cond, f"{dconf:.3f}", payload])
            logf.flush()
            state["banner_bin"] = b
            state["banner_sub"] = {"TAG": "Read from BioTag", "AI": "Read by AI (tag unreadable)",
                                   "UNSURE": "Unsure: when in doubt, landfill",
                                   "ITEM": "No tag: AI looked at the item",
                                   "NO_TAG": "No tag found"}.get(src, src)
            banner_until = now + 2.0
            print(f"[sorted] {b:<9} via {src:<6} conf={conf:.2f} tag={cond}")
        elif now > banner_until and armed:  # not armed = the sorted item is still there, keep showing its bin
            state.pop("banner_bin", None)
            state["banner_sub"] = "Place item under the camera"

        if decision:
            b, src, conf, cond, dconf, payload = decision
            if cond == "no_tag":
                state["info"] = ["No BioTag in view", "Read by: item AI", f"Bin guess: {b} ({conf:.0%})"]
            else:
                state["info"] = [f"Tag found: {dconf:.0%}", f"Condition: {cond}", f"Read by: {src}",
                                 f"Bin guess: {b} ({conf:.0%})"] + ([f"Code: {payload[:24]}"] if payload else [])
        elif mixed:
            state["info"] = ["Items for different bins", "One at a time, please"]
        else:
            state["info"] = ["No BioTag in view"]

        dt = time.time() - t_prev
        t_prev = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(dt, 1e-6)) if fps else 1.0 / max(dt, 1e-6)

        if not args.no_display:
            cv2.imshow(win, draw(frame, dets[:3], state, counts, fps, items=items))
            # GTK builds (JetPack's OpenCV) drop the request while the window is still being mapped, and
            # GNOME maximizes it instead when the bin starts with the desktop. About once a second, check
            # where the window really is: full screen sits at the top-left corner; if not, ask again.
            if want_full and n % 30 == 1:
                x, y, _, _ = cv2.getWindowImageRect(win)
                if x > 0 or y > 0:
                    cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
                    cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("r"):
                counts.clear()
            if key == ord("f"):
                want_full = not want_full
                cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN if want_full else cv2.WINDOW_NORMAL)
        elif n % 30 == 0:
            print(f"{fps:5.1f} FPS  {state['info'][0]}")
        if args.max_frames and n >= args.max_frames:
            break

    if not args.no_display:
        cv2.destroyAllWindows()
    logf.close()
    print(f"session totals: {dict(counts)}")


if __name__ == "__main__":
    main()
