#!/usr/bin/env python3
"""
BioTag smart-bin runtime for the Jetson Orin Nano

Pipeline per frame:
  camera -> YOLO26 detector (find tag + condition)
         -> try to decode the tag (QR / Data Matrix)     -> "TAG" decision
         -> else small classifier reads the tag crop     -> "AI" decision
         -> tag unreadable or no tag, but an item is there: ask GreenPT once per item -> "GREENPT"
            (in the background; needs a GreenPT key, see app/greenpt.py; --no-greenpt turns it off)
         -> GreenPT off, failed or unsure: item classifier looks at the whole frame -> "ITEM" decision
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
  python app/run_bin.py ... --source csi                     # Pi Camera v2 (IMX219): the first CSI camera found; csi:1 = second (only with both connectors on)
  python app/run_bin.py ... --source csi --flip 2            # camera mounted upside down
  python app/run_bin.py ... --source csi --servo             # lid servos on Jetson pins 33/15/32, no ESP32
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
import signal
import sys
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import cv2
from ultralytics import YOLO

from bin_screen import draw, hit  # the live screen (layout from the Figma design "BioTag Bin Screen")
import greenpt as greenpt_api

try:  # second QR decoder, much better on blurry or stained tags (needs libzbar0)
    from pyzbar import pyzbar as _zbar
except Exception:
    _zbar = None

CONDITIONS = ["clean", "occluded", "stained", "damaged"]
# BGR colours for the screen
BIN_BYTES = {"recycle": b"R", "compost": b"C", "landfill": b"T"}
# Rcycl product code -> bin. Same table the Jetson app uses, copied from the Rcycl phone app.
RCYCL_CODES = Path(__file__).resolve().parents[1] / "jetson" / "biotag" / "rcycl_codes.json"
LETTER_TO_BIN = {"R": "recycle", "C": "compost", "L": "landfill"}
BIN_TO_LETTER = {v: k for k, v in LETTER_TO_BIN.items()}
# --item-boxes with a stock COCO detector: the classes that can be trash. Furniture, people, screens etc. are ignored.
TRASH_LIKE = {"bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
              "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "book", "vase", "scissors", "toothbrush"}


def parse_servo_pins(text):
    """"recycle=33,landfill=15,compost=32" -> {"R": 33, "L": 15, "C": 32}."""
    pins = {}
    for part in filter(None, (p.strip() for p in text.split(","))):
        name, _, pin = part.partition("=")
        if name not in BIN_TO_LETTER or not pin.isdigit():
            raise SystemExit(f"--servo-pins: bad entry {part!r} (use e.g. recycle=33,landfill=15,compost=32)")
        pins[BIN_TO_LETTER[name]] = int(pin)
    if len(set(pins.values())) < len(pins):
        raise SystemExit("--servo-pins: two bins on the same pin")
    return pins


def make_servo(args):
    """One lid servo per bin on the Jetson's header pins, reusing the Jetson app's servo code
    (90 -> 140 -> 90, reversed, by default). 15, 32 and 33 have hardware PWM; other pins get software PWM."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "jetson"))
    from biotag.config import DEFAULTS
    from biotag.servo_lid import ServoLids
    lid = ServoLids(dict(DEFAULTS["servo"], pins=parse_servo_pins(args.servo_pins))).start()
    first = next(iter(lid.lids.values()), None)
    if first:
        print(f"servo lids: {lid.describe()}; {first.rest:.0f} -> {first.open:.0f} -> {first.rest:.0f}")
    for b, why in lid.failed.items():    # the bin still runs; that bin's lid just doesn't open
        print(f"servo lids: no lid for {LETTER_TO_BIN[b]} ({why})")
    atexit.register(lid.stop)          # back to rest and release the pins, however we exit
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
    if ids:
        return str(ids[0].resolve())
    # Some cameras get no by-id link (udev rule missing, or no serial number): find a USB capture node in sysfs.
    for node in sorted(Path("/sys/class/video4linux").glob("video*"), key=lambda p: int(p.name[5:] or 0)):
        try:
            if "/usb" in str((node / "device").resolve()) and (node / "index").read_text().strip() == "0":
                return f"/dev/{node.name}"
        except OSError:
            continue
    return None


def _first_frames(cap, tries=3):
    """True once the camera hands over a frame. Webcams can need a moment after opening.
    A read that gets nothing can block for OpenCV's V4L2 timeout (10 s), so only a few tries."""
    for _ in range(tries):
        if cap.isOpened() and cap.read()[0]:
            return True
        time.sleep(0.1)
    return False


def _open_v4l2(dev, mode):
    """VideoCapture on dev in mode (fourcc, width, height, fps), or the camera's own default with mode None."""
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
        cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 3000)   # fail a dead mode in 3 s, not 10 (where supported)
    if mode:
        fourcc, w, h, f = mode
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        cap.set(cv2.CAP_PROP_FPS, f)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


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
        dev = int(src) if src.isdigit() else src
        # Asked-for mode first (Arducam USB: MJPG for full fps). Some webcams (e.g. a Logitech BRIO) send
        # nothing in a mode they don't really support, so then the common 720p30, then the camera's own default.
        modes = [("MJPG", width, height, fps), ("MJPG", 1280, 720, 30), None]
        for i, mode in enumerate(modes):
            cap = _open_v4l2(dev, mode)
            if _first_frames(cap):
                break
            nxt = "the camera's default mode" if modes[i + 1:] == [None] else "1280x720 30 fps MJPG"
            if i + 1 < len(modes):
                print(f"[camera] no frames in {'%sx%s %s fps %s' % (mode[1], mode[2], mode[3], mode[0]) if mode else 'default mode'}; trying {nxt}", flush=True)
                cap.release()
        print(f"[camera] {src}: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} "
              f"at {cap.get(cv2.CAP_PROP_FPS):.0f} fps")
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


class GreenPTStep:
    """Ask GreenPT once per item, in the background, when the local models can't read a sticker.

    GreenPT takes a second or more and costs money, so it can't run on every frame like the local models.
    The first frame that needs it is sent; until the answer comes back the bin waits (nothing is sorted).
    No key, an error, a timeout, a low confidence or the hourly cap: the local decision is used instead.
    """

    def __init__(self, args):
        self.args, self.client, self.pool = args, None, None
        self.sent = deque()          # times of recent requests, for --greenpt-hour
        self.reset()
        if args.no_greenpt:
            return
        key = greenpt_api.find_key()
        if not key:
            print("[greenpt] off: set GREENPT_API_KEY or put the key in capture_app/.greenpt_key")
            return
        self.client = greenpt_api.GreenPT(key, args.greenpt_model, args.greenpt_url, timeout=args.greenpt_timeout)
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="greenpt")
        print(f"[greenpt] on: {args.greenpt_model} for items the sticker AI can't read "
              "(camera frames are sent to GreenPT)")

    def reset(self):
        """Forget the current item (it was sorted, or it left the view)."""
        self.job, self.started, self.answer = None, 0.0, None   # answer: dict, or False = use the local models
        self.panel = None   # what the GREENPT THINKS box shows: {"status": "asking" | "failed"}, the answer, or None

    def step(self, decision, frame, now, may_ask=True):
        """(decision, waiting). Replaces a fallback decision (item AI / unsure) with GreenPT's answer.

        may_ask=False (the item was already sorted): keep using the answer, but don't send a new request.
        """
        if self.client is None or decision is None or decision[1] not in ("ITEM", "UNSURE"):
            return decision, False
        if self.job is None and self.answer is None and may_ask:
            while self.sent and now - self.sent[0] > 3600:
                self.sent.popleft()
            if len(self.sent) >= self.args.greenpt_hour:
                print("[greenpt] hourly limit reached, using the local models")
                self.answer = False
            else:
                self.sent.append(now)
                self.job, self.started = self.pool.submit(self.client.classify_image, frame.copy()), now
                self.panel = {"status": "asking"}
        if self.job is not None:
            if self.job.done():
                a = self.job.result()
                self.job = None
                ok = bool(a) and a["confidence"] >= self.args.greenpt_conf
                self.answer = a if ok else False
                self.panel = a or {"status": "failed"}   # a guess too unsure to sort by is still shown
                print(f"[greenpt] {a['bin']} ({a['item']}, {a['confidence']:.2f})" + ("" if ok else ": too unsure")
                      if a else "[greenpt] no answer, using the local models")
            elif now - self.started > self.args.greenpt_timeout + 2:
                print("[greenpt] timed out, using the local models")
                self.job, self.answer, self.panel = None, False, {"status": "failed"}
            else:
                return None, True
        if self.answer:
            a = self.answer
            return (a["bin"], "GREENPT", a["confidence"], decision[3], decision[4], a["item"]), False
        return decision, False


class SwapWatch:
    """An item the stickers can't sort (item AI / unsure), swapped in without the view going empty.

    GreenPT was only asked while `armed` (after an empty view), and its answer was reused for anything
    unsure until the view went empty: a swapped-in item was sorted by the item AI alone, or by the last
    item's GreenPT answer. This compares the raw local read with the raw read the last item was sorted
    on; when it shows another bin for 2x --stable frames and --swap-secs, step() says to ask GreenPT again.
    """

    def __init__(self, stable, secs):
        self.need, self.secs = 2 * stable, secs
        self.last_raw = None      # local (pre-GreenPT) bin of the last sorted item
        self.frames, self.since = 0, 0.0
        self.asked = False        # GreenPT was asked about the swapped-in item

    def committed(self, raw_bin):
        """An item was sorted (or GreenPT said the swapped-in item goes in the same bin): track it."""
        self.last_raw, self.frames, self.asked = raw_bin, 0, False

    def step(self, raw, armed, now):
        """True once per swap: forget GreenPT's old answer and ask it about the item in view."""
        if armed or raw is None or raw[1] not in ("ITEM", "UNSURE") or self.last_raw is None:
            self.frames = 0
            if armed:
                self.asked = False
            return False
        if raw[0] == self.last_raw:
            self.frames, self.asked = 0, False
            return False
        if self.asked:
            return False
        if self.frames == 0:
            self.since = now
        self.frames += 1
        if self.frames >= self.need and now - self.since >= self.secs:
            self.asked = True
            return True
        return False


class Feedback:
    """After a sort the AI made (anything but a QR code), ask "Is the AI right?" with Right / Wrong buttons.

    Tap or click a button, or press Y / N. The answer goes in logs/feedback.csv (next to --log) and the
    frame the bin sorted by is saved to data/feedback/<right|wrong>/, for checking and retraining.
    """
    FIELDS = ["timestamp", "answer", "bin", "source", "confidence", "tag_condition", "item", "reason", "file"]

    def __init__(self, args):
        self.on, self.secs = not args.no_feedback, args.feedback_secs
        self.dir = Path(args.feedback_dir)
        self.csv = Path(args.log).parent / "feedback.csv"
        self.pending = None      # (decision, frame, GreenPT answer) waiting for an answer
        self.until = 0.0         # pending: when the question goes away; answered: when the thanks goes away
        self.done = ""
        self.click = None        # (x, y) of the last click, from the mouse callback

    def on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.click = (x, y)

    def ask(self, decision, frame, gpt_answer, now):
        if self.on and decision[1] != "TAG":
            self.pending, self.until, self.done = (decision, frame.copy(), gpt_answer), now + self.secs, ""

    def handle(self, key, now):
        """Apply a Y / N key or a click on a button."""
        click, self.click = self.click, None
        if self.pending is None:
            return
        answer = {ord("y"): "right", ord("n"): "wrong"}.get(key) or (hit(*click) if click else None)
        if answer:
            self.save(answer)
            self.pending, self.done, self.until = None, f"Thanks! Saved as {answer}", now + 2.0

    def save(self, answer):
        (b, src, conf, cond, _, payload), frame, g = self.pending
        stamp = datetime.now()
        folder = self.dir / answer
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / (f"{b}_{src.lower()}_{stamp:%Y%m%d_%H%M%S_%f}"[:-3] + ".jpg")
        cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
        g = g if isinstance(g, dict) and "bin" in g else {}
        new = not self.csv.exists()
        self.csv.parent.mkdir(parents=True, exist_ok=True)
        with open(self.csv, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(self.FIELDS)
            w.writerow([stamp.isoformat(timespec="seconds"), answer, b, src, f"{conf:.3f}", cond,
                        g.get("item", ""), g.get("reason", ""), str(path)])
        print(f"[feedback] {answer}: {b} via {src} -> {path}")

    def screen(self, state, now):
        """Put the question (or the thanks) on the screen; drop it when its time is up."""
        if self.pending is not None and now > self.until:
            self.pending = None
        if self.done and now > self.until:
            self.done = ""
        state["ask"] = self.pending is not None
        if self.pending is not None and self.pending[2] and not state.get("greenpt"):
            state["greenpt"] = self.pending[2]     # keep GreenPT's answer up while asking about it
        state["ask_done"] = self.done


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
    ap.add_argument("--no-greenpt", action="store_true", help="never ask GreenPT (items are judged on the Jetson only)")
    ap.add_argument("--greenpt-model", default=greenpt_api.DEFAULT_MODEL, help="GreenPT vision model")
    ap.add_argument("--greenpt-url", default=greenpt_api.DEFAULT_URL)
    ap.add_argument("--greenpt-timeout", type=float, default=8.0, help="seconds to wait for GreenPT before using the local models")
    ap.add_argument("--greenpt-conf", type=float, default=0.0,
                    help="GreenPT confidence needed to use its answer (default 0: GreenPT always decides when asked)")
    ap.add_argument("--greenpt-hour", type=int, default=120, help="most GreenPT requests per hour (cost guard)")
    ap.add_argument("--no-feedback", action="store_true", help="don't ask \"Is the AI right?\" after a sort")
    ap.add_argument("--feedback-secs", type=float, default=15.0, help="how long the Right / Wrong buttons stay up")
    ap.add_argument("--feedback-dir", default=str(Path(__file__).resolve().parents[1] / "data" / "feedback"),
                    help="where Right / Wrong photos are saved")
    ap.add_argument("--stable", type=int, default=5, help="frames a decision must hold before sorting")
    ap.add_argument("--swap-secs", type=float, default=2.0,
                    help="an item swapped without the view going empty must show a different bin this long to be sorted")
    ap.add_argument("--no-decode", action="store_true", help="skip QR decoding, always use the classifier")
    ap.add_argument("--serial", default=None, help="ESP32 port, e.g. /dev/ttyUSB0 or /dev/ttyACM0")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--servo", action="store_true",
                    help="cycle the sorted bin's lid servo on the Jetson's header pins (90 -> 140 -> 90)")
    ap.add_argument("--servo-pins", default="recycle=33,landfill=15,compost=32",
                    help="BOARD pin of each bin's servo; a bin left out has no lid. 15, 32 and 33 have hardware "
                         "PWM, other pins get software PWM")
    ap.add_argument("--trigger", action="store_true", help="decide only after the ESP32 sends 'B' (beam broken)")
    ap.add_argument("--fullscreen", action="store_true")
    ap.add_argument("--no-display", action="store_true")
    ap.add_argument("--max-frames", type=int, default=0, help="stop after N frames (testing)")
    ap.add_argument("--log", default="logs/scan_events.csv")
    args = ap.parse_args()
    # systemctl stop sends SIGTERM, which by default kills Python without running atexit, so the lid
    # servos kept getting pulses and their pins stayed claimed ("channel already in use"). Exit cleanly instead.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))

    bins = Path(args.bins).read_text().split() if Path(args.bins).exists() else ["compost", "landfill", "recycle"]
    det = YOLO(args.det, task="detect")
    cls = YOLO(args.cls, task="classify")
    codes = load_rcycl_codes(args.codes)
    item = load_item_model(args)
    box_model, box_keep = load_item_boxes(args, item)
    gpt = GreenPTStep(args)
    fb = Feedback(args)
    qr = cv2.QRCodeDetector()
    if _zbar is None and not args.no_decode:
        print("[qr] WARNING: %s" % "pyzbar/libzbar0 missing: QR codes are read by OpenCV alone, which can't read some stickers (e.g. Celsius, GloryBee, Tapatio). Install: sudo apt install libzbar0 && pip install pyzbar")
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
        try:
            cv2.setMouseCallback(win, fb.on_mouse)   # touchscreen taps arrive as left clicks
        except cv2.error as e:                       # no clicks: the Y / N keys still answer
            print(f"[feedback] no mouse/touch input ({e.err}); use the Y / N keys")
        if args.fullscreen:
            cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    counts = Counter()
    history = deque(maxlen=args.stable)
    state = {}
    armed = True          # must see "no tag" before the next item is counted...
    empty_frames = 0
    last = None           # ...or a new item replacing the last one: a different QR code, or a different
    other_frames = 0      # bin held for 2x --stable frames (other_frames counts those)
    other_since = 0.0     # ...and for --swap-secs (when the other bin was first seen)
    swap = SwapWatch(args.stable, args.swap_secs)
    banner_until = 0.0
    trigger_until = 0.0
    trigger_votes = []
    t_prev, fps, n = time.time(), 0.0, 0
    missed = 0            # live camera: frames in a row that didn't arrive

    while True:
        frame = cap.copy() if still else cap.read()[1]
        if frame is None:
            if isinstance(args.source, str) and Path(args.source).is_file():
                break  # end of a test video
            missed += 1
            if missed < 5:   # a dropped frame or two (USB hiccup) isn't worth restarting the bin for
                time.sleep(0.05)
                continue
            # A live camera that stops sending frames is a failure, not a clean exit, so the
            # biotag-bin service (Restart=on-failure) starts the bin again.
            raise SystemExit(f"camera {args.source} stopped sending frames after {n} frames")
        missed = 0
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
        waiting = False
        raw = decision                     # the local read, before GreenPT replaces it
        if not args.trigger:               # an item the local models can't read: GreenPT comes next
            if swap.step(raw, armed, now):
                gpt.reset()
                print("[greenpt] another item was swapped in, asking GreenPT about it")
            decision, waiting = gpt.step(decision, frame, now, may_ask=armed or swap.asked)
            if swap.asked and decision and decision[1] == "GREENPT" and last and decision[0] == last[0]:
                swap.committed(raw[0])     # GreenPT: same bin as the last item, nothing new to sort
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
                steady = len(history) == args.stable and len(set(history)) == 1
                # Items swapped without the view going empty in between: without this the screen
                # stayed on the old bin while showing the new item's tag.
                if last and decision[0] != last[0]:
                    other_since = now if other_frames == 0 else other_since
                    other_frames += 1
                else:
                    other_frames = 0
                new_code = bool(decision[5]) and last is not None and decision[5] != last[5]
                # The item AI flips bins for a moment while a hand moves the item in or out of view; at 30 fps
                # 2x --stable frames was only ~0.3 s, so it opened a second (wrong) lid. Hold for --swap-secs too.
                swapped = other_frames >= 2 * args.stable and now - other_since >= args.swap_secs
                # GreenPT answered for a swapped-in item (the swap already held for --swap-secs): sort it now
                swapped = swapped or (swap.asked and decision[1] == "GREENPT" and last is not None
                                      and decision[0] != last[0])
                if steady and (armed or new_code or swapped):
                    commit, armed, other_frames = decision, False, 0
            elif mixed or waiting:         # items for different bins, or waiting for GreenPT: not empty,
                empty_frames = other_frames = 0  # but nothing to sort yet
                history.clear()
            else:
                empty_frames += 1
                other_frames = 0
                history.clear()
                if empty_frames >= 8:
                    armed = True
                    gpt.reset()

        if armed and not args.trigger and (decision or waiting or mixed):
            fb.pending = None              # a new item is in view: the question was about the last one
        if commit:
            last = commit
            swap.committed(raw[0] if raw and raw[1] in ("ITEM", "UNSURE") else commit[0])
            if commit[1] in ("TAG", "AI"):  # a sticker was read: a different item from the one GreenPT saw
                gpt.reset()
            b, src, conf, cond, dconf, payload = commit
            counts[b] += 1
            ser.send_bin(b, counts)
            if lid is not None and BIN_TO_LETTER[b] in lid.bins:   # each bin has its own servo
                if not lid.open_lid(BIN_TO_LETTER[b]):
                    print(f"[servo] {b} lid still cycling, skipped")
            log.writerow([datetime.now().isoformat(timespec="seconds"), b, src, f"{conf:.3f}", cond, f"{dconf:.3f}", payload])
            logf.flush()
            fb.ask(commit, frame, gpt.panel if src == "GREENPT" else None, now)
            state["banner_bin"] = b
            state["banner_sub"] = {"TAG": "Read from BioTag", "AI": "Read by AI (tag unreadable)",
                                   "UNSURE": "Unsure: when in doubt, landfill",
                                   "ITEM": "No tag: AI looked at the item",
                                   "GREENPT": "GreenPT identified the item",
                                   "NO_TAG": "No tag found"}.get(src, src)
            banner_until = now + 2.0
            print(f"[sorted] {b:<9} via {src:<6} conf={conf:.2f} tag={cond}")
        elif now > banner_until and armed and fb.pending is None:  # not armed = the sorted item is still there,
            # keep showing its bin; same while the bin asks whether the AI was right
            state.pop("banner_bin", None)
            state["banner_sub"] = "Asking GreenPT about this item" if waiting else "Place an item under the camera"

        # The GREENPT THINKS box: GreenPT's answer for the item in view (hidden once a sticker is read).
        state["greenpt"] = gpt.panel if waiting or not decision or decision[1] not in ("TAG", "AI") else None
        if decision:
            b, src, conf, cond, dconf, payload = decision
            read_by = {"TAG": "BioTag", "AI": "Sticker AI", "ITEM": "Item AI", "UNSURE": "Unsure",
                       "GREENPT": "GreenPT"}.get(src, src)
            if src == "GREENPT":           # payload holds the item GreenPT named
                state["info"] = (["BioTag: None in view"] if cond == "no_tag" else
                                 [f"Tag found: {dconf:.0%}", "Tag read: Unsure"]) \
                                + ["Read by: GreenPT"]   # bin and confidence are in the GREENPT THINKS box
            elif cond == "no_tag":
                state["info"] = ["BioTag: None in view", "Read by: Item AI", f"Bin guess: {b.capitalize()} {conf:.0%}"]
            else:
                state["info"] = [f"Tag found: {dconf:.0%}", f"Condition: {cond.replace('biotag_', '').capitalize()}",
                                 f"Read by: {read_by}", f"Bin guess: {b.capitalize()} {conf:.0%}"] \
                                + ([f"Code: {payload}"] if payload else [])
        elif mixed:
            state["info"] = ["Items: Different bins", "Tip: One at a time, please"]
        elif waiting:
            state["info"] = ["Item: In view", "Read by: GreenPT"]
        else:
            state["info"] = ["BioTag: None in view"]

        fb.screen(state, now)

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
            fb.handle(key, time.time())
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
