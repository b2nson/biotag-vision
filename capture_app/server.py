#!/usr/bin/env python3
"""
BioTag phone app: point your phone camera at a piece of trash with a BioTag
and tap Detect. The PC runs the same pipeline as the bin (detector -> read the
tag's code -> classifier) and says RECYCLE / COMPOST / LANDFILL.

If it can't tell (no sticker found, or the classifier is unsure), the photo is
saved right away as test data in data/real/images/test/ and the phone asks you
for the right bin and sticker condition. You can also drag a box around the
sticker if the detector missed it. If a confident answer is wrong, tap Wrong
and it is saved the same way.

A confident answer you tap Correct on is saved too, with the detector's box
as its label, so every confirmed detection adds a labeled photo.

Items with no BioTag at all: pick "No tag" as the condition. The whole photo is
saved to data/real/no_tag/<bin>/ with no box. That is the folder layout an
item classifier (like the MobileNetV3 model) trains on; the YOLO sticker models
never see these photos.

Every saved photo gets a row in data/real/photos.csv (bin, condition, item,
what the model predicted, and whether it came from a Correct tap). Photos you
skip the box for go to data/real/needs_box/ so the test set only holds labeled
photos.

Run on the 3070 PC (from the repo root):
  .venv\\Scripts\\python capture_app\\server.py
Then open the printed https:// address on your phone. Phones only allow the
live camera over HTTPS, so the server makes a self-signed certificate: the
first time, tap "Advanced" -> "Proceed" on the warning page.

Options:
  --port 8000      port to listen on
  --http           plain http (live camera only works on the PC itself, or
                   behind `tailscale serve`; phones fall back to the photo picker)
  --det / --cls    models (default models/biotag_det.pt and models/biotag_cls.pt)
"""
import argparse
import csv
import json
import re
import shutil
import socket
import ssl
import subprocess
import sys
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
REAL = ROOT / "data" / "real"
CSV_PATH = REAL / "photos.csv"
CERT_DIR = HERE / ".cert"
CSV_FIELDS = ["file", "split", "bin", "condition", "item", "taken_at", "box_found",
              "det_conf", "det_class", "pred_bin", "pred_src", "pred_conf", "source"]

BINS = ["recycle", "compost", "landfill"]
CONDITIONS = ["biotag_clean", "biotag_occluded", "biotag_stained", "biotag_damaged"]  # same order as train_detector.py
NO_TAG = "no_tag"   # condition and split for items with no sticker at all
SPLITS = ["test", "needs_box", NO_TAG]
NAME_RE = re.compile(r"[a-z0-9_-]+\.jpg")
MAX_UPLOAD = 25 * 1024 * 1024

pipe = None  # Pipeline, set in main()
file_lock = threading.Lock()
detected = {b: 0 for b in BINS}  # confident answers since the server started


# ------------------------------------------------------------------ models
class Pipeline:
    """Same decision steps as app/run_bin.py, for one photo."""

    def __init__(self, det_path, cls_path, det_conf, cls_conf):
        import cv2
        from ultralytics import YOLO
        sys.path.insert(0, str(ROOT / "app"))
        from run_bin import bin_from_payload, decode_tag  # reuse the bin's own tag reader

        self.cv2, self.decode_tag, self.bin_from_payload = cv2, decode_tag, bin_from_payload
        self.det = YOLO(det_path, task="detect")
        self.cls = YOLO(cls_path, task="classify") if Path(cls_path).exists() else None
        self.qr = cv2.QRCodeDetector()
        self.det_conf, self.cls_conf = det_conf, cls_conf
        self.lock = threading.Lock()
        bins_txt = ROOT / "models" / "bins.txt"
        self.bins = bins_txt.read_text().split() if bins_txt.exists() else ["compost", "landfill", "recycle"]

    def run(self, data: bytes) -> dict:
        import numpy as np
        img = self.cv2.imdecode(np.frombuffer(data, np.uint8), self.cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("could not read the photo")
        h, w = img.shape[:2]
        with self.lock:
            r = self.det(img, conf=0.15, verbose=False)[0]
            if len(r.boxes) == 0:
                return {"box": None, "det_conf": 0.0, "det_class": "", "bin": None, "src": "NO_TAG", "bin_conf": 0.0}
            i = int(r.boxes.conf.argmax())
            b = r.boxes[i]
            det_conf = float(b.conf)
            out = {"box": [round(v, 4) for v in b.xywhn[0].tolist()], "det_conf": det_conf,
                   "det_class": r.names[int(b.cls)]}
            if det_conf < self.det_conf:
                return {**out, "bin": None, "src": "NO_TAG", "bin_conf": 0.0}

            x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
            pad = int(0.08 * max(x2 - x1, y2 - y1))
            crop = img[max(0, y1 - pad):min(h, y2 + pad), max(0, x1 - pad):min(w, x2 + pad)]
            payload = self.decode_tag(crop, self.qr)
            tag_bin = self.bin_from_payload(payload, self.bins) if payload else None
            if tag_bin:
                return {**out, "bin": tag_bin, "src": "TAG", "bin_conf": 1.0, "payload": payload}
            if self.cls is None:
                return {**out, "bin": None, "src": "UNSURE", "bin_conf": 0.0}
            p = self.cls(crop, imgsz=224, verbose=False)[0].probs
            name, conf = self.cls.names[int(p.top1)], float(p.top1conf)
            src = "AI" if conf >= self.cls_conf else "UNSURE"
            return {**out, "bin": name, "src": src, "bin_conf": conf}


# --------------------------------------------------------------- photo log
def read_rows():
    if not CSV_PATH.exists():
        return []
    with CSV_PATH.open(newline="") as f:
        return list(csv.DictReader(f))


def write_rows(rows):
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CSV_PATH.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore", restval="")
        w.writeheader()
        w.writerows(rows)


def slug(s: str, default: str = "item") -> str:
    s = re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:40]
    return s or default


def check_name(split, name):
    if split not in SPLITS or not NAME_RE.fullmatch(name or ""):
        raise ValueError("bad photo name")


def pred_fields(pred: dict) -> dict:
    return {"det_conf": f"{pred.get('det_conf', 0):.2f}" if pred.get("box") else "",
            "det_class": pred.get("det_class", ""), "pred_bin": pred.get("bin") or "",
            "pred_src": pred.get("src", ""), "pred_conf": f"{pred.get('bin_conf', 0):.2f}" if pred.get("bin") else ""}


def save_confirmed(data: bytes, pred: dict) -> dict:
    """A confident answer the user confirmed: save the photo with the detector's box as its label."""
    if not data.startswith(b"\xff\xd8"):
        raise ValueError("expected a JPEG")
    bin_, cond, box = pred.get("bin"), pred.get("det_class"), pred.get("box")
    if bin_ not in BINS or cond not in CONDITIONS:
        raise ValueError("nothing to confirm")
    if not (isinstance(box, list) and len(box) == 4 and all(isinstance(v, (int, float)) for v in box)):
        raise ValueError("bad box")
    x, y, w, h = (min(1.0, max(0.0, float(v))) for v in box)
    stamp = datetime.now()
    name = f"{bin_}_item_{stamp:%Y%m%d_%H%M%S_%f}"[:-3] + ".jpg"
    with file_lock:
        lbl_dir, img_dir = REAL / "labels" / "test", REAL / "images" / "test"
        lbl_dir.mkdir(parents=True, exist_ok=True)
        img_dir.mkdir(parents=True, exist_ok=True)
        # label before the image lands, so autolabel --watch never writes its own guess
        (lbl_dir / (name[:-4] + ".txt")).write_text(f"{CONDITIONS.index(cond)} {x:.4f} {y:.4f} {w:.4f} {h:.4f}\n")
        (img_dir / name).write_bytes(data)
        row = {"file": name, "split": "test", "bin": bin_, "condition": cond, "item": "item",
               "taken_at": stamp.isoformat(timespec="seconds"), "box_found": "yes", **pred_fields(pred),
               "source": "confirmed"}
        write_rows(read_rows() + [row])
    return row


def save_pending(data: bytes, pred: dict | None) -> dict:
    """Save a photo into the test set right away; it is labeled afterwards."""
    if not data.startswith(b"\xff\xd8"):
        raise ValueError("expected a JPEG")
    stamp = datetime.now()
    name = f"unlabeled_{stamp:%Y%m%d_%H%M%S_%f}"[:-3] + ".jpg"
    d = REAL / "images" / "test"
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_bytes(data)
    pred = pred or {}
    row = {"file": name, "split": "test", "bin": "unlabeled", "condition": "", "item": "",
           "taken_at": stamp.isoformat(timespec="seconds"), "box_found": "no", **pred_fields(pred),
           "source": "pending"}
    with file_lock:
        write_rows(read_rows() + [row])
    return row


def label_photo(split, name, bin_, cond, item, box):
    """Give a saved photo its bin/condition, and its label file if there is a box.

    condition "no_tag" sends the whole photo to data/real/no_tag/<bin>/ with no box.
    """
    check_name(split, name)
    if bin_ not in BINS or (cond not in CONDITIONS and cond != NO_TAG):
        raise ValueError("pick a bin and a condition")
    if cond == NO_TAG:
        box = None
    if box is not None:
        if not (isinstance(box, list) and len(box) == 4 and all(isinstance(v, (int, float)) for v in box)):
            raise ValueError("bad box")
        x, y, w, h = (min(1.0, max(0.0, float(v))) for v in box)
        if w < 0.005 or h < 0.005:
            raise ValueError("box is too small")
    with file_lock:
        rows = read_rows()
        row = next((r for r in rows if r["file"] == name and r["split"] == split), None)
        src = photo_path(split, name)
        if row is None or not src.exists():
            raise ValueError("photo not found")

        new_name = f"{bin_}_{slug(item)}_{name.split('_', 1)[1]}" if name.startswith("unlabeled_") else name
        if cond == NO_TAG:
            new_split, dst_dir = NO_TAG, REAL / NO_TAG / bin_
        elif box is not None:
            new_split, dst_dir = "test", REAL / "images" / "test"
        else:
            new_split, dst_dir = "needs_box", REAL / "needs_box"
        dst_dir.mkdir(parents=True, exist_ok=True)
        (REAL / "labels" / "test" / (name[:-4] + ".txt")).unlink(missing_ok=True)
        if box is not None:
            lbl_dir = REAL / "labels" / "test"
            lbl_dir.mkdir(parents=True, exist_ok=True)
            # Label before the image lands, so autolabel --watch never writes the model's guess.
            (lbl_dir / (new_name[:-4] + ".txt")).write_text(f"{CONDITIONS.index(cond)} {x:.4f} {y:.4f} {w:.4f} {h:.4f}\n")
        src.replace(dst_dir / new_name)

        row.update(file=new_name, split=new_split, bin=bin_, condition=cond, item=slug(item),
                   box_found="yes" if box is not None else "no")
        write_rows(rows)
    return row


def photo_path(split, name):
    if split == NO_TAG:  # data/real/no_tag/<bin>/<name>
        return next((REAL / NO_TAG).glob(f"*/{name}"), REAL / NO_TAG / name)
    return (REAL / "needs_box" if split == "needs_box" else REAL / "images" / split) / name


def delete_photo(split, name):
    check_name(split, name)
    with file_lock:
        photo_path(split, name).unlink(missing_ok=True)
        (REAL / "labels" / "test" / (name[:-4] + ".txt")).unlink(missing_ok=True)
        write_rows([r for r in read_rows() if not (r["file"] == name and r["split"] == split)])


def stats():
    rows = read_rows()
    counts = {b: 0 for b in BINS}
    for r in rows:
        if r["split"] in ("test", "train", "val") and r["bin"] in counts:
            counts[r["bin"]] += 1
    no_tag = {b: sum(r["split"] == NO_TAG and r["bin"] == b for r in rows) for b in BINS}
    return {"counts": counts,
            "detected": detected,
            "no_tag": no_tag,
            "training": sum(r["split"] in ("train", "val") for r in rows),
            "unlabeled": sum(r["bin"] == "unlabeled" for r in rows),
            "needs_box": sum(r["split"] == "needs_box" for r in rows),
            "recent": rows[-12:][::-1]}


# ------------------------------------------------------------------ server
class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def send_body(self, body: bytes, ctype: str, code=200, cache=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        if cache:
            self.send_header("Cache-Control", cache)
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, obj, code=200):
        self.send_body(json.dumps(obj).encode(), "application/json", code)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path in ("/", "/index.html"):
            self.send_body((HERE / "index.html").read_bytes(), "text/html; charset=utf-8", cache="no-store")
        elif u.path == "/api/stats":
            self.send_json(stats())
        elif u.path.startswith("/photos/"):
            parts = u.path.split("/")
            try:
                if parts[2] not in ("train", "val"):  # scripts/prepare_real.py moves photos there
                    check_name(parts[2], parts[3])
                elif not NAME_RE.fullmatch(parts[3]):
                    raise ValueError
                p = photo_path(parts[2], parts[3])
                if not p.exists():
                    raise ValueError
                self.send_body(p.read_bytes(), "image/jpeg", cache="max-age=3600")
            except (ValueError, IndexError):
                self.send_error(404)
        else:
            self.send_error(404)

    def do_POST(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            n = int(self.headers.get("Content-Length", 0))
            if n > MAX_UPLOAD:
                raise ValueError("photo too large")
            data = self.rfile.read(n) if n else b""

            if u.path == "/api/detect":
                pred = pipe.run(data)
                pred["confident"] = pred["src"] in ("TAG", "AI")
                if not pred["confident"]:
                    pred["saved"] = save_pending(data, pred)
                    print(f"  not sure ({pred['src']}) -> saved test/{pred['saved']['file']}")
                else:
                    with file_lock:
                        detected[pred["bin"]] += 1
                    print(f"  {pred['bin'].upper()} via {pred['src']} {pred['bin_conf']:.2f}")
                self.send_json(pred)
            elif u.path == "/api/confirm":  # a confident answer was right: keep it as a labeled photo
                pred = json.loads(q.get("pred", "{}") or "{}")
                row = save_confirmed(data, pred if isinstance(pred, dict) else {})
                print(f"  confirmed -> saved test/{row['file']} ({row['bin']}, {row['condition']})")
                self.send_json(row)
            elif u.path == "/api/pending":  # a confident answer was wrong
                pred = json.loads(q.get("pred", "{}") or "{}")
                row = save_pending(data, pred if isinstance(pred, dict) else {})
                print(f"  marked wrong -> saved test/{row['file']}")
                self.send_json(row)
            elif u.path == "/api/label":
                body = json.loads(data or b"{}")
                row = label_photo(q.get("split", ""), q.get("file", ""), body.get("bin"), body.get("condition"),
                                  body.get("item", ""), body.get("box"))
                where = {"test": "test", NO_TAG: f"no_tag/{row['bin']}"}.get(row["split"], "needs_box (no box)")
                print(f"  labeled {row['file']}: {row['bin']} / {row['condition']} -> {where}")
                self.send_json(row)
            elif u.path == "/api/delete":
                delete_photo(q.get("split", ""), q.get("file", ""))
                print(f"  deleted {q.get('split')}/{q.get('file')}")
                self.send_json({"ok": True})
            else:
                self.send_error(404)
        except ValueError as e:
            self.send_json({"error": str(e)}, 400)
        except Exception as e:
            print(f"  error: {e!r}")
            self.send_json({"error": f"server error: {e}"}, 500)


def lan_ips():
    ips = set()
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))  # no packets sent; just picks the outgoing interface
        ips.add(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    return sorted(ip for ip in ips if not ip.startswith("127."))


def find_openssl():
    for p in (shutil.which("openssl"), r"C:\Program Files\Git\usr\bin\openssl.exe",
              r"C:\Program Files\Git\mingw64\bin\openssl.exe"):
        if p and Path(p).exists():
            return p
    return None


def ensure_cert(ips):
    """Self-signed certificate for this PC's addresses (kept in capture_app/.cert/)."""
    crt, key = CERT_DIR / "server.crt", CERT_DIR / "server.key"
    names = CERT_DIR / "names.txt"
    want = ",".join(["DNS:localhost", "IP:127.0.0.1"] + [f"IP:{ip}" for ip in ips])
    if crt.exists() and key.exists() and names.exists() and names.read_text() == want:
        return crt, key
    openssl = find_openssl()
    if not openssl:
        raise SystemExit("openssl not found (it comes with Git for Windows). Install it, or run with --http.")
    CERT_DIR.mkdir(exist_ok=True)
    subprocess.run([openssl, "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "825",
                    "-keyout", str(key), "-out", str(crt), "-subj", "/CN=BioTag Capture",
                    "-addext", f"subjectAltName={want}"], check=True, capture_output=True)
    names.write_text(want)
    print("made a new self-signed certificate")
    return crt, key


def main():
    global pipe
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--http", action="store_true", help="plain http instead of https")
    ap.add_argument("--det", default=str(ROOT / "models" / "biotag_det.pt"))
    ap.add_argument("--cls", default=str(ROOT / "models" / "biotag_cls.pt"))
    ap.add_argument("--det-conf", type=float, default=0.40, help="same as run_bin.py")
    ap.add_argument("--cls-conf", type=float, default=0.65, help="below this the answer counts as unsure")
    args = ap.parse_args()

    pipe = Pipeline(args.det, args.cls, args.det_conf, args.cls_conf)
    print(f"detector: {args.det}\nclassifier: {args.cls if pipe.cls else 'none (every tag counts as unsure)'}")

    ips = lan_ips()
    srv = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
    scheme = "http"
    if not args.http:
        crt, key = ensure_cert(ips)
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(crt, key)
        srv.socket = ctx.wrap_socket(srv.socket, server_side=True)
        scheme = "https"
    print(f"saving to {REAL}")
    print(f"open on this PC:    {scheme}://localhost:{args.port}")
    for ip in ips:
        print(f"open on your phone: {scheme}://{ip}:{args.port}")
    if scheme == "https":
        print('first time on the phone: tap "Advanced" -> "Proceed" on the certificate warning')
    print("Ctrl+C to stop")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
