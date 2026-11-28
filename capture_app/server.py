#!/usr/bin/env python3
"""
BioTag photo capture app: take photos of trash with a BioTag on your phone
and save them straight into data/real/ as labeled test/training data.

Each photo is saved to data/real/images/<split>/, the detector draws the box
around the sticker, and the label file is written to data/real/labels/<split>/
using the condition YOU picked (not the model's guess). Every photo also gets
a row in data/real/photos.csv with its bin, item, condition and box.

Run on the 3070 PC (from the repo root):
  .venv\\Scripts\\python capture_app\\server.py
Then open the printed address on your phone (same Wi-Fi, or the PC's
Tailscale IP). The camera button works over plain http, no HTTPS needed.

Options:
  --port 8000          port to listen on
  --model PATH         detector used to find the sticker box (default models/biotag_det.pt)
  --no-model           save photos without boxes (run scripts/autolabel.py later)
"""
import argparse
import csv
import json
import re
import socket
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
REAL = ROOT / "data" / "real"
CSV_PATH = REAL / "photos.csv"
CSV_FIELDS = ["file", "split", "bin", "condition", "item", "taken_at", "box_found", "det_conf", "det_class"]

BINS = ["recycle", "compost", "landfill"]
CONDITIONS = ["biotag_clean", "biotag_occluded", "biotag_stained", "biotag_damaged"]  # same order as train_detector.py
SPLITS = ["test", "val", "train"]
MAX_UPLOAD = 25 * 1024 * 1024

model = None
model_lock = threading.Lock()
file_lock = threading.Lock()


def slug(s: str, default: str = "item") -> str:
    s = re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:40]
    return s or default


def read_rows():
    if not CSV_PATH.exists():
        return []
    with CSV_PATH.open(newline="") as f:
        return list(csv.DictReader(f))


def write_rows(rows):
    with CSV_PATH.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)


def detect_box(data: bytes):
    """Return (x, y, w, h normalized, conf, model class name) of the best sticker box, or None."""
    if model is None:
        return None
    import cv2
    import numpy as np
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("could not read the photo")
    with model_lock:
        r = model(img, conf=0.15, verbose=False)[0]
    if len(r.boxes) == 0:
        return None
    i = int(r.boxes.conf.argmax())
    b = r.boxes[i]
    x, y, w, h = b.xywhn[0].tolist()
    return (x, y, w, h), float(b.conf), r.names[int(b.cls)]


def stats():
    rows = read_rows()
    counts = {s: {b: 0 for b in BINS} for s in SPLITS}
    for r in rows:
        if r["split"] in counts and r["bin"] in counts[r["split"]]:
            counts[r["split"]][r["bin"]] += 1
    return {"counts": counts, "recent": rows[-12:][::-1], "model": model is not None}


def save_photo(data: bytes, q: dict):
    bin_ = q.get("bin", [""])[0]
    cond = q.get("condition", [""])[0]
    split = q.get("split", ["test"])[0]
    if bin_ not in BINS or cond not in CONDITIONS or split not in SPLITS:
        raise ValueError("bad bin / condition / split")
    if not data.startswith(b"\xff\xd8"):
        raise ValueError("expected a JPEG")
    item = slug(q.get("item", [""])[0])

    stamp = datetime.now()
    name = f"{bin_}_{item}_{stamp:%Y%m%d_%H%M%S_%f}"[:-3]
    img_dir, lbl_dir = REAL / "images" / split, REAL / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    img_path = img_dir / f"{name}.jpg"

    # Write the label (or decide there is none) BEFORE the image appears, so a
    # running autolabel --watch never races us and writes the model's guess.
    found = detect_box(data)
    if found:
        (x, y, w, h), conf, det_class = found
        (lbl_dir / f"{name}.txt").write_text(f"{CONDITIONS.index(cond)} {x:.4f} {y:.4f} {w:.4f} {h:.4f}\n")
    tmp = img_dir / f".{name}.part"
    tmp.write_bytes(data)
    tmp.replace(img_path)

    row = {
        "file": img_path.name, "split": split, "bin": bin_, "condition": cond, "item": item,
        "taken_at": stamp.isoformat(timespec="seconds"),
        "box_found": "yes" if found else "no",
        "det_conf": f"{found[1]:.2f}" if found else "",
        "det_class": found[2] if found else "",
    }
    with file_lock:
        new = not CSV_PATH.exists()
        with CSV_PATH.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            if new:
                w.writeheader()
            w.writerow(row)
    return {**row, "box": list(found[0]) if found else None}


def delete_photo(split: str, name: str):
    if split not in SPLITS or not re.fullmatch(r"[a-z0-9_-]+\.jpg", name):
        raise ValueError("bad name")
    (REAL / "images" / split / name).unlink(missing_ok=True)
    (REAL / "labels" / split / (name[:-4] + ".txt")).unlink(missing_ok=True)
    with file_lock:
        write_rows([r for r in read_rows() if not (r["file"] == name and r["split"] == split)])


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass  # keep the console for our own messages

    def send_json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path in ("/", "/index.html"):
            body = (HERE / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif u.path == "/api/stats":
            self.send_json(stats())
        elif u.path.startswith("/photos/"):
            parts = u.path.split("/")
            if len(parts) == 4 and parts[2] in SPLITS and re.fullmatch(r"[a-z0-9_-]+\.jpg", parts[3]):
                p = REAL / "images" / parts[2] / parts[3]
                if p.exists():
                    body = p.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Cache-Control", "max-age=3600")
                    self.end_headers()
                    self.wfile.write(body)
                    return
            self.send_error(404)
        else:
            self.send_error(404)

    def do_POST(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        try:
            n = int(self.headers.get("Content-Length", 0))
            if n > MAX_UPLOAD:
                raise ValueError("photo too large")
            data = self.rfile.read(n) if n else b""
            if u.path == "/api/photo":
                row = save_photo(data, q)
                box = "box ok" if row["box"] else "NO BOX - label by hand"
                print(f"  saved {row['split']}/{row['file']}  {row['condition']}  {box}")
                self.send_json(row)
            elif u.path == "/api/delete":
                delete_photo(q.get("split", [""])[0], q.get("file", [""])[0])
                print(f"  deleted {q.get('split', [''])[0]}/{q.get('file', [''])[0]}")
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


def main():
    global model
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model", default=str(ROOT / "models" / "biotag_det.pt"))
    ap.add_argument("--no-model", action="store_true")
    args = ap.parse_args()

    if not args.no_model:
        try:
            from ultralytics import YOLO
            model = YOLO(args.model)
            print(f"detector: {args.model}")
        except Exception as e:  # missing file or ultralytics: still useful without boxes
            print(f"no detector ({e}); photos will be saved without labels")

    srv = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
    print(f"saving to {REAL}")
    print("open on this PC:   http://localhost:%d" % args.port)
    for ip in lan_ips():
        print("open on your phone: http://%s:%d" % (ip, args.port))
    print("Ctrl+C to stop")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
