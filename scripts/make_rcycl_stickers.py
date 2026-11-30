#!/usr/bin/env python3
"""
Redraws the Rcycl stickers, print-ready, with a large, sharp QR code.

The original sticker images are soft (some were cropped out of a sheet and
scaled up), and their QR code is only about 30% of the sticker width, so a
webcam or Pi Camera sees the QR squares smeared together. These stickers keep
the same look (coloured band, headline, item name, code) but:
  - the QR code is drawn pixel-exact at print resolution (no scaling),
  - it is about 45% of the sticker width, with its white border (quiet zone),
  - every code in jetson/biotag/rcycl_codes.json gets a sticker, including
    Nature Valley and Cheetos, which had none.

  python scripts/make_rcycl_stickers.py                    # 2 in stickers, 600 dpi
  python scripts/make_rcycl_stickers.py --size 2.5 --copies 2

Writes:
  assets/stickers_print/<bin>/<code>.png      one sticker per code
  assets/stickers_print/rcycl_stickers.pdf    US Letter sheets, print at 100% / "actual size"
Each PNG is checked with run_bin.py's decoder before it is saved.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import qrcode
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
CODES = ROOT / "jetson" / "biotag" / "rcycl_codes.json"
sys.path.insert(0, str(ROOT / "app"))

BIN_DIR = {"R": "recycle", "C": "compost", "L": "landfill"}
# band colour, lower panel colour, band text colour
STYLE = {
    "R": ((14, 90, 170), (154, 184, 222), (255, 255, 255)),
    "C": ((27, 122, 61), (155, 204, 172), (255, 255, 255)),
    "L": ((76, 80, 84), (198, 201, 204), (255, 255, 255)),
    "OTHERS": ((240, 180, 0), (240, 180, 0), (25, 25, 25)),
}
# Band text per code, taken from the current stickers. New codes fall back to
# the bin name and the item name.
BAND = {
    "BT-BOTL-0101": ("RECYCLE", "EMPTY IT · CAP BACK ON"),
    "BT-NAPK-0102": ("COMPOST", "SOILED PAPER · NEVER RECYCLE"),
    "BT-PCTR-0103": ("RINSE FIRST", "RIGID PLASTIC · RINSE IT OUT"),
    "BT-TOUT-0104": ("COMPOST", "FIBER ONLY · DON'T SCRAPE IT"),
    "BT-MCAN-0105": ("RECYCLE", "ALUMINUM OR STEEL · EMPTY IT"),
    "BT-OTHR-0106": ("OTHERS", "ASK STAFF · IF UNSURE, LANDFILL"),
    "BT-LAND-0107": ("LANDFILL", "FILM · FOAM · LINED PAPER"),
    "BT-AQUA-0001": ("RECYCLE", "PET #1 · CAP BACK ON · CRV"),
    "BT-TAPA-0002": ("RINSE FIRST", "GLASS · RINSE THE SAUCE OUT"),
    "BT-GLBE-0003": ("RINSE FIRST", "PLASTIC · RINSE THE HONEY OUT"),
    "BT-NVAL-0004": ("LANDFILL", "FOIL-LINED WRAPPER"),
    "BT-CHTO-0005": ("LANDFILL", "CHIP BAG · FOIL FILM"),
    "BT-CELS-0007": ("RECYCLE", "ALUMINUM CAN · CRV · EMPTY IT"),
}
DEFAULT_HEAD = {"R": "RECYCLE", "C": "COMPOST", "L": "LANDFILL"}
FONT_PATHS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/Library/Fonts/Arial Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
]


def font(px):
    for p in FONT_PATHS:
        if Path(p).exists():
            return ImageFont.truetype(p, px)
    return ImageFont.load_default(px)


def fit(draw, text, max_w, px):
    """Largest font up to px that fits text in max_w."""
    while px > 8:
        f = font(px)
        if draw.textlength(text, font=f) <= max_w:
            return f
        px -= 2
    return font(px)


def wrap(draw, text, f, max_w):
    lines, cur = [], ""
    for word in text.split():
        trial = f"{cur} {word}".strip()
        if draw.textlength(trial, font=f) <= max_w or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = word
    return lines + [cur] if cur else lines


def qr_image(text, side):
    """QR code with a 4-module white border, scaled by a whole number so every square is sharp."""
    q = qrcode.QRCode(error_correction=qrcode.constants.ERROR_CORRECT_M, border=4, box_size=1)
    q.add_data(text)
    q.make(fit=True)
    m = np.array(q.get_matrix(), dtype=bool)          # includes the border
    box = max(1, side // m.shape[0])
    img = np.where(m, 0, 255).astype(np.uint8).repeat(box, 0).repeat(box, 1)
    return Image.fromarray(img).convert("RGB")


def sticker(code, info, width):
    head, sub = BAND.get(code, (DEFAULT_HEAD[info["bin"]], info["name"].upper()))
    band_col, panel_col, band_txt = STYLE["OTHERS" if head == "OTHERS" else info["bin"]]
    W, H = width, int(width * 0.96)
    band_h = int(H * 0.42)
    img = Image.new("RGB", (W, H), panel_col)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, band_h], fill=band_col)

    # band: headline + subline, centred
    pad = int(W * 0.05)
    hf = fit(d, head, W - 2 * pad, int(H * 0.17))
    sf = fit(d, sub, W - 2 * pad, int(H * 0.055))
    hh = hf.getbbox(head)[3]
    sh = sf.getbbox(sub)[3]
    gap = int(H * 0.03)
    y = (band_h - hh - gap - sh) // 2
    d.text(((W - d.textlength(head, font=hf)) / 2, y), head, font=hf, fill=band_txt)
    d.text(((W - d.textlength(sub, font=sf)) / 2, y + hh + gap), sub, font=sf, fill=band_txt)

    # lower panel: big QR on the left (white border included), name + code on the right
    panel_h = H - band_h
    qside = int(min(panel_h * 0.92, W * 0.50))
    q = qr_image(code, qside)
    qx, qy = int(W * 0.035), band_h + (panel_h - q.height) // 2
    img.paste(q, (qx, qy))
    tx = qx + q.width + int(W * 0.035)
    tw = W - tx - pad
    nf = font(int(H * 0.075))
    lines = wrap(d, info["name"], nf, tw)
    while (len(lines) > 3 or max(d.textlength(ln, font=nf) for ln in lines) > tw) and nf.size > 12:
        nf = font(nf.size - 2)
        lines = wrap(d, info["name"], nf, tw)
    cf = fit(d, code, tw, int(H * 0.06))
    lh = int(nf.size * 1.15)
    block = lh * len(lines) + int(H * 0.03) + cf.size
    y = band_h + (panel_h - block) // 2
    dark = band_txt if head == "OTHERS" else (20, 20, 20)
    for ln in lines:
        d.text((tx, y), ln, font=nf, fill=dark)
        y += lh
    d.text((tx, y + int(H * 0.03)), code, font=cf, fill=(60, 60, 60) if head != "OTHERS" else dark)

    # rounded corners on white
    mask = Image.new("L", (W, H), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, W - 1, H - 1], radius=int(W * 0.06), fill=255)
    out = Image.new("RGB", (W, H), (255, 255, 255))
    out.paste(img, (0, 0), mask)
    return out


def check(img, code):
    """Reads the sticker back with run_bin.py's decoder, full size and shrunk to webcam scale."""
    import run_bin
    qr = cv2.QRCodeDetector()
    bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    for target in (bgr.shape[1], 250, 150):
        s = target / bgr.shape[1]
        small = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        if run_bin.decode_tag(small, qr) != code:
            return f"not readable at {target}px wide"
    return None


def sheets(stickers, size_px, dpi):
    """Lays stickers out on US Letter pages with a thin grey cut outline."""
    pw, ph = int(8.5 * dpi), int(11 * dpi)
    margin, gap = int(0.4 * dpi), int(0.2 * dpi)
    w, h = stickers[0].size
    cols = max(1, (pw - 2 * margin + gap) // (w + gap))
    rows = max(1, (ph - 2 * margin + gap) // (h + gap))
    pages = []
    for i in range(0, len(stickers), cols * rows):
        page = Image.new("RGB", (pw, ph), "white")
        d = ImageDraw.Draw(page)
        for j, st in enumerate(stickers[i:i + cols * rows]):
            x = margin + (j % cols) * (w + gap)
            y = margin + (j // cols) * (h + gap)
            page.paste(st, (x, y))
            d.rounded_rectangle([x - 2, y - 2, x + w + 1, y + h + 1], radius=int(w * 0.06),
                                outline=(190, 190, 190), width=2)
        pages.append(page)
    return pages


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", type=float, default=2.0, help="sticker width in inches (default 2)")
    ap.add_argument("--dpi", type=int, default=600)
    ap.add_argument("--copies", type=int, default=1, help="copies of each sticker on the PDF")
    ap.add_argument("--codes", default=str(CODES))
    ap.add_argument("--out", default=str(ROOT / "assets" / "stickers_print"))
    args = ap.parse_args()

    codes = {k: v for k, v in json.loads(Path(args.codes).read_text()).items() if not k.startswith("_")}
    out = Path(args.out)
    width = int(args.size * args.dpi)
    made, failed = [], []
    for code, info in codes.items():
        img = sticker(code, info, width)
        problem = check(img, code)
        if problem:
            failed.append(f"{code}: {problem}")
            continue
        d = out / BIN_DIR[info["bin"]]
        d.mkdir(parents=True, exist_ok=True)
        img.save(d / f"{code}.png", dpi=(args.dpi, args.dpi))
        made.append(img)
        print(f"  {BIN_DIR[info['bin']]:<8} {code}  {info['name']}")

    if made:
        pages = sheets([m for m in made for _ in range(args.copies)], width, args.dpi)
        pdf = out / "rcycl_stickers.pdf"
        pages[0].save(pdf, save_all=True, append_images=pages[1:], resolution=args.dpi)
        print(f"{len(made)} stickers in {out}/, {len(pages)} page(s) in {pdf.name} "
              f'({args.size}" wide, print at 100% / actual size)')
    if failed:
        raise SystemExit("did not pass the read check:\n  " + "\n  ".join(failed))


if __name__ == "__main__":
    main()
