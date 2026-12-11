"""The bin's live screen: camera view with item boxes on the left, result panel on the right.

Layout, colors and type follow the Figma design "BioTag Bin Screen" (frames "Ready" and
"Sorted: Recycle"; the color names below are its variables). Text is drawn with Inter from
assets/fonts through Pillow; if Pillow or the fonts are missing it falls back to OpenCV's font.

draw(frame, dets, state, counts, fps, items=...) returns a 1280x720 BGR image for app/run_bin.py.
The pieces it is built from (video, live_chip, title, result_card, details, dot_rows, ...) are also
used by the other bin app's screen, jetson/biotag/display.py.
  state["banner_bin"]  bin just sorted (shows the colored result card), or absent for "Ready"
  state["banner_sub"]  line under the big word
  state["info"]        detail rows, "Label: value" strings
  state["greenpt"]     GreenPT's answer {"bin", "confidence", "item", "reason"}, or {"status": "asking" | "failed"},
                       shown in a GREENPT THINKS box under the details; absent / None = no box
  state["ask"]         True: show the "Is the AI right?" Right / Wrong buttons (rects in ASK_BUTTONS)
  state["ask_done"]    text shown in their place once answered, e.g. "Thanks! Saved as right"
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:  # pragma: no cover - Pillow ships with ultralytics
    Image = None

FONT_DIR = Path(__file__).resolve().parent.parent / "assets" / "fonts"
FONT_FILES = {"medium": "Inter-Medium.ttf", "semibold": "Inter-SemiBold.ttf", "bold": "Inter-Bold.ttf"}


def _bgr(h):
    return int(h[5:7], 16), int(h[3:5], 16), int(h[1:3], 16)


# Figma variables (collection "BioTag"), as BGR
C = {k: _bgr(v) for k, v in {
    "bg": "#0F1216", "surface": "#1A1F25", "border": "#2A313A", "text": "#F3F5F7", "muted": "#8B95A1",
    "recycle": "#2F80ED", "compost": "#34A853", "landfill": "#6B7280", "unsure": "#F2A93B", "live": "#34D399",
    "error": "#EF4444",
}.items()}
BINS = ("recycle", "compost", "landfill")

W, H = 1280, 720
PAD = 16
VIDEO = (PAD, PAD, 932, H - 2 * PAD)            # x, y, w, h of the camera card
PANEL_X, PANEL_W = PAD + 932 + PAD, 300
RADIUS = 14


def bin_color(b):
    return C.get(b, C["unsure"])


def _blend(a, b, t):
    """Color a mixed toward b by t (0..1): stands in for Figma's layer opacity."""
    return tuple(int(round(x + (y - x) * t)) for x, y in zip(a, b))


# ---------------------------------------------------------------- shapes
def rrect(img, x, y, w, h, r, color, thickness=-1):
    """Rounded rectangle, filled (thickness=-1) or outlined, anti-aliased."""
    x, y, w, h, r = int(x), int(y), int(w), int(h), int(min(r, w / 2, h / 2))
    x2, y2 = x + w - 1, y + h - 1
    if thickness < 0:
        cv2.rectangle(img, (x + r, y), (x2 - r, y2), color, -1)
        cv2.rectangle(img, (x, y + r), (x2, y2 - r), color, -1)
        for cx, cy in ((x + r, y + r), (x2 - r, y + r), (x + r, y2 - r), (x2 - r, y2 - r)):
            cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_AA)
        return
    t = thickness
    for p, q in (((x + r, y), (x2 - r, y)), ((x + r, y2), (x2 - r, y2)),
                 ((x, y + r), (x, y2 - r)), ((x2, y + r), (x2, y2 - r))):
        cv2.line(img, p, q, color, t, cv2.LINE_AA)
    for (cx, cy), a in (((x + r, y + r), 180), ((x2 - r, y + r), 270), ((x2 - r, y2 - r), 0), ((x + r, y2 - r), 90)):
        cv2.ellipse(img, (cx, cy), (r, r), a, 0, 90, color, t, cv2.LINE_AA)


@lru_cache(maxsize=4)
def _outside_mask(w, h, r):
    """True where a w x h box lies outside its rounded corners."""
    m = np.zeros((h, w), np.uint8)
    rrect(m, 0, 0, w, h, r, 255)
    return m < 128


def round_corners(img, x, y, w, h, r, color):
    """Paint color outside the rounded corners of the box (only the four r x r corner squares)."""
    out = _outside_mask(2 * r, 2 * r, r)
    for cx, cy, sl in ((x, y, (slice(0, r), slice(0, r))), (x + w - r, y, (slice(0, r), slice(r, 2 * r))),
                       (x, y + h - r, (slice(r, 2 * r), slice(0, r))),
                       (x + w - r, y + h - r, (slice(r, 2 * r), slice(r, 2 * r)))):
        img[cy:cy + r, cx:cx + r][out[sl]] = color


# ------------------------------------------------------------------ text
@lru_cache(maxsize=32)
def _font(weight, size):
    if Image is None:
        return None
    try:
        return ImageFont.truetype(str(FONT_DIR / FONT_FILES[weight]), size)
    except OSError:
        return None


@lru_cache(maxsize=4096)
def _width(s, weight, size, tracking):
    f = _font(weight, size)
    if f is None:
        return cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, size / 30, 1)[0][0]
    if tracking:  # letter-spaced text is drawn one letter at a time, so measure it that way too
        return sum(f.getlength(ch) for ch in s) + tracking * size * max(0, len(s) - 1)
    return f.getlength(s)


@lru_cache(maxsize=1024)
def _sprite(s, weight, size, tracking):
    """(alpha mask as float32 HxWx1, x offset, y offset from the capital-letter top). Rendered once per
    string: most labels repeat every frame, and Pillow is far slower than blending a cached mask."""
    f = _font(weight, size)
    ascent, descent = f.getmetrics()
    cap = -f.getbbox("H", anchor="ls")[1]
    pad = 2
    w = int(np.ceil(_width(s, weight, size, tracking))) + 2 * pad
    im = Image.new("L", (max(1, w), ascent + descent + 2 * pad), 0)
    d = ImageDraw.Draw(im)
    x = pad
    if tracking:
        for ch in s:
            d.text((x, pad + ascent), ch, font=f, fill=255, anchor="ls")
            x += f.getlength(ch) + tracking * size
    else:
        d.text((x, pad + ascent), s, font=f, fill=255, anchor="ls")
    a = np.asarray(im, np.float32)[..., None] / 255.0
    return a, -pad, -(pad + ascent - cap)


class Text:
    """Text placed while the shapes are drawn, blended in at the end (so it sits on top)."""

    def __init__(self):
        self.items = []

    def width(self, s, weight, size, tracking=0.0):
        return _width(s, weight, size, tracking)

    def fit(self, s, weight, size, max_w):
        """s, cut short with an ellipsis if it is wider than max_w."""
        if self.width(s, weight, size) <= max_w:
            return s
        while s and self.width(s + "…", weight, size) > max_w:
            s = s[:-1]
        return s.rstrip() + "…"

    def add(self, x, y, s, weight, size, color, align="left", tracking=0.0):
        """y is the top of the capital letters; tracking is extra space per letter, in em."""
        if align != "left":
            w = self.width(s, weight, size, tracking)
            x -= w if align == "right" else w / 2
        self.items.append((x, y, s, weight, size, color, tracking))

    def render(self, img):
        if any(_font(w, sz) is None for _, _, _, w, sz, _, _ in self.items):   # no Pillow / fonts
            for x, y, s, weight, size, color, _ in self.items:
                cv2.putText(img, s, (int(x), int(y + size * 0.72)), cv2.FONT_HERSHEY_SIMPLEX, size / 30, color,
                            2 if weight != "medium" else 1, cv2.LINE_AA)
            return img
        H, W = img.shape[:2]
        for x, y, s, weight, size, color, tracking in self.items:
            a, dx, dy = _sprite(s, weight, size, tracking)
            x0, y0 = int(round(x)) + dx, int(round(y)) + dy
            x1, y1 = max(0, x0), max(0, y0)
            x2, y2 = min(W, x0 + a.shape[1]), min(H, y0 + a.shape[0])
            if x2 <= x1 or y2 <= y1:
                continue
            roi = img[y1:y2, x1:x2]
            m = a[y1 - y0:y2 - y0, x1 - x0:x2 - x0]
            roi[:] = (roi + (np.array(color, np.float32) - roi) * m).astype(np.uint8)
        return img


# ---------------------------------------------------------------- pieces
def _split(line):
    label, sep, value = line.partition(": ")
    return (label, value) if sep else (line, "")


def tag(img, txt, x, y, label, col):
    """A colored pill with a white label whose bottom-left corner is at (x, y)."""
    size, padx, h = 14, 10, 26
    w = int(txt.width(label, "semibold", size, 0.02)) + 2 * padx
    x = int(max(0, min(x, img.shape[1] - w)))
    y = int(max(h, y))
    rrect(img, x, y - h, w, h, 6, col)
    txt.add(x + padx, y - h + 8, label, "semibold", size, C["text"], tracking=0.02)


@lru_cache(maxsize=1)
def _background():
    """Page color plus the empty camera card. Copying this beats filling with a color tuple (~5 ms)."""
    bg = np.empty((H, W, 3), np.uint8)
    bg[...] = np.array(C["bg"], np.uint8)
    rrect(bg, *VIDEO, RADIUS, C["surface"])
    return bg


def new_canvas():
    return _background().copy(), Text()


def video(canvas, frame, shapes=()):
    """Paste the camera frame, letterboxed, into the camera card. shapes are drawn on it first, in frame
    pixels: ("rect", (x1, y1, x2, y2), color, thickness, radius) or ("poly", points, color, thickness).
    Returns to_canvas(x, y), which maps a frame point to the canvas (for labels drawn over the card)."""
    vx, vy, vw, vh = VIDEO
    fh, fw = frame.shape[:2]
    s = min(vw / fw, vh / fh)
    sw, sh = int(fw * s), int(fh * s)
    ox, oy = vx + (vw - sw) // 2, vy + (vh - sh) // 2
    vid = cv2.resize(frame, (sw, sh))
    for kind, geo, col, th, *more in shapes:
        if kind == "rect":
            x1, y1, x2, y2 = [int(v * s) for v in geo]
            rrect(vid, x1, y1, x2 - x1, y2 - y1, more[0] if more else 6, col, th)
        else:
            pts = (np.asarray(geo, np.float32).reshape(-1, 2) * s).astype(np.int32)
            cv2.polylines(vid, [pts], True, col, th, cv2.LINE_AA)
    canvas[oy:oy + sh, ox:ox + sw] = vid
    round_corners(canvas, vx, vy, vw, vh, RADIUS, C["bg"])  # keep the card's corners round over the video
    return lambda x, y: (x * s + ox, y * s + oy)


def live_chip(canvas, txt, note="", dot=None):
    """The "LIVE  <note>" chip at the top-left of the camera card."""
    cw = 12 + 8 + 8 + int(txt.width("LIVE", "semibold", 13, 0.06)) + 12
    if note:
        cw += 8 + int(txt.width(note, "medium", 13))
    cx, cy = VIDEO[0] + 16, VIDEO[1] + 16
    roi = canvas[cy:cy + 28, cx:cx + cw]
    chip = roi.copy()
    rrect(chip, 0, 0, cw, 28, 14, C["bg"])
    cv2.addWeighted(chip, 0.75, roi, 0.25, 0, dst=roi)
    cv2.circle(canvas, (cx + 16, cy + 14), 4, dot or C["live"], -1, cv2.LINE_AA)
    txt.add(cx + 28, cy + 9, "LIVE", "semibold", 13, C["text"], tracking=0.06)
    if note:
        txt.add(cx + 28 + txt.width("LIVE", "semibold", 13, 0.06) + 8, cy + 9, note, "medium", 13, C["muted"])


def title(txt):
    """'BioTag Smart Bin' at the top of the panel. Returns the y where the next section starts."""
    y = PAD + 6
    txt.add(PANEL_X, y + 1, "BioTag", "bold", 20, C["text"])
    txt.add(PANEL_X + txt.width("BioTag ", "bold", 20), y + 1, "Smart Bin", "medium", 20, C["muted"])
    return y + 24 + 24


def result_card(canvas, txt, y, color, over, big, sub):
    """The big card: filled with color (a sorted item), or an outlined empty card when color is None."""
    px, card_h = PANEL_X, 176
    if color is not None:
        rrect(canvas, px, y, PANEL_W, card_h, RADIUS, color)
        big_size, over_col, sub_col = 44, _blend(color, C["text"], 0.8), _blend(color, C["text"], 0.85)
    else:
        rrect(canvas, px, y, PANEL_W, card_h, RADIUS, C["border"])
        rrect(canvas, px + 1, y + 1, PANEL_W - 2, card_h - 2, RADIUS - 1, C["surface"])
        big_size, over_col, sub_col = 40, C["muted"], C["muted"]
    big = txt.fit(big, "bold", big_size, PANEL_W - 48)
    sub = txt.fit(sub, "medium", 15, PANEL_W - 48)
    big_cap = int(big_size * 0.73)
    block = 9 + 14 + big_cap + 14 + 11           # overline, gap, big word, gap, sub line
    ty = y + (card_h - block) // 2
    txt.add(px + 24, ty, over, "semibold", 12, over_col, tracking=0.10)
    txt.add(px + 24, ty + 9 + 14, big, "bold", big_size, C["text"], tracking=0.02 if color is not None else -0.01)
    txt.add(px + 24, ty + 9 + 14 + big_cap + 14, sub, "medium", 15, sub_col)
    return y + card_h + 24


def details(canvas, txt, y, rows, heading="DETAILS", max_rows=6):
    """Label/value rows (gray label, white value on the right) under an overline."""
    px, right = PANEL_X, PANEL_X + PANEL_W
    txt.add(px, y, heading, "semibold", 12, C["muted"], tracking=0.10)
    y += 9 + 4
    for label, value in rows[:max_rows]:
        txt.add(px, y + 11, label, "medium", 15, C["muted"])
        if value:
            lw = txt.width(label, "medium", 15)
            txt.add(right, y + 11, txt.fit(value, "semibold", 15, PANEL_W - lw - 16), "semibold", 15, C["text"],
                    align="right")
        cv2.line(canvas, (px, y + 31), (right - 1, y + 31), C["border"], 1)
        y += 32 + 4
    return y


def greenpt_section(canvas, txt, y, bottom, g):
    """The GREENPT THINKS box, as in the phone app: bin and confidence, the item, then the reason
    wrapped in as many lines as fit above bottom (the last one ends in "..." if it is cut short)."""
    px, right = PANEL_X, PANEL_X + PANEL_W
    if y + 9 + 13 + 16 > bottom:
        return
    txt.add(px, y, "GREENPT THINKS", "semibold", 12, C["muted"], tracking=0.10)
    y += 9 + 13
    if "bin" not in g:
        note = "Looking at the item\u2026" if g.get("status") == "asking" else "No answer"
        txt.add(px, y, note, "medium", 15, C["muted"])
        return
    cv2.circle(canvas, (px + 5, y + 6), 5, bin_color(g["bin"]), -1, cv2.LINE_AA)
    txt.add(px + 22, y, g["bin"].upper(), "bold", 16, C["text"], tracking=0.02)
    txt.add(right, y, f"{g['confidence']:.0%} sure", "semibold", 15, C["text"], align="right")
    y += 12 + 12
    item = g.get("item", "")
    if item and y + 14 <= bottom:
        txt.add(px, y, txt.fit(item[0].upper() + item[1:], "semibold", 14, PANEL_W), "semibold", 14, C["text"])
        y += 10 + 10
    words = g.get("reason", "").split()
    while words and y + 14 <= bottom:
        last = y + 18 + 14 > bottom
        n = len(words)
        while n > 1 and txt.width(" ".join(words[:n]), "medium", 13) > PANEL_W:
            n -= 1
        line = " ".join(words if last else words[:n])
        txt.add(px, y, txt.fit(line, "medium", 13, PANEL_W), "medium", 13, C["muted"])
        words = [] if last else words[n:]
        y += 18


ASK_H = 48                                        # Right / Wrong buttons, just above the session counts
ASK_Y = H - PAD - 8 - (3 * 32 - 2) - 10 - 18 - 9 - 16 - ASK_H
ASK_W = (PANEL_W - 12) // 2
ASK_BUTTONS = {"right": (PANEL_X, ASK_Y, ASK_W, ASK_H),
               "wrong": (PANEL_X + PANEL_W - ASK_W, ASK_Y, ASK_W, ASK_H)}   # x, y, w, h on the 1280x720 screen
ASK_TOP = ASK_Y - 9 - 8                           # where the "IS THE AI RIGHT?" overline starts


def hit(x, y):
    """"right", "wrong" or None for a click at (x, y) on the 1280x720 screen."""
    for name, (bx, by, bw, bh) in ASK_BUTTONS.items():
        if bx <= x < bx + bw and by <= y < by + bh:
            return name
    return None


def ask_buttons(canvas, txt, done=""):
    """The "Is the AI right?" question: two big buttons (keys Y / N), or the thank-you line once answered."""
    px, right = PANEL_X, PANEL_X + PANEL_W
    txt.add(px, ASK_TOP, "IS THE AI RIGHT?", "semibold", 12, C["muted"], tracking=0.10)
    if done:
        rrect(canvas, px, ASK_Y, PANEL_W, ASK_H, 10, C["surface"])
        txt.add(px + PANEL_W // 2, ASK_Y + ASK_H // 2 - 6, txt.fit(done, "semibold", 16, PANEL_W - 24), "semibold", 16,
                C["text"], align="center")
        return
    txt.add(right, ASK_TOP, "KEYS Y / N", "semibold", 12, C["muted"], align="right", tracking=0.10)
    for name, label, color in (("right", "Right", C["compost"]), ("wrong", "Wrong", C["error"])):
        x, y, w, h = ASK_BUTTONS[name]
        rrect(canvas, x, y, w, h, 10, color)
        txt.add(x + w // 2, y + h // 2 - 8, label, "bold", 18, (255, 255, 255), align="center")


def dot_rows(canvas, txt, y, rows):
    """Rows of colored dot + name + value on the right, 32 px apart: (color, name, value)."""
    px, right = PANEL_X, PANEL_X + PANEL_W
    for color, name, value in rows:
        cv2.circle(canvas, (px + 5, y + 15), 5, color, -1, cv2.LINE_AA)
        txt.add(px + 22, y + 9, name, "medium", 16, C["text"])
        txt.add(right, y + 9, str(value), "semibold", 16, C["text"], align="right")
        y += 30 + 2
    return y


def bottom_top(n_rows, bar=False):
    """y where a bottom-pinned section (overline, optional share bar, n dot rows) starts."""
    return H - PAD - 8 - (n_rows * 32 - 2) - 10 - (18 if bar else 0) - 9


def share_bar(canvas, y, counts):
    """The 8 px bar split by each bin's share of counts."""
    px, right = PANEL_X, PANEL_X + PANEL_W
    rrect(canvas, px, y, PANEL_W, 8, 4, C["surface"])
    total = sum(counts.get(b, 0) for b in BINS)
    if total:
        shown = [b for b in BINS if counts.get(b, 0)]
        avail = PANEL_W - 3 * (len(shown) - 1)
        bar = np.empty((8, PANEL_W, 3), np.uint8)
        bar[...] = np.array(C["surface"], np.uint8)   # the 3 px gaps show the track
        x = 0
        for i, b in enumerate(shown):
            w = avail - x + 3 * i if i == len(shown) - 1 else round(avail * counts[b] / total)
            bar[:, x:x + w] = bin_color(b)
            x += w + 3
        canvas[y:y + 8, px:right] = bar
        round_corners(canvas, px, y, PANEL_W, 8, 4, C["bg"])
    return y + 8 + 10


def finish(canvas, txt, canvas_size=(W, H)):
    canvas = txt.render(canvas)
    if canvas_size != (W, H):
        canvas = cv2.resize(canvas, canvas_size, interpolation=cv2.INTER_AREA)
    return canvas


# ---------------------------------------------------------------- screen
def draw(frame, dets, state, counts, fps, canvas_size=(W, H), items=()):
    canvas, txt = new_canvas()

    def unsure(it):
        return it.get("src") == "UNSURE"

    shapes = [("rect", it["box"], C["unsure"] if unsure(it) else bin_color(it["bin"]), 3, 6) for it in items]
    shapes += [("rect", d["box"], bin_color(d["bin"]) if d.get("bin") else C["muted"], 2, 4) for d in dets]
    to_canvas = video(canvas, frame, shapes)
    for it in items:                              # whole items, colored by their bin
        x, y = to_canvas(it["box"][0], it["box"][1])
        label = f"{it['bin'].upper()} {it['conf']:.0%}" + (" ?" if unsure(it) else "")
        tag(canvas, txt, x - 1, y - 6, label, C["unsure"] if unsure(it) else bin_color(it["bin"]))
    for d in dets:                                # BioTag stickers
        x, y = to_canvas(d["box"][0], d["box"][1])
        label = f"TAG {d['bin'].upper()} {d['bin_conf']:.0%}" if d.get("bin") else f"TAG {d['conf']:.0%}"
        tag(canvas, txt, x - 1, y - 6, label, bin_color(d["bin"]) if d.get("bin") else C["border"])
    live_chip(canvas, txt, f"{fps:.1f} FPS")

    y = title(txt)
    cur = state.get("banner_bin")
    sub = state.get("banner_sub", "Place an item under the camera")
    if cur:
        y = result_card(canvas, txt, y, bin_color(cur), "PUT IT IN", cur.upper(), sub)
    else:
        y = result_card(canvas, txt, y, None, "WAITING", "Ready", sub)
    y = details(canvas, txt, y, [_split(line) for line in state.get("info", [])])
    asking = bool(state.get("ask") or state.get("ask_done"))
    if state.get("greenpt"):
        greenpt_section(canvas, txt, y + 12, (ASK_TOP - 12) if asking else bottom_top(3, bar=True) - 16,
                        state["greenpt"])
    if asking:
        ask_buttons(canvas, txt, state.get("ask_done", ""))

    y = bottom_top(3, bar=True)                   # session counts, pinned to the bottom
    total = sum(counts.get(b, 0) for b in BINS)
    txt.add(PANEL_X, y, "SORTED THIS SESSION", "semibold", 12, C["muted"], tracking=0.10)
    txt.add(PANEL_X + PANEL_W, y, f"{total} TOTAL", "semibold", 12, C["muted"], align="right", tracking=0.10)
    y = share_bar(canvas, y + 9 + 10, counts)
    dot_rows(canvas, txt, y, [(bin_color(b), b.capitalize(), counts.get(b, 0)) for b in BINS])
    return finish(canvas, txt, canvas_size)
