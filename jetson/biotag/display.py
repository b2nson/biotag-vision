"""On-screen UI: live camera view plus the result panel.

Same look as app/run_bin.py: the layout comes from the Figma file "BioTag Bin Screen"
(frame "jetson/biotag: Lid open") and is drawn with the shared pieces in app/bin_screen.py.
If that file can't be found (the jetson/ folder copied on its own), the older plain screen is used.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .types import Decision, Observation

COLORS = {"R": (200, 110, 20), "C": (60, 150, 40), "L": (70, 70, 70)}   # BGR, plain screen only
FONT = cv2.FONT_HERSHEY_SIMPLEX
WINDOW = "BioTag"


def _load_ui():
    path = Path(__file__).resolve().parents[2] / "app" / "bin_screen.py"
    if not path.exists():
        return None
    spec = importlib.util.spec_from_file_location("biotag_bin_screen", path)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except Exception as e:  # keep the bin running on the plain screen
        print(f"[display] {path} failed to load ({e!r}); using the plain screen")
        return None
    return mod


ui = _load_ui()

STATE_NOTE = {"IDLE": "Watching", "OPEN": "Lid open", "COOLDOWN": "Cooling down"}
LID = {"IDLE": "Closed", "OPEN": "Open", "COOLDOWN": "Closing"}
READ_BY = {"tag": "BioTag", "vision": "Item AI", "unsure": "Unsure"}


def render(image: np.ndarray, state: str, decision: Optional[Decision],
           obs: Optional[Observation], link_ok: bool, vision_ok: bool) -> np.ndarray:
    if ui is None:
        return _render_basic(image, state, decision, obs, link_ok, vision_ok)
    C = ui.C
    canvas, txt = ui.new_canvas()

    shapes, labels = [], []
    if obs is not None:
        if obs.tag_read.points is not None:
            shapes.append(("poly", obs.tag_read.points, C["unsure"] if obs.tag_read.damaged else C["live"], 3))
        for d in obs.detections:
            if d.box:
                shapes.append(("rect", d.box, C["muted"], 2, 6))
                labels.append((d.box, f"{(d.label or d.material).upper()} {d.confidence:.0%}"))
    to_canvas = ui.video(canvas, image, shapes)
    for box, label in labels:
        x, y = to_canvas(box[0], box[1])
        ui.tag(canvas, txt, x - 1, y - 6, label, C["border"])
    ui.live_chip(canvas, txt, STATE_NOTE.get(state, state.capitalize()))

    y = ui.title(txt)
    if decision is not None:
        over = "LID OPEN \u00b7 DROP IT IN" if state == "OPEN" else "PUT IT IN"
        y = ui.result_card(canvas, txt, y, ui.bin_color(decision.bin_name.lower()), over,
                           decision.bin_name, decision.material_name)
        rows = [("Material", decision.material_name),
                ("Read by", READ_BY.get(decision.source, decision.source.capitalize())),
                ("Confidence", f"{decision.confidence:.0%}")]
        if decision.item_id:
            rows.append(("Item", decision.item_id))
        if decision.reason:
            rows.append(("Why", decision.reason))
    else:
        sub, rows = "Hold the item up to the camera", [("BioTag", "None in view")]
        if obs is not None and obs.tag_read.damaged:
            sub, rows = "Tag is damaged, checking the item", [("BioTag", "Damaged")]
        elif obs is not None and (obs.present or obs.detections):
            sub = "Looking\u2026"
        if obs is not None and obs.detections:
            rows.append(("Items seen", str(len(obs.detections))))
        y = ui.result_card(canvas, txt, y, None, "WAITING", "Ready", sub)
    ui.details(canvas, txt, y, rows)

    y = ui.bottom_top(3)                          # system status, pinned to the bottom
    txt.add(ui.PANEL_X, y, "SYSTEM", "semibold", 12, C["muted"], tracking=0.10)
    ui.dot_rows(canvas, txt, y + 9 + 10, [
        (C["live"] if link_ok else C["error"], "ESP32 link", "Connected" if link_ok else "Offline"),
        (C["live"] if vision_ok else C["muted"], "Vision", "On" if vision_ok else "Off (tag only)"),
        (C["muted"], "Lid", LID.get(state, state.capitalize())),
    ])
    return ui.finish(canvas, txt)


def _render_basic(image: np.ndarray, state: str, decision: Optional[Decision],
           obs: Optional[Observation], link_ok: bool, vision_ok: bool) -> np.ndarray:
    canvas = image.copy()
    h, w = canvas.shape[:2]
    s = w / 1280.0

    if obs is not None:
        if obs.tag_read.points is not None:
            pts = np.asarray(obs.tag_read.points).reshape(-1, 2).astype(np.int32)
            color = (0, 200, 255) if obs.tag_read.damaged else (0, 255, 0)
            cv2.polylines(canvas, [pts], True, color, max(2, int(3 * s)))
        for d in obs.detections:
            if d.box:
                x1, y1, x2, y2 = d.box
                cv2.rectangle(canvas, (x1, y1), (x2, y2), (255, 200, 0), 2)
                cv2.putText(canvas, f"{d.label} {d.confidence:.2f}", (x1, max(20, y1 - 6)),
                            FONT, 0.6 * s, (255, 200, 0), 2)

    bar = int(150 * s)
    if decision is not None:
        cv2.rectangle(canvas, (0, h - bar), (w, h), COLORS[decision.bin], -1)
        cv2.putText(canvas, decision.bin_name, (int(30 * s), h - int(80 * s)),
                    FONT, 2.2 * s, (255, 255, 255), max(2, int(5 * s)))
        cv2.putText(canvas, decision.material_name, (int(30 * s), h - int(38 * s)),
                    FONT, 0.9 * s, (255, 255, 255), 2)
        cv2.putText(canvas, decision.reason, (int(30 * s), h - int(10 * s)),
                    FONT, 0.6 * s, (230, 230, 230), 1)
        hint = "Lid is open - drop it in" if state == "OPEN" else ""
        cv2.putText(canvas, hint, (int(w * 0.55), h - int(80 * s)), FONT, 0.9 * s, (255, 255, 255), 2)
    else:
        cv2.rectangle(canvas, (0, h - int(60 * s)), (w, h), (30, 30, 30), -1)
        msg = "Hold the item up to the camera"
        if obs is not None and obs.tag_read.damaged:
            msg = "Tag is damaged - checking the item itself..."
        elif obs is not None and (obs.present or obs.detections):
            msg = "Looking..."
        cv2.putText(canvas, msg, (int(30 * s), h - int(20 * s)), FONT, 0.9 * s, (255, 255, 255), 2)

    status = f"ESP32 {'OK' if link_ok else 'OFFLINE'} | vision {'ON' if vision_ok else 'OFF (tag only)'}"
    cv2.putText(canvas, status, (int(15 * s), int(30 * s)), FONT, 0.6 * s,
                (0, 255, 0) if link_ok else (0, 0, 255), 2)
    return canvas


class Screen:
    def __init__(self, enabled: bool = True, fullscreen: bool = False):
        self.enabled = enabled
        if enabled:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            if fullscreen:
                cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    def show(self, canvas: np.ndarray) -> bool:
        """Draw the frame. Returns False when the user presses q or Esc."""
        if not self.enabled:
            return True
        cv2.imshow(WINDOW, canvas)
        return (cv2.waitKey(1) & 0xFF) not in (ord("q"), 27)

    def close(self) -> None:
        if self.enabled:
            cv2.destroyAllWindows()
