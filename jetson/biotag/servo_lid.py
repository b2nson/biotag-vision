"""Lid servo driven straight from the Jetson's PWM pin, no ESP32.

Drop-in replacement for Esp32Link: main.py calls open_lid(bin) and waits for
an ["EVT", "CLOSED", ...] event from poll_events(). When the bin is one of
`servo.bins` (default: recycle only), the servo runs one cycle in a background
thread, rest -> rest+turn -> hold -> rest, the same motion as
tools/servo_direct.py. Other bins have no lid, so they report CLOSED at once.

PWM setup (jetson-io, the pin 33 50 Hz overlay, wiring) is described in
tools/servo_direct.py.
"""
from __future__ import annotations

import errno
import logging
import queue
import threading
import time
from typing import List, Optional

log = logging.getLogger("biotag.servo")

PERIOD_US = 20000  # 50 Hz servo frame


def duty_for(angle: float, min_us: int, max_us: int) -> float:
    """Percent duty for an angle in 0..180."""
    angle = max(0.0, min(180.0, angle))
    pulse = min_us + (max_us - min_us) * angle / 180.0
    return 100.0 * pulse / PERIOD_US


class ServoLid:
    def __init__(self, cfg: dict, gpio=None):
        self.pin = int(cfg["pin"])
        self.bins = {b.upper() for b in cfg["bins"]}
        self.rest = float(cfg["rest_deg"])
        self.open = self.rest + float(cfg["turn_deg"])
        self.hold_s = float(cfg["hold_s"])
        self.step_s = float(cfg["step_ms"]) / 1000.0
        self.min_us, self.max_us = int(cfg["min_us"]), int(cfg["max_us"])
        if cfg.get("reverse", False):           # same as servo_direct.py --reverse
            self.min_us, self.max_us = self.max_us, self.min_us
        self._gpio = gpio
        self._pwm = None
        self._angle = self.rest
        self._lock = threading.Lock()          # one cycle at a time
        self._abort = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.events: "queue.Queue[List[str]]" = queue.Queue()
        self.connected = False

    # ---- lifecycle (same shape as Esp32Link) ----------------------------
    def start(self) -> "ServoLid":
        if self._gpio is None:
            try:
                import Jetson.GPIO as gpio
            except ImportError as exc:
                raise SystemExit("Jetson.GPIO not found: pip install Jetson.GPIO "
                                 "(or set link.type: esp32 / use --no-link)") from exc
            self._gpio = gpio
        g = self._gpio
        g.setmode(g.BOARD)
        g.setup(self.pin, g.OUT, initial=g.LOW)
        self._pwm = g.PWM(self.pin, 1_000_000 // PERIOD_US)
        try:
            self._pwm.start(self._duty(self.rest))
        except OSError as exc:
            if exc.errno != errno.EINVAL:
                raise
            g.cleanup()
            raise SystemExit(
                f"Servo PWM on pin {self.pin} refused 50 Hz (EINVAL). On pin 33 this means the "
                "biotag-pwm5-50hz overlay isn't loaded; re-running jetson-io removes it from "
                "/boot/extlinux/extlinux.conf. Fix:\n"
                "  sudo sed -i '/^\\s*OVERLAYS /{/biotag-pwm5-50hz/!s|$|,/boot/biotag-pwm5-50hz.dtbo|}' "
                "/boot/extlinux/extlinux.conf && sudo reboot\n"
                "See jetson/tools/servo_direct.py and jetson/dt/biotag-pwm5-50hz.dts.") from exc
        self._angle = self.rest
        self.connected = True
        log.info("servo lid on pin %d for bins %s (%.0f -> %.0f deg)",
                 self.pin, ",".join(sorted(self.bins)), self.rest, self.open)
        return self

    def stop(self) -> None:
        self.close_lid()
        if self._pwm is not None:
            self._pwm.stop()
            self._pwm = None
        if self._gpio is not None and self.connected:
            self._gpio.cleanup()
        self.connected = False

    def wait_connected(self, timeout: float = 0.0) -> bool:
        return self.connected

    # ---- commands --------------------------------------------------------
    def open_lid(self, bin_id: str, timeout_ms: int = 0) -> bool:
        bin_id = bin_id.upper()
        if bin_id not in self.bins:
            log.info("no servo lid for bin %s - nothing to move", bin_id)
            self.events.put(["EVT", "CLOSED", bin_id, "NOLID"])
            return True
        if self._pwm is None or (self._thread and self._thread.is_alive()):
            return False
        self._abort.clear()
        self._thread = threading.Thread(target=self._cycle, args=(bin_id,), name="servo-lid", daemon=True)
        self._thread.start()
        return True

    def close_lid(self, bin_id: str = "A") -> bool:
        """Stop any cycle in progress and return the servo to rest."""
        self._abort.set()
        if self._thread and self._thread is not threading.current_thread():
            self._thread.join(timeout=5)
        if self._pwm is not None:
            with self._lock:
                self._sweep(self.rest, abortable=False)
        return True

    def poll_events(self) -> List[List[str]]:
        out = []
        while True:
            try:
                out.append(self.events.get_nowait())
            except queue.Empty:
                return out

    # ---- internals -------------------------------------------------------
    def _duty(self, angle: float) -> float:
        return duty_for(angle, self.min_us, self.max_us)

    def _cycle(self, bin_id: str) -> None:
        with self._lock:
            log.info("lid %s: %.0f -> %.0f", bin_id, self.rest, self.open)
            self._sweep(self.open)
            self._abort.wait(self.hold_s)
            self._sweep(self.rest, abortable=False)
            time.sleep(0.3)                    # let it settle before the next item
        self.events.put(["EVT", "CLOSED", bin_id, "CYCLE"])

    def _sweep(self, target: float, abortable: bool = True) -> None:
        """Move 1 degree per step so the lid doesn't slam."""
        if self.step_s <= 0:
            self._angle = target
            self._pwm.ChangeDutyCycle(self._duty(target))
            return
        step = 1.0 if target > self._angle else -1.0
        while abs(target - self._angle) >= 1.0:
            if abortable and self._abort.is_set():
                return
            self._angle += step
            self._pwm.ChangeDutyCycle(self._duty(self._angle))
            time.sleep(self.step_s)
        self._angle = target
        self._pwm.ChangeDutyCycle(self._duty(target))
