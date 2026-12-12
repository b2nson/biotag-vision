"""Lid servo driven straight from the Jetson's PWM pin, no ESP32.

Drop-in replacement for Esp32Link: main.py calls open_lid(bin) and waits for
an ["EVT", "CLOSED", ...] event from poll_events(). When the bin is one of
`servo.bins` (default: recycle only), the servo runs one cycle in a background
thread, rest -> rest+turn -> hold -> rest, the same motion as
tools/servo_direct.py. Other bins have no lid, so they report CLOSED at once.

PWM setup (jetson-io, the pin 33 50 Hz overlay, wiring) is described in
tools/servo_direct.py.

One servo per bin: make_lid(cfg) with servo.pins, e.g. {R: 33, L: 15, C: 32}, gives a ServoLids
that runs each bin's own servo. Only pins 15, 32 and 33 have hardware PWM on the Orin Nano; any
other pin gets software PWM (SoftPwm): pulses timed by a thread, a little jittery, so the pulses
stop once the lid is back at rest and the servo doesn't buzz.
"""
from __future__ import annotations

import errno
import logging
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import List, Optional

log = logging.getLogger("biotag.servo")

PERIOD_US = 20000  # 50 Hz servo frame
HARDWARE_PWM_PINS = {15, 32, 33}
SPIN_S = 0.0003   # SoftPwm: last part of each pulse is timed by spinning, not sleep()   # Jetson Orin Nano 40-pin header (pwm1, pwm7, pwm5)


class SoftPwm:
    """Servo pulses on a plain GPIO pin, same calls as Jetson.GPIO.PWM. Duty 0 = no pulses."""

    def __init__(self, gpio, pin: int, freq: int):
        self._g, self.pin, self.period = gpio, pin, 1.0 / freq
        self._duty = 0.0
        self._run = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self, duty: float) -> None:
        self._duty = duty
        self._run.set()
        self._thread = threading.Thread(target=self._loop, name=f"softpwm-{self.pin}", daemon=True)
        self._thread.start()

    def ChangeDutyCycle(self, duty: float) -> None:
        self._duty = duty

    def stop(self) -> None:
        self._run.clear()
        if self._thread:
            self._thread.join(timeout=1)
        self._g.output(self.pin, self._g.LOW)

    def _loop(self) -> None:
        g, nxt = self._g, time.perf_counter()
        while self._run.is_set():
            high = self.period * self._duty / 100.0
            if high > 0:
                g.output(self.pin, g.HIGH)
                end = time.perf_counter() + high
                # sleep() overshoots by ~0.1 ms (~10 degrees), so sleep most of the pulse and spin the rest
                time.sleep(max(0.0, high - SPIN_S))
                while time.perf_counter() < end:
                    pass
                g.output(self.pin, g.LOW)
            nxt += self.period
            time.sleep(max(0.0, nxt - time.perf_counter()))
            if time.perf_counter() - nxt > self.period:   # fell behind (busy CPU): don't burst to catch up
                nxt = time.perf_counter()


def duty_for(angle: float, min_us: int, max_us: int) -> float:
    """Percent duty for an angle in 0..180."""
    angle = max(0.0, min(180.0, angle))
    pulse = min_us + (max_us - min_us) * angle / 180.0
    return 100.0 * pulse / PERIOD_US


class SoftPwmProcess:
    """SoftPwm in a child process (softpwm_proc.py), same calls as Jetson.GPIO.PWM. Used by the bin:
    in its own process the main loop's Python work held the GIL and stretched pulses to 6-11 ms."""

    def __init__(self, pin: int, freq: int):
        self.pin, self.freq = pin, freq
        self._proc: Optional[subprocess.Popen] = None

    def start(self, duty: float) -> None:
        self._spawn()
        self.ChangeDutyCycle(duty)

    def _spawn(self) -> None:
        # -m from jetson/, not the file path: biotag/types.py would shadow the standard library's types
        self._proc = subprocess.Popen([sys.executable, "-m", "biotag.softpwm_proc", str(self.pin), str(self.freq)],
                                      cwd=str(Path(__file__).resolve().parents[1]), stdin=subprocess.PIPE, text=True)

    def ChangeDutyCycle(self, duty: float) -> None:
        if self._proc is None or self._proc.poll() is not None:   # it died (killed?): start a new one
            log.warning("software PWM process for pin %d wasn't running; starting it again", self.pin)
            self._spawn()
        try:
            self._proc.stdin.write(f"{duty:.4f}\n")
            self._proc.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise OSError(f"software PWM process for pin {self.pin} isn't running") from exc

    def stop(self) -> None:
        if self._proc is None:
            return
        try:
            self._proc.stdin.close()               # EOF: it sends LOW and releases the pin
            self._proc.wait(timeout=2)
        except (OSError, subprocess.TimeoutExpired):
            self._proc.kill()
        self._proc = None


class ServoLid:
    def __init__(self, cfg: dict, gpio=None, events=None):
        self.pin = int(cfg["pin"])
        self.bins = {b.upper() for b in cfg["bins"]}
        self.rest = float(cfg["rest_deg"])
        self.open = self.rest + float(cfg["turn_deg"])
        self.hold_s = float(cfg["hold_s"])
        self.step_s = float(cfg["step_ms"]) / 1000.0
        self.min_us, self.max_us = int(cfg["min_us"]), int(cfg["max_us"])
        mode = cfg.get("pwm", "auto")         # auto | hardware | software
        self.software = mode == "software" or (mode == "auto" and self.pin not in HARDWARE_PWM_PINS)
        if cfg.get("reverse", False):           # same as servo_direct.py --reverse
            self.min_us, self.max_us = self.max_us, self.min_us
        # Stop the pulses once the lid is back at rest (hardware pins too): a servo held at rest by a
        # steady pulse hunts around its target and buzzes/jitters, and the lid needs no torque to stay shut.
        self.release = bool(cfg.get("release_at_rest", False))
        self._gpio = gpio
        self._pwm = None
        self._angle = self.rest
        self._lock = threading.Lock()          # one cycle at a time
        self._abort = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.events: "queue.Queue[List[str]]" = events if events is not None else queue.Queue()
        self.connected = False

    # ---- lifecycle (same shape as Esp32Link) ----------------------------
    def start(self) -> "ServoLid":
        if self.software and self._gpio is None:   # real Jetson: pulses from a child process (own GIL)
            self._pwm = SoftPwmProcess(self.pin, 1_000_000 // PERIOD_US)
            self._pwm.start(self._duty(self.rest))
            time.sleep(0.5)                    # move to rest, then stop the pulses
            self._pwm.ChangeDutyCycle(0)
            self._angle = self.rest
            self.connected = True
            log.info("servo lid on pin %d (software PWM process) for bins %s (%.0f -> %.0f deg)",
                     self.pin, ",".join(sorted(self.bins)), self.rest, self.open)
            return self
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
        if self.software:
            self._pwm = SoftPwm(g, self.pin, 1_000_000 // PERIOD_US)
            self._pwm.start(self._duty(self.rest))
            time.sleep(0.5)                    # move to rest, then stop the pulses
            self._pwm.ChangeDutyCycle(0)
            self._angle = self.rest
            self.connected = True
            log.info("servo lid on pin %d (software PWM) for bins %s (%.0f -> %.0f deg)",
                     self.pin, ",".join(sorted(self.bins)), self.rest, self.open)
            return self
        self._pwm = g.PWM(self.pin, 1_000_000 // PERIOD_US)
        try:
            self._pwm.start(self._duty(self.rest))
        except OSError as exc:
            if exc.errno != errno.EINVAL:
                raise
            g.cleanup(self.pin)
            if self.pin != 33:
                raise SystemExit(
                    f"Servo PWM on pin {self.pin} refused 50 Hz (EINVAL): its PWM clock is too fast for 50 Hz. "
                    "Install jetson/dt/biotag-pwm-50hz.dtbo (pins 15, 32 and 33) in place of biotag-pwm5-50hz.dtbo "
                    "on the OVERLAYS line of /boot/extlinux/extlinux.conf and reboot: see jetson/dt/biotag-pwm-50hz.dts.") from exc
            raise SystemExit(
                f"Servo PWM on pin {self.pin} refused 50 Hz (EINVAL). On pin 33 this means the "
                "biotag-pwm5-50hz overlay isn't loaded; re-running jetson-io removes it from "
                "/boot/extlinux/extlinux.conf. Fix:\n"
                "  sudo sed -i '/^\\s*OVERLAYS /{/biotag-pwm5-50hz/!s|$|,/boot/biotag-pwm5-50hz.dtbo|}' "
                "/boot/extlinux/extlinux.conf && sudo reboot\n"
                "See jetson/tools/servo_direct.py and jetson/dt/biotag-pwm5-50hz.dts.") from exc
        if self.release:
            time.sleep(0.5)                    # move to rest, then stop the pulses
            self._pwm.ChangeDutyCycle(0)
        self._angle = self.rest
        self.connected = True
        log.info("servo lid on pin %d for bins %s (%.0f -> %.0f deg)",
                 self.pin, ",".join(sorted(self.bins)), self.rest, self.open)
        return self

    def stop(self) -> None:
        try:
            self.close_lid()
        except OSError as exc:   # shutting down anyway (systemd may stop the software PWM child first):
            log.warning("lid on pin %d didn't go back to rest: %s", self.pin, exc)  # don't let one lid stop the others
        if self._pwm is not None:
            self._pwm.stop()
            self._pwm = None
        if self._gpio is not None and self.connected:
            self._gpio.cleanup(self.pin)          # only this pin: the other bins' servos keep theirs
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
                if self.software or self.release:
                    time.sleep(0.3)
                    self._pwm.ChangeDutyCycle(0)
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
            if self.software or self.release:
                self._pwm.ChangeDutyCycle(0)   # no pulses while it rests: no buzz or jitter
        self.events.put(["EVT", "CLOSED", bin_id, "CYCLE"])

    def _sweep(self, target: float, abortable: bool = True) -> None:
        """Move at step_ms per degree so the lid doesn't slam. The angle is updated once per servo
        frame (20 ms) from the clock: 1 degree every 12 ms didn't line up with the 20 ms pulses, so
        the servo saw 0, 1 or 2 degree jumps per frame and moved in uneven jerks."""
        if self.step_s <= 0:
            self._angle = target
            self._pwm.ChangeDutyCycle(self._duty(target))
            return
        start_angle, t0 = self._angle, time.monotonic()
        span = target - start_angle
        total = abs(span) * self.step_s
        frame = min(PERIOD_US / 1e6, total) if total > 0 else 0
        while total > 0:
            if abortable and self._abort.is_set():
                return
            f = min(1.0, (time.monotonic() - t0) / total)
            self._angle = start_angle + span * f
            if f >= 1.0:
                break
            self._pwm.ChangeDutyCycle(self._duty(self._angle))
            time.sleep(frame)
        self._angle = target
        self._pwm.ChangeDutyCycle(self._duty(target))


class ServoLids:
    """One ServoLid per bin, same calls as a single ServoLid. A bin with no servo reports CLOSED at once."""

    def __init__(self, cfg: dict, gpio=None):
        self.events: "queue.Queue[List[str]]" = queue.Queue()
        self.lids = {str(b).upper(): ServoLid(dict(cfg, pin=int(pin), bins=[b]), gpio, self.events)
                     for b, pin in cfg["pins"].items()}
        self.bins = set(self.lids)
        self.connected = False

    def start(self) -> "ServoLids":
        """Start every bin's servo. One that fails (PWM not enabled on its pin...) is left out with a
        warning, so the bin keeps sorting and the other lids still open."""
        self.failed = {}
        for b, lid in list(self.lids.items()):
            try:
                lid.start()
            except (SystemExit, OSError, ValueError, RuntimeError) as exc:
                self.failed[b] = f"pin {lid.pin}: {exc}"
                log.warning("no lid servo for bin %s: pin %d failed: %s", b, lid.pin, exc)
                print(f"[servo] bin {b} has no lid: pin {lid.pin} failed: {exc}", flush=True)
                del self.lids[b]
        self.bins = set(self.lids)
        self.connected = True
        return self

    def stop(self) -> None:
        for lid in self.lids.values():
            lid.stop()
        self.connected = False

    def wait_connected(self, timeout: float = 0.0) -> bool:
        return self.connected

    def open_lid(self, bin_id: str, timeout_ms: int = 0) -> bool:
        lid = self.lids.get(bin_id.upper())
        if lid is None:
            self.events.put(["EVT", "CLOSED", bin_id.upper(), "NOLID"])
            return True
        return lid.open_lid(bin_id, timeout_ms)

    def close_lid(self, bin_id: str = "A") -> bool:
        for b, lid in self.lids.items():
            if bin_id.upper() in ("A", b):
                lid.close_lid(b)
        return True

    def poll_events(self) -> List[List[str]]:
        out = []
        while True:
            try:
                out.append(self.events.get_nowait())
            except queue.Empty:
                return out

    def describe(self) -> str:
        return ", ".join(f"{b} pin {lid.pin}{' (software PWM)' if lid.software else ''}"
                         for b, lid in self.lids.items())


def make_lid(cfg: dict, gpio=None):
    """ServoLids when cfg has pins (one servo per bin), else a single ServoLid on cfg["pin"]."""
    return ServoLids(cfg, gpio) if cfg.get("pins") else ServoLid(cfg, gpio)
