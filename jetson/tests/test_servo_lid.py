"""Direct-PWM lid servo, with a fake Jetson.GPIO so it runs on any machine."""
import copy
import time

from biotag.cameras.simple import MockCamera
from biotag.config import DEFAULTS
from biotag.main import App
from biotag.servo_lid import ServoLid, duty_for
from tests.test_tag_and_app import empty_frame, frame_with_tag, step_until


class FakePwm:
    def __init__(self):
        self.duties = []
        self.running = False

    def start(self, duty):
        self.running = True
        self.duties.append(duty)

    def ChangeDutyCycle(self, duty):
        self.duties.append(duty)

    def stop(self):
        self.running = False


class FakeGpio:
    BOARD, OUT, LOW = "BOARD", "OUT", 0

    def __init__(self):
        self.pwm = FakePwm()
        self.setup_calls = []
        self.cleaned = False

    def setmode(self, mode):
        self.mode = mode

    def setup(self, pin, direction, initial=None):
        self.setup_calls.append(pin)

    def PWM(self, pin, freq):
        assert freq == 50
        return self.pwm

    def cleanup(self):
        self.cleaned = True


def servo_cfg(**kw):
    cfg = copy.deepcopy(DEFAULTS["servo"])
    cfg.update({"step_ms": 0.5, "hold_s": 0.05, **kw})
    return cfg


def wait_event(lid, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        events = lid.poll_events()
        if events:
            return events
        time.sleep(0.01)
    return []


# Defaults: 90 -> 140 -> 90, reversed (0 deg = 2400 us), so opening lowers the pulse.
REST = duty_for(90, 2400, 500)
TOP = duty_for(140, 2400, 500)


def test_recycle_runs_full_cycle():
    gpio = FakeGpio()
    lid = ServoLid(servo_cfg(), gpio).start()
    try:
        rest, top = REST, TOP
        assert gpio.setup_calls == [33] and gpio.pwm.duties == [rest]
        assert lid.open_lid("R")
        assert wait_event(lid) == [["EVT", "CLOSED", "R", "CYCLE"]]
        d = gpio.pwm.duties
        assert min(d) == top and d[-1] == rest
        assert max(d) == rest                         # never past rest toward the 2400 us end
        assert d.index(top) > 0                       # went up first, then came back
    finally:
        lid.stop()
    assert gpio.cleaned and not gpio.pwm.running


def test_other_bins_do_not_move_servo():
    gpio = FakeGpio()
    lid = ServoLid(servo_cfg(), gpio).start()
    try:
        for b in ("C", "L"):
            assert lid.open_lid(b)
            assert lid.poll_events() == [["EVT", "CLOSED", b, "NOLID"]]
        assert gpio.pwm.duties == [REST]
    finally:
        lid.stop()


def test_busy_while_cycling_and_close_returns_to_rest():
    gpio = FakeGpio()
    lid = ServoLid(servo_cfg(step_ms=5, hold_s=1.0), gpio).start()
    try:
        assert lid.open_lid("R")
        time.sleep(0.1)
        assert not lid.open_lid("R")                  # one cycle at a time
        lid.close_lid()
        assert gpio.pwm.duties[-1] == REST
    finally:
        lid.stop()


def test_app_recycle_tag_cycles_the_lid(tmp_path):
    cfg = copy.deepcopy(DEFAULTS)
    cfg["_dir"] = str(tmp_path)
    cfg["lid"]["cooldown_s"] = 0.2
    gpio = FakeGpio()
    lid = ServoLid(servo_cfg(), gpio).start()
    cam = MockCamera(images=[frame_with_tag("PET", "R")], hold_frames=10_000)
    cam.open()
    app = App(cfg, cam, lid)
    try:
        assert step_until(app, lambda: app.state == "OPEN")
        assert app.decision.bin == "R"
        cam.set_images([empty_frame()])
        assert step_until(app, lambda: app.state == "IDLE")
        assert min(gpio.pwm.duties) == TOP
    finally:
        lid.stop()


def test_reverse_off_turns_the_other_way():
    gpio = FakeGpio()
    lid = ServoLid(servo_cfg(reverse=False), gpio).start()
    try:
        assert gpio.pwm.duties == [duty_for(90, 500, 2400)]
        assert lid.open_lid("R")
        assert wait_event(lid)
        assert max(gpio.pwm.duties) == duty_for(140, 500, 2400)
    finally:
        lid.stop()
