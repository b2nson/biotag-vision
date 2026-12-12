"""Direct-PWM lid servo, with a fake Jetson.GPIO so it runs on any machine."""
import copy
import time

from biotag.cameras.simple import MockCamera
from biotag.config import DEFAULTS
from biotag.main import App
from biotag.servo_lid import ServoLid, ServoLids, SoftPwm, SoftPwmProcess, duty_for, make_lid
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

    def cleanup(self, pin=None):
        self.cleaned = True


def servo_cfg(**kw):
    cfg = copy.deepcopy(DEFAULTS["servo"])
    cfg.update({"step_ms": 0.5, "hold_s": 0.05, "release_at_rest": False, **kw})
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


def test_release_at_rest_stops_hardware_pulses_after_each_cycle():
    """A steady rest pulse made the servos hunt and jitter; with release_at_rest the pulses stop."""
    gpio = FakeGpio()
    lid = ServoLid(servo_cfg(release_at_rest=True), gpio).start()
    try:
        assert gpio.pwm.duties == [REST, 0]           # moved to rest, then pulses off
        assert lid.open_lid("R")
        assert wait_event(lid) == [["EVT", "CLOSED", "R", "CYCLE"]]
        d = gpio.pwm.duties
        assert d[-1] == 0 and d[-2] == REST and min(x for x in d if x) == TOP
    finally:
        lid.stop()


def test_sweep_moves_once_per_servo_frame():
    """1 degree every 12 ms didn't line up with 20 ms servo frames (uneven jerks); one update per frame."""
    gpio = FakeGpio()
    lid = ServoLid(servo_cfg(step_ms=12, hold_s=0.0), gpio).start()
    try:
        t0 = time.monotonic()
        lid._sweep(lid.open)                          # 50 degrees at 12 ms/deg = 0.6 s
        took = time.monotonic() - t0
        steps = len(gpio.pwm.duties) - 1
        assert 0.55 < took < 0.8
        assert 20 <= steps <= 35                      # ~30 frames, not 50 one-degree steps
        assert gpio.pwm.duties[-1] == TOP
    finally:
        lid.stop()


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


class MultiGpio:
    """Fake Jetson.GPIO for several pins: hardware PWM objects per pin, and a log of output() calls."""
    BOARD, OUT, LOW, HIGH = "BOARD", "OUT", 0, 1

    def __init__(self):
        self.pwms, self.setup_calls, self.cleaned, self.outputs = {}, [], [], []

    def setmode(self, mode):
        self.mode = mode

    def setup(self, pin, direction, initial=None):
        self.setup_calls.append(pin)

    def PWM(self, pin, freq):
        assert freq == 50 and pin in (15, 32, 33), f"pin {pin} has no hardware PWM"
        return self.pwms.setdefault(pin, FakePwm())

    def output(self, pin, value):
        self.outputs.append((time.perf_counter(), pin, value))

    def cleanup(self, pin=None):
        self.cleaned.append(pin)


def high_pulses(gpio, pin):
    """Lengths in ms of the HIGH pulses sent on pin."""
    out, start = [], None
    for t, p, v in gpio.outputs:
        if p != pin:
            continue
        if v == gpio.HIGH:
            start = t
        elif start is not None:
            out.append(1000 * (t - start))
            start = None
    return out


def test_soft_pwm_sends_servo_pulses_and_stops_at_duty_zero():
    gpio = MultiGpio()
    pwm = SoftPwm(gpio, 31, 50)
    pwm.start(7.5)                         # 1.5 ms pulse every 20 ms
    time.sleep(0.25)
    pwm.ChangeDutyCycle(0)
    time.sleep(0.05)
    n = len(high_pulses(gpio, 31))
    time.sleep(0.1)
    pwm.stop()
    pulses = high_pulses(gpio, 31)
    assert 8 <= n <= 14, n                 # ~12 frames in 0.25 s
    assert len(pulses) == n                # none after duty 0
    assert 1.4 <= sorted(pulses)[len(pulses) // 2] <= 2.5   # median pulse near 1.5 ms (sleep overshoots a bit)
    assert gpio.outputs[-1][1:] == (31, gpio.LOW)


def test_default_pins_recycle_33_landfill_15_compost_32_all_hardware():
    gpio = MultiGpio()
    lids = make_lid(servo_cfg(), gpio).start()       # default pins: recycle 33, landfill 15, compost 32
    try:
        assert set(gpio.pwms) == {33, 15, 32} and not any(l.software for l in lids.lids.values())
        assert lids.open_lid("L") and wait_event(lids) == [["EVT", "CLOSED", "L", "CYCLE"]]
        assert TOP in gpio.pwms[15].duties and gpio.pwms[33].duties == [REST]
        assert lids.open_lid("C") and wait_event(lids) == [["EVT", "CLOSED", "C", "CYCLE"]]
        assert TOP in gpio.pwms[32].duties and gpio.pwms[33].duties == [REST]
    finally:
        lids.stop()
    assert sorted(gpio.cleaned) == [15, 32, 33]


def test_pins_without_hardware_pwm_get_software_pwm():
    gpio = MultiGpio()
    cfg = servo_cfg(pins={"R": 33, "L": 31, "C": 29})
    lids = make_lid(cfg, gpio)
    assert isinstance(lids, ServoLids)
    lids.start()
    try:
        assert sorted(gpio.setup_calls) == [29, 31, 33]
        assert not lids.lids["R"].software and lids.lids["L"].software and lids.lids["C"].software
        assert set(gpio.pwms) == {33}       # only pin 33 used Jetson.GPIO's hardware PWM
        before = len(high_pulses(gpio, 31))
        assert lids.open_lid("L")
        assert wait_event(lids) == [["EVT", "CLOSED", "L", "CYCLE"]]
        assert len(high_pulses(gpio, 31)) > before + 5     # the landfill servo moved
        assert gpio.pwms[33].duties == [REST]               # the recycle servo didn't
        assert lids.open_lid("C") and wait_event(lids) == [["EVT", "CLOSED", "C", "CYCLE"]]
        assert lids.open_lid("R") and wait_event(lids) == [["EVT", "CLOSED", "R", "CYCLE"]]
        assert TOP in gpio.pwms[33].duties
    finally:
        lids.stop()
    assert sorted(gpio.cleaned) == [29, 31, 33]


def test_bins_without_a_servo_report_closed_and_single_pin_config_still_works():
    gpio = MultiGpio()
    lids = make_lid(servo_cfg(pins={"R": 33}), gpio).start()
    try:
        assert lids.open_lid("C") and wait_event(lids) == [["EVT", "CLOSED", "C", "NOLID"]]
    finally:
        lids.stop()
    single = make_lid(servo_cfg(pins={}), FakeGpio())
    assert isinstance(single, ServoLid) and single.pin == 33


def test_default_config_has_one_servo_per_bin():
    assert DEFAULTS["servo"]["pins"] == {"R": 33, "L": 15, "C": 32}


class BrokenPinGpio(MultiGpio):
    """Pin 15's PWM isn't enabled: starting it fails with EINVAL, like on a Jetson without pwm1."""

    def PWM(self, pin, freq):
        pwm = super().PWM(pin, freq)
        if pin == 15:
            def refuse(duty):
                raise OSError(22, "Invalid argument")
            pwm.start = refuse
        return pwm


def test_a_servo_that_fails_to_start_is_skipped_and_the_others_still_work():
    gpio = BrokenPinGpio()
    lids = make_lid(servo_cfg(), gpio).start()
    try:
        assert set(lids.lids) == {"R", "C"} and lids.bins == {"R", "C"} and "L" in lids.failed
        assert "pin 15" in lids.failed["L"]
        assert lids.open_lid("L") and wait_event(lids) == [["EVT", "CLOSED", "L", "NOLID"]]
        assert lids.open_lid("R") and wait_event(lids) == [["EVT", "CLOSED", "R", "CYCLE"]]
    finally:
        lids.stop()


def test_software_pwm_process_keeps_pulses_exact_while_the_bin_is_busy(tmp_path, monkeypatch):
    """In-process software PWM stretched 1.45 ms pulses to 6-11 ms while another Python thread was busy
    (the GIL). The bin runs it in a child process instead, which a busy parent can't slow down."""
    import os
    import threading
    log = tmp_path / "gpio.log"
    fake = os.path.join(os.path.dirname(__file__), "fake_jetson")
    monkeypatch.setenv("FAKE_GPIO_LOG", str(log))
    monkeypatch.setenv("PYTHONPATH", fake + os.pathsep + os.environ.get("PYTHONPATH", ""))
    stop = threading.Event()

    def busy():
        while not stop.is_set():
            sum(range(1000))

    t = threading.Thread(target=busy, daemon=True)
    t.start()
    pwm = SoftPwmProcess(31, 50)
    try:
        pwm.start(7.25)                     # 1.45 ms, the rest angle
        time.sleep(1.5)
        pwm.ChangeDutyCycle(0)
        time.sleep(0.2)
    finally:
        pwm.stop()
        stop.set()
    lines = log.read_text().split("\n")
    assert lines[0] == "setup 31" and "cleanup 31" in lines
    pulses, start = [], None
    for line in lines:
        parts = line.split()
        if len(parts) == 3 and parts[1] == "31":
            if parts[2] == "1":
                start = float(parts[0])
            elif start is not None:
                pulses.append(1000 * (float(parts[0]) - start))
                start = None
    pulses.sort()
    assert len(pulses) > 30
    assert 1.40 <= pulses[len(pulses) // 2] <= 1.55, pulses[len(pulses) // 2]
    assert pulses[-len(pulses) // 20] < 2.0, pulses[-len(pulses) // 20]   # 95% within 0.55 ms of target


def test_real_jetson_software_pins_run_in_a_child_process():
    lid = ServoLid(servo_cfg(pin=31))      # no gpio passed in = the real Jetson.GPIO path
    assert lid.software


def test_software_pwm_process_survives_systemctl_stop_and_restarts_if_killed(tmp_path, monkeypatch):
    """systemctl stop sends SIGTERM to the bin and this child at once: the child must keep running so the
    bin can put the lid back at rest. If it dies anyway, the next command starts it again."""
    import os
    import signal
    fake = os.path.join(os.path.dirname(__file__), "fake_jetson")
    monkeypatch.setenv("FAKE_GPIO_LOG", str(tmp_path / "gpio.log"))
    monkeypatch.setenv("PYTHONPATH", fake + os.pathsep + os.environ.get("PYTHONPATH", ""))
    pwm = SoftPwmProcess(31, 50)
    try:
        pwm.start(7.25)
        time.sleep(0.5)
        pwm._proc.send_signal(signal.SIGTERM)
        time.sleep(0.3)
        assert pwm._proc.poll() is None            # ignored SIGTERM
        pwm.ChangeDutyCycle(4.6)
        pwm._proc.kill()
        pwm._proc.wait()
        pwm.ChangeDutyCycle(7.25)                  # starts a new process instead of raising
        assert pwm._proc.poll() is None
    finally:
        pwm.stop()
    assert pwm._proc is None
