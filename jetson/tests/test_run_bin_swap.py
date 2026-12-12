"""app/run_bin.py: an unsure item swapped in without the view going empty gets its own GreenPT answer."""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "app"))
run_bin = pytest.importorskip("run_bin")

FRAME = np.zeros((4, 4, 3), np.uint8)


def item(b, conf=0.9):
    return (b, "ITEM", conf, "no_tag", 0.0, "")


class FakeClient:
    def __init__(self, answers):
        self.answers, self.calls = list(answers), 0

    def classify_image(self, frame):
        self.calls += 1
        b = self.answers.pop(0)
        return {"bin": b, "item": f"thing {self.calls}", "confidence": 0.9}


def make_gpt(answers):
    gpt = object.__new__(run_bin.GreenPTStep)
    gpt.args = SimpleNamespace(greenpt_hour=100, greenpt_conf=0.0, greenpt_timeout=5.0)
    gpt.client, gpt.pool, gpt.sent = FakeClient(answers), ThreadPoolExecutor(1), run_bin.deque()
    gpt.reset()
    return gpt


def run(gpt, swap, raw, armed, now):
    """One frame of the main loop's GreenPT part; waits for the fake GreenPT to answer."""
    if swap.step(raw, armed, now):
        gpt.reset()
    may_ask = armed or swap.asked
    decision, waiting = gpt.step(raw, FRAME, now, may_ask=may_ask)
    if waiting:
        gpt.job.result(timeout=2)
        decision, waiting = gpt.step(raw, FRAME, now, may_ask=may_ask)
    return decision


def test_swap_needs_frames_and_seconds_then_fires_once():
    swap = run_bin.SwapWatch(stable=5, secs=2.0)
    swap.committed("recycle")
    fired = [swap.step(item("landfill"), False, t * 0.1) for t in range(40)]
    assert fired.count(True) == 1 and fired.index(True) == 20     # 2 s at 10 fps, and >= 10 frames
    assert not swap.step(item("recycle"), False, 5.0) and not swap.asked   # back to the old item: forget it


def test_brief_flip_does_not_fire():
    swap = run_bin.SwapWatch(stable=5, secs=2.0)
    swap.committed("recycle")
    for t in range(15):                                            # 1.5 s of "landfill" while a hand moves it
        assert not swap.step(item("landfill"), False, t * 0.1)
    assert not swap.step(item("recycle"), False, 1.6)
    assert not any(swap.step(item("landfill"), False, 1.7 + t * 0.1) for t in range(15))


def test_swapped_item_gets_a_fresh_greenpt_answer():
    gpt, swap = make_gpt(["recycle", "landfill"]), run_bin.SwapWatch(stable=5, secs=2.0)
    first = run(gpt, swap, item("landfill"), armed=True, now=0.0)  # item AI wrong, GreenPT: recycle
    assert first[:2] == ("recycle", "GREENPT")
    swap.committed("landfill")                                     # sorted; raw read was landfill
    # the same item stays in view: raw read matches, the old answer is kept, GreenPT not asked again
    assert run(gpt, swap, item("landfill"), armed=False, now=0.5)[:2] == ("recycle", "GREENPT")
    assert gpt.client.calls == 1
    # another item swapped in (item AI says compost): before, GreenPT's old "recycle" stuck to it
    d = None
    for t in range(30):
        d = run(gpt, swap, item("compost"), armed=False, now=1.0 + t * 0.1)
    assert gpt.client.calls == 2 and d[:2] == ("landfill", "GREENPT") and swap.asked


def test_without_the_fix_greenpt_is_never_asked_while_not_armed():
    gpt = make_gpt(["recycle"])
    gpt.answer = None
    d, waiting = gpt.step(item("landfill"), FRAME, 0.0, may_ask=False)
    assert d[:2] == ("landfill", "ITEM") and not waiting and gpt.client.calls == 0
