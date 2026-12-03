"""Fake Jetson.GPIO for child processes in tests: logs output() calls to $FAKE_GPIO_LOG."""
import os
import time

BOARD, OUT, LOW, HIGH = "BOARD", "OUT", 0, 1
_log = open(os.environ["FAKE_GPIO_LOG"], "a", buffering=1)


def setwarnings(flag):
    pass


def setmode(mode):
    pass


def setup(pin, direction, initial=None):
    _log.write(f"setup {pin}\n")


def output(pin, value):
    _log.write(f"{time.perf_counter()} {pin} {value}\n")


def cleanup(pin=None):
    _log.write(f"cleanup {pin}\n")
