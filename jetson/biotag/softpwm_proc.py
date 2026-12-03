"""Software servo PWM on one pin, in its own process (see SoftPwmProcess in servo_lid.py).

In the bin's own process, Python's GIL let the main loop stretch 1.5 ms pulses to 6-11 ms, which
slams a servo to its end stop. A process of its own has its own GIL, so the pulse timing holds.

    cd jetson && python3 -m biotag.softpwm_proc PIN FREQ    then one duty (percent) per line on stdin; EOF stops
"""
import sys


def main() -> int:
    pin, freq = int(sys.argv[1]), int(sys.argv[2])
    import Jetson.GPIO as GPIO
    from biotag.servo_lid import SoftPwm
    GPIO.setwarnings(False)
    GPIO.setmode(GPIO.BOARD)
    GPIO.setup(pin, GPIO.OUT, initial=GPIO.LOW)
    pwm = None
    try:
        for line in sys.stdin:             # blocks without holding the GIL, so the pulse thread runs freely
            duty = float(line)
            if pwm is None:
                pwm = SoftPwm(GPIO, pin, freq)
                pwm.start(duty)
            else:
                pwm.ChangeDutyCycle(duty)
    except KeyboardInterrupt:
        pass
    finally:
        if pwm is not None:
            pwm.stop()
        GPIO.cleanup(pin)
    return 0


if __name__ == "__main__":
    sys.exit(main())
