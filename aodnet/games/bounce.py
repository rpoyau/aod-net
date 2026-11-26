"""2D wall-reflection sensor and 3-slot paddle motor (`motors/bounce_paddle.dec`)."""
from . import run_motor_controller

if __name__ == "__main__":
    run_motor_controller("bounce_paddle", "bounce")
