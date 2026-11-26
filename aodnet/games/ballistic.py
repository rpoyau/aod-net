"""Discrete integer-lattice projectile sensor and elevation motor (`motors/ballistic_aim.dec`)."""
from . import run_motor_controller

if __name__ == "__main__":
    run_motor_controller("ballistic_aim", "ball")
