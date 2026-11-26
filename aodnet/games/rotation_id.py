"""Chiral angular omega (+1t / -1t) identification and phase-lock motor (`motors/chiral_rotor.dec`)."""
from . import run_motor_controller

if __name__ == "__main__":
    run_motor_controller("chiral_rotor", "rot")
