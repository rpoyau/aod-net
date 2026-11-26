"""Deterministic hand-threshold sensor and HIT/STAND motor (`motors/blackjack_threshold.dec`)."""
from . import run_motor_controller

if __name__ == "__main__":
    run_motor_controller("blackjack_threshold", "bj")
