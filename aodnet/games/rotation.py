"""8-octant chiral angular phase sensor and tracking motor (`motors/chiral_rotor.dec`)."""
from . import run_motor_controller

if __name__ == "__main__":
    run_motor_controller("chiral_rotor", "rotation")
