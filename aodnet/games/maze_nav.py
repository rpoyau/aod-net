"""4-direction corridor sensor and wall-blocked hinge-slide maze navigator (`motors/maze_navigator.dec`)."""
from . import run_motor_controller

if __name__ == "__main__":
    run_motor_controller("maze_navigator", "maze")
