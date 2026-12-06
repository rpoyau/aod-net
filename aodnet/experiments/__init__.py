"""Reproducible R04 DN02 self-learning, passivity, two-window, and held-out probe experiments."""

from importlib import import_module

__all__ = [
    "DEFAULT_DELIVERY_ARTIFACTS_DIR",
    "DEFAULT_PROTOCOL_FIXTURE",
    "HELD_OUT_START_YS",
    "HELD_OUT_VYS",
    "OBSERVATION_WINDOWS",
    "TRAINING_EXPOSURES",
    "execute_all_suites",
    "localize_first_frame_divergence",
    "render_figures_from_saved_artifacts",
    "run_suite_a_protocol_and_rejection",
    "run_suite_b_training_passivity_and_windows",
    "run_suite_c_held_out_probes",
    "slice_cut_window",
]


def __getattr__(name: str):
    if name in __all__:
        mod = import_module(".r04_bounce_learning", __name__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
