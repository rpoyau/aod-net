__version__ = "0.1.0"


def run_daemon():
    from .daemon import main

    return main()
