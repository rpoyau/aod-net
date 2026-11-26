"""NOT-SELF Python plant environments coupled over DN02 to universal kernel/daemon.dec."""

from ..bus import OperativeBusSession

__all__ = ["OperativeBusSession", "sign_trit"]


def sign_trit(delta):
    if delta < 0:
        return -1
    if delta > 0:
        return 1
    return 0
