"""NOT-SELF Python plant environments coupled over DN02 to stage2_num/dn02_kernel_daemon.dec."""

from ..bus import OperativeBusSession

__all__ = ["OperativeBusSession", "sign_trit"]


def sign_trit(delta):
    if delta < 0:
        return -1
    if delta > 0:
        return 1
    return 0
