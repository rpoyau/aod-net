"""NOT-SELF inverted-chirality (-1) rotor plant driven over DN02 by stage2_num/dn02_kernel_daemon.dec."""

import json

from .rotation import run_rotor


def run(tcp_addr=None):
    pos = run_rotor(chirality=1, steps=24, tcp_addr=tcp_addr)
    neg = run_rotor(chirality=-1, steps=24, tcp_addr=tcp_addr)
    return {
        "plant": "rotation_chirality_identification",
        "pos_zero_locks": pos["zero_locks"],
        "neg_zero_locks": neg["zero_locks"],
        "total_changed_cuts": pos["changed_cuts"] + neg["changed_cuts"],
    }


if __name__ == "__main__":
    summary = run()
    assert summary["pos_zero_locks"] >= 20 and summary["neg_zero_locks"] >= 20, summary
    print(json.dumps(summary, sort_keys=True))
