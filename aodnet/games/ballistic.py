"""NOT-SELF ballistic range plant driven over DN02 by stage2_num/dn02_kernel_daemon.dec."""

from fractions import Fraction
import json

from . import OperativeBusSession


def run(shots=18, tcp_addr=None):
    targets = (4, 8, 12)
    total_hits = 0
    late_hits = 0
    changed_shots = 0
    last_cut = 0

    with OperativeBusSession(tcp_addr=tcp_addr) as bus:
        bus.init_net(motor_count=4, c3_cap=3, win_len=1, max_relations=32, mindful_reflex=True)
        for shot in range(shots):
            target_x = targets[shot % 3]
            mf = bus.step(
                [(target_x, 1, 3, target_x, 12, Fraction(1, 3))],
                [True, True, True, True],
            )
            land_x = (mf["selected_motor"] + 1) * 4
            err = abs(land_x - target_x)
            hit = err == 0
            ret = bus.step(
                [(target_x, 1 if hit else -1, 3, err, 0, Fraction(1, 3))],
                [False, False, False, False],
                action_echo_id=mf["action_id"],
                return_traversals=2 if hit else 0,
            )
            total_hits += int(hit)
            if shot >= 9 and hit:
                late_hits += 1
            if mf["changed_by_carriage"]:
                changed_shots += 1
            last_cut = ret["cut"] + 1

    return {
        "plant": "ballistic",
        "shots": shots,
        "total_hits": total_hits,
        "late_hits": late_hits,
        "changed_shots": changed_shots,
        "cuts": last_cut,
    }


if __name__ == "__main__":
    summary = run()
    assert summary["late_hits"] == 9 and summary["changed_shots"] > 0, summary
    print(json.dumps(summary, sort_keys=True))
