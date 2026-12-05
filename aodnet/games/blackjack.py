"""NOT-SELF bounded-capacity (21) threshold plant driven over DN02 by stage2_num/dn02_kernel_daemon.dec."""

from fractions import Fraction
import json

from . import OperativeBusSession


def run(rounds=14, tcp_addr=None):
    busts = 0
    safe_closures = 0
    changed_cuts = 0
    last_cut = 0

    with OperativeBusSession(tcp_addr=tcp_addr) as bus:
        bus.init_net(motor_count=2, c3_cap=3, win_len=21, max_relations=32, mindful_reflex=True)
        for r_idx in range(rounds):
            total = 12 + (r_idx % 3)
            for step_idx in range(6):
                high_zone = total >= 16
                chan = 1 if high_zone else 0
                mf = bus.step(
                    [(chan, 1 if high_zone else -1, 3, total, 21, Fraction(1, 2))],
                    [True, True],
                )
                chose_draw = mf["selected_motor"] == 0
                if chose_draw:
                    total += 4 + ((mf["cut"] + step_idx) % 2)
                over_cap = total > 21
                under_band = (not chose_draw) and (total < 16)
                good_step = (not over_cap) and (not under_band)
                ret = bus.step(
                    [(chan, 1 if good_step else -1, 3, total if over_cap else 0, 21 if over_cap else 25, Fraction(1, 2))],
                    [False, False],
                    action_echo_id=mf["action_id"],
                    return_traversals=2 if good_step else 0,
                )
                if mf["changed_by_carriage"]:
                    changed_cuts += 1
                last_cut = ret["cut"] + 1
                if over_cap:
                    busts += 1
                    break
                if not chose_draw:
                    if total >= 16:
                        safe_closures += 1
                    break

    return {
        "plant": "threshold",
        "rounds": rounds,
        "busts": busts,
        "safe_closures": safe_closures,
        "changed_cuts": changed_cuts,
        "cuts": last_cut,
    }


if __name__ == "__main__":
    summary = run()
    assert summary["busts"] <= 2 and summary["safe_closures"] >= 12, summary
    print(json.dumps(summary, sort_keys=True))
