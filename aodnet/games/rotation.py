"""NOT-SELF chiral rotor plant (+1 chirality) driven over DN02 by stage2_num/dn02_kernel_daemon.dec."""

from fractions import Fraction
import json

from . import OperativeBusSession, sign_trit


def run_rotor(chirality=1, steps=24, tcp_addr=None):
    theta = 0
    prev_abs = 0
    echo_id = 0
    zero_locks = 0
    changed_cuts = 0

    with OperativeBusSession(tcp_addr=tcp_addr) as bus:
        bus.init_net(motor_count=3, c3_cap=3, win_len=1, max_relations=32, mindful_reflex=True)
        for step in range(steps):
            cur_abs = abs(theta)
            reduced = (cur_abs < prev_abs) or (prev_abs == 0 and cur_abs == 0)
            y_trav = 0 if echo_id == 0 else (2 if reduced else 0)
            kick = 2 if (step % 6 == 0) else (-2 if (step % 6 == 3) else 0)
            clamped = max(-4, min(4, theta + kick))
            sig = sign_trit(clamped)
            mf = bus.step(
                [(sig + 1, sig, 3, abs(clamped), 0, Fraction(1, 2))],
                [True, True, True],
                action_echo_id=echo_id,
                return_traversals=y_trav,
            )
            torque = (-chirality, 0, chirality)[mf["selected_motor"]]
            theta = clamped + torque
            prev_abs = abs(clamped)
            echo_id = mf["action_id"]
            if abs(theta) <= 1:
                zero_locks += 1
            if mf["changed_by_carriage"]:
                changed_cuts += 1

    return {
        "plant": "chiral_rotor",
        "chirality": chirality,
        "steps": steps,
        "zero_locks": zero_locks,
        "changed_cuts": changed_cuts,
    }


def run(tcp_addr=None):
    return run_rotor(chirality=1, steps=24, tcp_addr=tcp_addr)


if __name__ == "__main__":
    summary = run()
    assert summary["zero_locks"] >= 20 and summary["changed_cuts"] > 0, summary
    print(json.dumps(summary, sort_keys=True))
