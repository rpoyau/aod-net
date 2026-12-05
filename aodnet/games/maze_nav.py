"""NOT-SELF 8-junction corridor maze plant driven over DN02 by stage2_num/dn02_kernel_daemon.dec."""

from fractions import Fraction
import json

from . import OperativeBusSession

CORRIDOR_ADM = {
    0: [False, True, True, False],
    1: [False, False, False, True],
    3: [False, True, True, False],
    5: [False, True, True, False],
}

TRANSITIONS = {
    (0, 1): 1,
    (0, 2): 3,
    (1, 3): 2,
    (3, 1): 4,
    (3, 2): 5,
    (5, 1): 6,
    (5, 2): 7,
}


def run(episodes=10, tcp_addr=None):
    hazards = 0
    exits = 0
    changed_steps = 0

    with OperativeBusSession(tcp_addr=tcp_addr) as bus:
        bus.init_net(motor_count=4, c3_cap=3, win_len=4, max_relations=64, mindful_reflex=True)
        for _ in range(episodes):
            cell = 0
            echo_id = 0
            for _ in range(6):
                adm = CORRIDOR_ADM.get(cell, [False, False, False, False])
                mf = bus.step(
                    [(cell, 1, 3, 1, 4, Fraction(1, 2))],
                    adm,
                    action_echo_id=echo_id,
                    return_traversals=0 if echo_id == 0 else 1,
                    outer_close=0,
                )
                if mf["changed_by_carriage"]:
                    changed_steps += 1
                dst = TRANSITIONS.get((cell, mf["selected_motor"]), cell)
                haz = dst in (4, 6)
                dead = dst == 2
                goal = dst == 7
                if haz or dead or goal:
                    y_end = 2 if goal else (0 if haz else 1)
                    oc = 1 if goal else (-1 if dead else 0)
                    bus.step(
                        [(dst, 1 if goal else -1, 3, 9 if haz else 1, 4, Fraction(1, 2))],
                        [False, False, False, False],
                        action_echo_id=mf["action_id"],
                        return_traversals=y_end,
                        outer_close=oc,
                    )
                    hazards += int(haz)
                    exits += int(goal)
                    break
                cell = dst
                echo_id = mf["action_id"]

    return {
        "plant": "maze_nav",
        "episodes": episodes,
        "hazards": hazards,
        "exits": exits,
        "changed_steps": changed_steps,
    }


if __name__ == "__main__":
    summary = run()
    assert summary["hazards"] == 2 and summary["exits"] == 7, summary
    print(json.dumps(summary, sort_keys=True))
