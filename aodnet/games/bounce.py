"""NOT-SELF 2D court & ball plant driven over DN02 by stage2_num/dn02_kernel_daemon.dec."""

from fractions import Fraction
import json

from . import OperativeBusSession, sign_trit


def run(episodes=16, tcp_addr=None):
    deltas = (-1, 0, 1)
    intercepts = 0
    changed_cuts = 0
    last_cut = 0

    with OperativeBusSession(tcp_addr=tcp_addr) as bus:
        bus.init_net(motor_count=3, c3_cap=3, win_len=2, max_relations=32, mindful_reflex=True)
        for ep in range(episodes):
            start_y = ((ep * 3 + 2) % 9) + 1
            bx, by = 5, start_y
            vx, vy = -1, (1 if ep % 2 == 0 else -1)
            paddle_y = 5
            prev_ball_y = start_y
            prev_err = abs(start_y - paddle_y)
            pending_echo = 0

            for _ in range(20):
                post_err = abs(prev_ball_y - paddle_y)
                closer = (post_err < prev_err) or (prev_err == 0 and post_err == 0)
                y_trav = 0 if pending_echo == 0 else (2 if closer else 0)

                next_x = bx + vx
                raw_y = by + vy
                hit_y_wall = raw_y <= 0 or raw_y >= 10
                clamped_y = 0 if raw_y < 0 else (10 if raw_y > 10 else raw_y)
                vy = -vy if hit_y_wall else vy
                hit_back_wall = next_x >= 10
                vx = -vx if hit_back_wall else vx

                dy = clamped_y - paddle_y
                err_t = sign_trit(dy)
                pulse = (err_t + 1, err_t, 3, abs(dy), 2, Fraction(1, 2))
                adm = [paddle_y > 0, True, paddle_y < 10]
                mf = bus.step(
                    [pulse],
                    adm,
                    action_echo_id=pending_echo,
                    return_traversals=y_trav,
                    outer_close=0,
                )
                paddle_y += deltas[mf["selected_motor"]]
                at_plane = next_x <= 0
                if at_plane and abs(clamped_y - paddle_y) <= 1:
                    intercepts += 1
                bx = 0 if at_plane else next_x
                by = clamped_y
                vx = 1 if at_plane else vx
                prev_ball_y = clamped_y
                prev_err = abs(dy)
                pending_echo = mf["action_id"]
                if mf["changed_by_carriage"]:
                    changed_cuts += 1
                last_cut = mf["cut"] + 1

            if pending_echo != 0:
                mf = bus.step(
                    [(1, 0, 3, 0, 2, 0)],
                    [False, False, False],
                    action_echo_id=pending_echo,
                    return_traversals=1,
                    outer_close=0,
                )
                last_cut = mf["cut"] + 1

    return {
        "plant": "bounce",
        "episodes": episodes,
        "intercepts": intercepts,
        "changed_cuts": changed_cuts,
        "cuts": last_cut,
    }


if __name__ == "__main__":
    summary = run()
    assert summary["intercepts"] >= 14 and summary["changed_cuts"] > 0, summary
    print(json.dumps(summary, sort_keys=True))
