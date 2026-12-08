"""NOT-SELF 2D court & ball plant driven over DN02 by stage2_num/dn02_kernel_daemon.dec."""

from fractions import Fraction
import json

from . import OperativeBusSession, sign_trit


BOUNCE_DELTAS = (-1, 0, 1)
BOUNCE_INIT_SPEC = {
    "motor_count": 3,
    "c3_cap": 3,
    "win_len": 2,
    "max_relations": 32,
    "mindful_reflex": True,
}


def default_episode_schedule(episode_idx):
    """Return the pinned bounce episode start tuple `(start_y, init_vy)`."""
    start_y = ((episode_idx * 3 + 2) % 9) + 1
    init_vy = 1 if episode_idx % 2 == 0 else -1
    return start_y, init_vy


def run_episode_on_session(
    bus,
    *,
    start_y,
    init_vy,
    episode_idx=0,
    sidecar_sink=None,
):
    """Execute one 20-step bounce episode plus pending flush on an existing OperativeBusSession."""
    bx, by = 5, start_y
    vx, vy = -1, init_vy
    paddle_y = 5
    prev_ball_y = start_y
    prev_err = abs(start_y - paddle_y)
    pending_echo = 0
    intercepts = 0
    eligible_approaches = 0
    changed_cuts = 0
    last_cut = 0

    for step_idx in range(20):
        pre_bx, pre_by = bx, by
        pre_vx, pre_vy = vx, vy
        pre_paddle_y = paddle_y
        pre_prev_ball_y = prev_ball_y
        pre_prev_err = prev_err
        echo_in = pending_echo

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
        selected_delta = BOUNCE_DELTAS[mf["selected_motor"]]
        paddle_y += selected_delta
        at_plane = next_x <= 0
        intercepted = bool(at_plane and abs(clamped_y - paddle_y) <= 1)
        if at_plane:
            eligible_approaches += 1
        if intercepted:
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

        if sidecar_sink is not None:
            sidecar_sink(
                {
                    "phase": "step",
                    "episode_idx": episode_idx,
                    "step_idx": step_idx,
                    "is_flush": False,
                    "start_y": start_y,
                    "init_vy": init_vy,
                    "pre_bx": pre_bx,
                    "pre_by": pre_by,
                    "pre_vx": pre_vx,
                    "pre_vy": pre_vy,
                    "pre_paddle_y": pre_paddle_y,
                    "pre_prev_ball_y": pre_prev_ball_y,
                    "pre_prev_err": pre_prev_err,
                    "post_err_before_step": post_err,
                    "closer": closer,
                    "next_x_raw": next_x,
                    "raw_y": raw_y,
                    "hit_y_wall": hit_y_wall,
                    "clamped_y": clamped_y,
                    "hit_back_wall": hit_back_wall,
                    "dy": dy,
                    "err_trit": err_t,
                    "pulses": [pulse],
                    "admissible": list(adm),
                    "action_echo_id": echo_in,
                    "return_traversals": y_trav,
                    "outer_close": 0,
                    "motor_reply": dict(mf),
                    "selected_delta": selected_delta,
                    "post_bx": bx,
                    "post_by": by,
                    "post_vx": vx,
                    "post_vy": vy,
                    "post_paddle_y": paddle_y,
                    "at_plane": at_plane,
                    "intercepted": intercepted,
                    "tx_record": bus._last_tx_record,
                    "rx_record": bus._last_rx_record,
                }
            )

    flushed = False
    if pending_echo != 0:
        echo_in = pending_echo
        flush_pulse = (1, 0, 3, 0, 2, 0)
        flush_adm = [False, False, False]
        mf = bus.step(
            [flush_pulse],
            flush_adm,
            action_echo_id=pending_echo,
            return_traversals=1,
            outer_close=0,
        )
        last_cut = mf["cut"] + 1
        flushed = True
        if sidecar_sink is not None:
            sidecar_sink(
                {
                    "phase": "flush",
                    "episode_idx": episode_idx,
                    "step_idx": 20,
                    "is_flush": True,
                    "start_y": start_y,
                    "init_vy": init_vy,
                    "pre_bx": bx,
                    "pre_by": by,
                    "pre_vx": vx,
                    "pre_vy": vy,
                    "pre_paddle_y": paddle_y,
                    "pre_prev_ball_y": prev_ball_y,
                    "pre_prev_err": prev_err,
                    "post_err_before_step": None,
                    "closer": None,
                    "next_x_raw": None,
                    "raw_y": None,
                    "hit_y_wall": False,
                    "clamped_y": by,
                    "hit_back_wall": False,
                    "dy": 0,
                    "err_trit": 0,
                    "pulses": [flush_pulse],
                    "admissible": list(flush_adm),
                    "action_echo_id": echo_in,
                    "return_traversals": 1,
                    "outer_close": 0,
                    "motor_reply": dict(mf),
                    "selected_delta": 0,
                    "post_bx": bx,
                    "post_by": by,
                    "post_vx": vx,
                    "post_vy": vy,
                    "post_paddle_y": paddle_y,
                    "at_plane": False,
                    "intercepted": False,
                    "tx_record": bus._last_tx_record,
                    "rx_record": bus._last_rx_record,
                }
            )

    return {
        "episode_idx": episode_idx,
        "start_y": start_y,
        "init_vy": init_vy,
        "steps": 20,
        "flushed": flushed,
        "eligible_approaches": eligible_approaches,
        "intercepts": intercepts,
        "changed_cuts": changed_cuts,
        "last_cut": last_cut,
    }


def run(episodes=16, tcp_addr=None):
    intercepts = 0
    changed_cuts = 0
    last_cut = 0

    with OperativeBusSession(tcp_addr=tcp_addr) as bus:
        bus.init_net(**BOUNCE_INIT_SPEC)
        for ep in range(episodes):
            start_y, init_vy = default_episode_schedule(ep)
            ep_res = run_episode_on_session(
                bus,
                start_y=start_y,
                init_vy=init_vy,
                episode_idx=ep,
            )
            intercepts += ep_res["intercepts"]
            changed_cuts += ep_res["changed_cuts"]
            last_cut = ep_res["last_cut"]

    return {
        "plant": "bounce",
        "episodes": episodes,
        "intercepts": intercepts,
        "changed_cuts": changed_cuts,
        "cuts": last_cut,
    }


def verify_baseline_summary(summary):
    """Enforce default 16-episode bounce CLI invariant under both -B and -O Python."""
    if summary["intercepts"] < 14 or summary["changed_cuts"] <= 0:
        raise RuntimeError(f"bounce baseline summary failed invariant: {summary}")
    return summary


if __name__ == "__main__":
    summary = verify_baseline_summary(run())
    print(json.dumps(summary, sort_keys=True))
