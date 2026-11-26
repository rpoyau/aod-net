"""AOD-Net ZeroMQ daemon with a persistent Dec tic-tac-toe session."""
import argparse

import zmq

from .storage_layer import PageCache
from .node_table import NodeTable
from .tic_tac_toe import TicTacToe, TickError

CAP_DELTA, FANOUT = 4, 25


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', default='5555')
    ap.add_argument('--ssd_path', required=True)
    ap.add_argument('--gpu_nodes', type=int, default=0)
    ap.add_argument('--cpu_nodes', type=int, default=800000)
    ap.add_argument('--max_edges', type=int, default=30000000)
    args = ap.parse_args()

    with PageCache(args.ssd_path) as cache:
        table = NodeTable()
        game = TicTacToe()
        try:
            with zmq.Context() as ctx, ctx.socket(zmq.REP) as sock:
                sock.bind(f"tcp://*:{args.port}")
                avg_tick = 20
                while True:
                    req = sock.recv_json()
                    cell = None
                    if req.get("game") == "tic-tac-toe":
                        try:
                            cell = game.tick(req)
                        except TickError as exc:
                            sock.send_json({"error": str(exc), "move_node": None})
                            continue
                    alphas = [table.encode(tuple(t)) for t in req.get("alpha", [])]
                    for nid in alphas:
                        cache.touch_gpu(nid * 17 % 7919, b'')
                    cache.evict(avg_tick * 5, avg_tick * 100)
                    reply = {"move_node": None}
                    if cell is not None:
                        reply = {"move_node": table.encode(("ttt", "legal-cell", cell)),
                                 "move_cell": cell}
                    sock.send_json(reply)
        finally:
            game.close()


if __name__ == '__main__':
    main()
