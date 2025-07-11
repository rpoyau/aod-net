"""Minimal AOD‑Net daemon runnable on macOS (CPU‑only)."""
import argparse, zmq, os, time, random
from .storage_layer import PageCache
from .node_table import NodeTable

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

        ctx = zmq.Context(); sock = ctx.socket(zmq.REP)
        sock.bind(f"tcp://*:{args.port}")
        avg_tick = 20
        while True:
            req = sock.recv_json()
            alphas = [table.encode(tuple(t)) for t in req.get('alpha',[])]
            for nid in alphas:
                cache.touch_gpu(nid*17%7919, b'')        # dummy edge id
            cache.evict(avg_tick*5, avg_tick*100)
            sock.send_json({'move_node': None})

if __name__ == '__main__':
    main()
