"""Live link from Trainer.py to showcase.py: featured drones + stats over ZeroMQ.

Messages are plain arrays and JSON (never pickle), so receiving one cannot run code.
"""
import io
import json
import os
import socket
import subprocess
import time

import numpy as np

from modules.individual import Individual

TRAINER_PORT = 5555   # the trainer publishes here, on its own machine only
TUNNEL_PORT  = 5556   # local end of the ssh tunnel to a remote trainer


def pick_featured(grid):
    # Pick the best elite from each cell of a 3x3 split of the archive grid.
    # Returns (featured, sector_coords, present) where:
    #   featured[k]       — the k-th picked elite
    #   sector_coords[k]  — (row, col) in the 3x3 split for featured[k]
    #   present           — set of (row, col) sectors that had at least one elite
    R, C = grid.shape
    K = 3
    featured = []
    sector_coords = []
    present = set()
    for i in range(K):
        for j in range(K):
            block = grid[i*R//K:(i+1)*R//K, j*C//K:(j+1)*C//K]
            cands = [x for x in block.flat if x is not None]
            if cands:
                best = max(cands, key=lambda x: (x.fitness if x.fitness is not None else -np.inf))
                featured.append(best)
                sector_coords.append((i, j))
                present.add((i, j))
    return featured, sector_coords, present


def encode(featured, sector_coords, layers, stats):
    buf = io.BytesIO()
    np.savez(buf,
             meta=np.array(json.dumps({'layers': list(layers), 'stats': stats})),
             coords=np.array(sector_coords, dtype=np.int64),
             weights=np.stack([d.weights for d in featured]),
             biases=np.stack([d.biases for d in featured]))
    return buf.getvalue()


def decode(raw, layers):
    # returns (featured, sector_coords, stats). raises ValueError if the drones don't fit `layers`.
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        meta = json.loads(str(z['meta']))
        coords, weights, biases = z['coords'], z['weights'], z['biases']
    n_w = sum(a * b for a, b in zip(layers, layers[1:]))
    if (meta['layers'] != list(layers) or weights.shape != (len(coords), n_w)
            or biases.shape != (len(coords), sum(layers[1:]))):
        raise ValueError(f"trainer's network is {meta['layers']}, this config.toml has {list(layers)}")
    featured = [Individual('live', w, b, None) for w, b in zip(weights, biases)]
    return featured, [tuple(c) for c in coords.tolist()], meta['stats']


class Broadcaster:
    """Trainer side. Never raises and never waits: training matters more than the viewer."""
    def __init__(self, layers, port=TRAINER_PORT):
        self.layers = layers
        self.sock   = None
        self.warned = False
        try:
            import zmq
            sock = zmq.Context.instance().socket(zmq.PUB)
            sock.setsockopt(zmq.LINGER, 0)      # don't hold up exit for unsent messages
            sock.setsockopt(zmq.SNDHWM, 2)      # slow viewer: drop messages, don't queue them
            sock.bind(f'tcp://127.0.0.1:{port}')
            self.sock = sock
            print(f'Live view: broadcasting on port {port}', flush=True)
        except Exception as e:
            print(f'Live view off, training continues: {e}', flush=True)

    def send(self, view, stats):
        # view: function returning (drones, coords, stats of its own), such as alg.live_view
        if self.sock is None:
            return
        try:
            featured, coords, alg_stats = view()
            if featured:
                self.sock.send(encode(featured, coords, self.layers, {**stats, **alg_stats}), flags=1)   # 1 = NOBLOCK
        except Exception as e:
            if not self.warned:
                print(f'Live view: broadcast failed, training continues: {e}', flush=True)
                self.warned = True


class Listener:
    """Viewer side. host 'local' = trainer on this computer, else a name from your ssh config."""
    RETRY = 5.0   # s between checks on a missing tunnel

    def __init__(self, host, layers):
        import zmq
        self.zmq    = zmq
        self.host   = host
        self.layers = layers
        self.tunnel = None
        self.shared = False     # another viewer's tunnel is already open, use that one
        self.retry_at = 0.0
        self.error  = None      # why the last message couldn't be used
        port = TRAINER_PORT if host == 'local' else TUNNEL_PORT
        self._keep_tunnel()
        self.sock = zmq.Context.instance().socket(zmq.SUB)
        self.sock.setsockopt(zmq.LINGER, 0)
        self.sock.setsockopt(zmq.CONFLATE, 1)            # keep only the newest message
        self.sock.setsockopt(zmq.RECONNECT_IVL, 1000)    # zmq reconnects by itself
        self.sock.setsockopt(zmq.SUBSCRIBE, b'')
        self.sock.connect(f'tcp://127.0.0.1:{port}')

    def _keep_tunnel(self):
        # open the tunnel, or reopen it after a drop. raises FileNotFoundError when ssh isn't installed
        if self.host == 'local' or (self.tunnel is not None and self.tunnel.poll() is None):
            return
        now = time.monotonic()
        if now < self.retry_at:
            return
        self.retry_at = now + self.RETRY
        with socket.socket() as s:
            if os.name != 'nt':     # on Windows this option would hide a port that is in use
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(('127.0.0.1', TUNNEL_PORT))
                self.shared = False
            except OSError:
                self.shared = True
                return
        self.tunnel = subprocess.Popen([
            'ssh', '-N',
            '-o', 'ExitOnForwardFailure=yes',
            '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=3',  # notice a dead link
            '-o', 'LogLevel=ERROR',      # no line per retry while the trainer is off
            '-L', f'127.0.0.1:{TUNNEL_PORT}:127.0.0.1:{TRAINER_PORT}', self.host])

    def tunnel_down(self):
        return not self.shared and self.tunnel is not None and self.tunnel.poll() is not None

    def poll(self):
        """Newest (featured, sector_coords, stats), or None. Never waits."""
        self._keep_tunnel()
        try:
            raw = self.sock.recv(self.zmq.NOBLOCK)
        except self.zmq.Again:
            return None
        try:
            update = decode(raw, self.layers)
        except Exception as e:
            self.error = str(e)
            return None
        self.error = None
        return update

    def close(self):
        self.sock.close()
        if self.tunnel is not None and self.tunnel.poll() is None:
            self.tunnel.terminate()
