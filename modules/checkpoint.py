"""Checkpoint file: the algorithm's own state plus the trainer's settings and seeds."""
import os
import pickle as pkl

import numpy as np


def save(path, alg, settings, seed):
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'wb') as f:
        pkl.dump({**alg.state(), 'settings': settings, 'seed': seed}, f)
    os.replace(tmp, path)


def load(path) -> tuple:
    # returns (data, settings, seed). data goes to alg.load_state().
    with open(path, 'rb') as f:
        data = pkl.load(f)
    seed = data['seed']
    # backfill: pre-eval-seed checkpoints stored a single int
    if isinstance(seed, (int, np.integer)):
        seed = (int(seed), int(np.random.randint(0, 100)))
    return data, data['settings'], seed
