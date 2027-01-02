"""Checkpoint file: the algorithm's own state, one file per algorithm."""
import os
import pickle as pkl


def save(path, alg):
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'wb') as f:
        pkl.dump(alg.state(), f)
    os.replace(tmp, path)


def load(path) -> dict:
    # goes to alg.load_state()
    with open(path, 'rb') as f:
        return pkl.load(f)
