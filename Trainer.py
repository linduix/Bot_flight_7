import os
# one math thread per process: the pool already runs one worker per core.
# numpy reads this once, on first import, so it has to stay above every other import.
os.environ['OPENBLAS_NUM_THREADS'] = '1'

# THE ALGORITHM: to swap it, change these three lines. it needs the methods propose, update, state,
# load_state, report and finish, plus a gen counter.
from modules.evo_alg.mapElites import algorithm
from modules.simulation.rig_map import parallel_sim as fly
save_path = os.path.join('data', 'MAP_Checkpoint.pkl')

from modules.checkpoint import save, load
from modules.live import Broadcaster
from multiprocessing.pool import Pool
import argparse
import tomllib
import shutil
import time
import signal

SAVE_EVERY = 25     # gens


def _worker_init():
    # ignore SIGINT in workers — only main process handles Ctrl+C
    signal.signal(signal.SIGINT, signal.SIG_IGN)

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--reset-difficulty', action='store_true',
                        help='one-time: back up the checkpoint, then restart the curriculum from its easiest '
                             'stage, keeping drones, generation and seeds')
    args = parser.parse_args()

    alg = algorithm()
    if os.path.isfile(save_path):
        if args.reset_difficulty:
            root, ext = os.path.splitext(save_path)
            backup = f"{root}_backup_{time.strftime('%Y%m%d_%H%M%S')}{ext}"
            shutil.copy2(save_path, backup)
            print(f'Checkpoint backed up to {backup}', flush=True)
        alg.load_state(load(save_path), reset_difficulty=args.reset_difficulty)
        if args.reset_difficulty:
            # save now so the reset sticks and later starts continue from it without the flag
            save(save_path, alg)
            print(f'Difficulty reset (gen {alg.gen})', flush=True)
    elif args.reset_difficulty:
        print('No checkpoint to reset, starting fresh', flush=True)

    with open('config.toml', 'rb') as f:
        layers = tomllib.load(f)['network']['layers']

    with Pool(initializer=_worker_init) as Mpool:
        # lets showcase.py --live watch this run
        live = Broadcaster(layers)

        try:
            print('Training Start')
            while True:
                t0 = time.perf_counter()
                drones, settings  = alg.propose()
                t1 = time.perf_counter()
                drones, sim_stats = fly(drones, settings, Mpool)
                t2 = time.perf_counter()
                alg.update(drones, sim_stats)
                t3 = time.perf_counter()

                log, view = alg.report()
                print(f"\n=== gen {alg.gen} [{t3 - t0:.2f}s] ===\n"
                      f"  timing:     prop {t1 - t0:>5.2f}s | sim {t2 - t1:>5.2f}s | upd {t3 - t2:>5.2f}s\n{log}", flush=True)
                if view is not None:
                    live.send(view, {'gen_time': t3 - t0})

                # a gen can take several rounds, and each of them is worth keeping
                if alg.gen % SAVE_EVERY == 0:
                    save(save_path, alg)
                    print(f"  -> checkpoint saved (gen {alg.gen})", flush=True)

        except KeyboardInterrupt:
            print('Terminating Training')
            save(save_path, alg)
            print('Saved at', save_path)
            alg.finish()
