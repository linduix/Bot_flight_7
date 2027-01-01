import os
# one math thread per process: the pool already runs one worker per core.
# numpy reads this once, on first import, so it has to stay above every other import.
os.environ['OPENBLAS_NUM_THREADS'] = '1'

from modules.evo_alg.mapElites import algorithm
from modules.checkpoint import save, load
from modules.simulation.rig_map import sim, parallel_sim
from modules.live import Broadcaster
from multiprocessing.pool import Pool
import numpy as np
import argparse
import tomllib
import shutil
import time
import signal


def _worker_init():
    # ignore SIGINT in workers — only main process handles Ctrl+C
    signal.signal(signal.SIGINT, signal.SIG_IGN)

def format_gen_log(gen, elapsed, t_prop, t_sim, t_upd,
                   propose_log, sim_stats, update_log,
                   settings, train_seed, eval_seed):
    lines = [
        f"\n=== gen {gen} [{elapsed:.2f}s] ===",
        f"  timing:     prop {t_prop:>5.2f}s | sim {t_sim:>5.2f}s | upd {t_upd:>5.2f}s",
        propose_log,
        f"  sim:        fit_mean {sim_stats['fit_mean']:>6.3f} | fit_max {sim_stats['fit_max']:>6.3f}",
        update_log,
        f"  curriculum: length {settings['length']:>5.2f} | limit {settings['limit']:>5.2f} | progress {settings['curriculum_progress']} | perturbations {settings['perturbations']} | train_seed {train_seed} | eval_seed {eval_seed}",
    ]
    return '\n'.join(lines)

save_path = os.path.join('data', 'MAP_Checkpoint.pkl')

RESOLUTION = 10
MAX_LENGTH = 75

# difficulty a fresh run starts at; --reset-difficulty returns a loaded run to it
START_SETTINGS = {'limit': 10.0, 'length': 10.0, 'perturbations': False, 'curriculum_progress': 0}

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--reset-difficulty', action='store_true',
                        help='one-time: back up the checkpoint, then restart the curriculum from its easiest '
                             'stage, keeping drones, generation and seeds')
    args = parser.parse_args()

    # load save
    has_save = os.path.isfile(save_path)
    # to swap the algorithm, change this line and its import. it needs the same methods: propose, update,
    # check, elites, rescore, reset, new_stage, state, load_state, live_view, log, show, and a gen counter.
    alg = algorithm(resolution=RESOLUTION)
    if has_save:
        data, settings, seed = load(save_path)
        alg.load_state(data)
    else:
        settings  = dict(START_SETTINGS)
        seed = (int(np.random.randint(0, 100)), int(np.random.randint(0, 100)))

    train_seed, eval_seed = seed

    # backfill keys for older checkpoints
    settings.setdefault('perturbations', False)
    settings.setdefault('curriculum_progress', 0)

    simulator = parallel_sim
    # simulator = sim

    with open('config.toml', 'rb') as f:
        config = tomllib.load(f)
    population = config['trainer']['population']

    progress_old = None
    # load checkpoint
    # create Mp Pool
    with Pool(initializer=_worker_init) as Mpool:
        # one-time difficulty reset. runs before the try below, so Ctrl+C here leaves the checkpoint as it was.
        if args.reset_difficulty and has_save:
            root, ext = os.path.splitext(save_path)
            backup = f"{root}_backup_{time.strftime('%Y%m%d_%H%M%S')}{ext}"
            shutil.copy2(save_path, backup)
            print(f'Checkpoint backed up to {backup}', flush=True)

            settings.update(START_SETTINGS)
            # saved scores come from the old difficulty: re-score every elite
            elites = alg.elites()
            if elites:
                elites, _ = simulator(elites, settings, Mpool, seed=train_seed)
                alg.rescore(elites)
            # save now so the reset sticks and later starts continue from it without the flag
            save(save_path, alg, settings, (train_seed, eval_seed))
            print(f"Difficulty reset: length={settings['length']:.2f}, {len(elites)} drones re-scored (gen {alg.gen})", flush=True)
        elif args.reset_difficulty:
            print('No checkpoint to reset, starting fresh', flush=True)

        # lets showcase.py --live watch this run
        live = Broadcaster(config['network']['layers'])

        # generate simulation seed pool
        try:
            run = True
            print('Training Start')
            while run:
                t0 = time.perf_counter()

                # rotate training seed every 10 gens (eval_seed stays fixed until curriculum advance)
                if alg.gen > 0 and alg.gen % 10 == 0:
                    train_seed = int(np.random.randint(0, 100))
                    # re-score elites on the new seed so no score outlives the seed it came from.
                    # every 50 gens the alg also rebuilds itself from them.
                    elites = alg.elites()
                    if elites:
                        elites, _ = simulator(elites, settings, Mpool, seed=train_seed)
                        if alg.gen % 50 == 0:
                            alg.reset(elites)
                        else:
                            alg.rescore(elites)

                # propose networks          -> returns drone individuals + stats
                tp0 = time.perf_counter()
                individuals, propose_stats = alg.propose(population, None)
                t_prop = time.perf_counter() - tp0

                # score individuals         -> updates individuals + returns stats
                ts0 = time.perf_counter()
                scores, sim_stats = simulator(individuals, settings, Mpool, seed=train_seed)
                # scores, sim_stats = simulator(individuals, settings, seed=seed)
                t_sim = time.perf_counter() - ts0

                # send results to algorithm -> returns stats
                tu0 = time.perf_counter()
                update_stats = alg.update(scores, sim_stats)
                t_upd = time.perf_counter() - tu0

                elapsed = time.perf_counter() - t0

                propose_log, update_log = alg.log(propose_stats, update_stats)
                print(format_gen_log(alg.gen, elapsed, t_prop, t_sim, t_upd,
                                     propose_log, sim_stats, update_log,
                                     settings, train_seed, eval_seed), flush=True)

                # measure how accurate the critics are, just before the save below so it's kept
                if alg.gen % 25 == 0:
                    tc0 = time.perf_counter()
                    print(f'{alg.check(settings, Mpool)} [{time.perf_counter() - tc0:.2f}s]', flush=True)

                live.send(alg.live_view, {
                    'gen': int(alg.gen), 'gen_time': float(elapsed), 'length': float(settings['length']),
                    'limit': float(settings['limit']), 'perturbations': bool(settings['perturbations']),
                    'seed': int(train_seed)})

                # pool transition branch:
                if alg.gen % 50 == 0:
                    # measure progress on the held-out eval seed using the alg's current top-10 elites.
                    # decouples gating from train-seed rotation noise. eval results are discarded —
                    # the alg is not changed by this pass (workers operate on pickled copies).
                    top_elites = alg.elites(top=10)
                    if top_elites:
                        _, eval_stats = simulator(top_elites, settings, Mpool, seed=eval_seed)
                        progress = eval_stats['fit_mean']
                    else:
                        progress = 0.0

                    prev_str = 'none' if progress_old is None else f'{progress_old:.3f}'
                    print(f"  gate:       eval_progress {progress:.3f} (prev {prev_str})", flush=True)

                    # absolute-delta plateau gate. 0.01 in log-fitness space ≈ 1% improvement
                    # in pre-log space (log(1.01) ≈ 0.01). robust to small progress_old values.
                    # first check of a stage only records the baseline. no steps once length is maxed.
                    if (progress_old is not None and progress_old > 0 and settings['length'] < MAX_LENGTH
                            and (progress - progress_old) / progress_old < 0.01):
                        # update curriculum at pool end
                        settings['length'] *= 1.05
                        # count progression; enable perturbations after the 2nd advance
                        settings['curriculum_progress'] += 1
                        if settings['curriculum_progress'] >= 2:
                            settings['perturbations'] = True
                        # eval gets a fresh measuring stick for the new length. the 50-gen rebuild at the top
                        # of the next loop rotates train_seed and re-scores the elites on the new settings.
                        eval_seed  = int(np.random.randint(0, 100))
                        alg.new_stage()

                        # reset progress baseline so the next gate measures against the new stage
                        progress_old = None

                        print(f"  -> curriculum transition: length={settings['length']:.2f}  progress={settings['curriculum_progress']}  perturbations={settings['perturbations']}  new eval_seed={eval_seed}", flush=True)
                    else:
                        progress_old = progress

                # save checkpoint at generation threshold/new best
                if alg.gen % 25 == 0:
                    save(save_path, alg, settings, (train_seed, eval_seed))
                    print(f"  -> checkpoint saved (gen {alg.gen})", flush=True)

        except KeyboardInterrupt:
            print('Terminating Training')
            save(save_path, alg, settings, (train_seed, eval_seed))
            print('Saved at', save_path)
            alg.show()
