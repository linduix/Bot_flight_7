"""Watch the current drones fly their training courses.

    python viewport.py                 saved checkpoint
    python viewport.py --live          trainer on this computer
    python viewport.py --live NAME     trainer on a server named in your ssh config

Flights come from sim1.sim itself and are only played back here, so what you see and the
scores on screen are what training computes, not a copy of it.
"""
import os
os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = '1'

import argparse
import signal
import time
import tomllib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pygame as pg

import modules.simulation.sim1_visual as vis
from modules.simulation.sim1 import sim, gen_target_chain, trial_lengths, get_drone_conf, config_path
from modules.evo_alg.mapElites import load_alg
from modules.live import Listener, pick_featured
from showcase import draw_live_status, draw_sector_viz

DT = 0.016   # sim1.py's time step
ZOOM = vis.METERS_TO_PIXELS                  # pixels per meter in the two follow cameras
CAMERAS = ('drone', 'target', 'whole course')   # F cycles through these


def fly(featured, settings, seed):
    """Run training's sim and return every drone's flight on every course.

    Arrays are indexed [drone, course, tick]. Runs in a helper process, so the window stays smooth.
    """
    featured, stats = sim(featured, settings, seed=seed, ticks_per_drone=-1, log_per_tick=True)
    rel = stats['tick_rel']                              # drone - target
    N, S, T = rel.shape
    lengths = trial_lengths(settings['length'], S)
    chain   = gen_target_chain(lengths, settings['limit'], DT, np.random.default_rng(seed), S, base_S=S)

    # the target starts moving on first touch and advances one step per tick from there
    dist    = np.abs(rel)
    touched = np.maximum.accumulate(dist < 0.5, axis=2)
    step    = np.cumsum(touched, axis=2) - touched
    course  = np.arange(S)[None, :, None]
    target  = chain[course, step]
    v_target = (target - chain[course, np.maximum(step - 1, 0)]) / DT

    # the replay buffer holds the network inputs of every tick before a crash, in order.
    # they contain the rest of the drone's state.
    out     = dist > 1.5 * lengths[None, :, None]
    crashed = np.where(out.any(axis=2), out.argmax(axis=2), T)     # first crashed tick, T = never
    K       = T - 1                                                # the last tick isn't recorded
    valid   = np.arange(K) < crashed[:, :, None]
    obs     = np.zeros((N, S, K, 27), dtype=np.float32)
    obs[valid] = stats['buffer'][:, :27]
    last    = np.minimum(np.arange(K), np.maximum(crashed - 1, 0)[:, :, None])  # hold the pose after a crash
    obs     = np.take_along_axis(obs, last[..., None], axis=2)

    angle = np.arctan2(obs[..., 20], obs[..., 21])
    vel   = 10 * obs[..., 5] * (obs[..., 6] + 1j * obs[..., 7]) * np.exp(1j * angle)
    pos   = np.take_along_axis((target + rel)[:, :, :K], last, axis=2)
    state = np.stack([pos, vel, angle, obs[..., 22], obs[..., 23], obs[..., 24],
                      obs[..., 25] + 1j * obs[..., 26]], axis=-1).astype(np.complex64)

    return {'state': state, 'target': target[:, :, :K], 'v_target': v_target[:, :, :K],
            'chain': chain, 'lengths': lengths, 'crashed': crashed, 'seed': seed,
            'fitness': [d.fitness for d in featured],
            'score':  np.cumsum(stats['tick_fit'], axis=2),
            'track':  np.cumsum(stats['tick_track'], axis=2),
            'effort': np.cumsum(stats['tick_effort'], axis=2),
            'scale':  np.cumsum(stats['tick_scale'], axis=2)}


def scoring_vectors(flight, d, c, drone_conf):
    """The velocities and thrust impulses sim1.py scores one flight against (same formulas)."""
    max_a = 2 * drone_conf['th_force'] / drone_conf['M']
    pos, vel = flight['state'][d, c, :, 0], flight['state'][d, c, :, 1]
    delta = flight['target'][d, c] - pos
    dist  = np.abs(delta)
    ideal = (flight['v_target'][d, c]
             + 0.8 * np.sqrt(2 * max_a * (dist + 0.05)) * np.clip(dist / 0.5, 0, 1) * delta / (dist + 1e-8))
    prev_ideal = np.concatenate([ideal[:1], ideal[:-1]])
    prev_vel   = np.concatenate([vel[:1], vel[:-1]])
    v_free  = prev_vel - 9.81j * DT
    err     = (ideal - prev_ideal) + (prev_ideal - prev_vel) * (DT / 0.35) + 9.81j * DT
    mag     = np.abs(err)
    ideal_dv = err / (mag + 1e-8) * np.minimum(mag, max_a * DT)
    return {'vel': vel, 'ideal': ideal, 'v_free': v_free, 'ideal_dv': ideal_dv, 'actual_dv': vel - v_free}


def fit_course(flight, d, c):
    """Camera center and zoom that fit course c, and drone d's whole flight on it, in the window."""
    pts = np.concatenate([[0j], flight['chain'][c], flight['state'][d, c, :, 0]])
    x0, x1, y0, y1 = pts.real.min(), pts.real.max(), pts.imag.min(), pts.imag.max()
    margin = 4.0   # m
    zoom = min(vis.SCREEN_W / (x1 - x0 + margin), vis.SCREEN_H / (y1 - y0 + margin), ZOOM)
    return complex(x0 + x1, y0 + y1) / 2, float(zoom)


def viewport(pool, drones=None, listener=None):
    # drones: (featured, sector_coords, settings, seed, gen). in live mode they come from the listener.
    pg.init()
    screen = pg.display.set_mode((vis.SCREEN_W, vis.SCREEN_H))
    pg.display.set_caption("Viewport: training courses")
    clock = pg.time.Clock()
    font  = pg.font.SysFont(None, 20)

    drone_conf    = get_drone_conf(config_path)
    drone_surf = thruster_surf = drawn_zoom = None   # sprites, rebuilt when the zoom changes
    particles     = vis.ParticlePool(max_particles=4000)

    own_seed   = int(np.random.randint(0, 2**31))   # courses to use if the trainer doesn't send its seed
    camera, arrows, ghosts, random_courses = 0, True, True, False
    live_stats, live_at = None, 0.0
    flight = coords = gen = own_courses = None      # what is playing now
    ready = job = job_info = None                   # next flight, and the one being computed
    dirty = drones is not None                      # drones or seed changed since the last job
    course, tick = 0, 0
    vectors = fit = vectors_of = None

    while True:
        move_course = 0
        for event in pg.event.get():
            if event.type == pg.QUIT or (event.type == pg.KEYDOWN and event.key == pg.K_ESCAPE):
                pg.quit()
                return
            if event.type == pg.KEYDOWN:
                move_course += {pg.K_RIGHT: 1, pg.K_LEFT: -1}.get(event.key, 0)
                if event.key == pg.K_f: camera = (camera + 1) % len(CAMERAS)
                if event.key == pg.K_a: arrows = not arrows
                if event.key == pg.K_g: ghosts = not ghosts
                if event.key == pg.K_t:
                    random_courses = not random_courses
                    dirty = drones is not None

        update = listener.poll() if listener is not None else None
        if update is not None:
            featured, new_coords, live_stats = update
            live_at  = time.monotonic()
            # a trainer from before viewport.py sends only the length. gusts start at the second
            # curriculum step (10 * 1.05^2 = 11.025).
            length   = live_stats['length']
            settings = {'length': length, 'limit': live_stats.get('limit', 10.0),
                        'perturbations': live_stats.get('perturbations', length > 11.0)}
            drones = (featured, new_coords, settings, live_stats.get('seed'), live_stats['gen'])
            dirty  = True

        # compute the newest drones' flights in the background
        if job is not None and job.done():
            ready, job = (job.result(), *job_info), None
        if job is None and dirty:
            featured, new_coords, settings, seed, new_gen = drones
            own = random_courses or seed is None
            if random_courses:
                seed = int(np.random.randint(0, 2**31))
            elif seed is None:
                seed = own_seed
            job = pool.submit(fly, featured, settings, seed)
            job_info, dirty = (new_coords, new_gen, own), False

        # courses switch only when one ends, so a flight is never cut off by new drones
        if flight is not None:
            S = len(flight['lengths'])
            ended = tick >= flight['state'].shape[2]
            if ended or move_course:
                course = (course + (move_course or 1)) % S
                tick = 0
        if ready is not None and (flight is None or tick == 0):
            flight, coords, gen, own_courses = ready
            ready, tick, vectors_of = None, 0, None
            hl = int(np.argmax(flight['fitness']))     # the best drone, drawn solid
            course %= len(flight['lengths'])
            dirty = dirty or random_courses       # new random courses for the next switch

        screen.fill((20, 20, 20))
        if flight is None:
            if listener is None:
                screen.blit(font.render("Flying the courses...", True, (255, 220, 60)), (10, 58))
            else:
                draw_live_status(screen, listener, live_stats, live_at, font)
            pg.display.flip()
            clock.tick(60)
            continue

        if vectors_of != course:
            vectors, vectors_of = scoring_vectors(flight, hl, course, drone_conf), course
            fit = fit_course(flight, hl, course)

        state   = flight['state'][:, course, tick]
        target  = complex(flight['target'][hl, course, tick])
        crashed = tick >= flight['crashed'][:, course]
        vis.CAMERA, vis.METERS_TO_PIXELS = ((complex(state[hl, 0]), ZOOM), (target, ZOOM), fit)[camera]
        if drawn_zoom != vis.METERS_TO_PIXELS:
            drawn_zoom    = vis.METERS_TO_PIXELS
            sprite_zoom   = max(drawn_zoom, 10)     # smaller than this the body vanishes
            drone_surf    = vis.build_drone_surf(drone_conf['width'], drone_conf['height'], sprite_zoom)
            thruster_surf = vis.build_thruster_surf(drone_conf['height'] * 2, sprite_zoom)

        # course: red = way to the first point, green = path the target takes after the touch
        chain = flight['chain'][course]
        pg.draw.line(screen, (200, 60, 60), vis.world_to_screen(0j), vis.world_to_screen(chain[0]), 1)
        pg.draw.lines(screen, (60, 100, 60), False,
                      [vis.world_to_screen(p) for p in chain[::max(1, len(chain) // 200)]], 1)

        if not crashed[hl]:
            vis.spawn_thruster_particles(particles, state, None, drone_conf, [hl])
        particles.update(DT)
        particles.draw(screen)

        if ghosts:
            for i in range(len(coords)):
                if i != hl:
                    vis.draw_drone(screen, state[i], drone_surf, thruster_surf, drone_conf,
                                   alpha=25 if crashed[i] else 90)
        vis.draw_drone(screen, state[hl], drone_surf, thruster_surf, drone_conf, alpha=80 if crashed[hl] else 255)
        pg.draw.circle(screen, (100, 230, 100), vis.world_to_screen(target), 4)

        lines = []
        if arrows and not crashed[hl]:
            v, base, scale = {k: complex(a[tick]) for k, a in vectors.items()}, complex(state[hl, 0]), 0.4
            root = base + v['v_free'] * scale
            # thrust impulses are tiny per tick, so they are drawn 5x larger
            for text, start, vec, color in (("ideal velocity", base, v['ideal'], (230, 90, 220)),
                                            ("velocity", base, v['vel'], (80, 200, 255)),
                                            ("ideal thrust", root, 5 * v['ideal_dv'], (255, 170, 40)),
                                            ("actual thrust", root, 5 * v['actual_dv'], (255, 80, 80))):
                vis.draw_vector(screen, start, vec, color, scale=scale)
                lines.append((text, color))

        gray = (150, 150, 150)
        where = "own courses" if own_courses else f"training seed {flight['seed']}"
        part = {k: flight[k][hl, course, tick] for k in ('score', 'track', 'effort', 'scale')}
        header = [
            (f"gen {gen}   course {course + 1}/{len(flight['lengths'])}, {flight['lengths'][course]:.1f} m   {where}   "
             f"t {tick * DT:.1f}s", (220, 220, 230)),
            (f"left/right: course   T random courses   F camera: {CAMERAS[camera]}   A vectors   G other drones   ESC quit", (130, 130, 130))]
        for k, (text, color) in enumerate(header):
            screen.blit(font.render(text, True, color), (10, 10 + 22 * k))
        if listener is not None:
            draw_live_status(screen, listener, live_stats, live_at, font)
        body = [(f"this course: score {part['score']:.2f}   closeness {part['scale']:.2f}   "
                 f"track {part['track']:.2f}   effort {part['effort']:.2f}", gray),
                (f"training fitness, all courses: {flight['fitness'][hl]:.3f}", gray)]
        if crashed[hl]:
            body.append(("CRASHED: this course scores 0", (255, 110, 90)))
        for k, (text, color) in enumerate(body + lines):
            screen.blit(font.render(text, True, color), (10, 142 + 20 * k))
        draw_sector_viz(screen, coords, set(coords), hl, font)

        pg.display.flip()
        clock.tick(1 / DT)
        tick += 1


def _worker_init():
    signal.signal(signal.SIGINT, signal.SIG_IGN)   # Ctrl+C is the window's to handle


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--live', nargs='?', const='local', default=None, metavar='SSH_NAME',
                        help='watch a running trainer: on this computer, or on a server named in your ssh config')
    args = parser.parse_args()

    drones = listener = None
    if args.live is None:
        alg, settings, seed = load_alg(os.path.join('data', 'MAP_Checkpoint.pkl'))
        featured, coords, _ = pick_featured(alg.archive.indv)
        if not featured:
            raise SystemExit('No elites found in archive.')
        drones = (featured, coords, settings, seed[0], alg.gen)
    else:
        with open(config_path, 'rb') as f:
            layers = tomllib.load(f)['network']['layers']
        try:
            listener = Listener(args.live, layers)
        except ImportError:
            raise SystemExit('Live view needs pyzmq: pip install pyzmq')
        except FileNotFoundError:
            raise SystemExit('Live view of a server needs the ssh command, which was not found')

    try:
        with ProcessPoolExecutor(1, initializer=_worker_init) as pool:
            viewport(pool, drones, listener)
    except KeyboardInterrupt:
        pass
    finally:
        if listener is not None:
            listener.close()
