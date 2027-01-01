"""Watch the current drones fly their training courses.

    python viewport.py                 saved checkpoint
    python viewport.py --live          trainer on this computer
    python viewport.py --live NAME     trainer on a server named in your ssh config

Flights come from rig_map.sim itself and are only played back here, so what you see and the
scores on screen are what training computes, not a copy of it. When a new generation arrives, the
rest of the current flight is flown again with the new brains, from where the drones are now.

Every button also has a key: left/right course, 1/2/3 camera (F cycles), V vectors, G other
drones, T random courses, S speed, H graph's last 200 generations or all since opening, ESC quit.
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

import modules.hud as hud
import modules.simulation.rig_map as rig_map
import modules.simulation.sim1_visual as vis
from modules.batch_brain import brain
from modules.simulation.rig_map import sim
from modules.simulation.core import approach_speed, training_courses, get_drone_conf, config_path
from modules.evo_alg.mapElites import load_alg
from modules.live import Listener, pick_featured

DT = 0.016   # core.py's time step
ZOOM = vis.METERS_TO_PIXELS                  # pixels per meter in the two follow cameras
CAMERAS = ('Drone', 'Target', 'Whole course')
SPEEDS  = (1, 2, 0.25, 0.5)
WINDOW  = 200                                # generations in the sliding graph
SIDE, MARGIN = 232, 16                       # width of the side cards, gap to the window's edge
VECTORS = (('Ideal velocity', (230, 90, 220)), ('Velocity', (80, 200, 255)),
           ('Ideal thrust', (255, 170, 40)), ('Actual thrust', (255, 80, 80)))
ARMS    = (('ISO', ('iso',), (45, 190, 170)), ('CMA improve', ('cma_improv',), (65, 135, 235)),      # bands from the top
           ('CMA fitness', ('cma_fit',), (155, 110, 230)), ('Critic', ('critic',), (255, 125, 95)),
           ('Random, Gauss', ('random', 'gaussian'), (140, 140, 140)))
PARTS   = (('Score', hud.ORANGE), ('Closeness', hud.BLUE), ('Track', (150, 110, 230)),
           ('Effort', hud.GREEN), ('Smooth thrust', (240, 220, 90)))


class Relay:
    """Stands in for the rig's network and hands over to newer brains at set ticks."""
    def __init__(self, brains):
        self.turns = [(start, brain(drones)) for start, drones, _ in brains]
        self.tick  = 0

    def forward(self, obs, **kwargs):
        net = [net for start, net in self.turns if start <= self.tick][-1]
        self.tick += 1
        return net.forward(obs, **kwargs)


def fly(brains, settings, seed, **info):
    """Run training's sim and return every drone's flight on every course, plus info.

    brains: [(first tick, drones, generation), ...]. The sim is repeatable, so adding brains that
    start at tick k changes nothing before k: the drones keep their position and speed.
    Arrays are indexed [drone, course, tick]. Runs in a helper process, so the window stays smooth.
    """
    rig_map.brain = lambda _: Relay(brains)
    featured   = brains[-1][1]
    featured, stats = sim(featured, settings, seed=seed, full_buffer=True, log_per_tick=True)
    rel = stats['tick_rel']                              # drone - target
    N, S, T = rel.shape
    with open(config_path, 'rb') as f:
        trainer = tomllib.load(f)['trainer']
    chain, seen, lengths = training_courses(settings['length'], trainer['still_trials'], trainer['noisy_trials'],
                                            trainer['target_noise'], settings['limit'], DT, np.random.default_rng(seed), S)

    # the target starts moving on first touch and advances one step per tick from there
    dist    = np.abs(rel)
    touched = np.maximum.accumulate(dist < 0.5, axis=2)
    step    = np.cumsum(touched, axis=2) - touched
    course  = np.arange(S)[None, :, None]
    target  = chain[course, step]
    v_target = (target - chain[course, np.maximum(step - 2, 0)]) / (2 * DT)     # over 3 ticks, as in core.py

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

    # the score and the four parts core.py multiplies into it, each from 0 to 1 (before their floors)
    parts = np.stack([stats['tick_fit'] / DT, stats['tick_scale'] / DT * stats['tick_discount'], stats['tick_track'] / DT,
                      stats['tick_effort'] / DT, 1 - (1 - stats['tick_smooth']) / 0.80])     # 0.80 = core.py's JERK_COST
    parts = np.cumsum(parts, axis=-1) / K                          # running totals, 1 = perfect for the whole flight

    return {**info, 'brains': brains, 'settings': settings, 'seed': seed, 'state': state, 'target': target[:, :, :K], 'seen': seen[course, step][:, :, :K],
            'v_target': v_target[:, :, :K],
            'chain': chain, 'lengths': lengths, 'crashed': crashed,
            'fitness': [d.fitness for d in featured],
            'score': np.cumsum(stats['tick_fit'], axis=2),         # running score
            'parts': parts,                                        # [part, drone, course, tick], 0 to 1
            'distance': dist.mean(axis=(1, 2))}


def scoring_vectors(flight, d, c, drone_conf):
    """The velocities and thrust impulses core.py scores one flight against (same formulas)."""
    max_a = 2 * drone_conf['th_force'] / drone_conf['M']
    pos, vel = flight['state'][d, c, :, 0], flight['state'][d, c, :, 1]
    delta = flight['target'][d, c] - pos
    dist  = np.abs(delta)
    los_u = delta / (dist + 1e-8)
    ideal = flight['v_target'][d, c] + approach_speed(dist, los_u, drone_conf) * los_u
    prev_ideal = np.concatenate([ideal[:1], ideal[:-1]])
    prev_vel   = np.concatenate([vel[:1], vel[:-1]])
    v_free  = prev_vel - 9.81j * DT
    err     = (ideal - prev_ideal) + (prev_ideal - prev_vel) * (DT / 0.35) + 9.81j * DT
    mag     = np.abs(err)
    ideal_dv = err / (mag + 1e-8) * np.minimum(mag, max_a * DT)
    return {'vel': vel, 'ideal': ideal, 'v_free': v_free, 'ideal_dv': ideal_dv, 'actual_dv': vel - v_free}


def fit_course(flight, d, c):
    """Camera center and zoom that fit course c, and drone d's whole flight on it, between the cards."""
    pts = np.concatenate([[0j], flight['chain'][c], flight['state'][d, c, :, 0]])
    x0, x1, y0, y1 = pts.real.min(), pts.real.max(), pts.imag.min(), pts.imag.max()
    margin = 4.0   # m
    zoom = min((vis.SCREEN_W - 2 * (SIDE + MARGIN)) / (x1 - x0 + margin), (vis.SCREEN_H - 120) / (y1 - y0 + margin), ZOOM)
    return complex(x0 + x1, y0 + y1) / 2, float(zoom)


def draw_dashboard(screen, view, flight, hl, course, tick, crashed, vectors):
    """Side cards. view holds what the trainer sent and the history. Returns the graph's rect, if drawn."""
    x, y, w = MARGIN, MARGIN, SIDE - 2 * hud.PAD
    inner   = x + hud.PAD
    stats, best = view['stats'], view['best']
    arms = (stats or {}).get('arms')             # missing from older trainers
    graph_h = 60 if arms else 110                # leaves room for the arms card

    top, below = hud.card(screen, x, y, SIDE, 'Generation', extra=34)
    hud.write(screen, f"{view['gen']:,}", inner, top + 14, 28)
    text, color = view['badge']
    hud.pill(screen, text, x + SIDE - 36, y + 16, color, 10)

    rows = [('Best fitness', f"{best[-1]:.3f}"), ('Course length', f"{view['length']:.1f} m"),
            ('Average distance', f"{view['distance']:.2f} m")]
    if stats:
        rows += [('Archive filled', f"{stats['coverage']:.0%}"), ('Time per generation', f"{stats['gen_time']:.1f} s"),
                 ('Last update', f"{view['age']:.0f} s ago")]
    shown = tuple(best if view['whole'] else best[-WINDOW:])
    graph_rect = pg.Rect(inner, below + 38, w, graph_h) if len(shown) > 1 else None
    top, below = hud.card(screen, x, below, SIDE, 'Training', rows, extra=graph_h + 26 if graph_rect else 0)
    if graph_rect:
        screen.blit(hud.graph(shown, w, graph_h), graph_rect)
        text = 'since opening' if view['whole'] else f'last {len(shown)} generations'
        hud.write(screen, f'Best fitness, {text}', x + SIDE // 2, top + graph_h + 11, 12, align=0.5)
    if vectors:                                  # one line above the buttons, the side has no room left
        wide = 116 * len(vectors) + 4
        left, mid = (vis.SCREEN_W - wide) // 2, vis.SCREEN_H - 82
        hud.panel(screen, left, mid - 13, wide, 26)
        for k, (name, color) in enumerate(vectors):
            screen.blit(hud.box(10, 10, color, 5), (left + 14 + 116 * k, mid - 5))
            hud.write(screen, name, left + 29 + 116 * k, mid, 12)
    if arms:
        draw_arms(screen, x, below, stats)

    x = vis.SCREEN_W - MARGIN - SIDE
    inner = x + hud.PAD
    state = flight['state'][hl, course, tick]
    score = flight['score'][hl, course, tick] / ((tick + 1) * DT)
    top, below = hud.card(screen, x, MARGIN, SIDE, 'Best drone', [
        ('Speed', f'{abs(state[1]):.1f} m/s'),
        ('Distance to target', f"{abs(flight['target'][hl, course, tick] - state[0]):.2f} m"),
        ('Thrust, left / right', f'{state[6].real:.0%} / {state[6].imag:.0%}'),
        ('Score so far', 'crashed, 0%' if crashed[hl] else f'{score:.0%}')], extra=18)
    hud.progress(screen, inner, top + 5, w, (tick + 1) / flight['state'].shape[2])

    # the best drone's score on this course as it flies, and its four parts: running totals, as a share of
    # the most each could earn over the whole flight. the lines stop at a crash.
    T     = flight['state'].shape[2]
    parts = flight['parts'][:, hl, course, :min(tick + 1, flight['crashed'][hl, course])]
    colors = [color for _, color in PARTS]
    top, below = hud.card(screen, x, below, SIDE, 'Score, this flight',
                          [(name, f'{values[-1]:.0%}', color) for (name, color), values in zip(PARTS[1:], parts[1:])], extra=222)
    hud.write(screen, 'Score', inner, top + 9)
    hud.write(screen, '0%, crashed' if crashed[hl] else f'{parts[0, -1]:.0%}', inner + w, top + 9, bold=True, align=1)
    hud.line_graph(screen, inner, top + 19, w, 80, parts[:1], T, colors[:1])
    hud.line_graph(screen, inner, top + 109, w, 108, parts[1:], T, colors[1:])

    # the archive split 3x3: each lit square is one of the drones on screen
    top, _ = hud.card(screen, x, below, SIDE, 'Place in archive', extra=84)
    for i, j in np.ndindex(3, 3):
        color = hud.ORANGE if (i, j) == view['coords'][hl] else (150, 150, 150) if (i, j) in view['coords'] else hud.RAISED
        screen.blit(hud.box(42, 24, color, 6), (x + SIDE // 2 - 66 + 45 * j, top + 4 + 27 * i))
    return graph_rect


def draw_arms(screen, x, y, stats):
    """Each arm's share of all fitness gained, over the run, and a row of numbers per arm.
    Gain per 100 counts every drone flown, the critic's explorers too."""
    arms, row, graph_h, gray = stats['arms'], 19, 96, (170, 170, 170)
    maker  = next((name for name, tags, _ in ARMS if stats.get('best_arm') in tags), '-')
    right_action = stats.get('critic_accuracy', [None])[0]    # missing until the first check
    notes  = [('Best drone made by', maker),
              ('Critic arms now', f"{arms['critic']['made']} of {stats['critic_cap']}"),
              ('Critic accuracy, 50% = guessing', '-' if right_action is None else f'{right_action:.1%}')]
    run    = stats.get('arm_run', {'gains': {}})     # missing from older trainers
    gains  = tuple(tuple(map(sum, zip(*(run['gains'].get(tag, ()) for tag in tags)))) for _, tags, _ in ARMS)
    total  = sum(map(sum, gains))
    above  = graph_h + 20 if total else 0

    top, _ = hud.card(screen, x, y, SIDE, 'Who is improving the drones', extra=above + row * (1 + len(ARMS) + len(notes)))
    left, right = x + hud.PAD, x + SIDE - hud.PAD
    if total:
        screen.blit(hud.share_graph(gains, tuple(color for *_, color in ARMS), right - left, graph_h), (left, top + 2))
        hud.write(screen, f"gen {run['start'] if run['start'] > 1 else 0:,}", left, top + graph_h + 10, 11, color=gray)
        hud.write(screen, 'now', right, top + graph_h + 10, 11, color=gray, align=1)
    top += above + row // 2
    ends = (left + 124, left + 170, right)
    for text, end in zip(('Flying', 'Gain/100', 'Run'), ends):
        hud.write(screen, text, end, top, 11, color=gray, align=1)
    for k, ((name, tags, color), gained) in enumerate(zip(ARMS, gains), 1):
        mine  = [arms[tag] for tag in tags]
        # 'flown' has only the critic's main drones: scale it by how many fly per main one. unknown while none fly
        flown = sum(arm.get('flown', 0) * (arm['all_made'] / max(arm['made'], 1) if 'all_made' in arm else 1) for arm in mine)
        screen.blit(hud.box(10, 10, color, 3), (left, top + row * k - 5))
        hud.write(screen, name, left + 15, top + row * k, 12)
        values = (sum(arm.get('all_made', arm['made']) for arm in mine),
                  f"{100 * sum(arm['gain'] for arm in mine) / flown:.3f}" if flown else '-',
                  f'{sum(gained) / total:.0%}' if total else '-')
        for value, end in zip(values, ends):
            hud.write(screen, f'{value}', end, top + row * k, 12, bold=True, align=1)
    for k, (name, value) in enumerate(notes, 1 + len(ARMS)):
        hud.write(screen, name, left, top + row * k, 11, color=gray)
        hud.write(screen, value, right, top + row * k, 11, color=gray, align=1)


def live_badge(listener, stats, age):
    if listener is None:
        return 'SAVED', hud.RAISED
    # quiet for several generations: the trainer probably stopped
    stale = stats is None or listener.tunnel_down() or age > max(60.0, 4 * stats['gen_time'])
    return ('OFFLINE', hud.RED) if stale else ('LIVE', hud.GREEN)


def problems(listener, stats):
    """Messages about the connection, shown at the top of the window."""
    if listener is None:
        return []
    found = []
    if stats is None:
        where = 'this computer' if listener.host == 'local' else listener.host
        found.append(f'Waiting for the trainer on {where} (drones arrive once per generation)')
    if listener.tunnel_down():
        found.append(f'SSH connection to {listener.host} is down, retrying (see terminal)')
    if listener.error:
        found.append(f"Can't use the trainer's drones: {listener.error}")
    return found


def viewport(pool, drones=None, listener=None):
    # drones: (featured, sector_coords, settings, seed, gen). in live mode they come from the listener.
    pg.init()
    screen = pg.display.set_mode((vis.SCREEN_W, vis.SCREEN_H))
    pg.display.set_caption("Viewport: training courses")
    clock = pg.time.Clock()

    drone_conf    = get_drone_conf(config_path)
    drone_surf = thruster_surf = drawn_zoom = None   # sprites, rebuilt when the zoom changes
    particles     = vis.ParticlePool(max_particles=4000)

    own_seed   = int(np.random.randint(0, 2**31))   # courses to use if the trainer doesn't send its seed
    camera, speed, arrows, ghosts, random_courses, whole = 0, 0, True, True, False, False
    live_stats, live_at = None, 0.0
    flight = live = None                            # the newest full flights, and what is playing: the same,
                                                    # or the same with newer brains from some tick on
    ready = job = None                              # next flight, and the one being computed
    update_job, lead = None, 40                     # brain update being computed, and how many ticks ahead it starts
    dirty = drones is not None                      # drones or seed changed since the last job
    course, clock_tick = 0, 0.0                     # clock_tick has fractions in slow motion
    best = []                                       # history: one entry per generation
    buttons = {}                                    # key: rect, from the last frame drawn
    vectors = fit = None

    while True:
        move_course = 0
        for event in pg.event.get():
            if event.type == pg.QUIT or (event.type == pg.KEYDOWN and event.key == pg.K_ESCAPE):
                pg.quit()
                return
            key = event.key if event.type == pg.KEYDOWN else None
            if event.type == pg.MOUSEBUTTONDOWN and event.button == 1:
                key = next((k for k, rect in buttons.items() if rect.collidepoint(event.pos)), None)
            if key is not None:
                move_course += {pg.K_RIGHT: 1, pg.K_LEFT: -1}.get(key, 0)
                if key in (pg.K_1, pg.K_2, pg.K_3): camera = key - pg.K_1
                if key == pg.K_f: camera = (camera + 1) % len(CAMERAS)
                if key == pg.K_s: speed = (speed + 1) % len(SPEEDS)
                if key == pg.K_v: arrows = not arrows
                if key == pg.K_g: ghosts = not ghosts
                if key == pg.K_h: whole = not whole
                if key == pg.K_t:
                    random_courses = not random_courses
                    dirty = drones is not None

        update = listener.poll() if listener is not None else None
        if update is not None:
            featured, new_coords, live_stats = update
            live_at  = time.monotonic()
            best.append(live_stats['best'])
            # a trainer from before viewport.py sends only the length. gusts start at the second
            # curriculum step (10 * 1.05^2 = 11.025).
            length   = live_stats['length']
            settings = {'length': length, 'limit': live_stats.get('limit', 10.0),
                        'perturbations': live_stats.get('perturbations', length > 11.0)}
            drones = (featured, new_coords, settings, live_stats.get('seed'), live_stats['gen'])
            dirty  = True

        # newer brains take over the flight on screen, a moment ahead of where it is playing. each spot in
        # the archive keeps its drone, so this needs the same spots filled. if not, the next course has them.
        if update_job is not None and update_job[0].done():
            future, updated, swap = update_job
            update_job = None
            if updated is live:
                if clock_tick <= swap:
                    live, vectors = future.result(), None
                else:
                    lead *= 2       # it came too late: try again further ahead
        if update_job is None and live is not None and live['brains'][-1][2] != drones[4] and live['coords'] == drones[1]:
            swap = int(clock_tick + lead * SPEEDS[speed])
            if swap < live['state'].shape[2]:
                brains = live['brains'] + [(swap, drones[0], drones[4])]
                update_job = (pool.submit(fly, brains, live['settings'], live['seed'], coords=live['coords'],
                                          own=live['own'], random=live['random']), live, swap)

        # compute the newest drones' full flights in the background, for the next course
        if job is not None and job.done():
            ready, job = job.result(), None
        if job is None and dirty:
            featured, coords, settings, seed, gen = drones
            own = random_courses or seed is None
            if random_courses:
                seed = int(np.random.randint(0, 2**31))
            elif seed is None:
                seed = own_seed
            job   = pool.submit(fly, [(0, featured, gen)], settings, seed, coords=coords, own=own, random=random_courses)
            dirty = False

        # courses, and which drone is drawn solid, switch only when a course ends
        if live is not None and (move_course or clock_tick >= live['state'].shape[2]):
            course = (course + (move_course or 1)) % len(live['lengths'])
            live   = None
        if live is None and (ready or flight):
            if ready is not None:
                flight, ready = ready, None
                hl    = int(np.argmax(flight['fitness']))     # the best drone
                dirty = dirty or random_courses               # new random courses for the next switch
            live, clock_tick, vectors, fit = flight, 0.0, None, None

        screen.fill(hud.BG)
        notes = problems(listener, live_stats)
        if live is None:
            for k, text in enumerate(notes or ['Flying the courses...']):
                hud.pill(screen, text, vis.SCREEN_W // 2, vis.SCREEN_H // 2 + 34 * k)
            pg.display.flip()
            clock.tick(60)
            continue
        tick = int(clock_tick)

        if vectors is None:
            vectors = scoring_vectors(live, hl, course, drone_conf)
        if fit is None:
            fit = fit_course(live, hl, course)

        state   = live['state'][:, course, tick]
        target  = complex(live['target'][hl, course, tick])
        crashed = tick >= live['crashed'][:, course]
        vis.CAMERA, vis.METERS_TO_PIXELS = ((complex(state[hl, 0]), ZOOM), (target, ZOOM), fit)[camera]
        if drawn_zoom != vis.METERS_TO_PIXELS:
            drawn_zoom    = vis.METERS_TO_PIXELS
            sprite_zoom   = max(drawn_zoom, 10)     # smaller than this the body vanishes
            drone_surf    = vis.build_drone_surf(drone_conf['width'], drone_conf['height'], sprite_zoom)
            thruster_surf = vis.build_thruster_surf(drone_conf['height'] * 2, sprite_zoom)

        # course: red = way to the first point, green = path the target takes after the touch
        chain = live['chain'][course]
        pg.draw.line(screen, (200, 60, 60), vis.world_to_screen(0j), vis.world_to_screen(chain[0]), 1)
        pg.draw.lines(screen, (60, 100, 60), False,
                      [vis.world_to_screen(p) for p in chain[::max(1, len(chain) // 200)]], 1)

        if not crashed[hl]:
            vis.spawn_thruster_particles(particles, state, None, drone_conf, [hl])
        particles.update(DT)
        particles.draw(screen)

        if ghosts:
            for i in range(len(state)):
                if i != hl:
                    vis.draw_drone(screen, state[i], drone_surf, thruster_surf, drone_conf,
                                   alpha=25 if crashed[i] else 90)
        vis.draw_drone(screen, state[hl], drone_surf, thruster_surf, drone_conf, alpha=80 if crashed[hl] else 255)
        pg.draw.circle(screen, (100, 230, 100), vis.world_to_screen(complex(live['seen'][hl, course, tick])), 4)     # as the drone sees it

        if arrows and not crashed[hl]:
            v, base, scale = {k: complex(a[tick]) for k, a in vectors.items()}, complex(state[hl, 0]), 0.4
            root = base + v['v_free'] * scale
            # thrust impulses are tiny per tick, so they are drawn 5x larger
            for (_, color), start, vec in zip(VECTORS, (base, base, root, root),
                                              (v['ideal'], v['vel'], 5 * v['ideal_dv'], 5 * v['actual_dv'])):
                vis.draw_vector(screen, start, vec, color, scale=scale)

        age  = time.monotonic() - live_at
        newest = ready or flight
        view = {'gen': [gen for start, _, gen in live['brains'] if start <= tick][-1],
                'length': newest['settings']['length'], 'distance': newest['distance'][np.argmax(newest['fitness'])],
                'coords': live['coords'], 'stats': live_stats, 'age': age, 'whole': whole,
                'badge': live_badge(listener, live_stats, age),
                'best': best or [max(flight['fitness'])]}
        graph_rect = draw_dashboard(screen, view, live, hl, course, tick, crashed, VECTORS if arrows else ())

        courses = 'own courses' if live['own'] else 'training courses'
        notes.insert(0, f"Course {course + 1} of {len(live['lengths'])}   {live['lengths'][course]:.1f} m   {courses}")
        for k, text in enumerate(notes):
            hud.pill(screen, text, vis.SCREEN_W // 2, 34 + 34 * k)

        buttons = hud.button_bar(screen, vis.SCREEN_W // 2, vis.SCREEN_H - 58, [
            [('<', pg.K_LEFT, None, False), ('>', pg.K_RIGHT, None, False)],
            [(name, pg.K_1 + k, hud.ORANGE, camera == k) for k, name in enumerate(CAMERAS)],
            [(f'{SPEEDS[speed]}x', pg.K_s, hud.BLUE, speed != 0)],
            [('Vectors', pg.K_v, hud.GREEN, arrows), ('Others', pg.K_g, hud.GREEN, ghosts),
             ('Random', pg.K_t, hud.GREEN, random_courses)]])
        if graph_rect:
            buttons[pg.K_h] = graph_rect

        pg.display.flip()
        clock.tick(1 / DT)
        clock_tick += SPEEDS[speed]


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
