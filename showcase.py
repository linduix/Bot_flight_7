import os
os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = '1'

import argparse
import time
import tomllib

import numpy as np
import pygame as pg

from modules.batch_brain import brain
from modules.simulation.core import physics_update, get_drone_conf, config_path
from modules.simulation.sim1_visual import (
    ParticlePool, build_drone_surf, build_thruster_surf,
    draw_drone, spawn_thruster_particles, world_to_screen,
    METERS_TO_PIXELS, SCREEN_W, SCREEN_H,
)
from modules.evo_alg.mapElites import load_alg
from modules.live import Listener, pick_featured


def screen_to_world(mx: int, my: int) -> complex:
    x = (mx - SCREEN_W / 2) / METERS_TO_PIXELS
    y = (SCREEN_H / 2 - my) / METERS_TO_PIXELS
    return complex(x, y)


def draw_sector_viz(screen, sector_coords, present, highlight, label_font):
    # 3x3 grid in the top-right corner. Highlighted sector filled yellow,
    # other present sectors outlined, missing sectors drawn dim.
    K = 3
    cell = 32
    pad = 2
    margin = 12
    size = K * cell + (K + 1) * pad
    x0 = SCREEN_W - size - margin
    y0 = margin

    # backdrop
    bg = pg.Surface((size, size), pg.SRCALPHA)
    bg.fill((0, 0, 0, 140))
    screen.blit(bg, (x0, y0))

    hl_sector = sector_coords[highlight] if 0 <= highlight < len(sector_coords) else None
    for i in range(K):
        for j in range(K):
            rx = x0 + pad + j * (cell + pad)
            ry = y0 + pad + i * (cell + pad)
            rect = pg.Rect(rx, ry, cell, cell)
            if (i, j) == hl_sector:
                pg.draw.rect(screen, (255, 220, 60), rect)
                pg.draw.rect(screen, (255, 255, 255), rect, 1)
            elif (i, j) in present:
                pg.draw.rect(screen, (60, 60, 70), rect)
                pg.draw.rect(screen, (160, 160, 180), rect, 1)
            else:
                pg.draw.rect(screen, (35, 35, 40), rect)
                pg.draw.rect(screen, (70, 70, 75), rect, 1)

    # caption underneath
    if hl_sector is not None:
        cap = label_font.render(
            f"#{highlight}  sector ({hl_sector[0]},{hl_sector[1]})",
            True, (220, 220, 230))
        screen.blit(cap, (x0, y0 + size + 4))


def draw_live_status(screen, listener, stats, received_at, label_font):
    where = 'this computer' if listener.host == 'local' else listener.host
    lines = []
    if stats is None:
        lines.append((f"Waiting for the trainer on {where} (drones arrive once per generation)", (255, 220, 60)))
    else:
        age = time.monotonic() - received_at
        # quiet for several generations: the trainer probably stopped
        stale = age > max(60.0, 4 * stats['gen_time'])
        lines.append((f"LIVE {where}  gen {stats['gen']}  updated {age:.0f}s ago" + ("  (no news, trainer off?)" if stale else ""),
                      (255, 160, 60) if stale else (100, 230, 100)))
        lines.append((f"length {stats['length']:.1f}  best {stats['best']:.3f}  coverage {stats['coverage']:.2f}  "
                      f"{stats['gen_time']:.1f}s/gen", (150, 150, 150)))
    if listener.tunnel_down():
        lines.append((f"SSH connection to {listener.host} is down, retrying (see terminal)", (255, 110, 90)))
    if listener.error:
        lines.append((f"Can't use the trainer's drones: {listener.error}", (255, 110, 90)))
    for k, (text, color) in enumerate(lines):
        screen.blit(label_font.render(text, True, color), (10, 58 + 20 * k))


def showcase(individuals, sector_coords, present, dt=1/60, listener=None):
    # listener: live link to a running trainer. drones may then start empty and get new brains mid-flight.
    pg.init()
    screen = pg.display.set_mode((SCREEN_W, SCREEN_H))
    pg.display.set_caption("Showcase — follow the mouse")
    clock  = pg.time.Clock()
    font   = pg.font.SysFont(None, 28)
    label_font = pg.font.SysFont(None, 20)

    drone_conf = get_drone_conf(config_path)
    max_a = 2 * drone_conf['th_force'] / drone_conf['M']   # control authority for zem_a/zev_a cap
    hover = drone_conf['M'] * abs(drone_conf['G']) / (2 * drone_conf['th_force'])  # throttle pre-spool (matches core.py)
    Brain = brain(individuals) if individuals else None
    N = len(individuals)
    S = 1  # one trial per drone in showcase mode

    drone_surf    = build_drone_surf(drone_conf['width'], drone_conf['height'], METERS_TO_PIXELS)
    thruster_surf = build_thruster_surf(drone_conf['height'] * 2, METERS_TO_PIXELS)

    # highlight is cycled manually by mouse click (left = next, right = prev).
    highlight = 0

    # init state matrix (N, 6, S)
    state_matrix  = np.zeros((N, 7, S), dtype=complex)
    state_matrix[:, 6, :] = hover + 1j * hover   # pre-spool throttle to hover (matches core.py)
    action_matrix = np.zeros((N, 4, S), dtype=float)
    prev_los      = None
    prev_target   = None   # the target 1 and 2 ticks ago
    prev_target2  = None
    prev_vel      = None

    # distance after which we respawn a drone (offscreen)
    reset_dist = np.hypot(SCREEN_W, SCREEN_H) / METERS_TO_PIXELS

    particles = ParticlePool(max_particles=4000)
    live_stats, live_at = None, 0.0

    running = True
    while running:
        for event in pg.event.get():
            if event.type == pg.QUIT:
                running = False
            elif event.type == pg.KEYDOWN and event.key == pg.K_ESCAPE:
                running = False
            elif event.type == pg.MOUSEBUTTONDOWN:
                if N == 0:
                    continue
                if event.button == 1:
                    highlight = (highlight + 1) % N
                elif event.button == 3:
                    highlight = (highlight - 1) % N

        # live mode: swap in the newest brains. a drone keeps flying if its sector still has one,
        # so only sectors that are new to the archive spawn at the center.
        update = listener.poll() if listener is not None else None
        if update is not None:
            individuals, new_coords, live_stats = update
            live_at = time.monotonic()
            Brain   = brain(individuals)
            if new_coords != sector_coords:
                hl_sector = sector_coords[highlight] if N else None
                pairs = [(k, sector_coords.index(c)) for k, c in enumerate(new_coords) if c in sector_coords]
                kept, src = [k for k, _ in pairs], [o for _, o in pairs]
                N = len(new_coords)

                def carry(old, fill):
                    new = np.full((N,) + old.shape[1:], fill, dtype=old.dtype)
                    new[kept] = old[src]
                    return new

                state_matrix  = carry(state_matrix, 0)
                fresh = np.setdiff1d(np.arange(N), kept)
                state_matrix[fresh, 6, :] = hover + 1j * hover
                action_matrix = carry(action_matrix, 0)
                # nan = no history yet, filled from the current tick below
                if prev_los is not None:
                    prev_los    = carry(prev_los, np.nan)
                    prev_vel    = carry(prev_vel, np.nan)
                    prev_target  = np.full((N, S), prev_target.flat[0])
                    prev_target2 = np.full((N, S), prev_target2.flat[0])
                sector_coords = new_coords
                present   = set(new_coords)
                highlight = new_coords.index(hl_sector) if hl_sector in new_coords else 0

        if Brain is None:
            screen.fill((20, 20, 20))
            draw_live_status(screen, listener, live_stats, live_at, label_font)
            pg.display.flip()
            clock.tick(60)
            continue

        # target = mouse position
        mx, my = pg.mouse.get_pos()
        target_c = screen_to_world(mx, my)
        target = np.full((N, S), target_c, dtype=complex)

        # physics
        state_matrix = physics_update(dt, state_matrix, action_matrix, drone_conf)

        # respawn drones that drift too far
        pos_t0 = state_matrix[:, 0, 0]
        far = np.abs(pos_t0 - target_c) > reset_dist
        if np.any(far):
            for i in np.where(far)[0]:
                state_matrix[i, :, :] = 0
                state_matrix[i, 2, :] = np.random.uniform(-np.deg2rad(15), np.deg2rad(15))
                state_matrix[i, 6, :] = hover + 1j * hover   # re-spool throttle to hover

        # observations (27-input, mirrors core.py)
        eps   = 1e-8
        angle = state_matrix[:, 2, :].real

        delta_world = target - state_matrix[:, 0, :]
        delta_local = delta_world * np.exp(-1j * angle)

        # target geometry
        dist  = np.abs(delta_world)
        los_u = delta_world / (dist + eps)
        los_local = delta_local / (dist + eps)
        if prev_los is None:
            prev_los = los_u
        prev_los = np.where(np.isnan(prev_los), los_u, prev_los)
        # los rate in LOCAL frame = inertial los rate - drone angular velocity
        # conj, not a division: exactly on the target prev_los is 0, and 0 / 0 would turn the drone into nan
        los_rate = np.tanh((np.angle(los_u * np.conj(prev_los)) / dt - state_matrix[:, 3, :].real) / 3.0)
        prev_los = los_u

        # self velocity (local)
        vel = state_matrix[:, 1, :] * np.exp(-1j * angle)
        vel_mag = np.abs(vel); vel_u = vel / (vel_mag + eps)

        # relative velocity (local), target vel from mouse motion over 3 ticks (mirrors core.py)
        if prev_target is None:
            prev_target = prev_target2 = target
        v_target = (target - prev_target2) / (2 * dt)
        prev_target, prev_target2 = target, prev_target
        v_target_local = v_target * np.exp(-1j * angle)
        rel_vel = vel - v_target_local
        relvel_mag = np.abs(rel_vel); relvel_u = rel_vel / (relvel_mag + eps)

        # prev-tick net acceleration (world -> local)
        vel_world = state_matrix[:, 1, :].copy()   # copy: state_matrix is mutated in place next tick
        if prev_vel is None:
            prev_vel = vel_world
        prev_vel = np.where(np.isnan(prev_vel), vel_world, prev_vel)
        net_acc = ((vel_world - prev_vel) / dt) * np.exp(-1j * angle)
        prev_vel = vel_world
        acc_mag = np.abs(net_acc); acc_u = net_acc / (acc_mag + eps)

        # time to closest approach
        closest_approach = (delta_local * np.conjugate(rel_vel)).real / (np.abs(rel_vel) + eps)
        tti_raw = closest_approach / (np.abs(rel_vel) + eps)
        tti_obs = np.tanh(tti_raw / 10.0)

        # guidance accel commands: ZEM/ZEV at t_go = tti_raw w/ gravity, PN form, mag-capped
        grav_body = (1j * drone_conf['G']) * np.exp(-1j * angle)
        zem = delta_local - (rel_vel * tti_raw + 0.5 * grav_body * tti_raw ** 2)
        zev = v_target_local - (vel + grav_body * tti_raw)
        zem_a = zem / (tti_raw ** 2 + eps)
        zev_a = zev / (tti_raw + eps)
        zem_a = zem_a / (np.abs(zem_a) + eps) * np.tanh(np.abs(zem_a) / max_a)
        zev_a = zev_a / (np.abs(zev_a) + eps) * np.tanh(np.abs(zev_a) / max_a)
        zema_mag = np.abs(zem_a); zema_u = zem_a / (zema_mag + eps)
        zeva_mag = np.abs(zev_a); zeva_u = zev_a / (zeva_mag + eps)

        # attitude / actuators
        ang_vel   = state_matrix[:, 3, :].real
        t1_ang    = state_matrix[:, 4, :].real
        t2_ang    = state_matrix[:, 5, :].real
        # actual integrated throttle level (slot 6), not the command — mirrors core.py
        t1_thrust = state_matrix[:, 6, :].real
        t2_thrust = state_matrix[:, 6, :].imag

        obs = np.stack([
            dist / 10.0, los_local.real, los_local.imag, los_rate, tti_obs,
            vel_mag / 10.0, vel_u.real, vel_u.imag,
            relvel_mag / 10.0, relvel_u.real, relvel_u.imag,
            acc_mag, acc_u.real, acc_u.imag,
            zema_mag, zema_u.real, zema_u.imag,
            zeva_mag, zeva_u.real, zeva_u.imag,
            np.sin(angle), np.cos(angle), ang_vel,
            t1_ang, t2_ang, t1_thrust, t2_thrust,
        ], axis=1)

        action_matrix = Brain.forward(obs)

        # ---- RENDER ----
        state_t0  = state_matrix[:, :, 0]
        action_t0 = action_matrix[:, :, 0]

        spawn_thruster_particles(particles, state_t0, action_t0, drone_conf, [highlight])
        particles.update(dt)

        screen.fill((20, 20, 20))
        particles.draw(screen)

        # draw non-highlighted featured drones with low alpha
        for i in range(N):
            if i == highlight:
                continue
            draw_drone(screen, state_t0[i], drone_surf, thruster_surf, drone_conf, alpha=55)
            px, py = world_to_screen(state_t0[i, 0])
            lab = label_font.render(f"#{i}", True, (110, 110, 140))
            screen.blit(lab, lab.get_rect(center=(px, py - 30)))

        # highlight drone (no ring)
        hx, hy = world_to_screen(state_t0[highlight, 0])
        draw_drone(screen, state_t0[highlight], drone_surf, thruster_surf, drone_conf, alpha=255)
        lab = label_font.render(f"BEST #{highlight}", True, (255, 220, 60))
        screen.blit(lab, lab.get_rect(center=(hx, hy - 30)))

        # target marker (mouse)
        pg.draw.circle(screen, (100, 230, 100), (mx, my), 4)

        # HUD
        screen.blit(font.render(f"FPS: {clock.get_fps():.0f}  Drones: {N}", True, (150, 150, 150)),
                    (10, 10))
        screen.blit(label_font.render("click to cycle drones (right-click = prev) — ESC to quit",
                                       True, (130, 130, 130)), (10, 36))

        if listener is not None:
            draw_live_status(screen, listener, live_stats, live_at, label_font)

        # sector viz (top-right)
        draw_sector_viz(screen, sector_coords, present, highlight, label_font)

        pg.display.flip()
        clock.tick(60)

    pg.quit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--live', nargs='?', const='local', default=None, metavar='SSH_NAME',
                        help='watch a running trainer: on this computer, or on a server named in your ssh config')
    args = parser.parse_args()

    if args.live is not None:
        with open(config_path, 'rb') as f:
            layers = tomllib.load(f)['network']['layers']
        try:
            listener = Listener(args.live, layers)
        except ImportError:
            raise SystemExit('Live view needs pyzmq: pip install pyzmq')
        except FileNotFoundError:
            raise SystemExit('Live view of a server needs the ssh command, which was not found')
        try:
            showcase([], [], set(), listener=listener)
        finally:
            listener.close()
        raise SystemExit

    save_path = os.path.join('data', 'MAP_Checkpoint.pkl')
    alg, settings, _ = load_alg(save_path)

    featured, sector_coords, present = pick_featured(alg.archive.indv)
    if not featured:
        print("No elites found in archive.")
        raise SystemExit(1)

    print(f"loaded {len(featured)} featured elites from {save_path} (gen {alg.gen})")
    showcase(featured, sector_coords, present)
