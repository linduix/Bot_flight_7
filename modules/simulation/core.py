"""The simulation core: physics, courses, what a drone sees, and how each tick is scored.

It only knows how to fly one tick. It doesn't know which algorithm is training, what a network is,
or what gets saved; that is the job of the rigs (rig_map.py for MAP-Elites), which own the loop:

    world = World(n_drones, settings, seed)
    while True:
        action = ...world.observe()...
        ...world.reward, world.parts...     # how this tick scored
        if world.done:
            break
        world.step(action)
"""
import numpy as np
import tomllib


DT = .016   # s, time step

# SCORING CONSTANTS
TRACK_TOL     = 0.5    # hover tolerance for the tracking scale, m/s

# score = closeness * track * effort. each part is lifted to a floor so a bad one can't
# wipe out the others. a higher floor means the part matters less.
CLOSE_FLOOR   = 0.10  # closeness can cost up to 90% of the score
TRACK_FLOOR   = 0.30  # track can cost up to 70%
EFFORT_FLOOR  = 0.60  # effort can cost up to 40%
CLOSE_ENOUGH  = 0.15  # m, full closeness anywhere inside this distance
JERK_COST     = 0.80  # share of the score lost when thrust flips direction at full rate every tick
TAU_EFFORT    = 0.35  # s, time over which effort asks for leftover velocity error to be closed

# scale shape: f(x) = 1/(K·(x+A)) − A   where x = dist/L (normalized).
# constants chosen so f(0)=1, f(1)=0, f(0.2)=0.2 — packs the dynamic range
# into the hover regime (first 20% of L) so trained drones don't saturate at 1.
SCALE_A = 1.0 / 15.0     # ≈ 0.0667
SCALE_K = 225.0 / 16.0   # = 14.0625

# single-pole EMAs over the score components. effort uses a long K=16 window; tracking a tight
# K=4 window — velocity error is noisy and needs smoothing, but a short horizon keeps it
# responsive to a fast-moving target.
alpha_effort = 1.0 / 16
alpha_track  = 1.0 / 4

eps = 1e-8

IMPULSE_V = 0.5   # wind gust strength, m/s
IMPULSE_W = 0.5   # and rad/s

# Drone constants
config_path = 'config.toml'
def get_drone_conf(path) -> 'dict':
    with open(path, 'rb') as f:
        config = tomllib.load(f)
        drone_config = config['drone']
    drone = {
        'M'                 : drone_config['mass'],
        'I'                 : drone_config['inertia'],
        'width'             : drone_config['width'],
        'height'            : drone_config['height'],
        'G'                 : drone_config['gravity'],
        'th_offset'         : drone_config['thruster_offset'],
        'th_rotation_speed' : drone_config['thruster_rotation_speed'],
        'th_max_angle'      : drone_config['thruster_max_angle'],
        'th_force'          : drone_config['thruster_force'],
        # convert throttle_rate (seconds for full sweep) -> rate (1/s)
        'th_actuation_rate' : 1.0 / drone_config['throttle_rate'],
    }
    return drone

def approach_speed(dist, los_u, drone_conf):
    # fastest speed toward the target (along los_u) the drone can still stop from:
    #   dist = speed * t_flip + speed^2 / (2 * brake)
    g     = abs(drone_conf['G'])
    max_a = 2 * drone_conf['th_force'] / drone_conf['M']
    # full-thrust braking against the direction of travel. gravity adds to it going up, takes from it going down
    g_up  = g * los_u.imag
    brake = g_up + np.sqrt(g_up ** 2 + max_a ** 2 - g ** 2)
    # 180 deg flip, starting and ending without spin: one thruster full, then the other.
    # the last term is the throttle ramp's cost, fitted to the simulated flip (0.32 s for the current body)
    max_spin = drone_conf['th_force'] * drone_conf['th_offset'] / drone_conf['I']
    # float(): a NumPy scalar here would turn every score value after it into 64-bit
    t_flip   = 2 * float(np.sqrt(np.pi / max_spin)) + 0.35 / drone_conf['th_actuation_rate']
    # 0.95: small margin. falls smoothly to 0 at the target, so it needs no extra taper
    return 0.95 * (np.sqrt((brake * t_flip) ** 2 + 2 * brake * dist) - brake * t_flip)

# physics state
# 0. x + i*y
# 1. vx + i*vx
# 2. angle
# 3. angular vel
# 4. t1 angle
# 5. t2 angle
# 6. t1 thrust level + i * t2 thrust level (each clipped to [0, 1], fraction of th_force)
state = [0+0j, 0+0j, 0, 0, 0, 0, 0+0j]

def unit_vec(angle: np.ndarray) -> np.ndarray:
    # same as np.exp(1j * angle), but numpy's complex exp is several times slower
    return np.cos(angle) + 1j * np.sin(angle)

# physics state matrix + actions matrix -> updated state
def physics_update(dt, state: np.ndarray, actions: np.ndarray, drone_conf: dict):
    assert state.ndim   == 3, f"state must be 3D (n, state, S), got shape {state.shape}"
    assert actions.ndim == 3, f"actions must be 3D (n, action, S), got shape {actions.shape}"

    # process actions — target-command. throttle outputs sigmoid [0, 1] are target thrust
    # fractions; gimbal outputs tanh [-1, 1] are target angles scaled by max_angle.
    t1_cmd, t2_cmd, rot1, rot2 = actions[:, 0, :], actions[:, 1, :], actions[:, 2, :], actions[:, 3, :]

    # GIMBAL — target-command. tanh [-1, 1] -> target angle [-max_angle, +max_angle].
    # actuator slews toward target at rotation_speed.
    rotation_speed = float(np.deg2rad(drone_conf['th_rotation_speed']))
    max_angle      = float(np.deg2rad(drone_conf['th_max_angle']))
    max_delta_rot  = rotation_speed * dt
    t1_ang_target  = rot1 * max_angle
    t2_ang_target  = rot2 * max_angle
    cur_t1_ang     = state[:, 4, :].real + np.clip(t1_ang_target - state[:, 4, :].real, -max_delta_rot, max_delta_rot)
    cur_t2_ang     = state[:, 5, :].real + np.clip(t2_ang_target - state[:, 5, :].real, -max_delta_rot, max_delta_rot)
    state[:, 4, :] = np.clip(cur_t1_ang, -max_angle, max_angle) # type:ignore
    state[:, 5, :] = np.clip(cur_t2_ang, -max_angle, max_angle) # type:ignore

    # THROTTLE — target-command. sigmoid [0, 1] IS the target thrust fraction; actuator
    # slews toward target at actuation_rate. state[:, 6] packs both: real=t1, imag=t2.
    actuation_rate = drone_conf['th_actuation_rate']
    max_delta_thr  = actuation_rate * dt
    cur_t1 = state[:, 6, :].real + np.clip(t1_cmd - state[:, 6, :].real, -max_delta_thr, max_delta_thr)
    cur_t2 = state[:, 6, :].imag + np.clip(t2_cmd - state[:, 6, :].imag, -max_delta_thr, max_delta_thr)
    cur_t1 = np.clip(cur_t1, 0.0, 1.0)
    cur_t2 = np.clip(cur_t2, 0.0, 1.0)
    state[:, 6, :] = cur_t1 + 1j * cur_t2

    # THRUST
    # magnitude
    thrust1 = cur_t1 * drone_conf['th_force']
    thrust2 = cur_t2 * drone_conf['th_force']

    # vector
    thrust1dir: np.ndarray = 1j * unit_vec(state[:, 4, :].real)
    thrust2dir: np.ndarray = 1j * unit_vec(state[:, 5, :].real)
    F1 = thrust1 * thrust1dir
    F2 = thrust2 * thrust2dir
    F = F1 + F2

    # TORQUE
    # magnitude
    tau1: np.ndarray = -drone_conf['th_offset'] * F1.imag
    tau2: np.ndarray =  drone_conf['th_offset'] * F2.imag
    T = tau1 + tau2

    # update physics (world frame) -------------------------------
    # rotate drone
    ang_acc   = T / drone_conf['I']
    state[:, 3, :] += ang_acc * dt        # ang vel
    state[:, 2, :] += state[:, 3, :] * dt # ang rotation

    # translation
    F_world = F * unit_vec(state[:, 2, :].real)
    acc: np.ndarray = F_world / drone_conf['M'] - 9.81j

    vel: np.ndarray = acc * dt
    state[:, 1, :] += vel

    trans: np.ndarray = state[:, 1, :] * dt
    state[:, 0, :] += trans

    return state

# shortest course in every batch; matches the length the curriculum starts at
MIN_LENGTH = 10.0

def trial_lengths(length, S) -> np.ndarray:
    # spread the S trials evenly from MIN_LENGTH up to the curriculum length, so close
    # shadowing on short courses keeps being scored as the curriculum grows.
    return np.linspace(min(MIN_LENGTH, length), length, S)

def training_courses(length, n_still, n_noisy, noise, limit, dt, rng, S) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # the full set of courses a drone is scored on: moving chains, with n_still of the S
    # trials swapped for a target that never moves. in n_noisy of the moving trials the drone
    # sees the target with random noise (m) on its position, but is scored on the smooth path.
    # returns the smooth target positions (S, n_ticks), the ones the drone sees (S, n_ticks)
    # and the length each trial is scored with (S,).
    lengths = trial_lengths(length, S)
    chain   = gen_target_chain(lengths, limit, dt, rng, S, base_S=S)
    still   = np.zeros(0, dtype=int)
    if n_still > 0:
        # spaced evenly over the trials, so the moving ones keep their spread of lengths
        still = (np.arange(n_still) * S) // n_still
        # start distance from 2 m up to the full curriculum length, in the direction the
        # chain's first waypoint already had
        start = np.linspace(2.0, length, n_still)
        first = chain[still, 0]
        chain[still] = (first / np.abs(first) * start)[:, None]
        # score each with its own start distance as the length, so closeness pays from the
        # start and the crash limit (1.5x length) lies beyond it. never below the shortest
        # course, which keeps the near ones strict
        lengths[still] = np.maximum(start, min(MIN_LENGTH, length))
    seen = chain.copy()
    if n_noisy > 0:
        # spaced evenly over the moving trials, so they cover short and long courses
        moving = np.setdiff1d(np.arange(S), still)
        # own random stream, so these trials don't change anything else drawn from rng
        own_rng = rng.spawn(1)[0]
        noisy  = moving[(np.arange(n_noisy) * len(moving)) // n_noisy]
        jitter = own_rng.normal(0, noise, (2, n_noisy, chain.shape[1]))
        seen[noisy] += jitter[0] + 1j * jitter[1]
    return chain, seen, lengths

def gen_target_chain(length, limit, dt, rng, S, base_S=16) -> np.ndarray:
    # purpose: to map every tick in sim to the position of target after touch.
    # length: one chain length for all trials, or an array with one per trial (S,).
    # all rng draws are sized to `base_S` (default 16, matching the training S) so
    # the rng state advances identically regardless of the actual S requested. trials
    # 0..S-1 are then byte-identical across callers that request different S values
    # with the same seed (e.g., training S=16, visual S=4).
    assert S <= base_S, f"S ({S}) must be <= base_S ({base_S})"

    n_segments = 5
    n_points   = n_segments + 1   # origin -> wp1 + motion segments

    # path length + speed -------------
    alpha = 3.0
    concentration = 15
    lengths = rng.dirichlet([alpha] * n_points, size=base_S)      # (base_S, segments + 1)
    alphas  = lengths[:, 1:] * concentration   # NOT including origin -> wp1
    g       = rng.gamma(alphas, 1.0)
    times   = g / g.sum(axis=1, keepdims=True)

    # path angles ---------------------
    maneuvers = {
        'straight': dict(mu=0.0,        kappa=4.0, weight=0.4),
        'corner':   dict(mu=np.pi / 2,  kappa=3.0, weight=0.4),
        'reversal': dict(mu=np.pi,      kappa=3.0, weight=0.2),
    }

    weights = np.array([m['weight'] for m in maneuvers.values()])
    mus     = np.array([m['mu']     for m in maneuvers.values()])
    kappas  = np.array([m['kappa']  for m in maneuvers.values()])

    # pick a maneuver per segment, returns from 0 - n segments
    choice = rng.choice(len(maneuvers), size=(base_S, n_segments), p=weights / weights.sum())

    # remove left/right bias
    sign = rng.choice([-1.0, 1.0], size=(base_S, n_segments))
    deltas = sign * rng.vonmises(mu=mus[choice], kappa=kappas[choice])

    # add to angles
    angles = np.empty((base_S, n_points))
    angles[:, 0]  = rng.uniform(-np.pi, np.pi, size=base_S)  # initial heading is free
    angles[:, 1:] = angles[:, 0:1] + np.cumsum(deltas, axis=1)      # deltas is -1 than angles

    # truncate to requested S now that all rng draws are done. trials 0..S-1 are identical
    # to whatever a larger-S caller would have gotten from the same seed.
    lengths = lengths[:S]
    times   = times[:S]
    angles  = angles[:S]

    # normalize --------------------------------------------------------------
    # motion fills n_segments / n_points of the timeline (origin->wp1 is non-moving)
    lengths = np.reshape(length, (-1, 1)) * lengths    # (S, segments + 1)
    times   = ((n_segments - 1) / n_points) * limit * times  # (S, segments)

    # gen segment pos boundaries, n_segments -> n_points boundaries
    paths     = lengths * np.exp(1j * angles)
    waypoints = np.cumsum(paths, axis=1)

    # gen segment time boundaries, n_segments -> n_points boundaries
    cumtime        = np.empty((S, n_points))
    cumtime[:, 0]  = 0                         # first column of every row
    cumtime[:, 1:] = np.cumsum(times, axis=1)  # remaining columns

    # generate timestamp for every tick in sim
    n_ticks = int(np.ceil(limit/dt))
    t       = np.arange(n_ticks) * dt

    # match every timestamps correspoinding segment, length = t range = 0..n_segments
    segment = np.empty((S, n_ticks), dtype=int) # shape (S, ticks)
    for s in range(S):
        segment[s, :] = np.searchsorted(cumtime[s], t, side='right') # gets index where sorted t would be inserted in cumtime for each S
    segment = np.clip(segment - 1, 0, n_segments - 1)                # insertion idx - 1 = segment idx, clip to exclude end boundary

    # get completion percentage, (timestamp - segment start time) / segment time length for each timestamp
    # super weird indexing here, basically segments is an array of column indexes pointing to cumtime column
    # each row of that is a different trial idx array, so you need the np.arrange at the start
    # so that each col pointer lines up with its respective segment
    # eg [0][1] means for tstamp 0 it pionts to segment 0 for first trial but to seg 1 in second trial etc
    # since theyre in order arrange lines them up to their respective trials
    trial_idx = np.arange(S, dtype=int)[:, np.newaxis] # for the extra dim
    fraction = (t - cumtime[trial_idx, segment]) / times[trial_idx, segment]  # type: ignore
    fraction = np.clip(fraction, 0, 1) # size (S, n_ticks)
    # min jerk easing: bell-shaped velocity per segment, zero accel at waypoints
    fraction = fraction**3 * (10 - 15 * fraction + 6 * fraction**2)

    # calculate lerp position in segment
    # end point - start point * lerp frac + starting point
    t_pos = (waypoints[trial_idx, segment+1] - waypoints[trial_idx, segment]) * fraction + waypoints[trial_idx, segment] # type: ignore

    return t_pos


class World:
    """N drones, each flying the same S courses at once. All arrays are indexed (drone, course).

    Creating it flies the first tick with the thrusters at hover, so there is something to observe
    and a first score. After that, every step() applies an action for one tick and scores the result.

    What a rig can read, always about the latest tick:
      reward         (N, S)  score of this tick * dt: what the action given to step() earned
      parts          dict    the pieces behind the score, for plots and diagnostics
      newly_crashed  (N, S)  crashed in this tick
      crashed        (N, S)  crashed in this tick or any before
      flying         (N,)    drones that moved this tick. the others had crashed on all their courses
      done                   the flight is over, don't step() again
      tick                   number of this tick, from 0
      state          (N, 7, S)  position, velocity, angle, spin, both thruster angles, throttles
    """
    def __init__(self, n_drones, settings, seed=None, n_ticks=None):
        """n_ticks: fly this many ticks instead of settings['limit'] seconds. Past the limit the
        target stays at its last point."""
        with open(config_path, 'rb') as f:
            cfg = tomllib.load(f)['trainer']
        self.drone_conf = drone_conf = get_drone_conf(config_path)
        self.N  = N = n_drones
        self.S  = S = cfg['trials']      # courses per drone
        self.dt = dt = DT
        limit   = settings['limit']
        self.max_ticks = int(np.ceil(limit / dt))
        self.end       = limit if n_ticks is None else n_ticks * dt

        # COURSES: target position on every tick after the first touch.
        # tick_pos is scored, tick_seen is what the drone sees. lengths: (S,) chain length per trial
        self.rng = rng = np.random.default_rng(seed)
        tick_pos, tick_seen, lengths = training_courses(settings['length'], cfg['still_trials'], cfg['noisy_trials'],
                                                        cfg['target_noise'], limit, dt, rng, S)
        self.tick_pos  = tick_pos.astype(np.complex64)
        self.tick_seen = tick_seen.astype(np.complex64)
        self.lengths   = lengths = lengths.astype(np.float32)
        if n_ticks is not None:
            extra = ((0, 0), (0, n_ticks))
            self.tick_pos, self.tick_seen = (np.pad(t, extra, mode='edge') for t in (self.tick_pos, self.tick_seen))

        # START: at the origin, throttles pre-spooled to hover so random policies start in a viable
        # regime (the neutral point for rate-command thrust is gravity-matching, not zero).
        self.state = np.zeros((N, 7, S), dtype=np.complex64)
        hover = drone_conf['M'] * abs(drone_conf['G']) / (2 * drone_conf['th_force'])
        self.state[:, 6, :] = hover + 1j * hover

        # perturbations flag (settings) gates init randomization + wind gusts. when False,
        # drones spawn with zero velocity/angle/spin (clean state) and no gusts.
        self.perturbations = settings.get('perturbations', False)
        if self.perturbations:
            # randomized init, identical across drones on this seed
            angle0   = rng.uniform(-np.deg2rad(60), np.deg2rad(60))
            ang_vel0 = rng.uniform(-2.0, 2.0)

            v_init_max = 3
            v_mag = np.sqrt(rng.uniform(0, 1)) * v_init_max   # sqrt -> uniform 2D disk
            v_dir = rng.uniform(-np.pi, np.pi)

            self.state[:, 1, :] = v_mag * np.exp(1j * v_dir)
            self.state[:, 2, :] = angle0
            self.state[:, 3, :] = ang_vel0
        self.impulse_prob = 4 * dt / limit     # wind gust chance per tick, ~4 kicks per episode on average

        # progression
        self.toggle     = np.zeros((N, S), dtype=bool)   # tracks initial touch to start chain
        self.ticks      = np.zeros((N, S), dtype=int)    # ticks since touched
        self.crashed    = np.zeros((N, S), dtype=bool)   # latched flag: drone has flown out of bounds
        self.crash_dist = 1.5 * lengths  # (S,) crash threshold: 1.5x the trial's chain length away from target

        # TIME PRESSURE: ticks since the drone was last INSIDE the target (resets to 0 on
        # every touch, instantaneous — not the latched `toggle`). discount = touch_gamma **
        # ticks_since_touch, halving every 1/5 of the episode. applied to the PROXIMITY
        # component only: waiting near the target without touching it loses its closeness,
        # which kills the pre-touch hover-near-target farm.
        self.ticks_since_touch = np.zeros((N, S), dtype=np.float32)   # float32, not int: touch_gamma ** int gives 64-bit
        halflife_ticks         = max(1.0, np.ceil(limit / dt) / 5.0)
        self.touch_gamma       = float(0.5 ** (1.0 / halflife_ticks))

        # scoring
        self.max_a        = 2 * drone_conf['th_force'] / drone_conf['M']
        self.effort_floor = 0.05 * self.max_a * dt  # 5% of the dv budget; min divisor so near-zero err_v doesn't demand impossible precision
        self.max_jerk     = 2 * drone_conf['th_actuation_rate'] * dt   # biggest change of thrust change in one tick
        self.inv_L        = (1.0 / lengths).astype(np.float32)   # (S,) closeness is scaled by each trial's own length
        self.prev_thrust, self.prev_change = hover, 0.0
        # both seeded at 1.0 so a startup transient doesn't punish a smooth controller
        self.ema_effort   = np.ones((N, S), dtype=np.float32)
        self.ema_track    = np.ones((N, S), dtype=np.float32)

        # first tick
        self.arangeS = np.arange(S)
        self.tick    = 0
        self.time    = 0
        self._move(np.zeros((N, 4, S), dtype=np.float32))
        self.prev_vel = self.state[:, 1, :].copy()   # no history yet: nothing changed before this tick
        self.los = self.prev_los = self.prev_ideal_vel = None
        self._score()

    def step(self, action):
        """Fly one tick with this action, (N, 4, S). Returns (reward, newly_crashed, parts)."""
        self.ticks += self.toggle           # the target moves on once touched
        self.tick  += 1
        self.time  += self.dt
        self.prev_vel = self.state[:, 1, :].copy()   # copy: state is mutated in place
        self.prev_los = self.los
        self._move(action)
        self._score()
        return self.reward, self.newly_crashed, self.parts

    @property
    def done(self):
        return not self.time + self.dt < self.end or bool(self.crashed.all())

    def _move(self, action):
        # drones that crashed on all their courses are skipped to save compute
        self.flying = ~self.crashed.all(axis=1)              # (N,) bool
        if self.flying.all():
            self.state = physics_update(self.dt, self.state, action, self.drone_conf)
        else:
            self.state[self.flying] = physics_update(self.dt, self.state[self.flying], action[self.flying], self.drone_conf)

        # RANDOM IMPULSES (wind gusts) — shared across drones within a seed for fairness.
        if self.perturbations:
            rng, S = self.rng, self.S
            mask   = rng.random(S) < self.impulse_prob
            v_kick = (rng.normal(0, IMPULSE_V, S) + 1j * rng.normal(0, IMPULSE_V, S)) * mask
            w_kick = rng.normal(0, IMPULSE_W, S) * mask
            self.state[:, 1, :] += v_kick
            self.state[:, 3, :] += w_kick
        self.prev_ticks = np.maximum(self.ticks - 2, 0)     # for the target's speed, over 3 ticks

    def observe(self):
        """What every drone sees now, (N, 27, S). Call it once per tick, before step()."""
        # obs values (27)  -- each vector as [magnitude, unit_x, unit_y]; frame in []
        #   target geometry:
        #     1. dist            2. los ux     3. los uy      [local]
        #     4. los rate [world]  5. tti [scalar]
        #   self velocity [local]:        6. |vel|     7. ux   8. uy
        #   relative velocity [local]:    9. |relvel| 10. ux  11. uy
        #   prev-tick net accel [local]: 12. |acc|    13. ux  14. uy
        #   guidance accel cmds [local] (mag tanh-capped to max_a):
        #    15. |zem_a| 16. ux 17. uy        18. |zev_a| 19. ux 20. uy
        #   attitude [world]: 21. sin(angle) 22. cos(angle) 23. ang vel
        #   actuators [local/cmd]: 24. t1 angle 25. t2 angle 26. t1 thrust 27. t2 thrust (last tick)
        angle        = self.state[:, 2, :].real # type:ignore
        target       = self.tick_seen[self.arangeS, self.ticks]
        delta_world  = target - self.state[:, 0, :]
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        to_body      = cos_a - 1j * sin_a          # world -> body rotation, reused below
        delta_local  = delta_world * to_body

        # --- target geometry ---
        dist  = np.abs(delta_world)                # range (magnitude)
        los_u = delta_world / (dist + eps)         # world unit dir (for rate)
        los_local = delta_local / (dist + eps)     # local unit dir
        prev_los  = los_u if self.prev_los is None else self.prev_los
        # los rate in LOCAL frame = inertial los rate - drone angular velocity
        # (los_u stays world for the calc; only the obs value is converted to body)
        # conj, not a division: exactly on the target prev_los is 0, and 0 / 0 would turn the drone into nan
        los_rate = np.tanh((np.angle(los_u * np.conj(prev_los)) / self.dt - self.state[:, 3, :].real) / 3.0)
        self.los = los_u                           # step() turns this into prev_los

        # --- self velocity (local) ---
        vel = self.state[:, 1, :] * to_body
        vel_mag = np.abs(vel)
        vel_u   = vel / (vel_mag + eps)

        # --- relative velocity (drone - target, local) ---
        # target velocity over 3 ticks (now minus 2 ticks ago), which halves one-tick glitches
        v_target    = (target - self.tick_seen[self.arangeS, self.prev_ticks]) / (2 * self.dt)
        v_target_local = v_target * to_body
        rel_vel = vel - v_target_local
        relvel_mag = np.abs(rel_vel)
        relvel_u   = rel_vel / (relvel_mag + eps)

        # --- prev-tick net acceleration (world -> local) ---
        net_acc = ((self.state[:, 1, :] - self.prev_vel) / self.dt) * to_body
        acc_mag = np.abs(net_acc)
        acc_u   = net_acc / (acc_mag + eps)

        # --- time to closest approach ---
        closest_approach = (delta_local * np.conjugate(rel_vel)).real / (np.abs(rel_vel) + eps)
        tti_raw = closest_approach / (np.abs(rel_vel) + eps)
        tti_obs = np.tanh(tti_raw / 10.0)

        # --- guidance accel commands: ZEM/ZEV at t_go = tti_raw w/ gravity -> PN form, mag-capped ---
        grav_body = (1j * self.drone_conf['G']) * to_body  # world gravity -> body frame. G is negative, so this points down
        zem = delta_local - (rel_vel * tti_raw + 0.5 * grav_body * tti_raw ** 2)
        zev = v_target_local - (vel + grav_body * tti_raw)
        zem_a = zem / (tti_raw ** 2 + eps)
        zev_a = zev / (tti_raw + eps)
        zem_a = zem_a / (np.abs(zem_a) + eps) * np.tanh(np.abs(zem_a) / self.max_a)
        zev_a = zev_a / (np.abs(zev_a) + eps) * np.tanh(np.abs(zev_a) / self.max_a)
        zema_mag = np.abs(zem_a); zema_u = zem_a / (zema_mag + eps)
        zeva_mag = np.abs(zev_a); zeva_u = zev_a / (zeva_mag + eps)

        # --- attitude / actuators ---
        ang_vel   = self.state[:, 3, :].real # type:ignore
        t1_ang    = self.state[:, 4, :].real # type:ignore
        t2_ang    = self.state[:, 5, :].real # type:ignore
        # actual integrated thrust level (not the command) — what the drone is actually feeling.
        # left in [0, 1] to match the sigmoid output scale on the same channels.
        t1_thrust = self.state[:, 6, :].real
        t2_thrust = self.state[:, 6, :].imag

        return np.stack([
            dist / 10.0, los_local.real, los_local.imag, los_rate, tti_obs,
            vel_mag / 10.0, vel_u.real, vel_u.imag,
            relvel_mag / 10.0, relvel_u.real, relvel_u.imag,
            acc_mag, acc_u.real, acc_u.imag,
            zema_mag, zema_u.real, zema_u.imag,
            zeva_mag, zeva_u.real, zeva_u.imag,
            sin_a, cos_a, ang_vel,
            t1_ang, t2_ang, t1_thrust, t2_thrust,
        ], axis=1) # have to have 3 dim for forward pass (N, inputs, S)

    def _score(self):
        # judged on the smooth path, not on the one the drone saw
        target      = self.tick_pos[self.arangeS, self.ticks]
        delta_world = target - self.state[:, 0, :]
        dist        = np.abs(delta_world)
        los_u       = delta_world / (dist + eps)
        v_target    = (target - self.tick_pos[self.arangeS, self.prev_ticks]) / (2 * self.dt)

        # check if touched waypoint
        touching = dist < 0.5
        self.toggle |= touching

        # time-pressure counter: reset on touch, else increment. computed BEFORE the score
        # so a touch tick gets full credit (discount = touch_gamma ** 0 = 1).
        self.ticks_since_touch = np.where(touching, 0, self.ticks_since_touch + 1)
        self.discount          = self.touch_gamma ** self.ticks_since_touch

        # crash detection (latched): drone has flown more than crash_dist away from target.
        # zero crash tolerance: any (drone, seed) pair that ever crashes gets its FULL
        # episode total zeroed at the end of the sim — not just post-crash ticks.
        self.newly_crashed = (dist > self.crash_dist) & ~self.crashed
        self.crashed |= self.newly_crashed

        # SHARED: ideal drone vel VECTOR = match target motion + approach budget along los_u.
        # approach budget is purely along los_u (toward target); perpendicular ideal is just
        # the target's lateral drift, so the vector form scores it for free. used by both
        # the tracking and effort components below.
        v_tgt_par    = (v_target * np.conj(los_u)).real      # target vel along approach dir (N, S)
        ideal_vel    = v_target + approach_speed(dist, los_u, self.drone_conf) * los_u

        # TRACKING component (vratio, error form, hover-safe) ------------------------------
        # how close the achieved velocity actually is to ideal_vel. anchors the reward to the
        # high-level goal so the drone cant farm effort points from a self-made bad state.
        track_err   = np.abs(self.state[:, 1, :] - ideal_vel)
        track_scale = np.maximum(np.abs(ideal_vel), TRACK_TOL)  # floored for hover
        track_raw   = np.clip(1.0 - (track_err / track_scale) ** 2, 0.0, 1.0)

        # single-pole EMA on tracking (K=4) — velocity error is noisy; a tight window
        # smooths chatter without lagging a fast target.
        self.ema_track = alpha_track * track_raw + (1.0 - alpha_track) * self.ema_track
        track = self.ema_track

        # EFFORT component (regime-aware projection match) ----------------------------------
        # ideal_projection = how much actual_dv SHOULD project along err_unit this tick
        # (capped at dv budget). divisor floors at effort_floor so near-equilibrium ticks
        # dont demand impossible precision. penalizes both over- and under-shoot equally.
        v_free = self.prev_vel + -9.81j * self.dt
        # per-tick impulse capacity = max_a * dt (full-thrust velocity change in one tick).
        # NOT scaled by actuation_rate*dt: that's the throttle slew-rate (how fast thrust
        # can CHANGE), not the impulse a tick delivers. once at a given throttle every tick
        # delivers its full impulse, so the slew factor under-budgeted the ideal ~6x.
        dv = self.max_a * self.dt

        # follow this tick's change in ideal_vel right away, close leftover velocity error over
        # TAU_EFFORT seconds, and hold against gravity.
        if self.prev_ideal_vel is None:
            self.prev_ideal_vel = ideal_vel
        err_v    = (ideal_vel - self.prev_ideal_vel) + (self.prev_ideal_vel - self.prev_vel) * (self.dt / TAU_EFFORT) + 9.81j * self.dt
        self.prev_ideal_vel = ideal_vel
        err_mag  = np.abs(err_v)
        err_unit = err_v / (err_mag + eps)

        actual_dv        = self.state[:, 1, :] - v_free
        ideal_projection = np.minimum(err_mag, dv)          # capped ideal magnitude along err
        ideal_effort     = err_unit * ideal_projection      # full 2-D ideal effort vector (û · p*)
        effort_divisor   = np.maximum(ideal_projection, self.effort_floor)

        # 2-D miss between the actual thrust impulse and the capped ideal vector. only
        # differs from the scalar projection when |err| < dv (near/hover): there the drone
        # has spare lateral budget it could waste, and this charges for that perpendicular
        # thrust. when |err| >= dv the whole budget is along err, so it reduces to scalar.
        effort_err = np.abs(actual_dv - ideal_effort)
        effort_raw = np.clip(1.0 - (effort_err / effort_divisor) ** 2, 0.0, 1.0)

        # single-pole EMA over the RAW effort score (no gate: effort pays the
        # same however good the tracking is).
        self.ema_effort = alpha_effort * effort_raw + (1.0 - alpha_effort) * self.ema_effort
        effort = self.ema_effort

        # FINAL score = closeness * track * effort * smoothness, floors as above. per-tick score
        # stays in [0, 1]. inside CLOSE_ENOUGH closeness is full, so getting even closer
        # can't pay for jittery thrust. ---
        x_norm = np.maximum(dist - CLOSE_ENOUGH, 0.0) * self.inv_L
        prox = np.maximum(0.0, 1.0 / (SCALE_K * (x_norm + SCALE_A)) - SCALE_A)

        # time-pressure discount applied to PROXIMITY ONLY: waiting near the target without
        # touching it slowly loses the closeness, down to its floor.
        close = CLOSE_FLOOR + (1.0 - CLOSE_FLOOR) * prox * self.discount
        score = close * (TRACK_FLOOR + (1.0 - TRACK_FLOOR) * track) * (EFFORT_FLOOR + (1.0 - EFFORT_FLOOR) * effort)
        # smoothness: charges for sudden switches in thrust, not for moving it steadily. the jerkier thruster counts
        thrust = np.stack([self.state[:, 6, :].real, self.state[:, 6, :].imag])   # (2, N, S)
        change = thrust - self.prev_thrust
        smooth = 1.0 - JERK_COST * np.abs(change - self.prev_change).max(axis=0) / self.max_jerk
        self.prev_thrust, self.prev_change = thrust, change
        score  = score * smooth

        self.reward = self.dt * score
        self.parts  = {'score': score, 'prox': prox, 'track': track, 'effort': effort, 'smooth': smooth,
                       'discount': self.discount, 'track_raw': track_raw, 'effort_raw': effort_raw,
                       'rel': -delta_world}      # drone position in the target's frame
