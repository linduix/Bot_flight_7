from modules.individual import Individual
from modules.batch_brain import brain
from multiprocessing.pool import Pool
import numpy as np
import tomllib


# values a replay row adds to the drone's inputs, so the critic can see what changes the reward:
# time since the last touch, running track score, running effort score, course length
CRITIC_EXTRAS = 4

# most drones one worker simulates together
GROUP_SIZE = 100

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
    # all rng draws are sized to `base_S` (default 16, matching sim1.py's training S) so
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


# individuals + sim settings -> simulation stats
def sim(individuals: list[Individual], settings, seed=None, full_buffer: bool = False, log_per_tick: bool = False,
        share: float = 0.0, probe=None) -> tuple[list[Individual], dict]:
    # get configuration
    drone_conf = get_drone_conf(config_path)
    N = len(individuals) # drones
    with open(config_path, 'rb') as f:
        _cfg = tomllib.load(f)
        S          = _cfg['trainer']['trials']      # trials per drone
        n_still    = _cfg['trainer']['still_trials']   # trials whose target never moves
        n_noisy    = _cfg['trainer']['noisy_trials']   # trials whose target looks jittery
        noise      = _cfg['trainer']['target_noise']   # m, size of that jitter
        input_dim  = _cfg['network']['layers'][0]   # network observation width
        action_dim = _cfg['network']['layers'][-1]  # network action width
        row_ticks  = _cfg['critic']['row_ticks']    # ticks an explorer keeps one nudge
        discount_t = _cfg['critic']['discount']     # reward discount per tick
    dt = .016

    T_max = int(np.ceil(settings['limit'] / dt))

    # REPLAY ROWS: every stretch of row_ticks ticks is one row (a = its first action):
    #   (s, a, discounted reward sum, s' at the end of the row, done)
    # s and s' are the drone's inputs plus the CRITIC_EXTRAS.
    # done = 1 only when the drone crashed, which ends the row early. a row cut off by the time limit is dropped.
    # EXPLORERS: drones with a nonzero `explore`. they pick a fresh action every tick, plus a nudge that is
    # redrawn at the start of each row and stays the same in between. all their trials are recorded.
    # `share`: the chance that a trial of any other drone is recorded too.
    rec_rng   = np.random.default_rng()         # own generator, so recording never changes the courses or gusts
    explorers = np.flatnonzero([any(ind.explore) for ind in individuals])
    if explorers.size:
        nudge_size = np.array([individuals[i].explore for i in explorers], dtype=np.float32)[:, :, None]  # (E, 4, 1)
        action_min = np.array([0, 0, -1, -1], dtype=np.float32).reshape(1, 4, 1)
    recorded = rec_rng.random((N, S)) < share
    recorded[explorers] = True
    rec_d, rec_s = np.nonzero(recorded)         # drone and trial of each recorded flight, (R,) each
    row_width = 2 * (input_dim + CRITIC_EXTRAS) + action_dim + 2
    rows      = []

    # full_buffer (viewport): record (s, a, r, s', done) on every tick for every drone instead.
    # last tick excluded so s' is always valid.
    tuple_width = 2 * input_dim + action_dim + 2
    buffer = np.zeros((N, S, T_max - 1, tuple_width), dtype=np.float32) if full_buffer else None
    weight_penalty_coef = 1e-5   # tiny L2 penalty on genome weights, nudges toward simpler controllers

    # per-tick logging buffers (diagnostic only). when enabled, each tick's
    # raw increments (dt * track, dt * effort, dt * prox*pretouch, dt * score)
    # are stored so downstream tools can plot signal traces.
    if log_per_tick:
        T_alloc = int(np.ceil(settings['limit'] / dt))
        tick_fit        = np.zeros((N, S, T_alloc), dtype=np.float32)
        tick_track      = np.zeros((N, S, T_alloc), dtype=np.float32)
        tick_effort     = np.zeros((N, S, T_alloc), dtype=np.float32)
        tick_scale      = np.zeros((N, S, T_alloc), dtype=np.float32)
        tick_track_raw       = np.zeros((N, S, T_alloc), dtype=np.float32)  # pre-EMA
        tick_effort_raw      = np.zeros((N, S, T_alloc), dtype=np.float32)  # pre-criticality, pre-EMA
        tick_effort_weighted = np.zeros((N, S, T_alloc), dtype=np.float32)  # post-criticality, pre-EMA
        tick_smooth          = np.zeros((N, S, T_alloc), dtype=np.float32)  # smoothness factor of the score
        tick_discount        = np.zeros((N, S, T_alloc), dtype=np.float32)  # time-pressure decay, gamma**ticks_since_touch
        # drone position in the target's frame (drone - target, complex). |tick_rel|
        # gives distance-to-target; the complex value itself is the target-centered
        # trajectory. one buffer serves both the distance and trajectory diagnostics.
        tick_rel             = np.zeros((N, S, T_alloc), dtype=np.complex64)

    # PROBE (critic accuracy check): (tick, nudge (N, 4, S), ticks to fly after it). from that tick each flight's
    # action is nudged for one row. stats_out['probe'] is then what the critic sees at that tick, the discounted
    # reward from there on, and which flights were still going.
    end = settings['limit']
    if probe is not None:
        probe_tick, probe_nudge, after = probe
        end           = (probe_tick + after) * dt     # can be past the time limit
        probe_inputs  = np.zeros((N, S, input_dim + CRITIC_EXTRAS + action_dim), dtype=np.float32)
        probe_reward  = np.zeros((N, S))
        probe_flying  = np.zeros((N, S), dtype=bool)

    # initialize targets
    rng = np.random.default_rng(seed)
    # get the target position every tick
    # tick_pos is scored, tick_seen is what the drone sees. lengths: (S,) chain length per trial
    tick_pos, tick_seen, lengths = training_courses(settings['length'], n_still, n_noisy, noise, settings['limit'], dt, rng, S)
    tick_pos  = tick_pos.astype(np.complex64)
    tick_seen = tick_seen.astype(np.complex64)
    lengths   = lengths.astype(np.float32)
    if probe is not None:     # past the time limit the target stays at its last point
        extra = ((0, 0), (0, probe_tick + after))
        tick_pos, tick_seen = np.pad(tick_pos, extra, mode='edge'), np.pad(tick_seen, extra, mode='edge')

    # init brain
    Brain = brain(individuals)

    # have physics states of all drones in one matrix
    # rows are drones, columns is state values.
    # perturbations flag (settings) gates init randomization + wind gusts. when False,
    # drones spawn at origin with zero velocity/angle/spin (clean state) and no gusts.
    perturbations = settings.get('perturbations', False)

    state_matrix = np.zeros((N, 7, S), dtype=np.complex64)
    state_matrix[:, 0, :] = 0j         # spawn at origin
    # pre-spool throttles to hover so random policies start in a viable regime.
    # neutral op point for rate-command thrust is gravity-matching, not zero.
    hover = drone_conf['M'] * abs(drone_conf['G']) / (2 * drone_conf['th_force'])
    state_matrix[:, 6, :] = hover + 1j * hover
    # columns 4, 5 (thruster angles) stay 0

    if perturbations:
        # randomized init, identical across drones on this seed
        angle0   = rng.uniform(-np.deg2rad(60), np.deg2rad(60))
        ang_vel0 = rng.uniform(-2.0, 2.0)

        v_init_max = 3
        v_mag = np.sqrt(rng.uniform(0, 1)) * v_init_max   # sqrt -> uniform 2D disk
        v_dir = rng.uniform(-np.pi, np.pi)
        vel0  = v_mag * np.exp(1j * v_dir)

        state_matrix[:, 1, :] = vel0
        state_matrix[:, 2, :] = angle0
        state_matrix[:, 3, :] = ang_vel0

    # impulse (wind gust) params — per-tick prob set so ~4 kicks happen per episode on average
    impulse_prob    = 4 * dt / settings['limit']
    impulse_v_sigma = 0.5
    impulse_w_sigma = 0.5

    # initial action matrix
    action_matrix = np.zeros((N, 4, S), dtype=np.float32)

    # simulation progression arrays
    toggle  = np.zeros((N, S), dtype=bool) # tracks initial touch to start chain
    ticks   = np.zeros((N, S), dtype=int) # ticks since touched
    crashed = np.zeros((N, S), dtype=bool) # latched flag: drone has flown out of bounds; zeros all future fitness
    crash_dist = 1.5 * lengths  # (S,) crash threshold: 1.5x the trial's chain length away from target
    # first-crash tick per (drone, seed). T_max sentinel = never crashed. used to drop
    # post-crash tuples from the replay buffer while keeping pre-crash ones.
    crash_tick = np.full((N, S), T_max, dtype=np.int32) if full_buffer else None

    # TIME PRESSURE: ticks since the drone was last INSIDE the target (resets to 0 on
    # every touch, instantaneous — not the latched `toggle`). discount = touch_gamma **
    # ticks_since_touch, halving every 1/5 of the episode. applied to the PROXIMITY
    # component only: waiting near the target without touching it loses its closeness,
    # which kills the pre-touch hover-near-target farm.
    ticks_since_touch = np.zeros((N, S), dtype=np.float32)   # float32, not int: touch_gamma ** int gives 64-bit
    halflife_ticks    = max(1.0, np.ceil(settings['limit'] / dt) / 5.0)
    touch_gamma       = float(0.5 ** (1.0 / halflife_ticks))

    # fitness + descriptor arrays
    # descriptors: mean gimbal angle, activation variance
    fitness_velo  = np.zeros((N, S), dtype=np.float32)
    track_velo    = np.zeros((N, S), dtype=np.float32)  # diagnostic: ema track sum, sum(dt * track)
    effort_velo   = np.zeros((N, S), dtype=np.float32)  # diagnostic: raw effort sum, sum(dt * effort)
    scale_velo    = np.zeros((N, S), dtype=np.float32)  # diagnostic: scaling sum, sum(dt * prox)
    sum_acti2    = np.zeros((N, 4, S), dtype=np.float32)
    sum_acti     = np.zeros((N, 4, S), dtype=np.float32)
    mean_gimb    = np.zeros(N,         dtype=np.float32)
    total_ticks  = 0

    max_a = 2 * drone_conf['th_force'] / drone_conf['M']
    eps   = 1e-8
    floor = 0.5    # hover tolerance for the tracking scale, m/s
    effort_floor = 0.05 * max_a * dt  # 5% of the dv budget; min divisor so near-zero err_v doesn't demand impossible precision

    # score = closeness * track * effort. each part is lifted to a floor so a bad one can't
    # wipe out the others. a higher floor means the part matters less.
    CLOSE_FLOOR   = 0.10  # closeness can cost up to 90% of the score
    TRACK_FLOOR   = 0.30  # track can cost up to 70%
    EFFORT_FLOOR  = 0.60  # effort can cost up to 40%
    CLOSE_ENOUGH  = 0.15  # m, full closeness anywhere inside this distance
    JERK_COST     = 0.80  # share of the score lost when thrust flips direction at full rate every tick
    max_jerk      = 2 * drone_conf['th_actuation_rate'] * dt   # biggest change of thrust change in one tick
    TAU_EFFORT    = 0.35  # s, time over which effort asks for leftover velocity error to be closed

    # scale shape: f(x) = 1/(K·(x+A)) − A   where x = dist/L (normalized).
    # constants chosen so f(0)=1, f(1)=0, f(0.2)=0.2 — packs the dynamic range
    # into the hover regime (first 20% of L) so trained drones don't saturate at 1.
    SCALE_A = 1.0 / 15.0     # ≈ 0.0667
    SCALE_K = 225.0 / 16.0   # = 14.0625
    inv_L   = (1.0 / lengths).astype(np.float32)   # (S,) closeness is scaled by each trial's own length

    # prenitialize values
    prev_los   = None
    prev_vel   = None
    prev_ideal_vel = None
    prev_thrust, prev_change = hover, 0.0   # for the smoothness part of the score
    # single-pole EMAs over the score components, both seeded at 1.0 so a startup transient
    # doesn't punish a smooth controller. effort uses a long K=16 window; tracking a tight
    # K=4 window — velocity error is noisy and needs smoothing, but a short horizon keeps it
    # responsive to a fast-moving target.
    K_effort     = 16
    alpha_effort = 1.0 / K_effort   # = 0.0625
    K_track      = 4
    alpha_track  = 1.0 / K_track    # = 0.25
    ema_effort   = np.ones((N, S), dtype=np.float32)
    ema_track    = np.ones((N, S), dtype=np.float32)
    time = 0

    # hoisted loop constants
    arangeS    = np.arange(S)
    norm_const = np.array([1, 1, 2, 2], dtype=np.float32).reshape(1, 4, 1)
    while time < end:
        # alive mask: a drone is "alive" if at least one of its S seeds hasn't crashed.
        # fully-dead drones are skipped from physics + brain to save compute.
        alive_drones = ~crashed.all(axis=1)              # (N,) bool
        if not alive_drones.any():
            break                                         # whole population crashed, stop sim
        all_alive = bool(alive_drones.all())

        # UPDATE PHYSICS — full batch when nothing's dead, otherwise on the alive subset.
        if all_alive:
            state_matrix = physics_update(dt, state_matrix, action_matrix, drone_conf)
        else:
            sub_state = physics_update(dt, state_matrix[alive_drones], action_matrix[alive_drones], drone_conf)
            state_matrix[alive_drones] = sub_state

        # RANDOM IMPULSES (wind gusts) — shared across drones within a seed for fairness.
        # gated by perturbations flag; disabled gives clean trajectories with no external kicks.
        if perturbations:
            mask   = rng.random(S) < impulse_prob
            v_kick = (rng.normal(0, impulse_v_sigma, S) + 1j * rng.normal(0, impulse_v_sigma, S)) * mask
            w_kick = rng.normal(0, impulse_w_sigma, S) * mask
            state_matrix[:, 1, :] += v_kick
            state_matrix[:, 3, :] += w_kick

        # MAKE OBSERVATION ARRAY -----------------------------------------------------------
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
        angle        = state_matrix[:, 2, :].real # type:ignore
        target       = tick_seen[arangeS, ticks]
        delta_world  = target - state_matrix[:, 0, :]
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        to_body      = cos_a - 1j * sin_a          # world -> body rotation, reused below
        delta_local  = delta_world * to_body

        # --- target geometry ---
        dist  = np.abs(delta_world)                # range (magnitude)
        los_u = delta_world / (dist + eps)         # world unit dir (for rate)
        los_local = delta_local / (dist + eps)     # local unit dir
        if prev_los is None:
            prev_los = los_u
        # los rate in LOCAL frame = inertial los rate - drone angular velocity
        # (los_u stays world for the calc; only the obs value is converted to body)
        los_rate = np.tanh((np.angle(los_u / prev_los) / dt - state_matrix[:, 3, :].real) / 3.0)
        prev_los = los_u

        # --- self velocity (local) ---
        vel = state_matrix[:, 1, :] * to_body
        vel_mag = np.abs(vel)
        vel_u   = vel / (vel_mag + eps)

        # --- relative velocity (drone - target, local) ---
        # target velocity over 3 ticks (now minus 2 ticks ago), which halves one-tick glitches
        prev_ticks  = np.maximum(ticks - 2, 0)
        v_target    = (target - tick_seen[arangeS, prev_ticks]) / (2 * dt)
        v_target_local = v_target * to_body
        rel_vel = vel - v_target_local
        relvel_mag = np.abs(rel_vel)
        relvel_u   = rel_vel / (relvel_mag + eps)

        # --- prev-tick net acceleration (world -> local) ---
        vel_world = state_matrix[:, 1, :].copy()   # copy: state_matrix is mutated in place next tick
        if prev_vel is None:
            prev_vel = vel_world
        net_acc = ((vel_world - prev_vel) / dt) * to_body
        acc_mag = np.abs(net_acc)
        acc_u   = net_acc / (acc_mag + eps)

        # --- time to closest approach ---
        closest_approach = (delta_local * np.conjugate(rel_vel)).real / (np.abs(rel_vel) + eps)
        tti_raw = closest_approach / (np.abs(rel_vel) + eps)
        tti_obs = np.tanh(tti_raw / 10.0)

        # --- guidance accel commands: ZEM/ZEV at t_go = tti_raw w/ gravity -> PN form, mag-capped ---
        grav_body = (1j * drone_conf['G']) * to_body  # world gravity -> body frame. G is negative, so this points down
        zem = delta_local - (rel_vel * tti_raw + 0.5 * grav_body * tti_raw ** 2)
        zev = v_target_local - (vel + grav_body * tti_raw)
        zem_a = zem / (tti_raw ** 2 + eps)
        zev_a = zev / (tti_raw + eps)
        zem_a = zem_a / (np.abs(zem_a) + eps) * np.tanh(np.abs(zem_a) / max_a)
        zev_a = zev_a / (np.abs(zev_a) + eps) * np.tanh(np.abs(zev_a) / max_a)
        zema_mag = np.abs(zem_a); zema_u = zem_a / (zema_mag + eps)
        zeva_mag = np.abs(zev_a); zeva_u = zev_a / (zeva_mag + eps)

        # --- attitude / actuators ---
        ang_vel   = state_matrix[:, 3, :].real # type:ignore
        t1_ang    = state_matrix[:, 4, :].real # type:ignore
        t2_ang    = state_matrix[:, 5, :].real # type:ignore
        # actual integrated thrust level (not the command) — what the drone is actually feeling.
        # left in [0, 1] to match the sigmoid output scale on the same channels.
        t1_thrust = state_matrix[:, 6, :].real
        t2_thrust = state_matrix[:, 6, :].imag

        obs = np.stack([
            dist / 10.0, los_local.real, los_local.imag, los_rate, tti_obs,
            vel_mag / 10.0, vel_u.real, vel_u.imag,
            relvel_mag / 10.0, relvel_u.real, relvel_u.imag,
            acc_mag, acc_u.real, acc_u.imag,
            zema_mag, zema_u.real, zema_u.imag,
            zeva_mag, zeva_u.real, zeva_u.imag,
            sin_a, cos_a, ang_vel,
            t1_ang, t2_ang, t1_thrust, t2_thrust,
        ], axis=1) # have to have 3 dim for forward pass (N, inputs, S)

        # FORWARD PASS OBSERVATIONS --------------------------------------------------------
        # pass alive mask so brain skips fully-dead drones; their outputs hold last tick's.
        if all_alive:
            action_matrix = Brain.forward(obs)
        else:
            action_matrix = Brain.forward(obs, alive=alive_drones, prev_actions=action_matrix)

        # explorers fly their own fresh action plus a nudge that stays the same for the whole row
        if explorers.size:
            own_action = action_matrix[explorers]       # copy, (E, 4, S)
            if total_ticks % row_ticks == 0:
                nudge = rec_rng.standard_normal(own_action.shape, dtype=np.float32) * nudge_size
            action_matrix[explorers] = np.clip(own_action + nudge, action_min, 1.0)

        if probe is not None and probe_tick <= total_ticks < probe_tick + row_ticks:
            action_matrix = np.clip(action_matrix + probe_nudge, np.array([[0], [0], [-1], [-1]], dtype=np.float32), 1.0)

        # everything below is judged on the smooth path, not on the one the drone saw
        target      = tick_pos[arangeS, ticks]
        delta_world = target - state_matrix[:, 0, :]
        dist        = np.abs(delta_world)
        los_u       = delta_world / (dist + eps)
        v_target    = (target - tick_pos[arangeS, prev_ticks]) / (2 * dt)

        # PROGRESS SIMULATION --------------------------------------------------------------
        # check if touched waypoint
        touching = dist < 0.5
        toggle |= touching

        # time-pressure counter: reset on touch, else increment. computed BEFORE the score
        # so a touch tick gets full credit (discount = touch_gamma ** 0 = 1).
        ticks_since_touch = np.where(touching, 0, ticks_since_touch + 1)
        discount          = touch_gamma ** ticks_since_touch

        # crash detection (latched): drone has flown more than crash_dist away from target.
        # zero crash tolerance: any (drone, seed) pair that ever crashes gets its FULL
        # episode total zeroed at the end of the sim — not just post-crash ticks.
        newly_crashed = (dist > crash_dist) & ~crashed
        crashed |= newly_crashed
        # latch the iteration of each pair's first crash for buffer post-filtering.
        if crash_tick is not None:
            crash_tick = np.where(newly_crashed, total_ticks, crash_tick)

        # FITNESS CALULATIONS --------------------------------------------------------------
        # SHARED: ideal drone vel VECTOR = match target motion + approach budget along los_u.
        # approach budget is purely along los_u (toward target); perpendicular ideal is just
        # the target's lateral drift, so the vector form scores it for free. used by both
        # the tracking and effort components below.
        v_tgt_par    = (v_target * np.conj(los_u)).real      # target vel along approach dir (N, S)
        ideal_vel    = v_target + approach_speed(dist, los_u, drone_conf) * los_u

        # TRACKING component (vratio, error form, hover-safe) ------------------------------
        # how close the achieved velocity actually is to ideal_vel. anchors the reward to the
        # high-level goal so the drone cant farm effort points from a self-made bad state.
        track_err   = np.abs(state_matrix[:, 1, :] - ideal_vel)
        track_scale = np.maximum(np.abs(ideal_vel), floor)  # floored for hover
        track_raw   = np.clip(1.0 - (track_err / track_scale) ** 2, 0.0, 1.0)

        # single-pole EMA on tracking (K=4) — velocity error is noisy; a tight window
        # smooths chatter without lagging a fast target.
        ema_track = alpha_track * track_raw + (1.0 - alpha_track) * ema_track
        track = ema_track

        # EFFORT component (regime-aware projection match) ----------------------------------
        # ideal_projection = how much actual_dv SHOULD project along err_unit this tick
        # (capped at dv budget). divisor floors at effort_floor so near-equilibrium ticks
        # dont demand impossible precision. penalizes both over- and under-shoot equally.
        v_free = prev_vel + -9.81j * dt
        # per-tick impulse capacity = max_a * dt (full-thrust velocity change in one tick).
        # NOT scaled by actuation_rate*dt: that's the throttle slew-rate (how fast thrust
        # can CHANGE), not the impulse a tick delivers. once at a given throttle every tick
        # delivers its full impulse, so the slew factor under-budgeted the ideal ~6x.
        dv = max_a * dt

        # follow this tick's change in ideal_vel right away, close leftover velocity error over
        # TAU_EFFORT seconds, and hold against gravity.
        if prev_ideal_vel is None:
            prev_ideal_vel = ideal_vel
        err_v    = (ideal_vel - prev_ideal_vel) + (prev_ideal_vel - prev_vel) * (dt / TAU_EFFORT) + 9.81j * dt
        prev_ideal_vel = ideal_vel
        err_mag  = np.abs(err_v)
        err_unit = err_v / (err_mag + eps)

        actual_dv        = state_matrix[:, 1, :] - v_free
        ideal_projection = np.minimum(err_mag, dv)          # capped ideal magnitude along err
        ideal_effort     = err_unit * ideal_projection      # full 2-D ideal effort vector (û · p*)
        effort_divisor   = np.maximum(ideal_projection, effort_floor)

        prev_vel   = vel_world
        # 2-D miss between the actual thrust impulse and the capped ideal vector. only
        # differs from the scalar projection when |err| < dv (near/hover): there the drone
        # has spare lateral budget it could waste, and this charges for that perpendicular
        # thrust. when |err| >= dv the whole budget is along err, so it reduces to scalar.
        effort_err = np.abs(actual_dv - ideal_effort)
        effort_raw = np.clip(1.0 - (effort_err / effort_divisor) ** 2, 0.0, 1.0)

        # single-pole EMA over the RAW effort score (no gate: effort pays the
        # same however good the tracking is).
        ema_effort = alpha_effort * effort_raw + (1.0 - alpha_effort) * ema_effort
        effort = ema_effort

        # FINAL score = closeness * track * effort * smoothness, floors as above. per-tick score
        # stays in [0, 1]. inside CLOSE_ENOUGH closeness is full, so getting even closer
        # can't pay for jittery thrust. ---
        x_norm = np.maximum(dist - CLOSE_ENOUGH, 0.0) * inv_L
        prox = np.maximum(0.0, 1.0 / (SCALE_K * (x_norm + SCALE_A)) - SCALE_A)

        # time-pressure discount applied to PROXIMITY ONLY: waiting near the target without
        # touching it slowly loses the closeness, down to its floor.
        close = CLOSE_FLOOR + (1.0 - CLOSE_FLOOR) * prox * discount
        score = close * (TRACK_FLOOR + (1.0 - TRACK_FLOOR) * track) * (EFFORT_FLOOR + (1.0 - EFFORT_FLOOR) * effort)
        # smoothness: charges for sudden switches in thrust, not for moving it steadily. the jerkier thruster counts
        thrust = np.stack([t1_thrust, t2_thrust])           # (2, N, S)
        change = thrust - prev_thrust
        smooth = 1.0 - JERK_COST * np.abs(change - prev_change).max(axis=0) / max_jerk
        prev_thrust, prev_change = thrust, change
        score  = score * smooth
        fitness_velo += dt * score                          # (N, S) final fitness
        track_velo   += dt * track                          # ema-smoothed track quality (undiscounted)
        effort_velo  += dt * effort                         # ema-smoothed effort quality (undiscounted)
        scale_velo   += dt * prox                           # proximity scaling (undiscounted)

        if probe is not None:
            if total_ticks == probe_tick:
                extras = np.stack([discount, ema_track, ema_effort, np.broadcast_to(lengths / 75, (N, S))], axis=1)
                probe_inputs = np.concatenate([obs, extras, action_matrix], axis=1).transpose(0, 2, 1).astype(np.float32)
                probe_flying = ~crashed
            elif total_ticks > probe_tick:      # this tick's score is the reward for the action before it
                probe_reward += discount_t ** (total_ticks - 1 - probe_tick) * dt * score * (~crashed | newly_crashed)

        # REPLAY BUFFER WRITES -------------------------------------------------------------
        # at this iteration (total_ticks): obs = s_t, action_matrix = a_t, dt*score = r_{t-1}.
        if rec_d.size:
            extras = np.stack([discount[rec_d, rec_s], ema_track[rec_d, rec_s], ema_effort[rec_d, rec_s],
                               lengths[rec_s] / 75], axis=1)
            seen   = np.concatenate([obs[rec_d, :, rec_s], extras], axis=1)     # what the critic sees now, (R, 31)
            if total_ticks > 0:
                step        = (total_ticks - 1) % row_ticks      # which tick of the row this reward is for
                row_reward += discount_t ** step * dt * score[rec_d, rec_s]
                done        = newly_crashed[rec_d, rec_s]
                # save a row when it is complete, or right away when the drone crashes
                ended       = done | ((step == row_ticks - 1) & ~crashed[rec_d, rec_s])
                if ended.any():
                    row = np.concatenate([row_obs, row_action, row_reward[:, None], seen,
                                          done[:, None]], axis=1)      # (R, row_width)
                    rows.append(row[ended].astype(np.float32))
            if total_ticks % row_ticks == 0:
                row_obs, row_action = seen, action_matrix[rec_d, :, rec_s]
                row_reward = np.zeros(rec_d.size, dtype=np.float32)
        if full_buffer:
            # full-buffer mode: at iteration total_ticks, obs=s_t, action=a_t.
            # write (s_t, a_t) to slot total_ticks; write (r_{t-1}, s_t) to slot total_ticks-1.
            if total_ticks < T_max - 1:
                buffer[:, :, total_ticks, :input_dim] = obs.transpose(0, 2, 1)
                buffer[:, :, total_ticks, input_dim:input_dim + action_dim] = action_matrix.transpose(0, 2, 1)
            if 0 < total_ticks <= T_max - 1:
                prev = total_ticks - 1
                buffer[:, :, prev, input_dim + action_dim] = dt * score
                buffer[:, :, prev, input_dim + action_dim + 1:-1] = obs.transpose(0, 2, 1)
                buffer[:, :, prev, -1] = newly_crashed

        if log_per_tick:
            tick_fit            [:, :, total_ticks] = dt * score
            tick_track          [:, :, total_ticks] = dt * track             # ema-smoothed
            tick_effort         [:, :, total_ticks] = dt * effort            # ema-smoothed
            tick_scale          [:, :, total_ticks] = dt * prox
            tick_track_raw      [:, :, total_ticks] = dt * track_raw
            tick_effort_raw     [:, :, total_ticks] = dt * effort_raw        # raw effort, pre-EMA
            tick_effort_weighted[:, :, total_ticks] = dt * effort_raw        # criticality removed; == raw
            tick_smooth         [:, :, total_ticks] = smooth
            tick_discount       [:, :, total_ticks] = discount               # time-pressure decay (unscaled)
            tick_rel            [:, :, total_ticks] = -delta_world           # drone pos in target frame

        # DESCRIPTOR CALCULATIONS ----------------------------------------------------------
        # update descriptors
        normalized = action_matrix / norm_const
        sum_acti += normalized       # (N, 4, S)
        sum_acti2 += normalized ** 2 # (N, 4, S)
        mean_gimb += ((np.abs(state_matrix[:, 4, :]) + np.abs(state_matrix[:, 5, :])) / 2).mean(axis=1) # (N, )

        # forward ticks it toggled
        ticks += toggle
        total_ticks += 1

        time += dt

    # zero crash tolerance: any (drone, seed) pair that ever crashed gets its full
    # episode contribution wiped — fitness, track, effort, scale all set to 0.
    survived = (~crashed).astype(np.float32)
    fitness_velo *= survived
    track_velo   *= survived
    effort_velo  *= survived
    scale_velo   *= survived

    if full_buffer:
        # in full-buffer mode every tick has a slot; mask by both crash_tick and
        # the actual loop length (covers early-exit when all pairs crashed).
        K = buffer.shape[2]
        tick_range = np.arange(K)[None, None, :]                          # (1,1,K)
        # slot i has both (s,a) and (r,s') only if iter i+1 ran, i.e. i < total_ticks-1.
        valid = tick_range < (total_ticks - 1)
        valid = valid & (tick_range < crash_tick[:, :, None])             # (N,S,K)
        valid = np.broadcast_to(valid, buffer.shape[:3])
        buffer = buffer[valid]                                            # (n_valid, tuple_width)

    elif rec_d.size:
        buffer = np.concatenate(rows) if rows else np.empty((0, row_width), dtype=np.float32)

    # finalize descriptors and fitness
    var_acti = (sum_acti2 / total_ticks) - (sum_acti / total_ticks)**2 # (N, act, S)
    var_acti = var_acti.mean(axis=(1, 2)) # (N, )
    mean_gimb = mean_gimb / total_ticks   # (N, )

    # floor whole-episode fitness at 0, negatives within episode still shape gradient
    # fitness = np.maximum(fitness_velo, 0.0)
    fitness = fitness_velo

    # per-drone fitness: SE-penalized mean (mean - std/sqrt(S)).
    # this is the value that drives selection everywhere — archive ranking, bandit
    # scoring, CMA parent picks, parallel_sim's top-K. drones with consistent good
    # performance across seeds beat lucky-spike drones. raw per-drone signals
    # (per_track / per_effort / per_scale / tick_* / fit_mean) stay raw so the
    # diagnostic plots and trend metrics read uncontaminated.
    per_seed_mean = fitness.mean(axis=1)                 # raw per-drone mean (N,)
    per_seed_std  = fitness.std (axis=1)                 # raw per-drone std  (N,)
    per_drone_fit = per_seed_mean - per_seed_std / S ** 0.5

    # tiny parsimony pressure: penalize mean-squared genome weight magnitude so that,
    # all else equal, smaller/simpler weight vectors win out (smoother, less overfit
    # controllers). mean (not sum) keeps this independent of genome size; coefficient
    # is small enough to act only as a tie-breaker, not to outweigh the fitness signal.
    weight_l2 = np.array([np.mean(ind.weights**2) for ind in individuals])
    per_drone_fit = per_drone_fit - weight_penalty_coef * weight_l2

    top_idx = per_drone_fit.argsort()[-5:]
    top = fitness[top_idx, :]

    # print(f'in drone std {top.std(axis=1).mean(): .2f}, total std {top.std(): .2f}, cross drone std {top.mean(axis=1).std(): .2f}, arm {individuals[top_idx[-1]].tag}')

    for i, ind in enumerate(individuals):
        ind.fitness = float(per_drone_fit[i])
        ind.descriptors = {'mean_gimb': mean_gimb[i], 'var_action': var_acti[i]}

    stats_out = {'fit_mean'   : fitness.mean(),                      # raw population mean
                 'fit_max'    : float(per_drone_fit.max()),          # selection-relevant (SE'd)
                 'fit_velo'   : fitness_velo.mean(),
                 # per-drone arrays. per_fit is SE form (drives parallel_sim top-K).
                 # per_fit_raw, per_fit_std, per_track/effort/scale stay raw for diagnostics.
                 'per_fit'    : per_drone_fit,
                 'per_fit_raw': per_seed_mean,
                 'per_fit_std': per_seed_std,
                 'per_track'  : track_velo.mean(axis=1),
                 'per_effort' : effort_velo.mean(axis=1),
                 'per_scale'  : scale_velo.mean(axis=1),
                 'S'          : S,
                 'buffer'     : buffer}

    if probe is not None:
        stats_out['probe'] = probe_inputs, probe_reward, probe_flying

    if log_per_tick:
        # trim to actual ticks executed (in case loop exited early via all-crashed break)
        stats_out['tick_fit']             = tick_fit        [:, :, :total_ticks]
        stats_out['tick_track']           = tick_track          [:, :, :total_ticks]
        stats_out['tick_effort']          = tick_effort         [:, :, :total_ticks]
        stats_out['tick_scale']           = tick_scale          [:, :, :total_ticks]
        stats_out['tick_track_raw']       = tick_track_raw      [:, :, :total_ticks]
        stats_out['tick_effort_raw']      = tick_effort_raw     [:, :, :total_ticks]
        stats_out['tick_effort_weighted'] = tick_effort_weighted[:, :, :total_ticks]
        stats_out['tick_smooth']          = tick_smooth         [:, :, :total_ticks]
        stats_out['tick_discount']        = tick_discount       [:, :, :total_ticks]
        stats_out['tick_rel']             = tick_rel            [:, :, :total_ticks]
        stats_out['dt']                   = dt

    return individuals, stats_out

def parallel_sim(indivs: list[Individual], settings, Mpool: Pool, seed=None, full_buffer: bool = False) -> tuple[list[Individual], dict]:
    # most replay rows to keep from this call
    with open(config_path, 'rb') as f:
        cfg = tomllib.load(f)
    tuples_per_gen = cfg['critic']['tuples_per_gen']
    pop            = len(indivs)

    # even groups of at most GROUP_SIZE drones
    chunk_size = -(-pop // -(-pop // GROUP_SIZE))  # ceil divs
    chunks = [indivs[i:i + chunk_size] for i in range(0, pop, chunk_size)]

    # explorers' flights are always recorded, and as many flights of all the other drones, spread over them:
    # half and half, however many critic arms there are. no explorers = not a training flight, so nothing is recorded.
    n_expl = sum(any(ind.explore) for ind in indivs)
    share  = 0.0 if full_buffer else min(1.0, n_expl / max(1, pop - n_expl))
    args = [(chunk, settings, seed, full_buffer, False, share) for chunk in chunks]
    chunk_results = Mpool.starmap(sim, args)

    scored = []
    stats  = {'fit_max': -np.inf, 'fit_mean': 0.0, 'fit_velo': 0.0,
              'fit_track': 0.0, 'fit_effort': 0.0, 'fit_scale': 0.0}
    per_fit_all, per_fit_raw_all = [], []
    per_track_all, per_effort_all, per_scale_all = [], [], []
    per_fit_std_all = []
    buffer_chunks = []
    S_val = None
    for indvs, stat in chunk_results:
        scored.extend(indvs)
        # weighted by group size, since the last group can be smaller
        stats['fit_mean']   += stat['fit_mean'] * len(indvs) / pop
        stats['fit_velo']   += stat['fit_velo'] * len(indvs) / pop
        stats['fit_max' ] =  max(stats['fit_max' ], stat['fit_max' ])
        per_fit_all    .append(stat['per_fit'])
        per_fit_raw_all.append(stat['per_fit_raw'])
        per_track_all  .append(stat['per_track'])
        per_effort_all .append(stat['per_effort'])
        per_scale_all  .append(stat['per_scale'])
        per_fit_std_all.append(stat['per_fit_std'])
        if stat['buffer'] is not None:
            buffer_chunks.append(stat['buffer'])
        S_val = stat['S']

    # compile replay buffers across chunks. None when nothing was recorded.
    stats['buffer'] = np.concatenate(buffer_chunks, axis=0) if buffer_chunks else None
    # over the limit: keep a random share, so every flight and moment stays equally likely
    if stats['buffer'] is not None and not full_buffer and len(stats['buffer']) > tuples_per_gen:
        keep = np.random.default_rng().choice(len(stats['buffer']), size=tuples_per_gen, replace=False)
        stats['buffer'] = stats['buffer'][keep]
    # if stats['buffer'] is not None:
    #     buf = stats['buffer']
    #     with open(config_path, 'rb') as f:
    #         _c = tomllib.load(f)
    #         in_d  = _c['network']['layers'][0]
    #         act_d = _c['network']['layers'][-1]
    #     np.set_printoptions(precision=3, suppress=True, linewidth=200)
    #     print(f"\n--- buffer test log: shape {buf.shape} ---")
    #     rows = np.random.choice(buf.shape[0], size=min(3, buf.shape[0]), replace=False)
    #     for r in rows:
    #         s   = buf[r, :in_d]
    #         a   = buf[r, in_d:in_d + act_d]
    #         rew = buf[r, in_d + act_d]
    #         sn  = buf[r, in_d + act_d + 1:-1]
    #         print(f"  row {r}:")
    #         print(f"    s_t        = {s}")
    #         print(f"    a_t        = {a}")
    #         print(f"    r_t        = {rew:.6f}")
    #         print(f"    s_{{t+1}}    = {sn}")
    #         print(f"    ds = s'-s  = {sn - s}")
    #     all_zero = (buf == 0).all(axis=1).sum()
    #     print(f"  fully-zero rows: {all_zero}/{buf.shape[0]}  (should be 0 if every slot was written)")

    # global top 10 by per-drone SE-fitness (matches selection); report their raw component means
    per_fit     = np.concatenate(per_fit_all)        # SE form
    per_fit_raw = np.concatenate(per_fit_raw_all)    # raw mean
    per_track   = np.concatenate(per_track_all)
    per_effort  = np.concatenate(per_effort_all)
    per_scale   = np.concatenate(per_scale_all)
    k = min(10, per_fit.size)
    top10 = np.argpartition(per_fit, -k)[-k:]
    stats['fit_track']  = float(per_track [top10].mean())
    stats['fit_effort'] = float(per_effort[top10].mean())
    stats['fit_scale']  = float(per_scale  [top10].mean())

    print(f"track, {stats['fit_track']:.2f}, effort, {stats['fit_effort']:.2f}, scale, {stats['fit_scale']:.2f}")

    # SEM diagnostic is on RAW values so the noise ratio is comparable across versions
    # (sem comes from the raw per-drone std; pop_mean/cross_std use raw per-drone means).
    per_fit_std = np.concatenate(per_fit_std_all)
    sem        = (per_fit_std / np.sqrt(S_val)).mean()       # mean across drones of per-drone SEM
    pop_mean   = per_fit_raw.mean()                          # raw mean fitness across drones
    cross_std  = per_fit_raw.std()                           # raw std across drones (of seed-mean)
    ratio_mean = sem / pop_mean if pop_mean != 0 else float('inf')
    ratio_std  = sem / cross_std if cross_std != 0 else float('inf')
    print(f"SEM/pop_mean, {ratio_mean:.3f}, SEM/cross_std, {ratio_std:.3f}, S, {S_val}")

    return scored, stats


if __name__=="__main__":
    import time
    from modules.evo_alg.stub import evostub

    alg = evostub()
    qty = 1000
    indv, _ = alg.propose(qty, None)

    limit = 1
    t0 = time.perf_counter()
    sim(indv, {'limit': limit, 'length': 10})
    sim_time = time.perf_counter() - t0
    print(f"pop size: {qty}")
    print(f"sim time: {sim_time:.3f}s")
    print(f"per drone: {sim_time*1000/qty:.3f}ms")
    print(f"realtime factor: {limit/sim_time:.3f}x")
