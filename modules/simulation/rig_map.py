"""The MAP-Elites rig: flies a population on the simulation core and gives every drone its fitness
and its style (descriptors). Also records replay rows for the critic, with explorers that fly nudged
actions, and the per-tick logs behind the viewport and the diagnostics."""
from modules.individual import Individual
from modules.batch_brain import brain
from modules.simulation.core import World, config_path
from multiprocessing.pool import Pool
import numpy as np
import tomllib


# values a replay row adds to the drone's inputs, so the critic can see what changes the reward:
# time since the last touch, running track score, running effort score, course length
CRITIC_EXTRAS = 4

# most drones one worker simulates together
GROUP_SIZE = 100

# lowest value of each action (the highest is 1)
ACTION_MIN = np.array([0, 0, -1, -1], dtype=np.float32).reshape(1, 4, 1)

WEIGHT_PENALTY = 1e-5   # tiny L2 penalty on genome weights, nudges toward simpler controllers


def critic_extras(world) -> np.ndarray:
    # (N, CRITIC_EXTRAS, S)
    return np.stack([world.discount, world.ema_track, world.ema_effort,
                     np.broadcast_to(world.lengths / 75, (world.N, world.S))], axis=1)


class RowRecorder:
    """Replay rows for the critic. Every stretch of row_ticks ticks is one row (a = its first action):
      (s, a, discounted reward sum, s' at the end of the row, done)
    s and s' are the drone's inputs plus the CRITIC_EXTRAS. done = 1 only when the drone crashed,
    which ends the row early. A row cut off by the time limit is dropped."""
    def __init__(self, recorded, row_ticks, discount):
        self.rec_d, self.rec_s = np.nonzero(recorded)     # drone and trial of each recorded flight, (R,) each
        self.row_ticks, self.discount = row_ticks, discount
        self.rows = []

    def add(self, world, obs, action):
        d, s = self.rec_d, self.rec_s
        extras = np.stack([world.discount[d, s], world.ema_track[d, s], world.ema_effort[d, s],
                           world.lengths[s] / 75], axis=1)
        seen   = np.concatenate([obs[d, :, s], extras], axis=1)     # what the critic sees now, (R, 31)
        if world.tick > 0:
            step = (world.tick - 1) % self.row_ticks      # which tick of the row this reward is for
            self.row_reward += self.discount ** step * world.dt * world.parts['score'][d, s]
            done  = world.newly_crashed[d, s]
            # save a row when it is complete, or right away when the drone crashes
            ended = done | ((step == self.row_ticks - 1) & ~world.crashed[d, s])
            if ended.any():
                row = np.concatenate([self.row_obs, self.row_action, self.row_reward[:, None], seen,
                                      done[:, None]], axis=1)      # (R, row_width)
                self.rows.append(row[ended].astype(np.float32))
        if world.tick % self.row_ticks == 0:
            self.row_obs, self.row_action = seen, action[d, :, s]
            self.row_reward = np.zeros(d.size, dtype=np.float32)

    def result(self, input_dim, action_dim):
        width = 2 * (input_dim + CRITIC_EXTRAS) + action_dim + 2
        return np.concatenate(self.rows) if self.rows else np.empty((0, width), dtype=np.float32)


class FullRecorder:
    """Records (s, a, r, s', done) on every tick for every drone (viewport).
    The last tick is left out so s' is always valid."""
    def __init__(self, world, input_dim, action_dim):
        self.i, self.a = input_dim, input_dim + action_dim
        self.buffer = np.zeros((world.N, world.S, world.max_ticks - 1, 2 * input_dim + action_dim + 2), dtype=np.float32)
        # first-crash tick per (drone, seed), max_ticks = never crashed. used to drop
        # post-crash tuples while keeping pre-crash ones.
        self.crash_tick = np.full((world.N, world.S), world.max_ticks, dtype=np.int32)

    def add(self, world, obs, action):
        t, i, a = world.tick, self.i, self.a
        self.crash_tick[world.newly_crashed] = t
        # now: obs = s_t, action = a_t, world.reward = r_{t-1}
        if t < world.max_ticks - 1:
            self.buffer[:, :, t, :i]  = obs.transpose(0, 2, 1)
            self.buffer[:, :, t, i:a] = action.transpose(0, 2, 1)
        if 0 < t <= world.max_ticks - 1:
            self.buffer[:, :, t - 1, a]        = world.reward
            self.buffer[:, :, t - 1, a + 1:-1] = obs.transpose(0, 2, 1)
            self.buffer[:, :, t - 1, -1]       = world.newly_crashed

    def result(self, n_ticks):
        # every tick has a slot; mask by both crash_tick and the actual loop length
        # (covers early-exit when all pairs crashed).
        tick_range = np.arange(self.buffer.shape[2])[None, None, :]       # (1,1,K)
        # slot i has both (s,a) and (r,s') only if tick i+1 ran, i.e. i < n_ticks-1.
        valid = (tick_range < n_ticks - 1) & (tick_range < self.crash_tick[:, :, None])   # (N,S,K)
        return self.buffer[valid]                                         # (n_valid, tuple_width)


class TickLog:
    """Keeps the pieces of every tick's score, (N, S, ticks) each (viewport and diagnostics)."""
    # name in the stats: piece in world.parts, and whether it is multiplied by dt
    PIECES = {
        'tick_fit'            : ('score',      True),
        'tick_track'          : ('track',      True),    # ema-smoothed
        'tick_effort'         : ('effort',     True),    # ema-smoothed
        'tick_scale'          : ('prox',       True),
        'tick_track_raw'      : ('track_raw',  True),    # pre-EMA
        'tick_effort_raw'     : ('effort_raw', True),    # pre-EMA
        'tick_effort_weighted': ('effort_raw', True),    # criticality removed; == raw
        'tick_smooth'         : ('smooth',     False),   # smoothness factor of the score
        'tick_discount'       : ('discount',   False),   # time-pressure decay, gamma**ticks_since_touch
        # drone position in the target's frame (drone - target, complex). its size is the distance
        # to the target, the value itself the target-centered trajectory.
        'tick_rel'            : ('rel',        False),
    }

    def __init__(self, world):
        self.logs = {name: np.zeros((world.N, world.S, world.max_ticks), np.complex64 if name == 'tick_rel' else np.float32)
                     for name in self.PIECES}

    def add(self, world):
        for name, (piece, per_second) in self.PIECES.items():
            value = world.parts[piece]
            self.logs[name][:, :, world.tick] = world.dt * value if per_second else value

    def result(self, n_ticks):
        # trim to actual ticks executed (in case the flight ended early because all crashed)
        return {name: log[:, :, :n_ticks] for name, log in self.logs.items()}


class Probe:
    """Critic accuracy check: from one tick on, every flight's action is nudged for one row. The result is
    what the critic sees at that tick, the discounted reward from there on, and which flights were still going.

    spec: (tick, nudge (N, 4, S), ticks to fly after it)"""
    def __init__(self, spec, row_ticks, discount):
        self.tick, self.nudge, after = spec
        self.n_ticks = self.tick + after       # can be past the time limit
        self.row_ticks, self.discount = row_ticks, discount

    def nudged(self, world, action):
        if self.tick <= world.tick < self.tick + self.row_ticks:
            return np.clip(action + self.nudge, ACTION_MIN[0], 1.0)
        return action

    def add(self, world, obs, action):
        if world.tick == self.tick:
            self.inputs = np.concatenate([obs, critic_extras(world), action], axis=1).transpose(0, 2, 1).astype(np.float32)
            self.flying = ~world.crashed
        elif world.tick > self.tick:      # this tick's score is the reward for the action before it
            self.reward += self.discount ** (world.tick - 1 - self.tick) * world.dt * world.parts['score'] \
                           * (~world.crashed | world.newly_crashed)

    def start(self, world, width):
        # what is returned if the flight ends before the probed tick
        self.inputs = np.zeros((world.N, world.S, width), dtype=np.float32)
        self.reward = np.zeros((world.N, world.S))
        self.flying = np.zeros((world.N, world.S), dtype=bool)


# individuals + sim settings -> simulation stats
def sim(individuals: list[Individual], settings, seed=None, full_buffer: bool = False, log_per_tick: bool = False,
        share: float = 0.0, probe=None) -> tuple[list[Individual], dict]:
    """share: the chance that a trial of a drone that isn't an explorer is recorded for the critic.
    full_buffer: record every tick of every drone instead. probe: see Probe."""
    with open(config_path, 'rb') as f:
        cfg = tomllib.load(f)
    input_dim  = cfg['network']['layers'][0]   # network observation width
    action_dim = cfg['network']['layers'][-1]  # network action width
    row_ticks  = cfg['critic']['row_ticks']    # ticks an explorer keeps one nudge
    discount   = cfg['critic']['discount']     # reward discount per tick

    if probe is not None:
        probe = Probe(probe, row_ticks, discount)
    world = World(len(individuals), settings, seed, n_ticks=probe.n_ticks if probe else None)
    N, S, dt = world.N, world.S, world.dt
    Brain = brain(individuals)
    if probe is not None:
        probe.start(world, input_dim + CRITIC_EXTRAS + action_dim)

    # EXPLORERS: drones with a nonzero `explore`. they pick a fresh action every tick, plus a nudge that is
    # redrawn at the start of each row and stays the same in between. all their trials are recorded.
    rec_rng   = np.random.default_rng()         # own generator, so recording never changes the courses or gusts
    explorers = np.flatnonzero([any(ind.explore) for ind in individuals])
    if settings.get('mode') == 'check':         # a check flies everyone plainly
        explorers = explorers[:0]
    if explorers.size:
        nudge_size = np.array([individuals[i].explore for i in explorers], dtype=np.float32)[:, :, None]  # (E, 4, 1)
    recorded = rec_rng.random((N, S)) < share
    recorded[explorers] = True
    rows = RowRecorder(recorded, row_ticks, discount) if recorded.any() else None
    full = FullRecorder(world, input_dim, action_dim) if full_buffer else None
    log  = TickLog(world) if log_per_tick else None

    # running sums for fitness, its parts, and the descriptors (mean gimbal angle, activation variance)
    fitness_velo = np.zeros((N, S), dtype=np.float32)
    track_velo   = np.zeros((N, S), dtype=np.float32)  # diagnostic: ema track sum, sum(dt * track)
    effort_velo  = np.zeros((N, S), dtype=np.float32)  # diagnostic: ema effort sum, sum(dt * effort)
    scale_velo   = np.zeros((N, S), dtype=np.float32)  # diagnostic: scaling sum, sum(dt * prox)
    sum_acti2    = np.zeros((N, 4, S), dtype=np.float32)
    sum_acti     = np.zeros((N, 4, S), dtype=np.float32)
    mean_gimb    = np.zeros(N,         dtype=np.float32)
    norm_const   = np.array([1, 1, 2, 2], dtype=np.float32).reshape(1, 4, 1)

    action = np.zeros((N, 4, S), dtype=np.float32)
    while True:
        # CHOOSE ACTIONS. drones that are out on all their courses keep their last one
        obs = world.observe()
        if world.flying.all():
            action = Brain.forward(obs)
        else:
            action = Brain.forward(obs, alive=world.flying, prev_actions=action)

        # explorers fly their own fresh action plus a nudge that stays the same for the whole row
        if explorers.size:
            own_action = action[explorers]       # copy, (E, 4, S)
            if world.tick % row_ticks == 0:
                nudge = rec_rng.standard_normal(own_action.shape, dtype=np.float32) * nudge_size
            action[explorers] = np.clip(own_action + nudge, ACTION_MIN, 1.0)
        if probe is not None:
            action = probe.nudged(world, action)

        # ADD UP THIS TICK
        parts = world.parts
        fitness_velo += world.reward
        track_velo   += dt * parts['track']
        effort_velo  += dt * parts['effort']
        scale_velo   += dt * parts['prox']
        normalized = action / norm_const
        sum_acti  += normalized
        sum_acti2 += normalized ** 2
        mean_gimb += ((np.abs(world.state[:, 4, :]) + np.abs(world.state[:, 5, :])) / 2).mean(axis=1) # (N, )

        # RECORD IT
        for recorder in (probe, rows, full):
            if recorder is not None:
                recorder.add(world, obs, action)
        if log is not None:
            log.add(world)

        if world.done:
            break
        world.step(action)
    n_ticks = world.tick + 1

    # zero crash tolerance: any (drone, seed) pair that ever crashed gets its full
    # episode contribution wiped — fitness, track, effort, scale all set to 0.
    survived = (~world.crashed).astype(np.float32)
    fitness_velo *= survived
    track_velo   *= survived
    effort_velo  *= survived
    scale_velo   *= survived

    buffer = None
    if full is not None:
        buffer = full.result(n_ticks)
    elif rows is not None:
        buffer = rows.result(input_dim, action_dim)

    # finalize descriptors and fitness
    var_acti = (sum_acti2 / n_ticks) - (sum_acti / n_ticks)**2 # (N, act, S)
    var_acti = var_acti.mean(axis=(1, 2)) # (N, )
    mean_gimb = mean_gimb / n_ticks   # (N, )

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
    per_drone_fit = per_drone_fit - WEIGHT_PENALTY * weight_l2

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
        stats_out['probe'] = probe.inputs, probe.reward, probe.flying
    if log is not None:
        stats_out.update(log.result(n_ticks), dt=dt)

    return individuals, stats_out

def parallel_sim(indivs: list[Individual], settings, Mpool: Pool) -> tuple[list[Individual], dict]:
    """Fly a population spread over the CPU cores. settings['mode'] says what for:
      'train'  explorers get their nudges, and flights are recorded for the critic
      'check'  everyone flies plainly and nothing is recorded
      'probe'  the critic accuracy check: everyone flies once per (seed, probe) in settings['probes']"""
    mode = settings['mode']
    if mode == 'probe':
        jobs    = [(indivs, settings, seed, False, False, 0.0, probe) for seed, probe in settings['probes']]
        results = Mpool.starmap(sim, jobs, chunksize=1)
        return indivs, {'probes': [stats['probe'] for _, stats in results]}

    # most replay rows to keep from this call
    with open(config_path, 'rb') as f:
        cfg = tomllib.load(f)
    tuples_per_gen = cfg['critic']['tuples_per_gen']
    pop            = len(indivs)

    # even groups of at most GROUP_SIZE drones
    chunk_size = -(-pop // -(-pop // GROUP_SIZE))  # ceil divs
    chunks = [indivs[i:i + chunk_size] for i in range(0, pop, chunk_size)]

    # explorers' flights are always recorded, and as many flights of all the other drones, spread over them:
    # half and half, however many critic arms there are. no explorers = nothing is recorded.
    n_expl = sum(any(ind.explore) for ind in indivs) if mode == 'train' else 0
    share  = min(1.0, n_expl / max(1, pop - n_expl))
    args = [(chunk, settings, settings['seed'], False, False, share) for chunk in chunks]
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
    if stats['buffer'] is not None and len(stats['buffer']) > tuples_per_gen:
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
