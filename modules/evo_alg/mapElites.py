from modules.individual import Individual
from modules.evo_alg import arms
from modules.live import pick_featured
from modules import checkpoint
from typing import cast
import numpy as np
import tomllib
import os
from modules.evo_alg.critic import Critic, accuracy, accuracy_flights, learn, load_critics, save_critics
from modules.simulation.rig_map import CRITIC_EXTRAS

DROP_EVERY = 5     # generations between dropping the weakest arm
PATIENCE   = 10    # generations a new arm is safe from that
ARM_WINDOW = 100   # generations the live view's arm numbers cover
RUN_POINTS = 200   # most points in the whole-run history
# CHECKS: every so many gens the normal loop pauses and flies something else, see checks_due()
CRITIC_EVERY  = 25             # measure how accurate the critics are
RESCORE_EVERY = 10             # new courses: fly the archive again, so no score outlives the seed it came from
REBUILD_EVERY = 50             # test the progress, then re-score and also put every drone in its cell again

MAX_LENGTH = 75                # m, the courses stop getting longer here

ACCURACY_CHECKS = 4            # critic accuracy checks averaged for the viewport, one is too noisy


class RunHistory:
    """Fitness each arm type added over the whole run, in at most RUN_POINTS points. When they are
    full, neighbours are added together and each point covers twice as many generations."""
    def __init__(self, start: int) -> None:
        self.start  = start     # first generation recorded
        self.span   = 1         # generations per point
        self.filled = 0         # generations in the newest point
        self.points: list[dict[str, float]] = []

    def add(self, gained: dict[str, float]) -> None:
        if not self.points or self.filled == self.span:
            if len(self.points) == RUN_POINTS:
                self.points = [self.total(*self.points[i:i + 2]) for i in range(0, RUN_POINTS, 2)]
                self.span  *= 2
            self.points.append({})
            self.filled = 0
        self.points[-1] = self.total(self.points[-1], gained)
        self.filled += 1

    @staticmethod
    def total(a: dict[str, float], b: dict[str, float]) -> dict[str, float]:
        return {k: a.get(k, 0.0) + b.get(k, 0.0) for k in {**a, **b}}


class MAB():
    def __init__(self, arms: list[str]) -> None:
        self.decay = 0.99
        self.total_pulls = 0
        self.arms = {}
        for k in arms:
            self.arms[k] = {'pulls': 0.0, 'score': 0.0, 'value': np.inf}

    def update_stats(self, scores: dict[str, float]):
        # EMA each arm's reward: 95% old, 5% new
        for arm, score in scores.items():
            s = self.arms[arm]
            s['score'] = 0.95 * s['score'] + 0.05 * score

        # decay pull counts (drives the exploration term)
        for stats in self.arms.values():
            stats['pulls'] *= self.decay
        self.total_pulls *= self.decay

    def recompute_values(self):
        # calculate arm value
        for _, stats in self.arms.items():
            if stats['pulls'] == 0:
                continue

            # arm_value = EMA reward + sqrt( 2 * ln(total pulls) / arm pulls )
            # the log can't go below 0: under 1 total pull it would turn every value into nan
            exploration = np.sqrt(0.1 * np.log(max(self.total_pulls, 1.0)) / stats['pulls'])
            stats['value'] = stats['score'] + exploration

    def hold(self, arm: str):
        # an arm that keeps its seat for another generation counts as pulled again
        self.total_pulls += 1
        self.arms[arm]['pulls'] += 1

    def pull(self, qty: int, skip=()) -> list[str]: # dict[str, int]:
        # skip: arms that can't be picked right now
        budget = {k: 0 for k in self.arms}
        pulls = []

        for _ in range(qty):
            self.recompute_values()
            # get for arm with most value
            best = max((k for k in self.arms if k not in skip), key=lambda k: self.arms[k]['value'])

            # increment the budget + pulls
            budget[best]     += 1
            pulls.append(best)
            self.total_pulls += 1
            self.arms[best]['pulls'] += 1

        return pulls

class Archive():
    def __init__(self, res) -> None:
        # descriptor minmax; x: mean gimble angle, y: activation variance
        self.xrange: tuple = (0.20, .8)
        self.yrange: tuple = (0.02, 0.25)

        # archive matrices
        self.res  = res
        self.indv:    np.ndarray = np.empty((res, res), dtype=object) # matrix of Individuals
        self.fit :    np.ndarray = np.full((res, res),  -np.inf)      # fitness matrix
        self.curi:    np.ndarray = np.full((res, res),  0.01000)      # curiosity matrix
        self.impr:    np.ndarray = np.full((res, res),  0.01000)      # fitness improvement matrix
        self.failed:    np.ndarray = np.full((res, res), 0)            # failed-insert count per cell
        self.successes: np.ndarray = np.full((res, res), 0)            # successful-insert count per cell (discovery + improvement)

        self.curi_decay = 0.99

    def __setstate__(self, state):
        # compat: pre-failure-rate checkpoints lack failed/successes matrices.
        # backfill with zeros so resumed runs don't AttributeError.
        self.__dict__.update(state)
        if 'failed' not in state:
            self.failed = np.zeros((self.res, self.res), dtype=int)
        if 'successes' not in state:
            self.successes = np.zeros((self.res, self.res), dtype=int)

    def coordinates(self, i: Individual) -> tuple[int, int]:
        # calculate the archive coordinates for individual
        xval, yval = i.descriptors['mean_gimb'], i.descriptors['var_action']
        idx = int(((xval - self.xrange[0]) / (self.xrange[1] - self.xrange[0])) * self.res)
        idx = np.clip(idx, 0, self.res - 1) # keep index in bounds

        idy = int(((yval - self.yrange[0]) / (self.yrange[1] - self.yrange[0])) * self.res)
        idy = np.clip(idy, 0, self.res - 1) # keep index in bounds

        return idx, idy

    def insert(self, i: Individual) -> float:
        idx, idy = self.coordinates(i)
        old_fit = self.fit[idx, idy]

        if i.fitness <= old_fit:
            self.failed[idx, idy] += 1
            if i.parent_idx is not None:
                self.curi[i.parent_idx] = max(self.curi[i.parent_idx] * self.curi_decay, 0.01)
            return cast(float, i.fitness - old_fit)

        # update the archivess
        self.fit[idx, idy]  =  i.fitness
        self.indv[idx, idy] =  i
        self.successes[idx, idy] += 1
        if i.parent_idx is not None:
            self.curi[i.parent_idx] += 1
        if old_fit != -np.inf:
            self.impr[idx, idy] += i.fitness - old_fit

        return cast(float, i.fitness - old_fit if old_fit != -np.inf else i.fitness)

    def get(self, row: int, col: int) -> Individual:
        return cast(Individual, self.indv[row, col])

    def pop(self) -> list[Individual]:
        indv = [x for x in self.indv.flat if x is not None]
        return cast(list[Individual], indv)

class ReplayBuffer():
    """Rolling store of the newest `cap` flight records, one per row: (s, a, r, s', done)."""
    def __init__(self, cap: int, width: int) -> None:
        self.data = np.empty((cap, width), dtype=np.float32) # takes up no real memory until rows are written
        self.cap  = cap
        self.pos  = 0   # next row to write
        self.size = 0   # rows filled so far
        self.rng  = np.random.default_rng() # own generator, so sampling never shifts np.random

    def add(self, rows: np.ndarray | None):
        if rows is None or len(rows) == 0:
            return
        rows  = rows[-self.cap:]                    # more rows than fit: keep the newest
        n     = len(rows)
        first = min(n, self.cap - self.pos)         # rows that fit before the bottom

        self.data[self.pos:self.pos + first] = rows[:first]
        self.data[:n - first]                = rows[first:]  # the rest wraps to the top

        self.pos  = (self.pos + n) % self.cap
        self.size = min(self.size + n, self.cap)

    def sample(self, n: int) -> np.ndarray:
        # n random filled rows (copies, repeats possible)
        if self.size == 0:
            raise ValueError('replay buffer is empty')
        return self.data[self.rng.integers(0, self.size, size=n)]

class algorithm():
    def __init__(self, resolution=10) -> None:
        self.gen = 0
        self.archive = Archive(resolution)

        # flight records from the sim. survives reset(), not saved in checkpoints.
        with open('config.toml', 'rb') as f:
            config = tomllib.load(f)
        self.population = config['trainer']['population']
        layers = config['network']['layers']
        critic = config['critic']
        self.buffer = ReplayBuffer(cap   = int(critic['buffer_cap'] * critic['tuples_per_gen']),
                                   width = 2 * (layers[0] + CRITIC_EXTRAS) + layers[-1] + 2)

        # two critics with different random starts, shared by all critic arms. the lower rating always counts
        self.critics = [Critic(), Critic()]
        if os.path.exists('data/critic.pt'):
            load_critics('data/critic.pt', self.critics)

        # Bench rotation bandit design
        self.active: list[object] = []
        self.stateful = {'cma_improv', 'cma_fit', 'critic'}
        # drones each arm makes per generation. critic: 1 main drone, 9 explorers
        self.arm_size = {'cma_improv': 50, 'cma_fit': 50, 'random': 50, 'gaussian': 50, 'iso': 50, 'critic': 10}
        # an arm type gets no new arms once it holds this many drones. no entry = no limit
        self.arm_cap  = {'critic': 100}
        # an arm type always gets at least this many drones, before the bandit picks. no entry = none
        self.arm_floor = {'critic': 10}
        # arms compete for seats: every DROP_EVERY gens the running arm with the lowest recent success rate is dropped.
        # patience: gens a new arm is safe, gens its success rate covers, and gens it may go without any success.
        # critic arms get longer, since only 1 of their drones can get in
        self.patience = {'critic': 50}    # no entry = PATIENCE
        self.bench = {
            'cma_improv': arms.cma_improv,
            'cma_fit'   : arms.cma_fit,
            'random'    : arms.random,
            'gaussian'  : arms.gaussian,
            'iso'       : arms.iso,
            'critic'    : lambda: arms.critic(self.critics, self.buffer, self.archive, self.free_cells()),
        }

        self.bandit = MAB(list(self.bench.keys()))
        self.arm_stats: dict[str, dict] = {}   # last gen's drones and success per arm type, for the live view
        # per gen, newest last: {arm type: (drones flown, drones that got in, fitness gained)}. display only.
        self.arm_history: list[dict[str, tuple]] = []
        self.run_history = RunHistory(1)      # gen 0 is the random bootstrap
        self.critic_accuracy: list[tuple[float, float]] = []    # newest last: (actions, situations), see accuracy()

        # the courses, starting at the easiest stage
        self.limit         = 10.0      # s per flight
        self.length        = 10.0      # m, longest course
        self.perturbations = False     # random starts and wind gusts
        self.stage         = 0         # how often the courses got harder
        self.progress      = None      # last progress test of this stage
        self.train_seed    = int(np.random.randint(0, 100))    # courses the drones train on
        self.eval_seed     = int(np.random.randint(0, 100))    # courses of the progress test, fixed for a stage

        self.checks: list[str] = []    # checks to fly before the next generation
        self.round_log = ''
        self.was_check = False

    def settings(self) -> dict:
        return {'limit': self.limit, 'length': self.length, 'perturbations': self.perturbations,
                'curriculum_progress': self.stage}

    # ONE ROUND: propose() -> the rig flies the drones with these settings -> update().
    # normally a round is a generation. while checks are waiting, a round is the first of them instead:
    # its results go to finish_check() only, and neither gen nor the training moves.
    def propose(self) -> tuple[list[Individual], dict]:
        if self.checks:
            return self.propose_check(self.checks[0])
        drones, self.proposed = self.propose_generation(self.population)
        return drones, {**self.settings(), 'seed': self.train_seed, 'mode': 'train'}

    def update(self, drones: list[Individual], sim_stats: dict):
        self.was_check = bool(self.checks)
        if self.checks:
            self.round_log = self.finish_check(self.checks[0], drones, sim_stats)
            self.checks.pop(0)
            return
        stats = self.update_generation(drones, sim_stats)
        self.round_log = self.generation_log(self.proposed, sim_stats, stats)
        self.checks = self.checks_due()

    def checks_due(self) -> list[str]:
        # in the order they fly. a longer course has to be decided before the rebuild scores on it
        due = []
        if self.gen % CRITIC_EVERY == 0:
            due.append('critic')
        if self.gen % REBUILD_EVERY == 0:
            due += ['test', 'rebuild']      # the rebuild re-scores too
        elif self.gen % RESCORE_EVERY == 0:
            due.append('rescore')
        return due

    def propose_check(self, check) -> tuple[list[Individual], dict]:
        settings = {**self.settings(), 'mode': 'check'}
        if check == 'critic':
            drones, probes = accuracy_flights(self.elites())
            return drones, {**settings, 'mode': 'probe', 'probes': probes}
        if check == 'test':
            return self.elites(top=10), {**settings, 'seed': self.eval_seed}
        self.train_seed = int(np.random.randint(0, 100))        # rescore and rebuild
        return self.elites(), {**settings, 'seed': self.train_seed}

    def finish_check(self, check, drones, sim_stats) -> str:
        # returns a line for the log
        if check == 'critic':
            self.critic_accuracy = (self.critic_accuracy + [accuracy(self.critics, sim_stats['probes'])])[-ACCURACY_CHECKS:]
            actions, situations  = self.critic_accuracy[-1]
            return f'  critic:     better action picked {actions:.1%} (guessing 50%) | situations correlation {situations:.2f}'
        if check == 'test':
            return self.judge_progress(sim_stats['fit_mean'])
        if check == 'rebuild':
            self.reset(drones)
        else:
            self.rescore(drones)
        return f'  {check}:    {len(drones)} drones on new courses, train_seed {self.train_seed}'

    def judge_progress(self, progress) -> str:
        # the courses get harder when the best drones stopped improving: less than 1% since the last test.
        # the first test of a stage only records the baseline. no steps once length is maxed.
        # the test has its own fixed courses, so changing train seeds don't blur it.
        last = self.progress
        line = f"  gate:       eval_progress {progress:.3f} (prev {'none' if last is None else f'{last:.3f}'})"
        if last is None or last <= 0 or self.length >= MAX_LENGTH or (progress - last) / last >= 0.01:
            self.progress = progress
            return line

        self.length *= 1.05
        self.stage  += 1
        if self.stage >= 2:
            self.perturbations = True
        self.eval_seed = int(np.random.randint(0, 100))
        self.progress  = None
        self.bandit    = MAB(list(self.bench.keys()))    # what it learned about each arm is out of date
        return line + (f"\n  -> curriculum transition: length={self.length:.2f}  progress={self.stage}  "
                       f"perturbations={self.perturbations}  new eval_seed={self.eval_seed}")

    def propose_generation(self, qty) -> tuple[ list[Individual], dict ]:
        # initial bootsrap
        self.batch_size = qty
        if self.gen == 0:
            proposition: list[Individual] = arms.random(self.archive, qty)
            return proposition, {'active': 1, 'random': 1}

        # evict dead stateful emitters, freeing room for the bandit to refill
        self.active = [inst for inst in self.active if not getattr(inst, 'kill', False)]

        # drones the surviving arms will make
        held = {k: 0 for k in self.bench}
        for inst in self.active:
            held[inst.tag] += self.arm_size[inst.tag]
            self.bandit.hold(inst.tag)

        # first fill the floors, then pull arms until the drones add up to the population.
        # the last arm can go slightly over.
        while True:
            skip  = self.unavailable(held)
            short = [k for k, floor in self.arm_floor.items() if held[k] < floor and k not in skip]
            if short:
                pull = short[0]
                self.bandit.hold(pull)      # counts as pulled
            elif sum(held.values()) < qty:
                pull = self.bandit.pull(1, skip=skip)[0]
            else:
                break
            if pull in self.stateful:
                instance = self.bench[pull]()
            else:
                instance = arms.stateless_wrapper(self.bench[pull])
            self.active.append(instance)
            held[pull] += self.arm_size[pull]

        proposition: list[Individual] = []
        for i, instance in enumerate(self.active):
            indvs = instance.ask(self.archive, self.arm_size[instance.tag])
            for ind in indvs:
                ind.instance = i
            proposition.extend(indvs)

        counts: dict[str, int] = {}
        for inst in self.active:
            counts[inst.tag] = counts.get(inst.tag, 0) + 1
        return proposition, {'active': len(self.active), **counts}

    def unavailable(self, held: dict[str, int]) -> set[str]:
        # arms the bandit can't pull now: at their cap, or a critic arm without a free cell to pick from
        out = {k for k, cap in self.arm_cap.items() if held.get(k, 0) >= cap}
        if 'critic' in self.bench and not self.free_cells():
            out.add('critic')
        return out

    def free_cells(self) -> list[tuple[int, int]]:
        # filled archive cells that no live critic arm picked its drone from
        taken  = {inst.cell for inst in self.active if inst.tag == 'critic'}
        filled = np.argwhere(np.isfinite(self.archive.fit)).tolist()
        return [(r, c) for r, c in filled if (r, c) not in taken]

    def update_generation(self, individuals: list[Individual], sim_stats: dict) -> dict:
        self.buffer.add(sim_stats.get('buffer'))

        bandit_score = {k: 0.0 for k in self.bench.keys()}
        seats        = {k: 0   for k in self.bench.keys()}   # active instances per type this gen
        made         = {k: 0   for k in self.bench.keys()}   # drones per type this gen that could get in
        flown        = {k: 0   for k in self.bench.keys()}   # all drones per type this gen
        for inst in self.active:
            seats[inst.tag] += 1
        self.archive.curi_decay = 0.1 ** (8/self.batch_size) # curiosity decay factor
        instance_indvs    = {i: [] for i, instance in enumerate(self.active) if instance.stateful}
        instance_updates  = {i: 0  for i in instance_indvs}  # archive inserts per stateful instance this gen

        stats = {'discoveries': 0, 'updates': 0, 'bandit_score': bandit_score}
        gained = {k: 0.0 for k in self.bench.keys()}   # fitness added over the drones replaced, per type
        max_contrib = 0.0  # biggest single-individual contribution this batch
        for i in individuals:
            if i.tag in flown:
                flown[i.tag] += 1
            # explorers only fly to fill the buffer: no archive
            if any(i.explore):
                continue
            if i.tag in made:
                made[i.tag] += 1
            idx, idy = self.archive.coordinates(i)
            was_empty = self.archive.fit[idx, idy] == -np.inf
            delta = self.archive.insert(i)
            i.improv = delta
            delta = max(delta, 0.0)

            # if successful update, reward bandit:
            if delta > 0:
                if was_empty:
                    stats['discoveries'] += 1
                else:
                    stats['updates'] += 1

                if i.tag in bandit_score:
                    old_fit = i.fitness - delta                   # type:ignore
                    if old_fit < 0:
                        # occupant is negative: shift both up by -old_fit so the
                        # occupant sits at 0 and the candidate sits at its improvement.
                        # keeps contrib positive + monotonic while climbing out of negatives.
                        contrib = (i.fitness - old_fit)**2        # type:ignore
                    else:
                        contrib = i.fitness**2 - old_fit**2       # type:ignore
                    bandit_score[i.tag] += 1
                    # filling an empty cell replaces nobody, so it counts as getting in but adds no gain.
                    # its whole fitness would drown out every real improvement.
                    if not was_empty:
                        gained[i.tag] += float(delta)
                    max_contrib = max(max_contrib, contrib)

            # give feedback to any stateful instances
            if i.tag in self.stateful:
                assert isinstance(i.instance, int)
                instance_indvs[i.instance].append(i)
                if delta > 0:
                    instance_updates[i.instance] += 1


        for i, indvs in instance_indvs.items():
            self.active[i].tell(indvs, self.archive)

        # share of each stateful arm's drones that got in, one number per gen. every drone it flies counts
        for idx, n in instance_updates.items():
            arm = self.active[idx]
            arm.success = getattr(arm, 'success', []) + [n / self.arm_size[arm.tag]]

        # every DROP_EVERY gens the weakest arm that has had its safe time gives up its seat.
        # types at their floor are left out: they would get the seat right back
        weakest = None
        if self.gen % DROP_EVERY == 0:
            old_enough = [a for a in self.active if a.stateful and len(a.success) >= self.patience.get(a.tag, PATIENCE)
                          and seats[a.tag] * self.arm_size[a.tag] > self.arm_floor.get(a.tag, 0)]
            weakest = min(old_enough, key=lambda a: np.mean(a.success[-self.patience.get(a.tag, PATIENCE):]), default=None)

        # kill stateful emitters that converged (should_stop), are the weakest, or have gone
        # their whole patience without a single archive update
        killed_counts: dict[str, int] = {}
        next_active: list = []
        for idx, inst in enumerate(self.active):
            if not inst.stateful:
                continue
            if inst.kill or inst is weakest:
                killed_counts[inst.tag] = killed_counts.get(inst.tag, 0) + 1
                continue
            if instance_updates.get(idx, 0) > 0:
                inst.stagnation_count = 0
                next_active.append(inst)
            else:
                inst.stagnation_count = getattr(inst, 'stagnation_count', 0) + 1
                if inst.stagnation_count >= self.patience.get(inst.tag, PATIENCE):
                    killed_counts[inst.tag] = killed_counts.get(inst.tag, 0) + 1
                else:
                    next_active.append(inst)

        if killed_counts:
            parts = ' '.join(f'{tag} {n}x' for tag, n in sorted(killed_counts.items()))
            print(f'[emitter kill] killed: {parts}', flush=True)

        self.active = next_active

        # normalize each individual's reward to [0, 1] by the batch's single
        # best contribution, NOT by the arm totals. dividing by max_contrib (one
        # individual) keeps each arm's score a sum of per-pull rewards, so the
        # MAB's later score/pulls lands in [0, 1] instead of being squashed by
        # the batch budget. the unchanged fitness**2 formula still makes
        # high-fitness refinement worth more, and volume is preserved.
        # if max_contrib > 0:
        #     for k in bandit_score:
        #         bandit_score[k] /= max_contrib

        # gen 0 is the random bootstrap, not an arm's work
        if self.gen > 0:
            self.arm_history.append({k: (n, int(bandit_score[k]), gained[k]) for k, n in made.items()})
            self.arm_history = self.arm_history[-ARM_WINDOW:]
            self.run_history.add(gained)

        # score = share of all the drones the type flew that got into the archive, so neither
        # the number of arms nor their size is an advantage
        for k, n in flown.items():
            if n > 0:
                bandit_score[k] /= n
        self.arm_stats = {k: {'made': n, 'success': bandit_score[k] if n > 0 else None} for k, n in made.items()}

        # update the bandit. types with no seat weren't tried, so their average stays put
        if self.gen > 0:
            self.bandit.update_stats({k: v for k, v in bandit_score.items() if seats[k] > 0})

        # decay improvement matrix
        self.archive.impr *= 0.95
        self.archive.impr = np.maximum(0.01, self.archive.impr)

        # smoke-test diagnostics: is the archive actually filling?
        occupied = self.archive.fit > -np.inf
        stats['coverage']     = int(occupied.sum()) / (self.archive.res * self.archive.res)
        stats['archive_best'] = float(self.archive.fit[occupied].max()) if occupied.any() else None

        # train the critics on past flights. each critic arm's drone is a pilot
        pilots = [inst.main for inst in self.active if inst.tag == 'critic']
        if self.buffer.size > 0 and pilots:
            learn(self.critics, self.buffer, pilots)
            os.makedirs('data', exist_ok=True)
            save_critics('data/critic.pt', self.critics)

        # increment gen
        self.gen += 1
        return stats

    def elites(self, top=None) -> list[Individual]:
        # drones held in the archive, in grid order. top=n gives only the n fittest, worst first.
        drones = self.archive.indv[np.isfinite(self.archive.fit)]
        if top is not None:
            fits   = self.archive.fit[np.isfinite(self.archive.fit)]
            drones = drones[np.argsort(fits)[-top:]]
        return list(drones)

    def rescore(self, drones: list[Individual]):
        # take new scores for the drones from elites(), same order. each keeps its cell.
        cells = np.argwhere(np.isfinite(self.archive.fit))
        for (r, c), d in zip(cells, drones, strict=True):
            self.archive.indv[r, c] = d
            self.archive.fit[r, c]  = d.fitness

    def reset(self, drones: list[Individual]):
        # rebuild the grid from these drones, since behaviour (and so the right cell) shifts with the seed.
        # the bandit and the CMA arms carry over: the CMA mean+covariance live in genome space
        # (network topology is unchanged), so the learned distribution is still valid progress.
        # rebuilding them here would discard it and force a cold re-seed every time.
        self.archive = Archive(self.archive.res)
        for i in drones:
            i.parent_idx = None
            self.archive.insert(i)

    def state(self) -> dict:
        # what a checkpoint keeps
        return {'archive': self.archive, 'gen': self.gen, 'arm_history': self.arm_history,
                'run_history': vars(self.run_history),
                'critic_accuracy': self.critic_accuracy,
                'settings': self.settings(), 'seed': (self.train_seed, self.eval_seed),
                'progress': self.progress, 'checks': self.checks}

    def load_state(self, data: dict, reset_difficulty=False):
        # reset_difficulty: keep the drones, gen and seeds, but restart the courses from the easiest stage
        # new checkpoints store only the archive + gen; old ones store the whole alg
        res = self.archive.res
        self.archive     = data['archive'] if 'archive' in data else data['alg'].archive
        self.archive.res = res
        for d in self.archive.pop():       # older checkpoints hold some 64-bit drones
            d.weights, d.biases = d.weights.astype(np.float32), d.biases.astype(np.float32)
        self.gen         = data['gen']     if 'gen'     in data else data['alg'].gen
        self.arm_history = data.get('arm_history', [])     # missing from older checkpoints
        self.critic_accuracy = data.get('critic_accuracy', [])
        self.run_history = RunHistory(self.gen - len(self.arm_history))
        if 'run_history' in data:
            vars(self.run_history).update(data['run_history'])
        else:       # an older checkpoint: start from the last generations it does have
            for gen in self.arm_history:
                self.run_history.add({k: gain for k, (_, _, gain) in gen.items()})

        seed = data['seed']
        if isinstance(seed, (int, np.integer)):     # the oldest checkpoints had a single seed
            seed = (seed, np.random.randint(0, 100))
        self.train_seed, self.eval_seed = int(seed[0]), int(seed[1])

        # checks that were still waiting. older checkpoints were saved after the test and before the re-score
        self.checks = list(data['checks']) if 'checks' in data else [
            c for c in self.checks_due() if c in ('rescore', 'rebuild')]
        if reset_difficulty:        # the saved scores come from the old difficulty
            if not {'rescore', 'rebuild'} & set(self.checks):
                self.checks.append('rescore')
        else:
            settings = data['settings']
            self.limit, self.length = settings['limit'], settings['length']
            self.perturbations = settings.get('perturbations', False)
            self.stage         = settings.get('curriculum_progress', 0)
            self.progress      = data.get('progress')

    def report(self) -> tuple:
        # what there is to tell about the last round: text for the log, and the function that makes
        # the live viewer's data (None after a check, which has nothing new to show)
        return self.round_log, None if self.was_check else self.live_view

    def live_view(self) -> tuple:
        # drones for the live viewer, their (row, col) on its 3x3 screen, and the alg's own stats
        featured, coords, _ = pick_featured(self.archive.indv)
        coverage = np.isfinite(self.archive.fit).mean()
        # add each arm's totals over the last ARM_WINDOW gens to its last-gen numbers
        arm_stats = {}
        for k, last in self.arm_stats.items():
            flown, got_in, gain = (sum(gen.get(k, (0, 0, 0.0))[i] for gen in self.arm_history) for i in range(3))
            arm_stats[k] = {**last, 'flown': flown, 'got_in': got_in, 'gain': gain}
            if k == 'critic':
                arm_stats[k]['all_made'] = last['made'] * self.arm_size[k]    # with the drones that don't count
        stats = {'gen': int(self.gen), 'length': float(self.length), 'limit': float(self.limit),
                 'perturbations': bool(self.perturbations), 'seed': int(self.train_seed),
                 'best': float(np.max(self.archive.fit)), 'coverage': float(coverage),
                 'arms': arm_stats, 'arm_gens': len(self.arm_history),
                 'arm_run': {'start': self.run_history.start,
                             'gains': {k: [round(p.get(k, 0.0), 4) for p in self.run_history.points] for k in arm_stats}},
                 'critic_cap': self.arm_cap['critic'] // self.arm_size['critic']}   # in arms, one main drone each
        top = self.elites(top=1)
        if top:
            stats['best_arm'] = top[0].tag
        if self.critic_accuracy:
            stats['critic_accuracy'] = np.mean(self.critic_accuracy, axis=0).tolist()    # [actions, situations]
        return featured, coords, stats

    def generation_log(self, propose_stats, sim_stats, update_stats) -> str:
        best = update_stats['archive_best'] if update_stats['archive_best'] is not None else 0.0
        cov  = update_stats['coverage']
        disc = update_stats['discoveries']
        upd  = update_stats['updates']

        ps = propose_stats
        active_str = f"active {ps['active']}  " + '  '.join(f"{k} {v}" for k, v in ps.items() if k != 'active')
        score_str  = ' | '.join(f"{k} {v:>6.2f}" for k, v in update_stats['bandit_score'].items())

        return (f"  propose:    {active_str}\n"
                f"  sim:        fit_mean {sim_stats['fit_mean']:>6.3f} | fit_max {sim_stats['fit_max']:>6.3f}\n"
                f"  update:     coverage {cov:>4.2f} | discoveries {disc:>4d} | updates {upd:>4d} | best {best:>6.3f}\n"
                f"              improvement: {score_str}\n"
                f"  curriculum: length {self.length:>5.2f} | limit {self.limit:>5.2f} | progress {self.stage} | "
                f"perturbations {self.perturbations} | train_seed {self.train_seed} | eval_seed {self.eval_seed}")

    def finish(self):
        # training ended: show the archive
        import matplotlib.pyplot as plt
        occ_mask = self.archive.fit > -np.inf
        extent   = [self.archive.xrange[0], self.archive.xrange[1],
                    self.archive.yrange[0], self.archive.yrange[1]]

        fail_success = np.log10((self.archive.failed + 1) / (self.archive.successes + 1))

        panels = [
            ('fitness',       self.archive.fit,  'viridis'),
            ('log curiosity', self.archive.curi, 'magma'),
            ('improvement',   self.archive.impr, 'plasma'),
            ('fail/success',  fail_success,     'inferno'),
        ]

        fig, axes = plt.subplots(2, 2, figsize=(9, 9))
        axes = axes.flatten()
        for ax, (label, data, cmap) in zip(axes, panels):
            display = np.where(occ_mask, data, np.nan)
            im = ax.imshow(display.T, origin='lower', aspect='auto', cmap=cmap, extent=extent) # type: ignore
            ax.set_box_aspect(1)
            plt.colorbar(im, ax=ax, label=label)
            ax.set_xlabel('mean gimbal angle (rad)')
            ax.set_ylabel('activation variance')
            ax.set_title(f'{label} — gen {self.gen}')

        plt.subplots_adjust(left=0.08, right=0.96, top=0.93, bottom=0.08, hspace=0.45, wspace=0.3)
        plt.savefig('archive_heatmap.png', dpi=150)
        plt.show()

def load_alg(path) -> tuple:
    # reconstruct a fresh algorithm with the saved archive + gen restored, at the
    # archive's own resolution. for viz/diagnostic scripts that just want the
    # checkpoint's state without forcing a resolution.
    data = checkpoint.load(path)
    archive = data['archive'] if 'archive' in data else data['alg'].archive
    alg = algorithm(archive.res)
    alg.load_state(data)
    return alg, alg.settings(), (alg.train_seed, alg.eval_seed)

import signal as _signal
def _worker_init():
    _signal.signal(_signal.SIGINT, _signal.SIG_IGN)
