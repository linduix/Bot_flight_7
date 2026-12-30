from __future__ import annotations
from typing import TYPE_CHECKING
from cmaes import SepCMA
if TYPE_CHECKING:
    from modules.evo_alg.mapElites import Archive, ReplayBuffer
    from modules.evo_alg.critic import Critic

from modules.individual import Individual
from modules.evo_alg.critic import train
import numpy as np
import tomllib

def random(archive: Archive, qty) -> list[Individual]:
    children = []

    with open('config.toml', 'rb') as f:
        config = tomllib.load(f)

    total_weights = []
    total_biases  = 0
    stdevs = []
    shape = config['network']['layers']
    for i in range(len(shape)-1):
        total_weights.append(shape[i] * shape[i+1])
        stdevs.append(np.sqrt(2 / shape[i]))
        total_biases += shape[i+1]

    for _ in range(qty):
        w = np.array([])
        for weights, s in zip(total_weights, stdevs):
            w = np.append(w, np.random.normal(0, s, weights))

        weights = w.astype(np.float32)
        biases  = np.zeros(total_biases).astype(np.float32)

        child   = Individual('random', weights=weights, biases=biases, parent_idx=None)
        children.append(child)

    return children

# Explorer
def gaussian(archive: Archive, qty) -> list[Individual]:
    std = 0.3
    rng = np.random.default_rng()

    # weight by curiosity (for exploration)
    # using softmax formula
    Temp = 0.9
    w = archive.curi
    w_stable = w - w.max()
    probs = np.exp(w_stable / Temp).ravel()
    probs[archive.fit.ravel() == -np.inf] = 0.0
    assert(probs.sum() > 0)
    probs /= probs.sum()

    # randomly choose idx from occupied coordinates
    choices = rng.choice(len(probs), size=qty, p=probs)
    row, col = np.unravel_index(choices, shape=w.shape)

    children = []
    for i, j in zip(row, col):
        indv: Individual = archive.get(i, j)
        # mutate weights
        weights = indv.weights + rng.standard_normal(size=indv.weights.size, dtype=np.float32) * std
        biases  = indv.biases  + rng.standard_normal(size=indv.biases.size , dtype=np.float32) * std
        # make child
        child   = Individual('gaussian', weights=weights, biases=biases, parent_idx=(i, j))
        children.append(child)

    return(children)

# Exploiter
def iso(archive: Archive, qty) -> list[Individual]:
    rng = np.random.default_rng()
    children = []

    # calculate weights by improvement (for exploitation)
    Temp = 0.9
    w = archive.impr
    w_stable = w - w.max()
    probs = np.exp(w_stable / Temp).ravel()
    probs[archive.fit.ravel() == -np.inf] = 0.0
    assert(probs.sum() > 0)
    probs /= probs.sum()

    chosen_idx = rng.choice(probs.size, size=qty, p=probs)   # choose idx based on weight
    pa_r, pa_c = np.unravel_index(chosen_idx, shape=w.shape) # turn flat idx to matrix coords

    # get coords of all occupied
    occupied = np.argwhere(archive.fit > -np.inf)

    for row, col in zip(pa_r, pa_c):
        # get parent a
        pa: Individual = archive.get(row, col)
        # get the distances from parent a
        diff = occupied - np.array([row, col])
        dist = np.linalg.norm(diff, axis=1)
        self_mask = dist == 0

        # weight the rest by distance, closer is better
        b_weights = 1 / (1 + dist ** 1.2)
        b_weights[self_mask] = 0
        assert(b_weights.sum() > 0)
        b_probs   = b_weights / b_weights.sum()

        # get parent b
        chosen_idx = rng.choice(b_probs.size, p=b_probs)
        pb_r, pb_c = occupied[chosen_idx]
        pb: Individual = archive.get(pb_r, pb_c)

        # child weight = pa weight + noise + lerp between parent a and b
        noise_strength = 0.01
        lerp_strength = 0.2
        t = rng.standard_normal()
        w_noise = rng.standard_normal(size=pa.weights.size, dtype=np.float32) * noise_strength
        b_noise = rng.standard_normal(size=pa.biases.size , dtype=np.float32) * noise_strength

        # comence lerping
        child_w = pa.weights + w_noise + (pb.weights - pa.weights) * t * lerp_strength
        child_b = pa.biases  + b_noise + (pb.biases  - pa.biases ) * t * lerp_strength

        child = Individual('iso', weights=child_w, biases=child_b, parent_idx=(row, col))

        children.append(child)

    return children

class cma_fit():
    # class-level defaults so checkpoints pickled before these fields existed
    # fall back to them on unpickle (instance __dict__ is restored, __init__ is
    # not called). lets old MAP_Checkpoint.pkl resume without migration.
    step_norm = 0.4
    restart_reason = 'init'
    lag_count = 0
    tag = 'cma_fit'
    kill = False
    stateful = True

    def __init__(self, step_norm=0.4) -> None:
        # target aggregate displacement of a sample from the seed; per-dim sigma
        # is derived from this and the genome dimension at reset, so the spread
        # stays constant regardless of network size (sigma = step_norm / sqrt(n)).
        self.step_norm = step_norm
        self.sigma = step_norm

        # dummy variables
        self.n_weights = 0
        self.cma     = SepCMA(mean=np.zeros(2), sigma=self.sigma)
        self.pop     = np.inf

        self.buffer  = []
        self.restart = True
        self.restart_reason = 'init'
        self.lag_count = 0


    def ask(self, archive: Archive, qty) -> list[Individual]:
        if self.restart:
            self._reset(archive, qty)
            self.restart = False

        children = []
        for _ in range(qty):
            g = self.cma.ask()
            w = g[:self.n_weights].astype(np.float32)
            b = g[self.n_weights:].astype(np.float32)
            child = Individual(self.tag, w, b, None)
            children.append(child)

        return children

    def _add_to_buffer(self, individuals: list[Individual]):
        for i in individuals:
            g = np.concatenate([i.weights, i.biases])
            assert i.fitness is not None, 'fitness is None in cma.tell'
            self.buffer.append((g, i.fitness))

    def tell(self, individuals: list[Individual], archive: Archive):
        own = [i for i in individuals if i.tag == self.tag and i.fitness is not None]
        self._add_to_buffer(own)

        if len(self.buffer) >= self.pop:
            # take one population; sampling order is fitness-independent so the
            # first pop is an unbiased draw. discard the rest: any leftover was
            # sampled from this same pre-tell distribution and would be stale
            # against the updated mean/covariance on the next ask.
            batch = self.buffer[:self.pop] #type:ignore
            self.buffer = []
            self.cma.tell([(g, -f) for g, f in batch])

        if self.cma.should_stop():
            self.kill = True
            self.restart = True
            self.restart_reason = 'should_stop'

        # stale-seed restart: the seed is anchored on an old base that the rest of
        # the archive (iso/gaussian) has already surpassed. measured RELATIVE to the
        # current archive: stale when the arm's mean children can't clear the 15th
        # percentile of archive fitness for a window of gens. a still-competitive
        # seed (even one improving slowly) never trips; true convergence -> should_stop.
        if own:
            finite = archive.fit[np.isfinite(archive.fit)]
            if finite.size:
                bar = np.quantile(finite, 0.15)
                batch_mean = float(np.mean([i.fitness for i in own]))  # type:ignore
                if batch_mean < bar:
                    self.lag_count += 1
                else:
                    self.lag_count = 0
                if self.lag_count >= 10:
                    self.restart = True
                    self.restart_reason = 'stale_seed'
                    self.lag_count = 0

    def _reset(self, archive: Archive, pop_size):
        chosen: Individual = self._select_seed(archive)

        # create new cma instance; scale per-dim sigma to genome dimension.
        # fix CMA population to the emitter batch size so every ask() produces
        # exactly one CMA generation and every batch's feedback fills exactly one
        # tell -- no buffering across gens.
        base = np.concat([chosen.weights, chosen.biases])
        self.sigma  = self.step_norm / np.sqrt(len(base))
        self.cma    = SepCMA(mean=base, sigma=self.sigma, population_size=pop_size)
        self.buffer = []
        self.pop    = self.cma.population_size
        self.n_weights = len(chosen.weights)
        self.lag_count = 0

    def _select_seed(self, archive):
        # uniform pick among all occupied cells
        occupied = np.argwhere(np.isfinite(archive.fit))
        r, c = occupied[np.random.randint(len(occupied))]
        chosen: Individual = archive.indv[r, c] # type: ignore

        return chosen

class cma_improv(cma_fit):
    tag = 'cma_improv'

    def __init__(self, step_norm=0.4) -> None:
        super().__init__(step_norm)

    def _add_to_buffer(self, individuals: list[Individual]):
        for i in individuals:
            g = np.concatenate([i.weights, i.biases])
            self.buffer.append((g, i.improv))

class critic():
    tag = 'critic'
    stateful = True
    kill = False    # set True to end the arm early
    CHECK = 5       # generations between checks against the best version

    def __init__(self, critics: list[Critic], buffer: ReplayBuffer, archive: Archive, cells: list[tuple[int, int]]) -> None:
        self.critics = critics    # the two shared critics
        self.buffer  = buffer     # flight records to train on

        # pick a random drone from the free cells, and remember the cell so no other critic arm takes it
        self.cell = cells[np.random.default_rng().integers(len(cells))]
        self.best = self._copy(archive.get(*self.cell))   # best version so far
        self.main = self._copy(self.best)                 # the version being trained
        self.gaps = []    # main's score minus best's, one per generation since the last check

    def _copy(self, d: Individual, explore=(0.0, 0.0, 0.0, 0.0)) -> Individual:
        # own copy of the weights, so training never changes a drone that sits in the archive
        return Individual(self.tag, d.weights.astype(np.float32), d.biases.astype(np.float32), None, explore=explore)

    def ask(self, archive: Archive, qty) -> list[Individual]:
        # the main drone, its best version so far on the same courses, and copies of the main drone that fly
        # with nudged actions to give the critic something to learn from.
        # nudges are 5 to 10% of each action's range: thrust spans 1 (0 to 1), gimbal rate spans 2 (-1 to 1)
        sizes = np.linspace(0.05, 0.10, qty - 2)
        best  = self._copy(self.best)
        best.reference = True
        return [self._copy(self.main), best] + [self._copy(self.main, (s, s, 2*s, 2*s)) for s in sizes.tolist()]

    def tell(self, individuals: list[Individual], archive: Archive):
        # every CHECK generations: keep the training if main beat best on average, else go back to best.
        # both fly the same courses, and one bad generation alone doesn't decide it.
        # returns that check's result: 1 training helped, -1 it hurt, 0 no difference, None = no check this time.
        result = None
        main, best = sorted(individuals, key=lambda i: i.reference)
        self.gaps.append(main.fitness - best.fitness)
        if len(self.gaps) >= self.CHECK:
            result = int(np.sign(np.mean(self.gaps)))
            if result > 0:
                self.best = self._copy(main)
            else:
                self.main = self._copy(self.best)
            self.gaps = []
        # the next ask() makes fresh explorers from the trained drone
        self.main = train(self.critics, [self.main], self.buffer)[0]
        return result

class stateless_wrapper(object):
    def __init__(self, func) -> None:
        self.func = func
        self.stateful = False
        self.tag = func.__name__

    def ask(self, archive, qty):
        return self.func(archive, qty)
