import torch
import torch.nn as nn
import numpy as np
import copy
import os
from modules.individual import Individual
from typing import TYPE_CHECKING
import tomllib
from modules.simulation.rig_map import CRITIC_EXTRAS

if TYPE_CHECKING:    # only the editor reads this, so mapElites and critic don't import each other in a circle
    from modules.evo_alg.mapElites import ReplayBuffer

# the networks are so small that splitting the math over threads costs more than it saves
torch.set_num_threads(1)

STATE  = 27 + CRITIC_EXTRAS    # the drone's inputs plus the values only the critic sees
INPUTS = STATE + 4             # and the action
VERSION = 3                    # raise when the inputs or the file layout change, so older critic files aren't used

# typical spread of each input, measured on good drones. dividing by it puts them all on one scale:
# acceleration (8.5) and spin (3.5) used to drown out the actions (0.3 to 0.6)
SCALE = [0.6, 0.6, 0.6, 0.65, 0.12, 0.4, 0.7, 0.7, 0.45, 0.7, 0.7, 8.5, 0.65, 0.7, 0.3, 0.6, 0.7, 0.25, 0.55, 0.55,
         0.5, 0.4, 3.5, 0.26, 0.26, 0.24, 0.24,     # the drone's 27 inputs
         0.3, 0.3, 0.3, 0.3,                        # touch clock, track, effort, course length
         0.27, 0.27, 0.6, 0.6]                      # actions

# the actions: thrusts go from 0 to 1, gimbal rates from -1 to 1
ACTION_MIN = torch.tensor([0., 0., -1., -1.])
ACTION_MAX = torch.tensor([1., 1.,  1.,  1.])
HALF_RANGE = (ACTION_MAX - ACTION_MIN) / 2

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(INPUTS, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )
        self.register_buffer('scale', torch.tensor(SCALE), persistent=False)

    def forward(self, x): # Size 35
        # input description: current state 0-30 (drone inputs 0-26, extras 27-30), current action 31-34
        # outputs: expected reward for episode | shape n, 1
        return self.layers(x / self.scale)

class _drone_net(nn.Module):
    def __init__(self):
        super().__init__()
        with open('config.toml', 'rb') as f:
            layers = tomllib.load(f)['network']['layers']
            self.output = layers[-1]

        parts = []
        for inp, out in zip(layers[:-1], layers[1:]):
            parts.append(nn.Linear(inp, out))
            parts.append(nn.LeakyReLU(0.01))
        parts.pop()    # no LeakyReLU after the last layer

        self.layers = nn.Sequential(*parts)

    def forward(self, x): # Size drone inputs
        x = self.layers(x)
        # same as the NumPy brain: sigmoid on the 2 thrusts, tanh on the 2 angles
        return torch.cat([torch.sigmoid(x[:, :2]), torch.tanh(x[:, 2:])], dim=1)


def load_brain(d: Individual) -> _drone_net:
    # rebuild a drone's flat NumPy weights as a pytorch net
    net = _drone_net()
    pointer_w = 0
    pointer_b = 0
    with torch.no_grad():
        for l in net.layers[::2]:    # every second layer, skipping the LeakyReLUs
            nextW = pointer_w + l.weight.numel()
            l.weight.copy_(torch.from_numpy(d.weights[pointer_w : nextW]).reshape(l.weight.shape))
            pointer_w = nextW

            nextB = pointer_b + l.bias.numel()    # one bias per output
            l.bias.copy_(torch.from_numpy(d.biases[pointer_b : nextB]))
            pointer_b = nextB
    return net


class Critic():
    """One critic: its network, the slow copy that rates the next state, and its optimizer."""
    def __init__(self) -> None:
        self.net = Net()
        self.slow: Net = copy.deepcopy(self.net)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=1e-3, fused=True)

    def state(self) -> dict:
        return {'net': self.net.state_dict(), 'slow': self.slow.state_dict(), 'opt': self.optimizer.state_dict()}

    def load_state(self, data: dict):
        self.net.load_state_dict(data['net'])
        self.slow.load_state_dict(data['slow'])
        self.optimizer.load_state_dict(data['opt'])
        for group in self.optimizer.param_groups:    # files saved before fused was used would turn it off
            group['fused'], group['foreach'] = True, False


def save_critics(path, critics: list[Critic]):
    # both in one file, swapped in at the end, so a stop halfway can't leave a broken or mixed pair
    torch.save({'critics': [c.state() for c in critics], 'version': VERSION}, path + '.tmp')
    os.replace(path + '.tmp', path)


def load_critics(path, critics: list[Critic]):
    # fills the critics from the file. they stay new if the file is from an older version
    data = torch.load(path)
    if data.get('version') == VERSION and len(data['critics']) == len(critics):
        for c, state in zip(critics, data['critics']):
            c.load_state(state)
    else:
        print(f'{path} was made by an older version: starting with new critics', flush=True)


def learn(critics: list[Critic], buffer: 'ReplayBuffer', pilots: list[Individual]):
    """Train the critics on past flights. The pilots are the drones the critic arms picked: whoever flew a row,
    its future is rated as if a pilot takes over at the end of it. They take turns, one step each."""
    with open('config.toml', 'rb') as f:
        conf = tomllib.load(f)['critic']
    mu     = conf['discount'] ** conf['row_ticks']    # one row covers row_ticks ticks
    brains = [load_brain(p) for p in pilots]

    for step in range(conf['learn_steps']):
        # rows: current state 0-30, current action 31-34, reward 35, next state 36-66, crashed 67
        rows      = torch.from_numpy(buffer.sample(256))
        inputs    = rows[:, 0:35]
        reward    = rows[:, 35:36]
        nextState = rows[:, 36:67]
        crashed   = rows[:, 67:68]

        # no_grad: y is a fixed answer to aim at, so nothing in here gets trained
        with torch.no_grad():
            nextAction = brains[step % len(brains)](nextState[:, 0:27])    # the drone doesn't see the extras
            # a little noise on that action, so a fake peak in the ratings isn't learned: similar actions
            # should get similar ratings
            noise = (torch.randn_like(nextAction) * 0.2).clamp(-0.5, 0.5) * HALF_RANGE
            nextAction = torch.minimum(torch.maximum(nextAction + noise, ACTION_MIN), ACTION_MAX)
            nextInputs = torch.cat([nextState, nextAction], dim=1)
            # the lower of the two ratings, so one critic's overconfidence isn't learned by both
            rating = torch.stack([c.slow(nextInputs) for c in critics]).amin(dim=0)
            y = reward + rating * mu * (1 - crashed)

        for c in critics:
            loss = ((c.net(inputs) - y)**2).mean()
            c.optimizer.zero_grad()
            loss.backward()
            c.optimizer.step()

            # step the slow critic
            with torch.no_grad():
                for s, n in zip(c.slow.parameters(), c.net.parameters()):
                    s.lerp_(n, 0.005)


def accuracy_flights(drones: list[Individual]) -> tuple[list[Individual], list]:
    """The flights accuracy() needs: (drones, [(seed, probe), ...]), to be flown once per seed.
    Each drone flies every course twice, the same until one moment. There one flight gets a small nudge on its action
    and the other the opposite nudge, and both fly on until later rewards barely count."""
    with open('config.toml', 'rb') as f:
        trials = tomllib.load(f)['trainer']['trials']
    rng    = np.random.default_rng()    # own generator, so checking doesn't change the training
    size   = np.array([0.075, 0.075, 0.15, 0.15], dtype=np.float32)[:, None]    # like the middle explorer
    drones = [drones[i] for i in rng.permutation(len(drones))[:24]]

    probes = []
    for tick in (50, 150, 250, 350):    # the moments, each on its own courses. training only uses seeds 0-99
        nudge = rng.standard_normal((len(drones), 4, trials), dtype=np.float32) * size
        probes.append((int(rng.integers(100, 2**31)), (tick, np.concatenate([nudge, -nudge]), 800)))
    return drones + drones, probes


def accuracy(critics: list[Critic], results: list) -> tuple[float, float]:
    """How good the critics' ratings are, against rewards that were really flown on courses they never learned from.
    results: what the rig measured on the flights from accuracy_flights(), one entry per seed. Returns:
      actions:    how often the flight they rate higher really got more, 0 to 1. guessing gets 0.5
      situations: correlation between their ratings and the real rewards. guessing gets 0"""
    # both flights of each pair side by side: (2, pairs)
    inputs, real, flying = (np.concatenate([np.stack(np.split(r[k], 2), axis=1) for r in results]) for k in range(3))
    inputs, real = (a.swapaxes(0, 1)[:, flying[:, 0]] for a in (inputs, real))
    with torch.no_grad():
        rating = torch.stack([c.net(torch.from_numpy(inputs)) for c in critics]).amin(dim=0)[..., 0].numpy()

    actions    = ((rating[0] > rating[1]) == (real[0] > real[1])).mean()
    situations = np.corrcoef(rating.mean(axis=0), real.mean(axis=0))[0, 1]
    return float(actions), float(situations)


def train(critics: list[Critic], drones: list[Individual], buffer: 'ReplayBuffer') -> list[Individual]:
    for d in drones:
        net = load_brain(d)
        opt = torch.optim.Adam(net.parameters(), lr=3e-4, fused=True)

        for _ in range(250):
            # training step for drone
            state = torch.from_numpy(buffer.sample(256))[:, 0:STATE]

            actions = net(state[:, 0:27])    # the drone doesn't see the extras
            inputs  = torch.cat([state, actions], dim=1)
            # both critics rate each action and the lower rating counts.
            # optimizer minimizes loss, so loss will be the mean rating but negative
            # which should make optimizer maximise rewards
            loss = -torch.stack([c.net(inputs) for c in critics]).amin(dim=0).mean()

            opt.zero_grad()
            loss.backward()
            opt.step()

        # copy the trained weights back into the drone as flat NumPy, same layout as before
        linears = net.layers[::2]    # every second layer, skipping the LeakyReLUs
        d.weights = torch.cat([l.weight.detach().flatten() for l in linears]).numpy()
        d.biases  = torch.cat([l.bias.detach() for l in linears]).numpy()

    return drones
