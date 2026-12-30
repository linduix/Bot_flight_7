import torch
import torch.nn as nn
import copy
from modules.individual import Individual
from typing import TYPE_CHECKING
import tomllib
from modules.simulation.sim1 import CRITIC_EXTRAS

if TYPE_CHECKING:    # only the editor reads this, so mapElites and critic don't import each other in a circle
    from modules.evo_alg.mapElites import ReplayBuffer

STATE  = 27 + CRITIC_EXTRAS    # the drone's inputs plus the values only the critic sees
INPUTS = STATE + 4             # and the action
VERSION = 2                    # raise when the meaning of the inputs changes, so older critic files aren't used

# typical spread of each input, measured on good drones. dividing by it puts them all on one scale:
# acceleration (8.5) and spin (3.5) used to drown out the actions (0.3 to 0.6)
SCALE = [0.6, 0.6, 0.6, 0.65, 0.12, 0.4, 0.7, 0.7, 0.45, 0.7, 0.7, 8.5, 0.65, 0.7, 0.3, 0.6, 0.7, 0.25, 0.55, 0.55,
         0.5, 0.4, 3.5, 0.26, 0.26, 0.24, 0.24,     # the drone's 27 inputs
         0.3, 0.3, 0.3, 0.3,                        # touch clock, track, effort, course length
         0.27, 0.27, 0.6, 0.6]                      # actions

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(INPUTS, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )
        self.register_buffer('scale', torch.tensor(SCALE), persistent=False)

    def forward(self, x): # Size 35
        # input description: current state 0-30 (drone inputs 0-26, extras 27-30), current action 31-34
        # outputs: expected reward for episode | shape 256, 1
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


class Critic():
    def __init__(self, path: str|None = None) -> None:
        with open('config.toml', 'rb') as f:
            conf = tomllib.load(f)['critic']
        self.mu = conf['discount'] ** conf['row_ticks']    # one row covers row_ticks ticks

        self.net = Net()
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=1e-3)
        if path:
            data = torch.load(path)
            if data.get('version') == VERSION:
                self.net.load_state_dict(data['net'])
                self.optimizer.load_state_dict(data['opt'])
            else:
                print(f'{path} was made for older critic inputs: starting with a new critic', flush=True)

        self.slow: Net = copy.deepcopy(self.net)

    def save(self, path):
        torch.save({
            "net": self.net.state_dict(),
            "opt": self.optimizer.state_dict(),
            "version": VERSION,
        }, path)

    def learn(self, buffer):
        # buffer shape: n rows, 72 columns
        # buffer description: current state 0-30, current action 31-34, reward 35, next state 36-66, crashed 67,
        #                     the drone's own next action 68-71 (before any nudge)
        inputs = buffer[:, 0:35]
        reward = buffer[:, 35:36]
        nextState = buffer[:, 36:67]
        crashed = buffer[:, 67:68]
        nextAction = buffer[:, 68:72]

        # no_grad: y is a fixed answer to aim at, so nothing in here gets trained
        with torch.no_grad():
            nextInputs = torch.cat([nextState, nextAction], dim=1) # join columns: n rows, 35 columns
            y = reward + self.slow.forward(nextInputs) * self.mu * (1-crashed)

        predictions = self.net.forward(inputs)
        loss = ((predictions - y)**2).mean()

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # step the slow critic
        with torch.no_grad():
            for s, n in zip(self.slow.parameters(), self.net.parameters()):
                s.lerp_(n, 0.005)

    def train(self, drones: list[Individual], buffer: 'ReplayBuffer'):
        with open('config.toml', 'rb') as f:
            layers = tomllib.load(f)['network']['layers']
        layer_sizes = []
        for i in range(len(layers) - 1):
            layer_sizes.append((layers[i+1], layers[i]))    # (outputs, inputs)

        for d in drones:
            net = _drone_net()

            pointer_w = 0
            pointer_b = 0
            for i in range(len(layers) - 1):
                # Reconstruct the drones network as pytorch nn
                nextW = pointer_w + (layers[i] * layers[i+1])
                weights = d.weights[pointer_w : nextW].reshape(layer_sizes[i])
                pointer_w = nextW

                nextB = pointer_b + layers[i+1]    # one bias per output
                biases = d.biases[pointer_b : nextB]
                pointer_b = nextB

                # 2*i: the Linear layers sit at 0, 2, 4, 6, with a LeakyReLU between each
                with torch.no_grad():
                    net.layers[2*i].weight.copy_(torch.from_numpy(weights))
                    net.layers[2*i].bias.copy_(torch.from_numpy(biases))

            opt = torch.optim.Adam(net.parameters(), lr=1e-4)

            for _ in range(5):
                # training step for drone
                sample = torch.from_numpy(buffer.sample(256))

                state = sample[:, 0:STATE]

                actions = net.forward(state[:, 0:27])    # the drone doesn't see the extras
                scores = self.net.forward(torch.cat([state, actions], dim=1))
                # optimizer minimizes loss, so loss will be the mean score for the actions but negative
                # which should make optimizer maximise rewards
                loss = -scores.mean()

                opt.zero_grad()
                loss.backward()
                opt.step()

            # copy the trained weights back into the drone as flat NumPy, same layout as before
            linears = net.layers[::2]    # every second layer, skipping the LeakyReLUs
            d.weights = torch.cat([l.weight.detach().flatten() for l in linears]).numpy()
            d.biases  = torch.cat([l.bias.detach() for l in linears]).numpy()

        return drones
