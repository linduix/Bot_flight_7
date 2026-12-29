import torch
import torch.nn as nn
import copy
from modules.individual import Individual
from typing import TYPE_CHECKING
import tomllib

if TYPE_CHECKING:    # only the editor reads this, so mapElites and critic don't import each other in a circle
    from modules.evo_alg.mapElites import ReplayBuffer

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(31, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )

    def forward(self, x): # Size 31
        # input description: current state 0-26, current action 27-30
        # outputs: expected reward for episode | shape 256, 1
        return self.layers(x)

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
        self.net = Net()
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=1e-3)
        if path:
            data = torch.load(path)
            self.net.load_state_dict(data['net'])
            self.optimizer.load_state_dict(data['opt'])

        self.slow: Net = copy.deepcopy(self.net)

    def save(self, path):
        torch.save({
            "net": self.net.state_dict(),
            "opt": self.optimizer.state_dict(),
        }, path)

    def learn(self, buffer, brain):
        # buffer shape: n rows, 60 columns
        # buffer description: current state 0-26, current action 27-30, reward 31, next state 32-58, crashed 59
        inputs = buffer[:, 0:31]
        reward = buffer[:, 31:32]
        nextState = buffer[:, 32:59]
        crashed = buffer[:, 59:60]
        mu = .99

        # no_grad: y is a fixed answer to aim at, so nothing in here gets trained
        with torch.no_grad():
            # brain.forward is NumPy, shape (drones, 27 inputs, n) -> (drones, 4 actions, n). brain holds one drone.
            # .T swaps rows and columns, [None] adds the drones axis, [0] takes it off again
            obs = nextState.numpy().T[None]
            nextAction = torch.from_numpy(brain.forward(obs)[0].T)

            nextInputs = torch.cat([nextState, nextAction], dim=1) # join columns: n rows, 31 columns
            y = reward + self.slow.forward(nextInputs) * mu *(1-crashed)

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

            opt = torch.optim.Adam(net.parameters(), lr=1e-3)

            for _ in range(50):
                # training step for drone
                sample = torch.from_numpy(buffer.sample(256))

                obs = sample[:, 0:27]

                actions = net.forward(obs)
                scores = self.net.forward(torch.cat([obs, actions], dim=1))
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
