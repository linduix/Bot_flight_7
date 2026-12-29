import torch
import torch.nn as nn
import copy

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
        return self.layers(x)[:, 0:1]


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
        crashed = buffer[:, 59:60]
        reward = buffer[:, 31:32]
        nextState = buffer[:, 32:59]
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
