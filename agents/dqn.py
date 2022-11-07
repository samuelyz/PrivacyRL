import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T


class DQN(nn.Module):

    def __init__(self, input, hidden_size, output, size = 3) -> None:
        super(DQN, self).__init__()

        layers = []
        for i in range(size):
            if i == 0:
                layers += [nn.Linear(input, hidden_size), nn.ReLU()]
            elif i < size - 1:
                layers += [nn.Linear(hidden_size, hidden_size), nn.ReLU()] 
            else:
                layers += [nn.Linear(hidden_size, output)]

        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)

