import numpy as np

from agents.dqn import DQN
from agents.replay_buffer import ReplayBuffer

import torch
import torch.optim as optim

class DQNAgent():

    def __init__(self, cfg):
        
        self.BATCH_SIZE      = cfg.batch_size
        self.GAMMA           = cfg.discount
        self.EPS_END         = cfg.base_rate
        self.EPS_DECAY       = cfg.decay
        self.TARGET_UPDATE   = cfg.target_update
        self.device          = cfg.device

        self.age = 0
        self.rng = np.random.default_rng()
        self.epsilon         = cfg.explore_rate
        self.n_actions       = cfg.n_actions

        self.policy_net = DQN(cfg.inputs, cfg.hidden, cfg.outputs)
        self.target_net = DQN(cfg.inputs, cfg.hidden, cfg.outputs)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.buffer = ReplayBuffer(cfg.buffer_size)
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=cfg.lr)

    
    def policy(self, state):
        if self.rng.random() > self.epsilon:
            with torch.no_grad():
                a = torch.argmax(self.policy_net(state)).view(1,1)
        else:
            a = torch.tensor([[self.rng.randrange(self.n_actions)]])

        a = a.to(self.device)
        return a


    # aka optimize
    def train(self):
        pass