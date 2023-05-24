import numpy as np
import math
import random

from agents.dqn import DQN
from agents.replay_buffer import Transition, ReplayBuffer

import torch
import torch.nn as nn
import torch.optim as optim

class DQNAgent():

    def __init__(self, cfg):
        self.cfg             = cfg
        self.BATCH_SIZE      = cfg.batch_size
        self.GAMMA           = cfg.discount
        self.EPS_START       = cfg.explore_rate
        self.EPS_END         = cfg.base_rate
        self.EPS_DECAY       = cfg.decay
        self.TARGET_UPDATE   = cfg.target_update
        self.device          = cfg.device

        self.age = 0
        self.rng = np.random.default_rng()
        self.epsilon         = cfg.explore_rate
        self.n_actions       = cfg.n_actions
        self.explored        = False

        self.policy_net = DQN(cfg.inputs, cfg.hidden, cfg.n_actions).to(self.device)
        self.target_net = DQN(cfg.inputs, cfg.hidden, cfg.n_actions).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.buffer = ReplayBuffer(cfg.buffer_size)
        self.criterion = nn.SmoothL1Loss()
        self.optimizer = optim.RMSprop(self.policy_net.parameters())

    def policy(self, state):
        self.policy_net.eval()
        if self.rng.random() > self.epsilon:
            self.explored = False
            with torch.no_grad():
                a = torch.argmax(self.policy_net(state)).view(1,1)
        else:
            self.explored = True
            a = torch.tensor([[random.randrange(self.n_actions)]]).to(self.device)

        self.age += 1
        self._update_explore_rate()
        a = a.to(self.device)
        return a

    def _update_explore_rate(self):
        self.epsilon = self.EPS_END + (self.EPS_START - self.EPS_END) * math.exp(-1. * self.age / self.EPS_DECAY)

    # aka optimize
    def optimize(self):
        self.policy_net.train()
        if len(self.buffer) < self.BATCH_SIZE:
            return
        
        transitions = self.buffer.sample(self.BATCH_SIZE)
        batch = Transition(*zip(*transitions))

        non_final_mask = torch.tensor(tuple(map(lambda s: s is not None,
                                            batch.next_state)), device=self.device, dtype=torch.bool)
        non_final_next_states = torch.cat([s for s in batch.next_state
                                                    if s is not None]).to(self.device)

        state_batch = torch.cat(batch.state).to(self.device) #, dtype=torch.float32
        action_batch = torch.cat(batch.action).to(self.device)
        reward_batch = torch.cat(batch.reward).to(self.device)

        state_action_values = self.policy_net(state_batch).gather(1, action_batch)

        next_state_values = torch.zeros(self.BATCH_SIZE, device=self.device)
        next_state_values[non_final_mask] = self.target_net(non_final_next_states).max(1)[0].detach()
        expected_state_action_values = (next_state_values * self.GAMMA) + reward_batch

        loss = self.criterion(state_action_values, expected_state_action_values.unsqueeze(1))

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss.item()

    def store_transition(self, *args):
        self.buffer.push(*args)

    
    def update_target(self):
        if self.age % self.TARGET_UPDATE == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

    def save(self, path):
        data = {
            'age' : self.age,
            'epsilon' : self.epsilon,
            'policy_state_dict': self.policy_net.state_dict(),
            'target_state_dict': self.target_net.state_dict(),
            'optim_state_dict': self.optimizer.state_dict()
        }
        torch.save(data, path)

    def load(self, path):
        checkpoint = torch.load(path, map_location=self.device)
        self.age = checkpoint['age']
        self.epsilon = checkpoint['epsilon']
        self.policy_net.load_state_dict(checkpoint['policy_state_dict'])
        self.target_net.load_state_dict(checkpoint['target_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optim_state_dict'])
