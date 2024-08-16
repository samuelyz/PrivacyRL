# Implementation for a simple RNN-based DQN agent.
import numpy as np
import math
import random

from agents.replay_buffer import POTransition, SeqReplayBuffer

import torch
import torch.nn as nn
import torch.optim as optim
import torch.functional as F


class ADRQN(nn.Module):

    def __init__(
        self,
        obs_size,
        n_actions,
        embedding_size
    ) -> None:
        super(ADRQN, self).__init__()

        self.n_actions = n_actions
        self.embedding_size = embedding_size

        self.action_encoder = nn.Linear(n_actions, embedding_size)
        self.obs_encoder = nn.Sequential(
            nn.Linear(obs_size, 8),
            nn.ReLU(),
            nn.Linear(8, embedding_size),
            nn.ReLU()
        )

        self.lstm = nn.LSTM(input_size = 2 * embedding_size, hidden_size = 32, batch_first = True)
        self.out_ = nn.Linear(64, n_actions)

    def forward(self, observation, action, hidden):
        actions = self.action_encoder(action)
        observations = self.obs_encoder(observation)
        lstm_input = torch.cat([observations, actions], dim = -1)
        lstm_out, hidden_out = self.lstm(lstm_input, hidden)

        q_values = self.out_(lstm_out)
        return q_values, hidden_out
    

class ADRQNAgent():

    def __init__(self, cfg) -> None:
        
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

        self.policy_net = ADRQN(cfg.inputs, cfg.n_actions, 16).to(self.device)
        self.target_net = ADRQN(cfg.inputs, cfg.n_actions, 16)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.buffer = SeqReplayBuffer(cfg.buffer_size, cfg.seq_len)
        self.criterion = nn.SmoothL1Loss()
        self.optimizer = optim.RMSprop(self.policy_net.parameters())

    def policy(self, observation, last_action, hidden):
        self.policy_net.eval()
        if self.rng.random() > self.epsilon:
            self.explored = False
            with torch.no_grad():
                a = torch.argmax(self.policy_net(observation, last_action), hidden).view(1,1)
        else:
            self.explored = True
            a = torch.tensor([[random.randrange(self.n_actions)]]).to(self.device)

        self.age += 1
        self._update_explore_rate()
        a = a.to(self.device)
        return a
    
    def _update_explore_rate(self):
        self.epsilon = self.EPS_END + (self.EPS_START - self.EPS_END) * math.exp(-1. * self.age / self.EPS_DECAY)


    def optimize(self):
        self.policy_net.train()
        if self.buffer.nsamples < self.BATCH_SIZE:
            return
        
        last_actions, last_observations, actions, observations, rewards = self.buffer.sample(self.BATCH_SIZE)
        last_actions = last_actions.to(self.device)
        last_observations = last_observations.to(self.device)
        actions = actions.to(self.device)
        observations = observations.to(self.device)
        rewards = rewards.to(self.device)

        Q_, _ = self.policy_net.forward(last_observations, F.one_hot(last_actions, self.n_actions).float())
        Q_ = torch.gather(Q_, -1, actions.unsqueeze(-1)).squeeze(-1)
        Q_predict, _ = self.target_net.forward(observations, F.one_hot(actions, self.n_actions).float())
        expected_Q = rewards + (self.GAMMA * torch.max(Q_predict, dim = -1)[0])

        loss = self.criterion(Q_, expected_Q.detach())
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss.item()
    
    def store_transition(self, *args):
        self.buffer.push(*args)

    
    def update_target(self):
        if self.age % self.TARGET_UPDATE == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())
