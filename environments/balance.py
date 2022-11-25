import math
import random
import numpy as np
import gymnasium as gym

from gymnasium import spaces

import util

status_enum = util.enum('Left', 'Right')

sLeft = status_enum.Left
sRight = status_enum.Right

class Balance(gym.Env):

    def __init__(self, cfg = None) -> None:
        super().__init__()
        assert(cfg)

        self.id                 = cfg.id
        self.num_actions        = cfg.n_actions
        self.delta              = cfg.delta
        self.n_steps            = cfg.n_steps
        self.t_params           = cfg.t_params
        self.episode_length     = cfg.episode_length
        self.N                  = cfg.N

        assert(self.N > 1000), "Population size too small"
        assert(self.delta > 0.01), "Balance sensitivity too small"

        # Initialize
        self.state              = self.init_state()
        self.action_map         = self.init_action(self.num_actions)
        self.t                  = 0
        self.counter            = 0
        self.action_space       = spaces.Discrete(self.num_actions)
        self.observation_space  = spaces.Box(low = 0.0, high = 1.0, shape = (2,), dtype = np.float32)

    def init_state(self):
        p = self.np_random.uniform(low=0.3, high=0.7)
        state = np.array([int(p*self.N), self.N - int(p*self.N)], dtype=np.float32)
        return state
    
    def init_actions(self, num_actions):
        # delta \geq 0.01, N > 1000 => delta_N >= 10
        delta_N = int(self.delta * self.N) 

        action_map = {}
        count = 0
        for p in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 2, 4, 6, 8, 10]:
            a = int(delta_N * p)
            action_map[count] = a
            count += 1

        return action_map

    def step(self, action):
        a = self.decode_action(action)
        s = self.transition_state(a)
        reward = 0.0
        if abs(s[0] - s[1]) > (self.delta*self.N):
            reward = -1.0
            self.counter += 1
        else:
            reward = 1.0
            self.counter = 0

        done = self.is_terminal(s)
        trunc = self.t >= self.episode_length

        obs = self.generate_observation(s)
        self.t += 1
        return obs, reward, done, trunc, None

    def reset(self):
        self.state = self.init_state()
        obs = self.generate_observation(self.state)
        self.t = 0
        self.counter = 0
        return obs, None

    def render(self):
        pass

    def is_terminal(self, state):
        return self.counter > self.n_steps

    def transition_state(self, action):
        beta, gamma = self.t_params

        # Transition counts
        a2b = self.np_random.binomial(self.state[0], beta)
        b2a = self.np_random.binomial(self.state[1], gamma)

        # Update state
        state_new = np.zeros(2)
        state_new[0] = self.state[0] - a2b + b2a
        state_new[1] = self.state[1] - b2a + a2b
        assert(np.sum(state_new) == self.N)
        self.state = state_new

        return self.state

    def observation_dimensions(self):
        return 2

    def generate_observation(self, state):
        obs = state / self.N
        return obs
    
    def generate_reward(self, state, action):
        if abs(state[0] - state[1]) > (self.delta*self.N):
            reward = -1.0
        else:
            reward = 1.0
        return reward

    def decode_action(self, action):
        return self.action_map[action]





