import random
from collections import namedtuple, deque
import numpy as np
import torch

Transition = namedtuple('Transition', ('state', 'action', 'next_state', 'reward'))

POTransition = namedtuple('POTransition', ('last_action', 'last_obs', 'action', 'observation', 'reward'))

class ReplayBuffer(object):
    """
    Replay buffer implemented as a Deque - once max size reached,
    new items push item out from other end.
    """
    def __init__(self, capacity):
        self.memory = deque([], maxlen = capacity)

    def push(self, *args):
        self.memory.append(Transition(*args))

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)
    

class SeqReplayBuffer(object):

    def __init__(self, capacity, L) -> None:
        self.capacity = capacity
        self.L = L
        self.memory = []
        self.counter = -1
        # self.filled = -1

    def push(self, *args):
        if self.counter < self.capacity - 1:
            self.counter += 1
            # if self.filled < self.capacity - 1:
            #     self.filled += 1
        else:
            self.counter = 0
        
        self.memory[self.counter] = POTransition(*args)

    def sample(self, batch_size):
        seq_len = self.L
        last_actions = []
        last_obs = []
        actions = []
        rewards = []
        obs = []

        for i in range(batch_size):
            if len(self.memory) - seq_len < 0:
                raise Exception()
            
            start_idx = np.random.randint(len(self.memory) - seq_len)
            la, lo, a, o, r = zip(*self.memory[start_idx:start_idx + seq_len])
            last_actions.append(list(la))
            last_obs.append(list(lo))
            actions.append(list(a))
            obs.append(list(o))
            rewards.append(list(r))

        return (torch.tensor(last_actions), 
               torch.tensor(last_obs, dtype=torch.float32), 
               torch.tensor(actions),
               torch.tensor(obs, dtype=torch.float32),
               torch.tensor(rewards, dtype=torch.float32))
    
    def nsamples(self):
        return max(0, len(self.memory) - self.L)