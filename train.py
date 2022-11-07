import random
import math

from agents.dqn import DQN
from agents.replay_buffer import ReplayBuffer

import torch
import torch.optim as optim



def train_dqn(env, options):
    BATCH_SIZE      = options['batch-size']
    GAMMA           = options['discount']
    EPS_START       = options['explore-rate']
    EPS_END         = options['min-explore-rate']
    EPS_DECAY       = options['decay-factor']
    TARGET_UPDATE   = options['target-update']

    device          = options['device']

    input_dim = env.observation_dimensions()
    num_actions = env.action_space.n


    policy_net = DQN(input_dim, num_actions, num_actions).to(device)
    target_net = DQN(input_dim, num_actions, num_actions).to(device)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = optim.RMSprop(policy_net.parameters())
    memory = ReplayBuffer(10000)


    def eps_greedy(state, t):
        sample = random.random()
        eps_threshold = EPS_END + (EPS_START - EPS_END) * math.exp(-1. * t / EPS_DECAY)

        if sample > eps_threshold:
            with torch.no_grad():
                return policy_net(state).max(1)[1].view(-1, 1)
        else:
            return torch.tensor([[random.randrange(num_actions)]], device=device)

    def optimize_model():
        if len(memory) < BATCH_SIZE:
            return

        transitions = memory.sample(BATCH_SIZE)
        batch = Transition()