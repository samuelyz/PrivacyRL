import math
import random
import numpy as np
import cupy as cp
import gymnasium as gym
import torch
import networkx as nx

import os
import sys
sys.path.insert(0, os.getcwd())

import util

from gymnasium import spaces
from typing import Tuple, NewType

from environments.wrappers import *

status_enum = util.enum('Susceptible', 'Exposed', 'Infectious', 'Recovered')
action_enum = util.enum('DoNothing', 'Vaccinate', 'Quarantine')
obs_enum = util.enum('Negative', 'Positive', 'Unknown')


sSusceptible        = status_enum.Susceptible
sExposed            = status_enum.Exposed
sInfectious         = status_enum.Infectious
sRecovered          = status_enum.Recovered

oPositive           = obs_enum.Positive
oNegative           = obs_enum.Negative
oUnknown            = obs_enum.Unknown

aQuarantine         = action_enum.Quarantine
aVaccinate          = action_enum.Vaccinate
aDoNothing          = action_enum.DoNothing

torch.set_printoptions(precision=3, sci_mode=False)

class SEIR(gym.Env):

    def __init__(self, cfg = None) -> None:
        super().__init__()

        # Config settings
        assert(cfg)
        self.id                 = cfg.id
        self.num_actions        = cfg.n_actions

        assert(cfg.g_file.endswith('npz')), 'adj. matrix file must be .npz extension'
        container = np.load(cfg.g_file, allow_pickle = True)
        dat = [container[x].item() for x in container.files]
        self.A                  = dat[0]
        self.episode_length     = cfg.episode_length
        self.params             = cfg.parameters
        self.init_infectious    = cfg.init_infectious
        self.reset_method       = cfg.reset_method
        self.w                  = cfg.weighting
        self.N                  = self.A.shape[0]

        # Initialize
        self.state              = self.init_state()
        self.action_map         = self.init_actions(self.num_actions)
        self.t                  = 0
        self.action_space       = spaces.Discrete(self.num_actions)
        self.observation_space  = spaces.Box(low = 0.0, high = 1.0, shape=(4,), dtype=np.float32)

    def step(self, action):
        # Step environment
        a = self.decode_action(action)
        s = self.transition_state(a)

        # Check for termination
        done = self.is_terminal(s)
        trunc = self.t >= self.episode_length

        # Generate percept, udpate time count, return
        obs, reward = self.generate_percept(s, a)
        self.t += 1

        return obs, reward, done, trunc, reward

    def observation_dimensions(self):
        return 4

    def reset(self, seed=None):
        super().reset(seed = seed)
        self.state = self.init_state()
        self.t = 0
        obs = self.generate_observation(self.state)
        return obs, None
    
    def render(self):
        pass

    def decode_action(self, a):
        return self.action_map[a]

    def display_action(self, a):
        action = self.decode_action(a)
        A = np.array([np.sum(action == aDoNothing), np.sum(action == aQuarantine)])
        return A / self.N

    def is_terminal(self, state):
        return (np.sum(state == sInfectious) + np.sum(state == sExposed)) == 0

    def generate_percept(self, state, action):
        obs = self.generate_observation(state)
        reward = self.generate_reward(state, action)
        return obs, reward


    def _final_cost(self, a_cost, e_cost):
        return -(self.w * a_cost + (1-self.w) * e_cost) # -((self.w * a_cost + (1-self.w) * e_cost) / self.N) * 10

    def generate_reward(self, state, action):
        a_cost = np.sum(action == aQuarantine)
        e_cost = (np.sum(state == sExposed) + np.sum(state == sInfectious))
        return self._final_cost(a_cost, e_cost)

    # Called from wrappers of this class
    def compute_reward(self, obs, action):
        action = self.decode_action(action)
        a_cost = np.sum(action == aQuarantine)
        e_cost = obs[1] + obs[2]
        return self._final_cost(a_cost, e_cost)


    def generate_observation(self, state):
        obs = np.array((np.sum(state == sSusceptible), np.sum(state == sExposed), \
            np.sum(state == sInfectious), np.sum(state == sRecovered)), dtype=np.float32)
        return obs

    def transition_state(self, action):
        beta, sigma, gamma, xi = self.params

        rng = self.np_random
        states = self.state
        states = states.reshape(1, -1)
        state_new = np.copy(states)

        rands = rng.random(size = states.shape[1], dtype=np.float32)
        i_ind = (states == sInfectious)
        nq_ind = (action != aQuarantine)  # non-quarantined nodes

        # S -- (\beta) --> E
        # excluding quarantined infectious neighbours
        K = self.A.dot(np.logical_and(i_ind, nq_ind).T.astype(np.uint32)).T 
        q = 1. - beta
        pr = (1. - np.power(q, K, dtype=np.float32)); del q, K
        s2e_ind = np.logical_and(rands < pr, states == sSusceptible, nq_ind.reshape(1, -1)); del pr
        state_new[s2e_ind] = sExposed; del s2e_ind

        # E -- (\sigma) --> I
        e2i_ind = np.logical_and(rands < sigma, states == sExposed)
        state_new[e2i_ind] = sInfectious; del e2i_ind
        
        # I -- (\gamma) --> R
        i2r_ind = np.logical_and(rands < gamma, i_ind); del i_ind
        state_new[i2r_ind] = sRecovered; del i2r_ind

        # R -- (\xi) --> S
        r2s_ind = np.logical_and(rands < xi, states == sRecovered)
        state_new[r2s_ind] = sSusceptible

        # Store new state
        state_new = np.squeeze(state_new)
        self.state = state_new

        return self.state

    def init_actions(self, num_actions):
        """
        Actions as subsets of best degree centrality nodes.
        """
        G = nx.from_scipy_sparse_array(self.A)
        d_centrality = sorted(nx.degree_centrality(G).items(),
                             key = lambda x: x[1], reverse = True)
        dc_nodes = [x[0] for x in d_centrality]

        action_map = {}
        base_action = np.full(self.N, aDoNothing)
        nodes = dc_nodes
        count = 0

        # Half actions are dummy actions - make exploration more balanced.
        for i in range(int(num_actions / 2)):
            a = np.copy(base_action)
            action_map[count] = a
            count += 1

        for p in np.linspace(0.1, 1.0, int(num_actions / 2)):
            a = np.copy(base_action)
            a[nodes[:math.floor(p*self.N)]] = aQuarantine
            action_map[count] = a
            count += 1
        return action_map

    def init_state(self):
        method = self.reset_method
        N = self.init_infectious

        if method == "normal":
            return self.normal_state_init(N)
        elif method == "randomize":
            rng = self.np_random
            if rng.random() < 0.7:
                return self.normal_state_init(N)
            return self.random_state_init()

    def random_state_init(self):
        P = np.random.uniform(low=0.3, high=0.48)
        Q = np.random.uniform(low=0.3, high=0.4)
        state = np.random.choice([sSusceptible, sExposed, sInfectious, sRecovered],
                                 size=self.N, p = [P, 0.5-Q, Q, 0.5-P])
        state = state.astype(np.float32)
        return state

    def normal_state_init(self, n):
        state = np.zeros(self.N).astype(np.float32)
        state[:] = sSusceptible
        for i in range(n):
            state[self.np_random.integers(0, high=self.N)] = sInfectious
        return state


class SEIR_cp(SEIR):
    """
    SEIR modifier to run matrix computations on GPU
    """
    def __init__(self, cfg=None) -> None:
        super().__init__(cfg)
        self.device = cfg.device
        with cp.cuda.Device(self.device):
            self.A_gpu = cp.sparse.csr_matrix(self.A.astype(np.float32))

    # ! CHECK
    def transition_state(self, action):
        with cp.cuda.Device(self.device):
            beta, sigma, gamma, xi = self.params

            rng = cp.random.default_rng()
            action = cp.asarray(action)
            states = cp.asarray(self.state)
            states = states.reshape(1, -1)
            state_new = cp.copy(states)

            rands = rng.random(size = states.shape[1], dtype=cp.float32)
            i_ind = (states == sInfectious)
            nq_ind = (action != aQuarantine)  # non-quarantined nodes

            # S -- (\beta) --> E
            # ! Cupy matrix operations
            inq_ind = cp.asarray(cp.logical_and(i_ind, nq_ind).T.astype(cp.uint32))
            K = self.A_gpu.dot(inq_ind).T 
            q = 1. - beta
            pr = cp.asarray((1. - cp.power(q, K, dtype=cp.float32))); del q, K
            # !
            s2e_ind = cp.logical_and(rands < pr, states == sSusceptible, nq_ind.reshape(1, -1)); del pr
            state_new[s2e_ind] = sExposed; del s2e_ind

            # E -- (\sigma) --> I
            e2i_ind = cp.logical_and(rands < sigma, states == sExposed)
            state_new[e2i_ind] = sInfectious; del e2i_ind
            
            # I -- (\gamma) --> R
            i2r_ind = cp.logical_and(rands < gamma, i_ind); del i_ind
            state_new[i2r_ind] = sRecovered; del i2r_ind

            # R -- (\xi) --> S
            r2s_ind = cp.logical_and(rands < xi, states == sRecovered)
            state_new[r2s_ind] = sSusceptible

            # Store new state
            state_new = cp.squeeze(state_new)
            self.state = cp.asnumpy(state_new)

        return self.state


def generate_SEIR_parameters(base_params, K):
    params = []
    mu = np.array(base_params)

    params = np.random.normal(mu, mu/3, size=(K-1,4))

    # Loop to ensure SEIR parameters make sense
    while True:
        if np.all(params > 0) and np.all(params < 1.0):
            break
        params = np.random.normal(mu, mu/3, size=(K-1,4))

    params = np.vstack([mu, params])
    return params





if __name__ == "__main__":
    from attrdict import AttrDict
    import time

    cfg = AttrDict({
    "id"                : 0,
    "n_actions"         : 5,
    "g_file"            : "environments/graphs/email-33k-180k.npz",
    "N"                 : 33696,
    "episode_length"    : 200,
    "parameters"        : [0.2, 0.3, 0.1, 0.01],
    "init_infectious"   : 169,
    "reset_method"      : "normal",
    "weighting"         : 0.5
})

    env = SEIR(cfg)
    action_space = env.action_space

    env.reset()
    start = time.time()
    for i in range(1000):
        a = action_space.sample()
        next_state, reward, done, trunc, _ = env.step(a)
        if done or trunc:
            env.reset()
    end = time.time()

    print(f"Done: {end - start:.3f}, {(end - start)/1000:.3f}")









# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # 
# OLD


# class SEIR_Tensor(SEIR):
#     """
#     Wrapper to provide torch wrapper around numpy output.
    
#     """
#     def __init__(self, cfg=None) -> None:
#         super().__init__(cfg)

#     def step(self, action):
#         obs, reward, done, trunc, _ = super().step(action)
#         obs = torch.from_numpy(obs).unsqueeze(0)
#         reward = torch.tensor([reward], dtype = torch.float32)

#         return obs, reward, done, trunc, None

#     def reset(self):
#         obs, _ = super().reset()
#         obs = torch.from_numpy(obs).unsqueeze(0)
#         return obs, None


# class Private_SEIR_Tensor(SEIR):

#     """
#     Wrapper around SEIR environment that produces a differentially private
#     observation and reward.

#     Observations are generated via sampling. Suppose we can sample k times. For 
#     each category C in (S, E, I, R), we use the SCQ mechanism to privately 
#     answer a query of Ind(i == C), where i is an individual drawn uniformly from
#     the underlying observation and Ind is an indicator function. We then return
#     the mean for each category.

#     Rewards:
#     - Do we need to privatise rewards?
#     - Does R(p_obs, a) work? I think so.
#     """
#     def __init__(self, cfg=None) -> None:
#         super().__init__(cfg)
#         # TODO
#         self.epsilon = cfg.epsilon
#         self.delta   = cfg.delta
#         self.n_samples      = int(cfg.k)
#         # TODO: class for privacy mechanisms.
#         self.privacy_mechanism = SubSamplingLaplace(cfg.privacy_parameters)

#     def step(self, action):
#         obs, reward, done, trunc, _ = super().step(action)
#         obs, reward = self.privatise(obs, reward, action)
#         obs = torch.from_numpy(obs).unsqueeze(0)
#         reward = torch.tensor([reward], dtype = torch.float32)
#         return obs, reward, done, trunc, None


#     def privatise(self, obs, reward, action, privatise_reward = False):
#         p_obs = np.zeros(4, dtype=np.float32)
#         p_obs = self.privacy_mechanism.privatise_observations(obs, self.epsilon, self.delta, self.n_samples)
#         if privatise_reward:
#             reward = self.privacy_mechanism.privatise_reward(p_obs, action, self.epsilon, self.delta, self.n_samples)

#         return p_obs, reward


#     def reset(self):
#         obs, _ = super().reset()
#         obs = torch.from_numpy(obs).unsqueeze(0)
#         return obs, None

