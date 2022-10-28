import numpy as np
import networkx as nx
import math
import copy
import util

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

class Environment():
    def __init__(self) -> None:
        pass


class SEIR(Environment):
    def __init__(self, options) -> None:
        self.id                 = options['id']
        self.rng                = np.random.default_rng(None)
        self.options            = options
        self.A                  = copy.deepcopy(options['adj-matrix'])
        self.N                  = self.A.shape[0]
        self.params             = copy.deepcopy(options['parameters'])
        self.actions            = self.init_actions()
        self.state              = self.init_state()
        self.percept            = (self.generate_observation(), self.generate_reward(self.actions[0]))
        self.is_end_episode     = 0
        self.is_finished        = 0
        self.episode_length     = options['episode-length']
        self.episode_t          = 0

    def get_state(self):
        return self.state

    def get_percept(self):
        return self.percept

    def init_actions(self):
        actions = {0:np.full(self.N, aDoNothing)}
        base_action = np.full(self.N, aDoNothing)
        nodes = list(range(self.N))
        count = 1
        for p in [0.0, 0.2, 0.4, 0.8, 1.0]:
            a = np.copy(base_action)
            a[nodes[:math.floor(p*self.N)]] = aQuarantine
            actions[count] = a
            count += 1
        return actions

    def init_state(self, init_infectious = 5):
        # each row is for status, quarantine steps left, resistance
        state = np.zeros(self.N).astype(np.int8) 
        state[:] = sSusceptible
        for i in range(init_infectious):
            state[self.rng.integers(0, high=self.N)] = sInfectious
        return state

    def generate_reward(self, action, w = 0.0):
        state = self.state
        a_cost = np.sum(action == aQuarantine)/self.N
        e_cost = np.sum(((state == sInfectious).astype(int) + (state == sExposed).astype(int)))/self.N
        return 1-(w*a_cost + (1-w)*e_cost)

    def generate_observation(self):
        state = self.state
        return tuple(self.state)

    def hash(self, state):
        return np.sum(state == sInfectious), np.sum(state == sExposed), np.sum(state == sInfectious), np.sum(state == sRecovered)

    def histogram(self):
        state = self.state
        obs = (np.sum((state == sSusceptible).astype(int)), np.sum((state == sExposed).astype(int)),
            np.sum((state == sInfectious).astype(int)), np.sum((state == sRecovered).astype(int)))
        return obs

    def transition_state(self, action):
        beta, sigma, gamma, xi = self.params

        rng = np.random.default_rng()
        states = self.state
        states = states.reshape(1, -1)
        state_new = np.copy(states)

        rands = rng.random(size = states.shape[1], dtype=np.float32)
        i_ind = (states == sInfectious)
        nq_ind = (action != aQuarantine)  # non-quarantined nodes

        # S -- (\beta) --> E
        K = self.A.dot(np.logical_and(i_ind, nq_ind).T.astype(np.uint32)).T  # excluding quarantined infectious neighbours
        q = 1. - beta
        pr = (1. - np.power(q, K, dtype=np.float32)); del q, K
        s2e_ind = np.logical_and.reduce([rands < pr, states == sSusceptible, nq_ind.reshape(1, -1)]); del pr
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

    def perform_action(self, a):
        assert(a <= self.N)
        action = self.actions[a]
        if (not (np.any(self.state == sExposed) or np.any(self.state == sInfectious))) or self.episode_t >= self.episode_length:
            self.is_end_episode = 1
            obs = self.generate_observation()
            reward = self.generate_reward(action)
            self.percept = (obs, reward)
        else:
            self.transition_state(action)
            self.observation = self.generate_observation()
            self.reward = self.generate_reward(action)
            self.percept = (self.observation, self.reward)
            self.episode_t += 1
        return self.percept

    def sample_reward(self, state, a):
        action = self.actions[a]
        w = 0.1
        a_cost = np.sum(action == aQuarantine)/self.N
        e_cost = np.sum(((state == sInfectious).astype(int) + (state == sExposed).astype(int)))/self.N
        return 1-(w*a_cost + (1-w)*e_cost)

    def sample_percept(self, state, a):
        rng = np.random.default_rng()
        beta, sigma, gamma, xi = self.params
        action = self.actions[a]
        state = np.array(state)
        state = state.reshape(1, -1)
        state_new = np.copy(state)

        rands = rng.random(size = state.shape[1], dtype=np.float32)
        i_ind = (state == sInfectious)
        nq_ind = (action != aQuarantine)  # non-quarantined nodes

        # S -- (\beta) --> E
        K = self.A.dot(np.logical_and(i_ind, nq_ind).T.astype(np.uint32)).T  # excluding quarantined infectious neighbours
        q = 1. - beta
        pr = (1. - np.power(q, K, dtype=np.float32)); del q, K
        s2e_ind = np.logical_and.reduce([rands < pr, state == sSusceptible, nq_ind.reshape(1, -1)]); del pr
        state_new[s2e_ind] = sExposed; del s2e_ind

        # E -- (\sigma) --> I
        e2i_ind = np.logical_and(rands < sigma, state == sExposed)
        state_new[e2i_ind] = sInfectious; del e2i_ind
        
        # I -- (\gamma) --> R
        i2r_ind = np.logical_and(rands < gamma, i_ind); del i_ind
        state_new[i2r_ind] = sRecovered; del i2r_ind

        # R -- (\xi) --> S
        r2s_ind = np.logical_and(rands < xi, state == sRecovered)
        state_new[r2s_ind] = sSusceptible

        state_new = np.squeeze(state_new)
        reward = self.sample_reward(state_new, a)
        return (tuple(state_new), reward)

    def is_terminal_state(self, s: tuple) -> bool:
        state = np.array(s)
        if ((np.sum(state == sInfectious) + np.sum(state == sExposed)) == 0):
            return True
        else:
            return False
    
    def terminal_reward(self) -> float:
        return 2.0 * self.N

    def reset(self):
        self.resistance         = 1
        self.is_finished        = 0
        self.is_end_episode     = 0
        self.episode_t          = 0

        self.reward             = [0.0]
        self.state              = self.init_state()
        self.observation        = self.generate_observation()
        self.percept            = (self.observation, self.reward)


def SEIR_Undo():
    def __init__(self, model):
        self.state              = model.state
        self.percept            = model.percept
        self.is_end_episode     = model.is_end_episode
        self.is_finished        = model.is_finished
        self.episode_t          = model.episode_t


def init_K_models(num_models, mu = [0.2, 0.3, 0.08, 0.01], N = 100):
    models = []
    mu = np.array(mu)
    params = np.random.normal(mu, mu/3, size=(num_models-1,4))
    params = np.vstack([params, mu])
    while True:
        if (np.sum((params > 0).astype(int)) == num_models*4):
            break
        params = np.random.normal(mu, mu/3, size=(num_models-1,4))
        params = np.vstack([params, mu])
    # np.random.shuffle(params)

    # G = nx.complete_graph(N)
    G = nx.watts_strogatz_graph(N, 5, 0.1)
    A = nx.to_numpy_array(G)
    options = {
            'parameters':None,
            'adj-matrix': A,
            'episode-length': 1000
            }

    id_ = 0
    for p in params:
        options['id'] = id_
        options['parameters'] = p
        models.append(SEIR(options))
        id_ += 1

    return models
    

