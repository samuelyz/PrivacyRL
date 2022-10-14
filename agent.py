import sys
import matplotlib.pyplot as plt
import numpy as np
import time
from multiprocessing import Process, Queue, Manager
from environment import *
import pickle

MIN_VISITS = 5
MAX_DIST_FROM_ROOT = 101
MAX_TREE_SIZE = 20000

class Agent:
    def __init__(self) -> None:
        pass

    def hash_state(self, state):
        state = np.array(state)
        obs = (np.sum((state == sSusceptible).astype(int)), np.sum((state == sExposed).astype(int)),
            np.sum((state == sInfectious).astype(int)), np.sum((state == sRecovered).astype(int)))
        return obs

    def policy(self, state):
        pass

class MBAgent(Agent):
    def __init__(self, expert) -> None:
        self.name = 'best_agent'
        self.expert = expert

    def policy(self, state):
        a = self.expert.expertAction(state)
        return a

class RandomAgent(Agent):
    def __init__(self, n_actions) -> None:
        self.name = 'random_agent'
        self.n_actions = n_actions

    def policy(self, state):
        a = np.random.choice(range(self.n_actions))
        return a


class HedgeMDP(Agent):
    """
    state in HedgeMDP is (#S, #E, #I, #R). Note this is different in the MDPExpert class.
    """
    def __init__(self, experts, N, eps, delta, T) -> None:
        self.name = 'hedge_agent'
        self.experts = experts
        self.w_t = np.ones(len(self.experts))
        self.eta = (N*eps)/np.sqrt(32*T*np.log(1/delta))

    def train_experts(self):
        jobs = []
        manager = Manager()
        return_dict = manager.dict()
        i = 0
        for expert in self.experts:
            p = Process(target=expert.compute, args=(i,return_dict))
            jobs.append(p)
            p.start()
            i += 1
        for p in jobs:
            p.join()
        
        self.experts = list(return_dict.values())

    def get_weights(self):
        w_map = {}
        for i in range(self.experts):
            w_map[self.experts[i].id] = self.w_t[i]
        return w_map

    def update_weights(self, state, action, reward):
        l_t = np.abs(reward - np.array([x.mean_reward(state, action) for x in self.experts]))
        # l_t = 1 - np.array([x.mean_reward(state, action) for x in self.experts])
        d_t = np.exp(-self.eta*l_t)
        self.w_t = self.w_t * d_t
    
    def update_agent(self, state, action, reward):
        self.update_weights(state, action, reward)

    def policy(self, state):
        # Rows - experts. Columns - actions
        actions  = [x.expertAction(state) for x in self.experts]
        p = self.w_t / np.sum(self.w_t)
        a = np.random.choice(actions, p=p)
        return a

    def reset(self):
        for expert in self.experts:
            expert.reset()
        self.w_t = np.ones(len(self.experts))

    def save(self, true_id, fnames = ['experts.pkl', 'true_expert.pkl']):
        with open(fnames[0], 'wb') as f:
            pickle.dump(self.experts, f)
        
        true_expert = None
        for i in range(len(self.experts)):
            if self.experts[i].model.id == true_id:
                true_expert = self.experts[i]
                break

        assert(true_expert != None)
        with open(fnames[1], 'wb') as f:
            pickle.dump(true_expert, f)


class MDPExpert():
    def __init__(self, model, n_actions, mc_sims = 10, discount = 0.99, horizon = 200, time_limit = 1, explore_bias = 2) -> None:
        self.horizon            = horizon
        self.discount           = discount
        self.explore_bias       = explore_bias
        self.time_limit         = time_limit
        self.mc_sims            = mc_sims
        self.model              = model
        self.id                 = self.model.id
        self.n_actions          = n_actions
        self.MC_table           = {} # maps hashes to MC_table
        self.Qt                 = {} # dictionary. Key: state, Val: Array size |A|. Q(state, action) in each element.
        self.R                  = {} # dictionary. Key: state, Val: Array size |A|. r(state, action) in each element.
        self.avg_rewards        = []

    def expertAction(self, state):
        if state not in self.Qt:
            return np.random.choice(range(self.n_actions))
        else:
            return np.argmax(self.Qt[state])

    # MCTS as policy + interaction loop. Q learn the Q value under a model.
    def compute(self, procnum, q):
        start = time.time()
        env = self.model

        t = 0
        while (time.time() - start < self.time_limit):
            env.reset()
            (state, reward) = env.get_percept()
            
            epi_rewards = []
            epi_start = time.time()
            while not env.is_end_episode and env.episode_t < 200:
                a = self.search(state)
                (state, reward) = env.perform_action(a)
                epi_rewards.append(reward)
            # print(epi_rewards)
            
            t += 1
            epi_end = time.time()
            self.avg_rewards.append(np.average(epi_rewards))
            print(f"{procnum}: time {epi_end - epi_start:.2f}: agent {self.id}: episode {t}: epi reward: {np.average(epi_rewards):.4f}")

        # Merge Q values.
        table = {}
        norm_ = np.sum([np.power(self.discount, n) for n in range(self.horizon)])
        for hash_, node in self.MC_table.items():
            if len(hash_) != (self.model.N + 1):
                continue
            else:
                state = self.hash_state(hash_[:-1])
                action = hash_[-1]
                if state not in table:
                    table[state] = {a:[] for a in range(self.n_actions)}

                table[state][action] += [(node.m_mean/norm_, node.m_visits)]

        for state, a_table in table.items():
            if state not in self.Qt:
                self.Qt[state] = np.zeros(self.n_actions)

            for a in range(self.n_actions):
                if len(a_table[a]) > 0:
                    Q_estimates = [x[0] for x in a_table[a]]
                    p = [x[1] for x in a_table[a]]
                    p = p/np.sum(p)
                    self.Qt[state][a] = np.average(Q_estimates, weights=p)

        print(f"{procnum} end: improvement: {self.avg_rewards[-1] - self.avg_rewards[0]}")
        q[procnum] = self

    def mean_reward(self, state, action):
        return self.R[state][0, action] / self.R[state][1, action]

    def bestQ(self, state):
        Q_ = []
        for a in range(self.n_actions):
            hash_ = state + (a,)
            if hash_ in self.MC_table:
                Q_.append(self.MC_table[hash_].m_mean)
            else:
                Q_.append(0.0)
        return np.max(Q_)

    def sample(self, state):
        node = self.findOrCreateNode(state, False)
        node.sample(self, 0)

    # Generate an MCTS action.
    def search(self, state):
        for t in range(self.mc_sims):
            self.sample(state)
        return self.getMCBestAction(state)

    def hash_state(self, state):
        state = np.array(state)
        obs = (np.sum((state == sSusceptible).astype(int)), np.sum((state == sExposed).astype(int)),
            np.sum((state == sInfectious).astype(int)), np.sum((state == sRecovered).astype(int)))
        return obs
    
    def generate_percept(self, hash_):
        state = hash_[:-1]
        action = hash_[-1]
        assert(len(state) == self.model.N)
        return self.model.sample_percept(state, action)

    def getMCBestAction(self, state):
        maxQ = -np.inf
        action = np.random.choice(range(self.n_actions))
        for a in range(self.n_actions):
            sa = state + (a,)
            if sa in self.MC_table:
                Q_sa = self.MC_table[sa].m_mean
            else:
                Q_sa = 0.0
            if Q_sa > maxQ:
                maxQ = Q_sa
                action = a
        return action

    def update_reward(self, hash_, r_t):
        assert(len(hash_) == (self.model.N + 1))
        state = hash_[:-1]
        action = hash_[-1]
        try:
            r_sa = self.R[state]
        except KeyError:
            self.R[state] = np.zeros((2, self.n_actions))
            r_sa = self.R[state]

        r_sa[0, action] += r_t
        r_sa[1, action] += 1

    def findNode(self, hash_):
        try:
            node = self.MC_table[hash_]
            return node
        except KeyError:
            return None

    def findOrCreateNode(self, hash_, chance_node):
        try:
            node = self.MC_table[hash_]
            return node
        except KeyError:
            if len(self.MC_table) < MAX_TREE_SIZE:
                self.MC_table[hash_] = SearchNode(hash_, chance_node, self.horizon)
                return self.MC_table[hash_]
            else:
                # ! CHECK
                k = np.random.choice(list(self.MC_table.keys()))
                return self.MC_table[k]


class SearchNode():
    def __init__(self, hash_, is_chance_node, horizon, explore_bias = 2.0) -> None:
        self.m_hash         = hash_
        self.explore_bias   = explore_bias
        self.m_horizon      = horizon
        self.m_chance_node  = is_chance_node
        self.m_mean         = 0.0
        self.m_visits       = 0

    def sample(self, agent, dfr):
        if dfr == agent.horizon:
            # return agent.bestQ(self.m_hash)
            return 0.0

        reward = 0.0
        if self.m_chance_node:
            (state_new, r_t) = agent.generate_percept(self.m_hash)
            node = agent.findOrCreateNode(state_new, False)
            reward += r_t + agent.discount * node.sample(agent, dfr + 1)
        else:
            if self.m_visits < MIN_VISITS or dfr >= MAX_DIST_FROM_ROOT:
                reward = self.playout(self.m_hash, agent, dfr)
            else:
                a = self.UCT_Action(agent)
                hash_ = self.m_hash + (a,)
                node = agent.findOrCreateNode(hash_, True)
                reward = node.sample(agent, dfr)
        
        lr_ = 1 / (self.m_visits + 1.0)
        self.m_mean = (1.0 - lr_) * self.m_mean + lr_ * reward
        self.m_visits += 1
        return reward


    def UCT_Action(self, agent):
        rng = np.random.default_rng()
        unexplored_bias = 10000000.0
        Q_ = np.zeros(agent.n_actions)
        bias_ = np.zeros(agent.n_actions) + unexplored_bias
        for a in range(agent.n_actions):
            hash_ = self.m_hash + (a,)
            node = agent.findNode(hash_)
            if node and node.m_visits > 0:
                N_s = self.m_visits
                N_sa = node.m_visits
                Q_[a] = node.m_mean
                bias_[a] = self.explore_bias * np.sqrt((2*np.log(N_s))/N_sa)
        
        norm_ = np.sum([np.power(agent.discount, n) for n in range(self.m_horizon)])
        a = np.argmax(Q_/norm_ + bias_ + rng.random(size=agent.n_actions)*0.0001)
        return a

    def playout(self, state, agent, dfr):
        reward = 0.0
        discount = agent.discount
        for i in range(agent.horizon - dfr):
            a = np.random.choice(range(agent.n_actions))
            hash_ = state + (a,)
            (state, r_t) = agent.generate_percept(hash_)
            reward += np.power(discount, i)*r_t
        return reward


def init_agent(eps, delta, T, t_limit = 10, train=True, models = None, fnames = ['experts.pkl', 'true_expert.pkl']):
    if train:
        assert(models != None)
        true_id = models[-1].id
        experts = [MDPExpert(x, len(x.actions), time_limit=t_limit) for x in models]
        agent = HedgeMDP(experts, eps=eps, delta=delta, T=T)
        agent.train_experts()
        agent.save(true_id)

        for i in range(len(agent.experts)):
            if agent.experts[i].id == true_id:
                true_expert = agent.experts[i]

        # Plot learning curves
        fig, ax = plt.subplots(1,1)
        for expert in agent.experts:
            ax.plot(expert.avg_rewards, label = f'{expert.id}')
            ax.legend(loc='lower right')
            ax.set_title('Expert avg reward during learning')
            fig.savefig('./experts_learning_curves.pdf')

    else:
        assert(fnames != None)
        with open(fnames[0], 'rb') as f:
            experts = pickle.load(f)
        with open(fnames[1], 'rb') as f:
            true_expert = pickle.load(f)
        agent = HedgeMDP(experts, eps=eps, delta=delta, T=T)

    return agent, true_expert