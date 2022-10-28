import sys
from agent import MAX_DIST_FROM_ROOT, MIN_VISITS
import numpy as np
from typing import Type
import time
from environment import *

MIN_VISITS = 3
MAX_DIST_FROM_ROOT = 200


class Simulator():
    def __init__(self,
                model: Environment,
                n_actions: int,
                episode_length: int,
                mc_sims: int = 10,
                discount_factor: float = 0.99,
                horizon: int = 200,
                time_limit: int = 1,
                explore_bias: float = 2.0
                ) -> None:

        self.Model              = model
        self.ID                 = self.Model.id
        self.horizon            = horizon
        self.discount_factor    = discount_factor
        self.explore_bias       = explore_bias
        self.episode_length     = episode_length
        self.time_limit         = time_limit
        self.mc_sims            = mc_sims
        
        self.n_actions          = n_actions
        self.nodeMap            = {}
        self.Q                  = {}
        self.R                  = {}
        self.avg_rewards        = []


    # Compress the representation of R down to a smaller map.
    def compute_mean_reward(self) -> dict:
        R = {}  
        for s in self.R.keys():
            R[s] = self.R[s][0] / self.R[s][1]
        return R


    # Simluation procedure to generate Q value and R value estimates.
    def compute(self, procnum, q) -> None:
        Env = self.Model

        episode_num = 0
        start = time.time()
        while (time.time() - start < self.time_limit):
            Env.reset()
            (state, reward) = Env.get_percept()

            epi_rewards = []
            episode_start = time.time()
            while not Env.is_end_episode and Env.episode_t < self.episode_length:
                # MCTS action
                a = self.search(state)

                # Returned percept
                (state, reward) = Env.perform_action(a)

                # Record episodic reward.
                epi_rewards += [reward]

            episode_num += 1
            episode_end = time.time()
            print(f"Process   : {procnum}\n" + \
                  f"time      : {episode_end - episode_start:.2f}\n" + \
                  f"agent     : {self.id}\n" + \
                  f"episode   : {episode_num}\n" + \
                  f"epi reward: {np.average(epi_rewards):.2f}\n")


        R = self.compute_mean_reward()

        q[procnum] = self.Model.ID, self.Q, R

    # 
    def search(self, state) -> int:
        """
        MCTS to determine best action to perform.
        """
        for t in range(self.mc_sims):
            self.sample(state)
        return self.getBestAction(state)


    # Sample an MC path from the given state.
    def sample(self, state: np.ndarray) -> None:
        node = self.findOrCreateNode(state, False)

        # Sample and return MC estimate
        MC_estimate = node.sample(self, 0)

        # Store MC path data in hashed state.
        hash_ = self.hash(state)
        if hash_ not in self.Q:
            self.Q[hash_] = np.zeros(2)
        
        # Update hashed state Q value.
        m_mean, m_visits = self.Q[hash_]
        self.Q[hash_][0] = ((m_visits * m_mean) + MC_estimate)/ (m_visits + 1.0)
        self.Q[hash_][1] += 1

        # Clear MC_table to avoid memory blow up
        del self.nodeMap; self.nodeMap = {}


    def findOrCreateNode(self, hash_, is_chance_node):
        """
        Find/create node in nodeMap to (recursively) search from
        """
        if hash_ not in self.nodeMap:
            self.nodeMap[hash_] = SearchNode(hash_, is_chance_node)
        node = self.nodeMap[hash_]
        return node


    def getBestAction(self, state, n = 100) -> tuple[int, float]:
        """
        Compute the best action a in state s by comparing Q values computed as:

        Q = r(s, a) + \gamma E[V(s')], where s' ~ p( | s, a)
        
        E[V(s')] computed via sampling and getting V(s') from Q table. 
        \gamma is discount factor.
        """
        best_Q = -np.inf
        best_a = 0

        for a in range(self.n_actions):
            Q_est = self.generate_reward(state, a)
            Q_next = 0.0
            for i in range(n):
                state, reward = self.generate_percept(a)
                s_next = self.hash(state)
                if s_next in self.Q:
                    self.Q_next += self.Q[s_next]

            Q_est += Q_next / n

            if Q_est > best_Q:
                best_Q = Q_est
                best_a = a

        return best_a, best_Q


    def generate_reward(self, state, action) -> float:
        """
        Compute reward for given state action pair.
        """
        return self.Model.sample_reward(state, action)


    def update_reward(self, state, action) -> None:
        """
        Update R table which is recording the mean rewards at a given state-action
        pair. 
        """
        if state not in self.R:
            self.R[state] = np.zeros((2, self.n_actions))

        r = self.generate_reward(state, action)

        self.R[state][0, action] += r
        self.R[state][1, action] += 1

    def hash(self, state: np.ndarray):
        """
        A f'n for aggregating states together if necessary. In the case where 
        the underlying state space is large, this is a way to essentially use a 
        smaller state space (at the cost of perfect Q values).
        """
        return self.Model.hash(state)


    def generate_percept(self, sa: tuple) -> tuple:
        """
        Sample from p(state-reward | state-action)
        """
        state, action = sa[:-1], sa[-1]
        assert(len(state) == self.Model.N)
        
        # Add a sample for R(s, a) to self.R
        self.update_reward(self.hash(state), action)

        # Return next state-reward
        return self.Model.sample_percept(state, action)


class SearchNode:
    def __init__(self, hash_: tuple, is_chance_node: bool, explore_bias: float = 2.0) -> None:
        """
        hash_ -> the state or state-action from which MCTS will be performed.
        is_chance_node -> Indicator for whether its a state or state-action node.
        explore-bias -> UCB exploration constant.
        """
        self.m_hash         = hash_
        self.explore_bias   = explore_bias
        self.m_chance_node  = is_chance_node
        self.m_mean         = 0.0
        self.m_visits       = 0

    # Recursively generate a MC trajectory. dfr denotes the current search depth.
    def sample(self, agent: Simulator, dfr: int) -> float:
        # Reached end of search horizon.
        if dfr == agent.horizon:
            return 0.0

        # terminal state reward
        if (not self.m_chance_node) and agent.Model.is_terminal_state(self.m_hash):
            return 2.0 * len(self.m_hash)

        reward = 0.0
        if self.m_chance_node:
            (state, r_t) = agent.generate_percept(self.m_hash)
            node = agent.findOrCreateNode(state, False)
            reward += r_t + node.sample(agent, dfr + 1)
        else:
            if self.m_visits < MIN_VISITS or dfr >= MAX_DIST_FROM_ROOT:
                reward = self.playout(self.m_hash, agent, dfr)
            else:
                a = self.tree_policy(agent)
                sa = self.m_hash + (a,)
                node = agent.findOrCreateNode(sa, True)
                reward = node.sample(agent, dfr)

        # Update MC statistics
        lr_ = 1 / (self.m_visits + 1.0)
        self.m_mean = (1.0 - lr_) * self.m_mean + lr_ * reward
        self.m_visits += 1

        return reward

    # UCB policy for selecting actions that balance exploration-exploitation
    def tree_policy(self, agent: Simulator) -> int:
        rng = np.random.default_rng()
        unexplored_bias = 10000000.0
        Q_ = np.zeros(agent.n_actions)
        bias_ = np.zeros(agent.n_actions) + unexplored_bias
        for a in range(agent.n_actions):
            sa = self.m_hash + (a,)
            node = agent.findNode(sa)
            if node and node.m_visits > 0:
                N_s = self.m_visits
                N_sa = node.m_visits
                Q_[a] = node.m_mean
                bias_[a] = self.explore_bias * np.sqrt((2*np.log(N_s))/N_sa)
        
        norm_ = np.sum([np.power(agent.discount, n) for n in range(self.m_horizon)])
        a = np.argmax(Q_/norm_ + bias_ + rng.random(size=agent.n_actions)*0.0001)
        return a

    # Rollout the environment with random policy until horizon reached OR terminal state reached.
    def playout(self, state: tuple, agent: Simulator, dfr: int) -> float:
        reward = 0.0
        s_ = np.array(state)
        for i in range(agent.horizon - dfr):
            # Check if episode end.
            if agent.Model.is_terminal_state(state):
                return reward + agent.Model.terminal_reward()

            # Random action rollout
            a = np.random.choice(range(agent.n_actions))
            sa = state + (a,)
            (state, r_t) = agent.generate_percept(sa)
            reward += r_t

        return reward
