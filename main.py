import argparse
import pretty_errors
import pickle
import pandas as pd

from agent import *
from multiprocessing import Process, Queue, Manager
from environment import *


def run_(N, T, agent, env):
    rf_name = agent.name + "_rewards.csv"
    logfile = open(agent.name + ".log", 'w')

    env.reset()
    (state, reward) = env.get_percept()
    state = agent.hash_state(state)
    rewards = []
    for t in range(1, N+1):
        if env.is_end_episode or env.episode_t > T:
            env.reset()
            df = pd.DataFrame(rewards, columns=["reward"])
            df.to_csv(rf_name)
        
        a = agent.policy(state)
        (obs, reward) = env.perform_action(a)
        agent.update_weights(state, a, reward)
        state = agent.hash_state(obs)
        rewards.append(reward)

        msg = f"time    = {t}\n" + \
              f"a_t     = {a}\n" + \
              f"s_t+1   = {state}\n" + \
              f"r_t+1   = {reward:.3f}\n" + \
              f"weights = {agent.get_weights()}\n" +\
              f"avg r   = {np.average(rewards[-100:]):.3f}\n" + \
              f"---\n"
        logfile.write(msg)
    
    df = pd.DataFrame(rewards, columns=["reward"])
    df.to_csv(rf_name)

def train_evaluate(K, eps, delta, N, T, t_limit=10):
    hedge_agent, best_expert = init_agent(K, eps, delta, T, t_limit=t_limit)
    best_agent = MBAgent(best_expert)
    agents = [hedge_agent, best_agent]
    env = init_K_models(1)[0]

    jobs = []
    for agent in agents:
        p = Process(target=run_, args=(N, T, agent, copy.deepcopy(env)))
        jobs.append(p)
        p.start()

    for p in jobs:
        p.join()

def load_evaluate(K, eps, delta, N, T, t_limit=10):
    hedge_agent, best_expert = init_agent(K, eps, delta, N, train=False, t_limit=t_limit)
    best_agent = MBAgent(best_expert)
    agents = [hedge_agent, best_agent]
    env = init_K_models(1)[0]

    jobs = []
    for agent in agents:
        env1 = copy.deepcopy(env)
        p = Process(target=run_, args=(N, T, agent, env1))
        jobs.append(p)
        p.start()

    for p in jobs:
        p.join()

def test_run():
    env = init_K_models(1)[0]
    agent = RandomAgent(len(env.actions))
    run_(1000, 200, agent, env)


"""
H - episode length
T - Total steps
K - number of models
N - population size
"""

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('-t', '--train', help="Train or load boolean")
    args = parser.parse_args()
    train_ = int(args.train)

    eps     = 2
    delta   = 0.01
    K       = 10
    T       = 200000
    H       = 200
    t_limit = 120

    if train_:
        train_evaluate(K, eps, delta, N, T, t_limit)
    else:
        print("Loading agent")
        load_evaluate(K, eps, delta, N, T, t_limit)