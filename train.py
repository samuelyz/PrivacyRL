import json
import argparse
import logging
import os
import pandas as pd
import numpy as np
from datetime import datetime

from attrdict import AttrDict
from itertools import count

import torch

# from environments.seir import SEIR_Tensor, Private_SEIR_Tensor
from environments.init import init_SEIR
from agents.dqn_agent import DQNAgent

def update_agent_config(env, agent_cfg):
    agent_cfg['inputs'] = env.observation_dimensions()
    agent_cfg['hidden'] = env.action_space.n
    agent_cfg['n_actions'] = env.action_space.n

    return agent_cfg


def train(agent_cfg, env_cfg, run_cfg):
    # Initialise environment
    print("Initializing environment.")
    st_ = datetime.now()
    env = init_SEIR(env_cfg)
    print(f"time: {datetime.now() - st_}")

    # Update agent config
    print("Update agent config")
    st_ = datetime.now()
    agent_cfg = update_agent_config(env, agent_cfg)
    print(f"time: {datetime.now() - st_}")

    # Initalise agent
    print("Initializing agent.")
    st_ = datetime.now()
    agent = DQNAgent(agent_cfg)
    print(f"time: {datetime.now() - st_}")
    
    # Train
    train_loop(agent, env, run_cfg)


def load_train(config_file):
    with open(config_file, 'r') as f:
        cfg = json.load(f)

    run_cfg = AttrDict(cfg['run_config'])
    run_cfg['device'] = f'cuda:{run_cfg.device}'
    assert(torch.cuda.is_available())

    # Init environment
    env_cfg = AttrDict(cfg['env_config'])
    env = init_SEIR(env_cfg)

    # Load DQN agent
    agent_cfg = AttrDict(cfg['agent_config'])
    agent = DQNAgent(agent_cfg)
    agent.load(cfg.load_file)

    train_loop(agent, env, run_cfg)



def train_loop(agent, env, cfg):
    episode_durations = []
    episode_rewards = []
    episode_losses = []
    episode_actions = []
    episode_t = 0
    while agent.age < cfg.train_steps:
        state, _ = env.reset()
        losses = []
        rewards = []
        actions = []
        start_ = datetime.now()
        for t in count():
            s = state.to(cfg.device)
            action = agent.policy(s)
            next_state, reward, done, trunc, _ = env.step(action.item())

            agent.store_transition(state, action, next_state, reward)
            loss = agent.optimize()

            rewards.append(reward.item())
            if loss:
                losses.append(loss)

            agent.update_target()

            if done or trunc:
                break
            state = next_state

        msg = f"\nExperiment    : {cfg.experiment}\n" + \
              f"episode       : {episode_t}\n" + \
              f"time          : {datetime.now() - start_}\n" + \
              f"length        : {t}\n" + \
              f"total reward  : {np.sum(rewards):.3f}\n" + \
              f"average reward: {np.mean(rewards):.3f}\n"

        logging.info(msg)
        episode_t += 1

        print(msg)

        episode_durations.append(t)
        episode_rewards.append(rewards)
        episode_losses.append(losses)
        episode_actions.append(actions)

        if episode_t % 100 == 0:
            print(f"{cfg.folder}:{msg}")
            agent.save(f'{cfg.folder}/dqn_{episode_t}.tar')
            df = pd.DataFrame(episode_rewards)
            df.to_csv(f'{cfg.folder}/rewards.csv')
            df = pd.DataFrame(episode_losses)
            df.to_csv(f'{cfg.folder}/losses.csv')
            df = pd.DataFrame(episode_durations)
            df.to_csv(f'{cfg.folder}/episode_lengths.csv')


    agent.save(f'{cfg.folder}/dqn_{episode_t}.tar')
    df = pd.DataFrame(episode_rewards)
    df.to_csv(f'{cfg.folder}/rewards.csv')
    df = pd.DataFrame(episode_losses)
    df.to_csv(f'{cfg.folder}/losses.csv')
    df = pd.DataFrame(episode_durations)
    df.to_csv(f'{cfg.folder}/episode_lengths.csv')



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('-c', '--config', help='config file')
    parser.add_argument('-l', '--load', help='load agent')
    args = parser.parse_args()
    cfg_path = args.config
    load_ = int(args.load)

    if load_:
        load_train(cfg_path)
    else:
        train(cfg_path)