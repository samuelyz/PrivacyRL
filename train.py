import json
import argparse
import logging
import pandas as pd
import numpy as np

from attrdict import AttrDict
from itertools import count

import torch

from environments.seir import SEIR_Tensor, Private_SEIR_Tensor
from agents.dqn_agent import DQNAgent

def update_agent_config(env, agent_cfg):
    agent_cfg['inputs'] = env.observation_dimensions()
    agent_cfg['hidden'] = env.action_space.n
    agent_cfg['n_actions'] = env.action_space.n

    return agent_cfg


def train(agent_cfg, env_cfg, run_cfg):
    if run_cfg.experiment == "DiffPrivacy":
        print("Private_SEIR")
        env = Private_SEIR_Tensor(env_cfg)
    else:
        env = SEIR_Tensor(env_cfg)
    agent_cfg = update_agent_config(env, agent_cfg)
    agent = DQNAgent(agent_cfg)
    train_loop(agent, env, run_cfg)


def load_train(config_file):
    with open(config_file, 'r') as f:
        cfg = json.load(f)

    run_cfg = AttrDict(cfg['run_config'])
    run_cfg['device'] = f'cuda:{run_cfg.device}'
    assert(torch.cuda.is_available())

    if cfg['environment'] == "SEIR":
        env_cfg = AttrDict(cfg['env_config'])
        Env = SEIR_Tensor(env_cfg)
    else:
        assert(False), "Error: No other environments implemented yet."

    if cfg['agent'] == "DQN":
        agent_cfg = AttrDict(cfg['agent_config'])
        agent = DQNAgent(agent_cfg)
        agent.load(cfg.load_file)

    train_loop(agent, Env, run_cfg)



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

        msg = f"\nepisode     : {episode_t}\n" + \
            f"length      : {t}\n" + \
            f"total reward: {np.sum(rewards):.3f}\n" + \
            f"average reward: {np.mean(rewards):.3f}\n"

        logging.info(msg)
        episode_t += 1

        episode_durations.append(t)
        episode_rewards.append(rewards)
        episode_losses.append(losses)
        episode_actions.append(actions)

        if episode_t % 100 == 0:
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