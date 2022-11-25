import pretty_errors
import json
import sys
import inspect
import os
import itertools
import logging
import argparse
import numpy as np

from attrdict import AttrDict
from multiprocessing import Pool

from environments.configs import *
from environments.init import init_SEIR
from train import train


def make_directory(path):
    if not os.path.exists(path):
        os.mkdir(path)


def logging_config(path):
    logging.basicConfig(filename=f"{path}/info.log",
                    filemode='w',
                    format='%(asctime)s: %(message)s',
                    level=logging.INFO)


# Experiment 1: Pick an environment and then vary eps, delta.
def run_eps_delta(params, exp_name, env_cfg, device):
    dir_path = '/mnt/' + exp_name
    make_directory(dir_path)
    logging_config(dir_path)

    env_cfg['mechanism']      = "subsampling-laplace"
    env_cfg['mechanism_args'] = params #(eps, delta, n, k), eps delta varying
    
    run_cfg = AttrDict({
        "experiment": "eps-delta",
        "train_steps": 2e6,
        "device": device,
        "folder": dir_path
    })

    agent_cfg = AttrDict({
        "device": device,
        "batch_size": 128,
        "explore_rate": 0.9999,
        "base_rate": 0.03,
        "decay": 333333,
        "discount": 0.999,
        "target_update":800,
        "buffer_size": 10000
    })

    cfg = {
        "environment": env_cfg.name,
        "agent": "DQN",
        "device": device,
        "env_config": dict(env_cfg),
        "agent_config": dict(agent_cfg),
        "run_config": dict(run_cfg)
    }

    config_file = f"{dir_path}/config.json"
    with open(config_file, "w") as f:
        json.dump(cfg, f)

    train(agent_cfg, env_cfg, run_cfg)


# Experiment 2: Vary N (via env_cfg) and see effect on performance.
def run_population_size(env_cfg, exp_name, device):
    dir_path = '/mnt/' + exp_name
    make_directory(dir_path)
    logging_config(dir_path)

    env_cfg['mechanism']      = "subsampling-laplace"
    env_cfg['mechanism_args'] =  [0.01, 0.001, env_cfg.N, 2e6]
    # TODO: Set eps-delta appropriately
    
    run_cfg = AttrDict({
        "experiment": "pop-size",
        "train_steps": 2e6,
        "device": device,
        "folder": dir_path
    })

    agent_cfg = AttrDict({
        "device": device,
        "batch_size": 128,
        "explore_rate": 0.9999,
        "base_rate": 0.03,
        "decay": 333333,
        "discount": 0.999,
        "target_update":800,
        "buffer_size": 10000
    })

    cfg = {
        "environment": env_cfg.name,
        "agent": "DQN",
        "device": device,
        "env_config": dict(env_cfg),
        "agent_config": dict(agent_cfg),
        "run_config": dict(run_cfg)
    }

    config_file = f"{dir_path}/config.json"
    with open(config_file, "w") as f:
        json.dump(cfg, f)

    train(agent_cfg, env_cfg, run_cfg)



# Experiment 3: Vary N, delta, epsilon for the Balance environment.
def run_action_sensitivity(params, exp_name, env_cfg, device):
    dir_path = '/mnt/' + exp_name
    make_directory(dir_path)
    logging_config(dir_path)

    run_cfg = AttrDict({
        "experiment": "action-sensitivity",
        "train_steps": 2e6,
        "device": device,
        "folder": dir_path
    })

    env_cfg = 



    agent_cfg = AttrDict({
        "device": device,
        "batch_size": 128,
        "explore_rate": 0.9999,
        "base_rate": 0.03,
        "decay": 333333,
        "discount": 0.999,
        "target_update":800,
        "buffer_size": 10000
    })

    cfg = {
        "environment": env_cfg.name,
        "agent": "DQN",
        "device": device,
        "env_config": dict(env_cfg),
        "agent_config": dict(agent_cfg),
        "run_config": dict(run_cfg)
    }

