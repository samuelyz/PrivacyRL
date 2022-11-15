# """
# Purpose:
#     - Perform hyperparam search (write config files and kick off the training for each)
#     - Train 10 different models. Potentially hyper-param search for each.

# Env Models:
# - 100, 1000, 33k, 190k nodes
# - fix transition parameters across all 3.
# - 2 cost_weightings: 0, 0.5

# Experiments:
# 1. Fix N, multiple eps     -> 33k, w = [0, 0.5]
# 2. Fix eps, multiple N     -> 100, 1k, 33k, 190k (if possible), w = [0, 0.5]
# 3. Fix eps, N change n_max -> ~1k, change graph structure, i.e. fully connected, etc.

# Do 1, 2 first:
# - 4 graphs x 2 weightings = 8 configurations.

# Agent hyper-param search:
# - discount - [0.99, 0.999]
# - target_update - [200, 400, 800, 1600]
# - buffer_size - [5000, 10000]
# - decay
# """
import pretty_errors
import json
import os
import itertools
import logging
import argparse

from attrdict import AttrDict
from multiprocessing import Pool

from environments.configs import *
from environments.seir import SEIR, generate_SEIR_parameters
from train import train



def make_directory(path):
    if not os.path.exists(path):
        os.mkdir(path)


def run(params, exp_name, env_cfg, device):
    dir_path = '/mnt/' + exp_name
    make_directory(dir_path)
    logging_config(dir_path)

    run_cfg = AttrDict({
        "experiment": "Normal",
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
        "discount": params[0],
        "target_update":params[1],
        "buffer_size": params[2]
    })

    cfg = {
        "environment": "SEIR",
        "agent": "DQN",
        "device": "cuda:3",
        "env_config": dict(env_cfg),
        "agent_config": dict(agent_cfg),
        "run_config": dict(run_cfg)
    }

    config_file = f"{dir_path}/config.json"
    with open(config_file, "w") as f:
        json.dump(cfg, f)

    train(agent_cfg, env_cfg, run_cfg)


def grid_search(exp_name, env_cfg, n = 12, device="cuda:3"):
    discount_factors = [0.99, 0.999]
    target_updates = [200, 400, 800, 1600]
    buffer_size = [5000, 10000]

    params = list(itertools.product(discount_factors, target_updates, buffer_size))

    args = []
    for i in range(len(params)):
        name_ = exp_name + '_' + '_'.join(map(str, params[i]))
        args += [(params[i], name_, env_cfg, device)]

    with Pool(n) as p:
        p.starmap(run, args)


def logging_config(path):
    logging.basicConfig(filename=f"{path}/info.log",
                    filemode='w',
                    format='%(asctime)s: %(message)s',
                    level=logging.INFO)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("-n", "--name", help="experiment name")
    parser.add_argument("-e", "--environment", help="Choose from: env_100_w0\n \
                                                                  env_100_w05\n \
                                                                  env_1k_w0\n \
                                                                  env_1k_w05\n \
                                                                  env_33k_w0\n \
                                                                  env_33k_w05\n \
                                                                  env_196k_w0\n \
                                                                  env_196k_w05")

    valid_environments = ["env_100_w0", "env_100_w05", "env_1k_w0", "env_1k_w05", "env_33k_w0", "env_33k_w05", "env_196k_w0", "env_196k_w05"]
    args = parser.parse_args()
    assert(args.environment in valid_environments)
    
    env_cfg = eval(args.environment)
    exp_name = args.name

    grid_search(exp_name, env_cfg)

