import pretty_errors
import json
import sys
import os
import itertools
import logging
import argparse
import numpy as np

from attrdict import AttrDict
from multiprocessing import Pool

from environments.configs import *
from environments.seir import SEIR, generate_SEIR_parameters
from train import train


def make_directory(path):
    if not os.path.exists(path):
        os.mkdir(path)


def logging_config(path):
    logging.basicConfig(filename=f"{path}/info.log",
                    filemode='w',
                    format='%(asctime)s: %(message)s',
                    level=logging.INFO)


def run(params, exp_name, env_cfg, device):
    dir_path = '/mnt/' + exp_name
    make_directory(dir_path)
    logging_config(dir_path)

    env_cfg["acc"]  = params[0]
    env_cfg["k"]    = params[1]

    run_cfg = AttrDict({
        "experiment": "DiffPrivacy",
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
        "environment": "SEIR",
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


def differential_privacy_grid_search(exp_name, env_cfg, device, n = 12):
    epsilons = [0.1, 0.2, 0.3, 0.4]
    deltas   = [0.05, 0.1, 0.2, 0.3]
    accuracy = [0.03, 0.05, 0.1]
    N = env_cfg.N

    args = []
    for eps, delta, acc in itertools.product(epsilons, deltas, accuracy):
        K = int(np.power((N * acc * eps), 2) / (8 * np.log(1 / delta)))
        if K < N:
            name_ = exp_name + f"_{eps:.1f}_{delta:.2f}_{acc:.2f}_{K}"
            args += [((acc, K), name_, env_cfg, device)]

    with Pool(n) as p:
        p.starmap(run, args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-g", "--gpu", help="gpu number.")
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
    device_string = f"cuda:{args.gpu}"

    differential_privacy_grid_search(exp_name, env_cfg, device="cuda:0")