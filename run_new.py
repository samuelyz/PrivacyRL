import pretty_errors
import json
import sys
import inspect
import os
import itertools
import logging
import argparse
import numpy as np
import copy
import pretty_errors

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


# Experiment 1
def run(agent_cfg, env_cfg, run_cfg, device):

    make_directory(run_cfg.folder)
    logging_config(run_cfg.folder)

    cfg = {
        "experiment": run_cfg.experiment,
        "environment": env_cfg.name,
        "agent": "DQN",
        "device": device,
        "env_config": dict(env_cfg),
        "agent_config": dict(agent_cfg),
        "run_config": dict(run_cfg)
    }

    config_file = f"{run_cfg.folder}/config.json"
    with open(config_file, "w") as f:
        json.dump(cfg, f)

    print(f"Running: {run_cfg.folder}")

    train(agent_cfg, env_cfg, run_cfg)




# Vary environment
def experiment_one(exp_name, device, n = 12):

    base_run_cfg = AttrDict({
        "experiment": exp_name,
        "train_steps": 2e6,
        "device": device,
        "folder": '/mnt/' + exp_name
    })

    base_agent_cfg = AttrDict({
        "device": device,
        "batch_size": 128,
        "explore_rate": 0.9999,
        "base_rate": 0.03,
        "decay": 333333,
        "discount": 0.999,
        "target_update":800,
        "buffer_size": 10000
    })

    env_module = __import__("environments.configs", globals(), locals(), ["configs"], 0)

    run_configs = []
    for name, obj in inspect.getmembers(env_module)[1:8]:
        run_cfg = copy.deepcopy(base_run_cfg)
        run_cfg.experiment = exp_name + f"_{obj.N}_default"
        run_cfg.folder = "/mnt/" + exp_name + f"_{obj.N}_default"
    #     # Default with no privacy applied.
        run_configs += [(copy.deepcopy(base_agent_cfg), copy.deepcopy(obj), copy.deepcopy(run_cfg), device)]

        for eps in np.linspace(1e-3, 2e-1, 12):
            env_cfg = copy.deepcopy(obj)
            run_cfg = copy.deepcopy(base_run_cfg)
            run_cfg.experiment = exp_name + f"_{env_cfg.N}_{eps:.3f}"
            run_cfg.folder = "/mnt/" + exp_name + f"_{env_cfg.N}_{eps:.3f}"

            env_cfg = copy.deepcopy(obj)
            env_cfg.use_private = True
            env_cfg.mechanism_args = AttrDict({"epsilon":eps, "delta":1e-4, "n":env_cfg.N, "k":run_cfg.train_steps})
            run_configs += [(copy.deepcopy(base_agent_cfg), copy.deepcopy(env_cfg), copy.deepcopy(run_cfg), device)]

    with Pool(n) as p:
        p.starmap(run, run_configs)

# Balance experiment.
def experiment_two(exp_name, device, n = 12):
    base_run_cfg = AttrDict({
        "experiment": exp_name,
        "train_steps": 2e6,
        "device": device,
        "folder": '/mnt/' + exp_name
    })

    base_agent_cfg = AttrDict({
        "device": device,
        "batch_size": 128,
        "explore_rate": 0.9999,
        "base_rate": 0.03,
        "decay": 333333,
        "discount": 0.999,
        "target_update":800,
        "buffer_size": 10000
    })

    Balance_ = AttrDict({
    "name"              : "Balance",
    "id"                : 0,
    "N"                 : 1000,
    "delta"             : 0.01,
    "n_actions"         : 11,
    "n_steps"           : 10,
    "t_params"          : [0.05, 0.01],
    "episode_length"    : 100,
    "use_gpu"           : False,
    "use_private"       : False,
    "mechanism"         : "subsampling-laplace",
    "mechanism_args"    : AttrDict({"epsilon":0.0, "delta":0.0, "n":0.0, "k":0.0})
})

    # Initialize with default.
    run_cfg = copy.deepcopy(base_run_cfg)
    run_cfg.experiment = exp_name + f"_default"
    run_configs = [(copy.deepcopy(base_agent_cfg), copy.deepcopy(Balance_), copy.deepcopy(run_cfg), device)]

    population_sizes = [1000, 5000, 10000, 20000, 40000, 60000, 100000]
    privacy_factors = [1e-3, 1e-2, 1e-1]
    delta_values = list(np.arange(0.01, 0.11, 0.1))

    for N, eps, delta in itertools.product(population_sizes, privacy_factors, delta_values):
        run_cfg = copy.deepcopy(base_run_cfg)
        run_cfg.experiment = exp_name + f"_{N}_{eps:.3f}_{delta:.2f}"
        env_cfg = copy.deepcopy(Balance_)
        env_cfg.use_private = True
        env_cfg.N = N
        env_cfg.delta = delta
        env_cfg.mechanism_args = AttrDict({"epsilon":eps, "delta":1e-4, "n":env_cfg.N, "k":base_run_cfg.train_steps})
        run_configs += [(copy.deepcopy(base_agent_cfg), copy.deepcopy(env_cfg), copy.deepcopy(base_run_cfg), device)]

    with Pool(n) as p:
        p.starmap(run, run_configs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--environment", help="Choose environment")
    
    args = parser.parse_args()

    if args.environment == "SEIR":
        experiment_one(args.environment, "cuda:0")
    elif args.environment == "Balance":
        experiment_two(args.environment, "cuda:0")
    else:
        raise Exception(f"Environment {args.environment} is either not configured or undefined.")