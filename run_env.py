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


def test_environment(exp_name, device, nprocesses = 5):
    # Run configuration
    base_run_cfg = AttrDict({
        "experiment": exp_name,
        "train_steps": 1e6,
        "device": device,
        "folder": '/mnt/' + exp_name
    })

    # Agent configuration
    base_agent_cfg = AttrDict({
        "device": device,
        "batch_size": 128,
        "explore_rate": 0.9999,
        "base_rate": 0.03,
        "decay": 200000,
        "discount": 0.999,
        "target_update":800,
        "buffer_size": 10000
    })

    env_module = __import__("environments.configs", globals(), locals(), ["configs"], 0)


    env_cfg = None
    for name, obj in inspect.getmembers(env_module)[1:8]:
        if not name.startswith("SEIR"):
            continue
        if name == exp_name:
            env_cfg = obj
    
    if not env_cfg:
        raise Exception(f"Environment config for {args.environment} not found.")
    
    run_configs = []

    # Default no privacy config
    run_cfg = copy.deepcopy(base_run_cfg)
    run_cfg.experiment = exp_name + f"_{env_cfg.N}_default"
    run_cfg.folder = "/mnt/" + run_cfg.experiment
    run_configs += [(copy.deepcopy(base_agent_cfg), copy.deepcopy(env_cfg), copy.deepcopy(run_cfg), device)]

    delta = 0.001
    for eps in [0.1, 1.0, 5.0, 10.0]:
        e_cfg = copy.deepcopy(env_cfg)
        r_cfg = copy.deepcopy(base_run_cfg)
        r_cfg.experiment = exp_name + f"_{e_cfg.N}_{eps:.1f}"
        r_cfg.folder = "/mnt/" + r_cfg.experiment

        e_cfg.use_private = True
        e_cfg.mechanism = "adaptive-trunc-laplace" # "adaptive-laplace"
        e_cfg.mechanism_args = AttrDict({"epsilon":eps, "delta":1e-3, "n":e_cfg.N, "k":r_cfg.train_steps, "sensitivity":2})

        run_configs += [(copy.deepcopy(base_agent_cfg), copy.deepcopy(e_cfg), copy.deepcopy(r_cfg), device)]

    with Pool(nprocesses) as p:
        p.starmap(run, run_configs)


def run_environment(exp_name, eps, device):
    # Run configuration
    run_cfg = AttrDict({
        "experiment": exp_name,
        "train_steps": 1e6,
        "device": device,
        "folder": '/mnt/' + exp_name
    })

    # Agent configuration
    agent_cfg = AttrDict({
        "device": device,
        "batch_size": 128,
        "explore_rate": 0.9999,
        "base_rate": 0.03,
        "decay": 200000,
        "discount": 0.999,
        "target_update":800,
        "buffer_size": 10000
    })

    env_module = __import__("environments.configs", globals(), locals(), ["configs"], 0)


    env_cfg = None
    for name, obj in inspect.getmembers(env_module)[1:8]:
        if not name.startswith("SEIR"):
            continue
        if name == exp_name:
            env_cfg = obj
    
    if not env_cfg:
        raise Exception(f"Environment config for {args.environment} not found.")

    if eps > 0:
        print(f"Running privacy experiment: {exp_name}, eps = {eps}")
        run_cfg.experiment = exp_name + f"_{eps:.1f}"
        run_cfg.folder = "/mnt/" + run_cfg.experiment
        env_cfg.use_private = True
        env_cfg.mechanism = "adaptive-trunc-laplace"
        env_cfg.mechanism_args = AttrDict({"epsilon":eps, "delta":1e-3, "n":env_cfg.N, "k":run_cfg.train_steps, "sensitivity":2})
    else:
        # Run default
        print(f"Running default experiment: {exp_name}")
        run_cfg.experiment = exp_name + f"_{eps:.1f}"
        run_cfg.folder = "/mnt/" + run_cfg.experiment

    run(agent_cfg, env_cfg, run_cfg, device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--environment", help="Choose environment")
    parser.add_argument("-p", "--parameter", help="privacy parameter")
    args = parser.parse_args()

    exp_name = args.environment
    epsilon = float(args.parameter)

    run_environment(exp_name, epsilon,"cuda:3")