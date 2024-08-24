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
    else:
        raise ValueError(f"{path} already exists.")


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


def test_environment(env_name, device, param_id, mech_name, eps, exp_name, nprocesses = 2):

    # Run configuration
    base_run_cfg = AttrDict({
        "experiment": exp_name,
        "train_steps": 2e5,
        "device": device,
        "folder": '/mnt/' + exp_name
    })

    # Agent configuration
    # TODO
    base_agent_cfg = AttrDict({
        "device": device,
        "batch_size": 128,
        "explore_rate": 0.9999,
        "base_rate": 0.03,
        "decay": 40000,
        "discount": 0.999,
        "target_update":800,
        "buffer_size": 10000
    })

    env_module = __import__("environments.configs", globals(), locals(), ["configs"], 0)


    env_cfg = None
    for name, obj in inspect.getmembers(env_module):
        if not name.startswith("SEIR"):
            continue
        if name == env_name:
            env_cfg = obj
    
    if not env_cfg:
        raise Exception(f"Environment config for {args.environment} not found.")
    
    env_cfg["device"] = int(device[-1])


    run_configs = []


    # Transition params based on command line arg
    transition_parameters = [[0.2, 0.3, 0.1, 0.01], [0.3, 0.5, 0.143, 0.015]]
    t_param = transition_parameters[param_id]

    env_cfg.parameters = t_param

    print(env_cfg)

    e_cfg = copy.deepcopy(env_cfg)
    r_cfg = copy.deepcopy(base_run_cfg)
    r_cfg.experiment = exp_name + f"_{mech_name}_{param_id}_{eps:.1f}"
    r_cfg.folder = "/mnt/" + r_cfg.experiment

    e_cfg.use_private = True
    e_cfg.mechanism = mech_name
    e_cfg.mechanism_args = AttrDict({"epsilon":eps, 
                                        "delta":1e-5, 
                                        "n":e_cfg.N, 
                                        "k":r_cfg.train_steps, 
                                        "sensitivity":2})

    run_configs += [(copy.deepcopy(base_agent_cfg), copy.deepcopy(e_cfg), copy.deepcopy(r_cfg), device)]

    for cfg in run_configs:
        run(*cfg)




def test_default(env_name, device, param_id, exp_name):

    # Run configuration
    base_run_cfg = AttrDict({
        "experiment": exp_name,
        "train_steps": 2e5,
        "device": device,
        "folder": '/mnt/' + exp_name
    })

    # Agent configuration
    # TODO
    base_agent_cfg = AttrDict({
        "device": device,
        "batch_size": 128,
        "explore_rate": 0.9999,
        "base_rate": 0.03,
        "decay": 40000,
        "discount": 0.999,
        "target_update":800,
        "buffer_size": 10000
    })

    env_module = __import__("environments.configs", globals(), locals(), ["configs"], 0)


    env_cfg = None
    for name, obj in inspect.getmembers(env_module):
        if not name.startswith("SEIR"):
            continue
        if name == env_name:
            env_cfg = obj
    
    if not env_cfg:
        raise Exception(f"Environment config for {args.environment} not found.")
    
    env_cfg["device"] = int(device[-1])


    run_configs = []


    # Transition params based on command line arg
    transition_parameters = [[0.2, 0.3, 0.1, 0.01], [0.3, 0.5, 0.143, 0.015]]
    t_param = transition_parameters[param_id]

    env_cfg.parameters = t_param

    print(env_cfg)

    run_cfg = copy.deepcopy(base_run_cfg)
    run_cfg.experiment = exp_name + f"_{param_id}_default"
    run_cfg.folder = "/mnt/" + run_cfg.experiment
    run_configs += [(copy.deepcopy(base_agent_cfg), copy.deepcopy(env_cfg), copy.deepcopy(run_cfg), device)]

    for cfg in run_configs:
        run(*cfg)





if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--environment", help="Choose environment")
    parser.add_argument("-d", "--device", help="Device ID")
    parser.add_argument("-t", "--transition", help="transition parameter index")
    parser.add_argument("-m", "--mechanism", help="mechanism name")
    parser.add_argument("-p", "--epsilon", help="epsilon value")
    parser.add_argument("-n", "--name", help="experiment name")
    args = parser.parse_args()

    print(f"cuda:{args.device}")

    if args.epsilon:
        test_environment(args.environment, 
                        f"cuda:{args.device}", 
                        int(args.transition), 
                        args.mechanism, 
                        float(args.epsilon),
                        args.name)
    else:
        test_default(args.environment, 
                     f"cuda:{args.device}", 
                     int(args.transition),
                     args.name)