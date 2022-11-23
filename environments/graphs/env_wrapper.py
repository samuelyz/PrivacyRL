import math
import random
import numpy as np
import cupy as cp
import gymnasium as gym
import torch
import networkx as nx

import os
import sys
sys.path.insert(0, os.getcwd())

import util

from gymnasium import spaces
from typing import Tuple, NewType

status_enum = util.enum('Susceptible', 'Exposed', 'Infectious', 'Recovered')
action_enum = util.enum('DoNothing', 'Vaccinate', 'Quarantine')
obs_enum = util.enum('Negative', 'Positive', 'Unknown')


sSusceptible        = status_enum.Susceptible
sExposed            = status_enum.Exposed
sInfectious         = status_enum.Infectious
sRecovered          = status_enum.Recovered

oPositive           = obs_enum.Positive
oNegative           = obs_enum.Negative
oUnknown            = obs_enum.Unknown

aQuarantine         = action_enum.Quarantine
aVaccinate          = action_enum.Vaccinate
aDoNothing          = action_enum.DoNothing

torch.set_printoptions(precision=3, sci_mode=False)

def configure_SEIR(cfg):
    if cfg.use_gpu and cfg.use_private:
        # GPU, private
        pass
    elif cfg.use_gpu and (not cfg.use_private):
        # GPU, non-private
        pass
    elif (not cfg.use_gpu) and cfg.use_private:
        # CPU, private
        pass
    else:
        # CPU, non-private
        pass
