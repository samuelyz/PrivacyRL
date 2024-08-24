from environments.seir import *
from environments.balance import *
from environments.wrappers import *
from privacy.mechanisms import *

def init_SEIR(cfg):
    # gpu or cpu env simulation
    if cfg.use_gpu:
        env = SEIR_cp(cfg)
    else:
        env = SEIR(cfg)

    # Privatised obs, reward wrapper
    if cfg.use_private:
        if cfg.mechanism == "subsampling-laplace":
            mech = SubSampling_Laplace(cfg.mechanism_args)
        elif cfg.mechanism == "adaptive-laplace":
            mech = AdaptiveLaplace(cfg.mechanism_args)
        elif cfg.mechanism == "L2":
            mech = L2ProjectionAdaptiveLaplace(cfg.mechanism_args)
        elif cfg.mechanism == "adaptive-trunc-laplace":
            mech = AdaptiveTruncatedLaplace(cfg.mechanism_args)
        elif cfg.mechanism == "subsampling-gaussian":
            mech = SubSampling_Gaussian(cfg.mechanism_args)
        elif cfg.mechanism == "l2-projection-adaptive-laplace":
            mech = L2ProjectionAdaptiveLaplace(cfg.mechanism_args)
        else:
            raise Exception(f"Mechanism {cfg.mechanism} unimplemented.")

        # Initialize privacy wrapper
        env = EnvPrivacyWrapper(env, mech)
    
    # torch tensor wrapper
    env = EnvTensorWrapper(env)

    return env

def init_Balance(cfg):
    env = Balance(cfg)
    # Privatised obs, reward wrapper
    if cfg.use_private:
        if cfg.mechanism == "subsampling-laplace":
            mech = SubSampling_Laplace(cfg.mechanism_args)
        elif cfg.mechanism == "subsampling-gaussian":
            mech = SubSampling_Gaussian(cfg.mechanism_args)
        elif cfg.mechanism == "L2":
            mech = L2ProjectionAdaptiveLaplace(cfg.mechanism_args)
        else:
            raise Exception(f"Mechanism {cfg.mechanism} unimplemented.")

        env = EnvPrivacyWrapper(env, mech)

    env = EnvTensorWrapper(env)
    return env


def init_environment(cfg):
    if cfg.name == "SEIR":
        return init_SEIR(cfg)
    elif cfg.name == "Balance":
        return init_Balance(cfg)
    else:
        raise Exception(f"Undefined environment {cfg.name}")
    