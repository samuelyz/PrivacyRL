import numpy as np
import cupy as cp
from environments.seir import sSusceptible, sExposed, sInfectious, sRecovered

# NOTE:
# We let rewards be a f'n of already privatised observations.

# TODO:
#   - Gaussian Mechanism



class Mechanism:

    def __init__(self, args) -> None:
        self.epsilon = args.epsilon
        self.delta = args.delta

    def privatise_observation(self, obs):
        return obs

    def compute_reward(self, reward, obs, action, env):
        return env.compute_reward(obs, action)

    def privatise_reward(self, reward, obs, action, env):
        # NOTE: env arg. required as generating reward is often a domain specific
        #       function of obs and action.
        return self.compute_reward(reward, obs, action, env)


class SubSampling_Laplace(Mechanism):
    """
    Implementation of Subsampling + Laplace mechanism over histogram count queries.
    """

    def __init__(self, args) -> None:
        super().__init__(args)

        self.n = args.n
        self.k = args.k
        self.l = min(int(self.n/2), int(2 * np.sqrt(2 * self.k * np.log(1/self.delta))))
        assert(self.l < self.n)
        self.scale = (self.epsilon * self.n) / (4 * np.sqrt(2 * self.k * np.log(1 / self.delta)))

    def privatise_observation(self, obs):
        categories = list(range(len(obs)))
        # Generate samples
        sample_ = np.random.choice(categories, p = obs, size = self.l)
        # Create observation from samples
        sample_obs = np.array([np.sum(sample_ == categories[i]) for i in range(len(obs))], dtype = np.float32)
        # Add Laplace noise
        p_obs = ((sample_obs + np.random.laplace(1 / self.scale, size = len(sample_obs)))).astype(np.float32)

        # NOTE: DP is safe to post-processing
        #       Do we need to normalise to ensure semantic observation?
        #       Unnecessary if using DQN, but damaging for other policies.
        #       Perhaps consider dirichlet differential privacy.
        p_obs = p_obs / self.l
        return p_obs


class SubSampling_Gaussian(Mechanism):
    # TODO
    def __init__(self, args) -> None:
        super().__init__(args)


