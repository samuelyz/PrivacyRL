import numpy as np
import cupy as cp
from environments.seir import sSusceptible, sExposed, sInfectious, sRecovered

# TODO:
#   - Gaussian Mechanism

class Mechanism:

    def __init__(self, args) -> None:
        self.epsilon = args.epsilon
        self.delta = args.delta

    def privatise_observation(self, obs):
        return obs

    def privatise_reward(self, reward, obs):
        return reward


class SubSampling_Laplace(Mechanism):

    def __init__(self, args) -> None:
        super().__init__(args)

        self.n = args.n
        self.l = args.l
        self.k = args.k
        self.scale = (self.l * self.eps * (self.n / self.l)) / (4 * np.sqrt(2 * self.k * np.log(1 / self.delta)))

    def privatise_observation(self, obs):
        categories = list(range(len(obs)))
        # Generate samples
        sample_ = np.random.choice(categories, p = obs, size = self.l)
        # Create observation from samples
        sample_obs = np.array([np.sum(sample_ == categories[i]) for i in range(len(obs))], dtype = np.float32)
        # Add Laplace noise
        return (sample_obs + np.random.laplace(1 / self.scale, size = len(sample_obs))) / self.n

    def privatise_reward(self, reward, obs):
        return ((reward * self.n) + np.random.laplace(1 / self.scale)) / self.n





# class SCQ_SubSampling(Mechanism):

#     def __init__(self, args) -> None:
#         super().__init__(args.epsilon, args.delta)
#         self.k = args.k
#         self.acc = args.acc

#     def privatise_observation(self, obs):
#         p_obs = np.zeros(4, dtype=np.float32)
#         for status in [sSusceptible, sExposed, sInfectious, sRecovered]:
#                     # Sample the underlying state according to the distribution of each 
#                     # category. Equivalent to sampling form underlying state.
#                     sample_ = np.random.choice([sSusceptible, sExposed, sInfectious, sRecovered], p=obs, size = int(self.k / 4))
#                     private_query = self._SCQ_Mechanism((sample_ == status), self.acc)
#                     p_obs[status] = np.sum(private_query) / (self.k / 4)

#     def _SCQ_Mechanism(self, query, alpha):
#         p = np.random.rand(query.shape[0])
#         query[p < alpha] = 1-query[p < alpha]
#         return query