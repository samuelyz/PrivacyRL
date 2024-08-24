import numpy as np
# import cupy as cp
from environments.seir import sSusceptible, sExposed, sInfectious, sRecovered

# NOTE:
# We let rewards be a f'n of already privatised observations.


class Mechanism:
    def __init__(self, args) -> None:
        self.rng = np.random.default_rng()
        self.epsilon = args.epsilon
        self.delta = args.delta
        self.sensitivity = args.sensitivity

    def privatise_observation(self, obs):
        return obs

    def compute_reward(self, reward, obs, action, env):
        return env.compute_reward(obs, action)

    def privatise_reward(self, reward, obs, action, env):
        # NOTE: env arg. required as generating reward is often a domain specific
        #       function of obs and action.
        # return min(0.0, max(-1.0, self.compute_reward(reward, obs, action, env)))
        return self.compute_reward(reward, obs, action, env)


class AdaptiveLaplace(Mechanism):
    def __init__(self, args) -> None:
        super().__init__(args)
        self.k = args.k # Number of adaptive compositions.
        self.n = args.n # population size.
        self.eps = self.epsilon / (2 * np.sqrt(2 * self.k * np.log(1 / self.delta)))
        self.scale = self.eps / self.sensitivity

    def privatise_observation(self, obs):
        p_obs = (obs + np.random.laplace(1 / self.scale, size = len(obs))).astype(np.float32)
        return p_obs


class L2ProjectionAdaptiveLaplace(Mechanism):
    def __init__(self, args) -> None:
        super().__init__(args)
        self.k = args.k # number of adaptive compositions.
        self.n = args.n # population size.
        self.eps = self.epsilon / (2 * np.sqrt(2 * self.k * np.log(1 / self.delta)))
        self.scale = self.eps / self.sensitivity

    def _projection_simplex(self, v, z=1):
        """
        L2 Projection onto the simplex. Code taken from 
        https://gist.github.com/mblondel/6f3b7aaad90606b98f71 
        """
        n_features = v.shape[0]
        u = np.sort(v)[::-1]
        cssv = np.cumsum(u) - z
        ind = np.arange(n_features) + 1
        cond = u - cssv / ind > 0
        rho = ind[cond][-1]
        theta = cssv[cond][-1] / float(rho)
        return np.maximum(v - theta, 0)


    def _project_to_state_space(self, x):
        """
        L2 Projection onto the state space from R^k
        """
        K = np.shape(x)[0]
        N = self.n
        S1 = np.arange(0, 1 + 1/(2*N), 1/N)

        # Get projection onto the simplex 
        y = self._projection_simplex(x, z=1)

        # Compute nearest point in state space
        args = np.zeros(K).astype(int)
        for i in range(K):
            args[i] = np.argmin(np.abs(S1 - y[i]))

        error = np.zeros(K)
        for i in range(K):
            error[i] = S1[args[i]] - y[i]

        min_idx = -1
        min_val = np.inf
        for i in range(K):
            e = np.linalg.norm(list(error)[:i] + list(error)[i+1:], 2)
            if e < min_val:
                min_idx = i
                min_val = e
        
        error[min_idx] = -(np.sum(error) - error[min_idx])

        return y + error

    def privatise_observation(self, obs):
        obs1 = (obs + np.random.laplace(1 / self.scale, size = len(obs))).astype(np.float32)
        p_obs = self._project_to_state_space(obs1/self.n) * self.n
        return p_obs



class AdaptiveTruncatedLaplace(Mechanism):
    def __init__(self, args) -> None:
        super().__init__(args)
        self.k = args.k # Number of adaptive compositions.
        self.n = args.n # population size.
        self.eps = self.epsilon / (2 * np.sqrt(2 * self.k * np.log(1 / self.delta)))
        self.scale = self.eps / self.sensitivity

    def privatise_observation(self, obs):
        p_obs = (obs + np.random.laplace(1 / self.scale, size = len(obs))).astype(np.float32)
        t_obs = self.truncate(p_obs)
        return t_obs
    
    def truncate(self, obs):
        t_obs = np.copy(obs)
        b = self.n
        # NOTE: order to add noise specific to SEIR env since L1 projection not unique.
        indices = list(range(1, len(t_obs)-1)) + [0, len(t_obs)-1]
        for i in indices:
            # Truncate to [0,b] range.
            if obs[i] > b:
                t_obs[i] = b
            elif obs[i] < 0:
                t_obs[i] = 0

            # project to integers
            t_obs[i] = int(t_obs[i])

            # Update truncation range.
            b -= t_obs[i]

        # All elements of state space add to n.
        # If under required amount, distribute evenly.
        if np.sum(t_obs) < self.n:
            remainder = int(self.n - np.sum(t_obs))
            for i in range(remainder):
                t_obs[i % len(t_obs)] += 1
        
        return t_obs


class L2ProjectionAdaptiveLaplace(Mechanism):
    def __init__(self, args) -> None:
        super().__init__(args)
        self.k = args.k
        self.n = args.n
        self.eps = self.epsilon / (2 * np.sqrt(2 * self.k * np.log(1 / self.delta)))
        self.scale = self.eps / self.sensitivity


    def _project_simplex(self, v, z=1):
        """
        L2 projection onto the `simplex'. Code taken from
        https://gist.github.com/mblondel/6f3b7aaad90606b98f71
        """
        n_features = v.shape[0]
        u = np.sort(v)[::-1]
        cssv = np.cumsum(u) - z
        ind = np.arange(n_features) + 1
        cond = u - cssv / ind > 0
        rho = ind[cond][-1]
        theta = cssv[cond][-1] / float(rho)
        return np.maximum(v - theta, 0)
    

    def _project_to_state_space(self, x):
        K = np.shape(x)[0]
        N = self.n
        S1 = np.arange(0, N+1)

        # x, is unnormalized and \sum_i x_i = z is a primal constraint.
        # hence z = n.
        y = self._project_simplex(x, z=self.n).astype(int)
        args = np.zeros(K).astype(int)
        for i in range(K):
            args[i] = np.argmin(np.abs(S1 - y[i]))

        error = np.zeros(K)
        for i in range(K):
            error[i] = S1[args[i]] - y[i]

        min_idx = -1
        min_val = np.inf
        for i in range(K):
            e = np.linalg.norm(list(error)[:i] + list(error)[i+1:], 2)
            if e < min_val:
                min_idx = i
                min_val = e
        
        error[min_idx] = -(np.sum(error) - error[min_idx])
        return y + error


    def privatise_observation(self, obs):
        obs1 = self.rng.laplace(loc=obs, scale = 1/self.scale).astype(np.float32)
        p_obs = self._project_to_state_space(obs1)
        return p_obs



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


