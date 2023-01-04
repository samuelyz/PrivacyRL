import gymnasium as gym
import torch
import numpy as np

class EnvTensorWrapper(gym.Wrapper):

    def __init__(self, env) -> None:
        super().__init__(env)

    def step(self, action):
        obs, reward, done, trunc, _ = self.env.step(action)
        obs = torch.from_numpy(obs).unsqueeze(0)
        reward = torch.tensor([reward], dtype = torch.float32)
        return obs, reward, done, trunc, None

    def reset(self):
        obs, _ = self.env.reset()
        obs = torch.from_numpy(obs).unsqueeze(0)
        return obs, None


class EnvPrivacyWrapper(gym.Wrapper):
    def __init__(self, env, mechanism):
        super().__init__(env)
        self.mechanism = mechanism

    def step(self, action):
        obs, reward, done, trunc, _ = self.env.step(action)
        p_obs = self.mechanism.privatise_observation(obs)
        p_reward = self.mechanism.privatise_reward(reward, p_obs, action, self.env)

        # with np.printoptions(precision=4, suppress=True):
            # print(f"{np.sum(np.abs(reward - p_reward)):.5f}, {np.sum(np.abs(obs - p_obs)):.5f}")
        return p_obs, p_reward, done, trunc, None

    def reset(self):
        obs, _ = super().reset()
        obs = self.mechanism.privatise_observation(obs)
        return obs, None