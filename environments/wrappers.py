import gymnasium as gym
import torch
import numpy as np

class EnvTensorWrapper(gym.Wrapper):

    def __init__(self, env) -> None:
        super().__init__(env)

    def step(self, action):
        obs, reward, done, trunc, t_reward = self.env.step(action)
        obs = torch.from_numpy(obs).unsqueeze(0).to(torch.float32)
        obs = self.normalize(obs)
        reward = torch.tensor([reward], dtype = torch.float32)
        return obs, reward, done, trunc, t_reward

    def reset(self):
        obs, _ = self.env.reset()
        obs = torch.from_numpy(obs).unsqueeze(0).to(torch.float32)
        obs = self.normalize(obs)
        return obs, None
    
    def normalize(self, obs):
        return obs / torch.sum(obs)


class EnvPrivacyWrapper(gym.Wrapper):
    def __init__(self, env, mechanism):
        super().__init__(env)
        self.mechanism = mechanism

    def step(self, action):
        obs, reward, done, trunc, t_reward = self.env.step(action)
        p_obs = self.mechanism.privatise_observation(obs)
        p_reward = self.mechanism.privatise_reward(reward, p_obs, action, self.env)
        return p_obs, p_reward, done, trunc, reward

    def reset(self):
        obs, _ = super().reset()
        obs = self.mechanism.privatise_observation(obs)
        return obs, None