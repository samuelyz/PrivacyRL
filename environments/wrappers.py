import gymnasium as gym
import torch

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
        obs = self.mechanism.privatise_observations(obs)
        reward = self.mechanism.privatise_reward(reward, obs)
        return obs, reward, done, trunc, None

    def reset(self):
        obs, _ = super().reset()
        obs = self.mechanism.privatise_observations(obs)
        return obs, None