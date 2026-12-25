import gym
import torch
import random, datetime, numpy as np
from skimage import transform

from gym.spaces import Box

class StackChannels(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)

    def observation(self, observation:np.ndarray):

        observation = np.transpose(observation,[0, 3, 1, 2])

        return observation.reshape((1, observation.shape[0]*observation.shape[1],) + observation.shape[2:])
    

class NormalizeObservation(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)

    def observation(self, observation):
        # print(observation.shape) # (240, 256)

        return observation / 255.

class StackFrames(gym.ObservationWrapper):
    def __init__(self, env, num_stack):
        super().__init__(env)
        self.size = num_stack
        self.stack = None

    def observation(self, observation:np.ndarray):

        observation = observation.reshape((1,)+observation.shape)
    
        if self.stack is None:
            self.stack = np.zeros_like(observation).repeat(4, axis=3)
        
        self.stack = np.concatenate([self.stack, observation], axis=3)[:,:,:,-3*self.size:]

        return self.stack
    
    def reset(self, **kwargs):
        self.stack = None
        return super().reset(**kwargs)

class SkipFrame(gym.Wrapper):
    def __init__(self, env, skip):
        """Return only every `skip`-th frame"""
        super().__init__(env)
        self.skip = skip

    def step(self, action):
        """Repeat action, and sum reward"""
        total_reward = 0.0
        done = False
        for _ in range(self.skip):
            # Accumulate reward and repeat the same action
            returns = self.env.step(action)
            obs, reward, done, info = returns
            total_reward += reward
            if done:
                break
        return obs, total_reward, done, info
    
    def reset(self, **kwargs):
        return super().reset(**kwargs)

