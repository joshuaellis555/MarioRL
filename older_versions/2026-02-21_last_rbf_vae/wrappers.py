import gym
import torch
import random, datetime, numpy as np
from skimage import transform

from gym.spaces import Box

class ResizeObservation(gym.ObservationWrapper):
    def __init__(self, env, shape):
        super().__init__(env)
        if isinstance(shape, int):
            self.shape = (shape, shape)
        else:
            self.shape = tuple(shape)

        obs_shape = self.shape + self.observation_space.shape[2:]
        self.observation_space = Box(low=0, high=255, shape=obs_shape, dtype=np.uint8)

    def observation(self, observation):
        # print(observation.shape) # (240, 256)
        resize_obs = transform.resize(observation, self.shape)
        # cast float back to uint8
        resize_obs *= 255
        resize_obs = resize_obs.astype(np.uint8)
        return resize_obs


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
    
class CompatibilityWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)

    def step(self, action):
        returns = self.env.step(action)
        if len(returns) == 4:
            obs, reward, done, info = returns
        elif len(returns) == 5:
            obs, reward, done, _, info = returns
        return obs, reward, done, info
    
    def reset(self, **kwargs):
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
    
class NegateBorder(gym.Wrapper):
    def __init__(self, env, border_size=1):
        """Return only every `skip`-th frame"""
        super().__init__(env)
        self.border_size = border_size

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        m = np.max(obs)
        # obs[:,:,0:self.border_size,:] = m - obs[:,:,0:self.border_size,:]
        obs[:,:,-self.border_size:-1,:] = m - obs[:,:,-self.border_size:-1,:]
        # obs[:,:,:,0:self.border_size] = m - obs[:,:,:,0:self.border_size]
        # obs[:,:,:,-self.border_size:-1] = m - obs[:,:,:,-self.border_size:-1]
        return obs, reward, done, info
    
    def reset(self, **kwargs):
        return super().reset(**kwargs)

class DelTop(gym.Wrapper):
    def __init__(self, env, border_size=1):
        """Return only every `skip`-th frame"""
        super().__init__(env)
        self.border_size = border_size

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        obs = obs[:,:,self.border_size:,:]
        return obs, reward, done, info
    
    def reset(self, **kwargs):
        return super().reset(**kwargs)
    
class DelBottom(gym.Wrapper):
    def __init__(self, env, border_size=1):
        """Return only every `skip`-th frame"""
        super().__init__(env)
        self.border_size = border_size

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        obs = obs[:,:,:-self.border_size,:]
        return obs, reward, done, info
    
    def reset(self, **kwargs):
        return super().reset(**kwargs)

class FrameDiff(gym.Wrapper):
    def __init__(self, env):
        """Return one frame and one difference frame"""
        super().__init__(env)

    def reset(self):
        """Repeat action, and sum reward"""
            # Accumulate reward and repeat the same action
        obs = self.env.reset()
        new_obs = np.zeros((2,obs.shape[-2],obs.shape[-1]))
        new_obs[0] = obs[-1]
        new_obs[1] = obs[-1] - obs[0]
        new_obs[1] -= np.min(new_obs[1])
        m = np.max(new_obs[1])
        if m > 0:
            new_obs[1] = (new_obs[1] / m * 255)
        new_obs = new_obs.astype(np.uint8)
        # print("reset",new_obs.shape, np.min(new_obs[0]), np.max(new_obs[0]), np.min(new_obs[1]), np.max(new_obs[1]))
        return new_obs

    def step(self, action):
        """Repeat action, and sum reward"""
            # Accumulate reward and repeat the same action
        obs, reward, done, info = self.env.step(action)
        # obs = np.array(obs)
        # print(obs)
        new_obs = np.zeros((2,obs.shape[-2],obs.shape[-1]))
        new_obs[0] = obs[-1]
        new_obs[1] = obs[-1] - obs[0]
        new_obs[1] -= np.min(new_obs[1])
        m = np.max(new_obs[1])
        if m > 0:
            new_obs[1] = (new_obs[1] / m * 255)
        new_obs = new_obs.astype(np.uint8)
        # print("step",new_obs.shape, np.min(new_obs[0]), np.max(new_obs[0]), np.min(new_obs[1]), np.max(new_obs[1]))
        return new_obs, reward, done, info

    # def observation(self, obs):
    #     new_obs = np.zeros((2,obs.shape[-2],obs.shape[-1]))
    #     new_obs[0] = new_obs[-1]
    #     new_obs[1] = new_obs[-1] - new_obs[0]
    #     new_obs[1] -= np.min(new_obs[1])
    #     m = np.max(new_obs[1])
    #     if m > 0:
    #         new_obs[1] = (new_obs[1] / m * 255).astype(np.uint8)
    #     print("observation",new_obs.shape)
    #     return new_obs

# class NormalizeRewards(gym.Wrapper):
#     def __init__(self, env):
#         """Return one frame and one difference frame"""
#         super().__init__(env)

#         self.N = 0
#         self.mean = 0
#         self.std = 1

#     def step(self, action):
#         """Repeat action, and sum reward"""
#             # Accumulate reward and repeat the same action
#         obs, reward, done, info = self.env.step(action)
        
#         return obs, reward, done, info
