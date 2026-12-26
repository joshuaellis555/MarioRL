from time import sleep, time
import gym
from gym import spaces
import gym_super_mario_bros
# from gym.wrappers import FrameStack, GrayScaleObservation, TransformObservation
from nes_py.wrappers import JoypadSpace
from tqdm import tqdm
from wrappers import *

from typing import Tuple

from torch import Tensor

import sys
import os

import numpy as np
import random, copy

import matplotlib.pyplot as plt
from PIL import Image
import imageio

import math

import dill

from itertools import permutations

import time

from copy import deepcopy

from tools import timekeeper

# def wrap_env(env):
#         # Apply Wrappers to environment

#         actions = [
#             # ['right'],
#             # ['right', 'A'],
#             # ['NOOP'],
#             # ['right', 'B'],
#             # ['right', 'A', 'B'],
#             # ['A'],
#             # ['left'],
#             ['NOOP'],
#             *[  
#                 UD + LR + A + B
#                 for LR in [[],['right']]
#                 for UD in [[],]
#                 for A in [[],['A']]
#                 for B in [[],['B']]
#                 if len(UD + LR + A + B) > 0
#             ],
#             ['down'],
#             ['left', 'B'],
#             ['left', 'A', 'B'],
#         ]

#         # Limit the action-space to
#         #   0. walk right
#         #   1. jump right
#         env = JoypadSpace(env, actions)

#         env = SkipFrame(env, skip=4)
#         env = GrayScaleObservation(env, keep_dim=False)
#         env = ResizeObservation(env, shape=(120,128))
#         # env = TransformObservation(env, f=lambda x: x)# / 255.)
#         env = FrameStack(env, num_stack=4)
#         env = FrameDiff(env)
#         return env

# print(1)
# env = gym_super_mario_bros.make(f'SuperMarioBros-{1}-{1}-v0')

# while True:
#     env.reset()
#     next_state, _, done, info = env.step(1)
#     last_env = copy.deepcopy(env)
#     old_next_state, _, old_done, old_info = last_env.step(1)

#     while not done:
#         last_env = copy.deepcopy(env)
#         next_state, _, done, info = env.step(1)
#         print(np.sum(next_state), np.sum(old_next_state))



class MarioEnv(gym.Env):
    """Custom Environment that follows gym interface"""
    metadata = {'render.modes': ['human']}

    def __init__(self, random_levels=False, verbose=True, use_env_dict=True, random_parameters=True):
        super(MarioEnv, self).__init__()
        # Define action and observation space
        # They must be gym.spaces objects

        # self.timekeeper = timekeeper(save_path="env")

        self.template = np.array(Image.open("Mario_overlay_template_3.png"))[:,:,:3]

        self.games = ["SuperMarioBros", "SuperMarioBros2"]
        self.worlds = ['1','2','3','4','5','6','7','8']
        self.stages = ['1','2','3','4']

        self.env = None
        self.env_dict = {}
        self.use_env_dict = use_env_dict

        self.actions = [
            ['NOOP'],
            *[  
                LR + A + B
                for LR in [[], ['left'], ['right']]
                # for UD in [[],['down'],]
                for A in [[],['A']]
                for B in [[],['B']]
                if len(LR + A + B) > 0
            ],
        ]
        self.actions = list(map(lambda x:[x], self.actions)) + [
            [['down']],
            [['NOOP'], ['NOOP'], ['NOOP'], ['NOOP']],
            [['right', 'B', 'A'], ['right', 'B', 'A'], ['right', 'B', 'A'], ['right', 'B', 'A'], ['right', 'B', 'A']],
            [['right', 'B', 'A'], ['right', 'B', 'A']],
            [['right', 'B'], ['right', 'B'], ['right', 'B'], ['right', 'B']],
            [['right', 'B'], ['right', 'B']],
            [['left'], ['left'], ['left'], ['left']],
            [['left'], ['left']],
        ]

        self.basic_actions = list(map(list, set([tuple(action_key) for action_set in self.actions for action_key in action_set])))

        # print([(i, action) for i, action in enumerate(self.actions)])

        self.random_parameters = random_parameters

        self.gammas_halflife =  {"sp4":6, "sp10":10, "weird":8, "score":16, "coins":16, "powerup":48, "tall":12, "warp":24, "loop":64, "dead":30} # How far it looks ahead

        self.mcts_rewards =     {"sp4":0.3, "sp10":0.7, "weird":-2, "score":20, "coins":30, "powerup":150, "tall":3, "warp":40, "loop":-10, "dead":-10} # Values for actions
        # self.mcts_rewards =     {"sp4":1, "sp10":2, "weird":-2, "score":20, "coins":30, "powerup":75, "tall":3, "warp":20, "loop":-10, "dead":-10} # Values for actions
        self.eval_rewards =     {"sp4":1, "sp10":2, "weird":0, "score":20, "coins":30, "powerup":50, "tall":0, "warp":0, "loop":0, "dead":0}

        _tau = 1.00
        self.mcts_tau =         {"sp4":_tau, "sp10":_tau, "weird":_tau, "score":_tau, "coins":_tau, "powerup":_tau, "tall":_tau, "warp":_tau, "loop":_tau, "dead":_tau} # Degree of risk taking

        self.gamma_ranges =     {k:(2, self.gammas_halflife[k]*2) for k in self.gammas_halflife}
        self.reward_ranges =    {k:tuple(sorted([0, self.mcts_rewards[k]*2])) for k in self.mcts_rewards}
        self.tau_ranges =       {k:(0.7, 1.00) for k in self.mcts_rewards}

        if self.random_parameters:
            self.cur_gammas =       {k:random.random() * (self.gamma_ranges[k][1] - self.gamma_ranges[k][0]) + self.gamma_ranges[k][0] for k in self.gamma_ranges}
            self.cur_mcts_rewards = {k:random.random() * (self.reward_ranges[k][1] - self.reward_ranges[k][0]) + self.reward_ranges[k][0] for k in self.reward_ranges}
            self.cur_tau =          {k:random.random() * (self.tau_ranges[k][1] - self.tau_ranges[k][0]) + self.tau_ranges[k][0] for k in self.tau_ranges}
        else:
            self.cur_gammas =       self.gammas_halflife.copy()
            self.cur_mcts_rewards = self.mcts_rewards.copy()
            self.cur_tau =          self.mcts_tau.copy()

        self.num_levels = 48

        self.levels = [i for i in range(self.num_levels)]# if (self.games[i // 32], self.worlds[i // 4], self.stages[i % 4]) not in [("SuperMarioBros", '4','4'), ("SuperMarioBros", '7','4'), ("SuperMarioBros", '8','4')]]
        # self.levels = [2, 3, 5, 22]
        # self.levels = [i for i in range(32) if (self.worlds[i // 4], self.stages[i % 4]) in [('4','4'), ('5','4'), ('7','4'), ('8','4')]]
        # self.levels = [i for i in range(1, 32) if (self.worlds[i // 4], self.stages[i % 4]) not in [('4','4'), ('5','4'), ('7','4'), ('8','4'),
        #                                                                                          ('6','4'), ('7','1'), ('',''), ('','')
        #                                                                                         ]]
        # self.levels = [i for i in range(self.num_levels) if int(self.worlds[i // 4]) <= 4]

        # self.levels = [self.levels[i] for i in [2] + list(range(7,len(self.levels)))]#,1,2,3,5,6]]
        # self.levels = [self.levels[i] for i in [0,1,2,3]]#,1,2,3,5,6]]
        # self.levels = self.levels[2:]

        # self.game = "SuperMarioBros"
        # self.game = "SuperMarioBros2"

        self.replay_frames = []

        self.random_levels = random_levels
        # self.max_level = 30
        self.verbose = verbose

        self.action_dim = len(self.actions)
        self.history_dim = 12

        self.base_progress = 100
        self.progress_rate = 1/1

        self.start_delay = 4
        self.end_delay = 4

        self.frame_skip = 4

        # self.action_stack = permutations()

        self.level = None
        self.delay = self.start_delay
        self.returns = None
        self.is_done_delay = None
        self.life = None
        self.frame = None
        self.progress = None
        self.is_done = None

        self.game = None
        self.world = None
        self.stage = None

        self.episode_id = None

        self.true_lives = None

        self.previous_action = None
        self.action_history = None
        self.position_history = None
        self.movement_history = None
        self.acceleration_history = None
        self.reward_totals = None

        self.substep = None

        self.probs:Tuple[Tensor,Tensor] = None
        self.vals:Tuple[Tensor,Tensor] = None

        # self.render_predictions = None

        self.previous_state = []

        self.probs_max = None
        self.probs_mean = None
        self.probs_std = None
        self.probs_gamma = 1 - math.log(2) / 6


        self.action_list = []

        self.pbar = None
        if self.verbose:
            self.pbar = tqdm(total=0)
            # self.timekeeper = timekeeper(save_path="env", save_every=2000, locked=True)
        
        self.reset()
        _, _, _, _, info, *_ = self.step(0)
        self.info_dim = len(info)

        self.reset()

    
    def report(self, *args):
        if self.verbose:
            if self.pbar is not None:
                self.pbar.write(' '.join(tuple(map(str,args))))
            else:
                print(*args)


    def wrap_env(self, env):
        # Apply Wrappers to environment
        # env = CompatibilityWrapper(env)
        env = JoypadSpace(env, self.basic_actions)
        # env = FrameStack(env, num_stack=4)
        env = StackFrames(env, num_stack=4)  
        env = SkipFrame(env, skip=4)
  
        env = StackChannels(env)
        # env = DelTop(env, border_size=32)
        # env = DelBottom(env, border_size=16)
        # env = NegateBorder(env, border_size=8)
        env = NormalizeObservation(env)
        # env = CompatibilityWrapper(env)
        
        return env


    def make_env(self, game, world, stage):
        env = gym_super_mario_bros.SuperMarioBrosEnv('vanilla', False if game == 'SuperMarioBros' else True, target=(int(world), int(stage)))
        env = self.wrap_env(env)

        return env


    def reset(self, level=None, level_counts=None, game=None, world=None, stage=None):
        self.level = -1

        # self.max_level = max_level

        self.true_lives = 3
        self.status = 'small'
        self.previous_action = 7

        # print("env reset", type(self))

        # if self.pbar is not None:
        #     self.pbar.reset(total = 0)

        return self.next_level(level=level, level_counts=level_counts, game=game, world=world, stage=stage)
    

    def gen_episode_id(self):
        self.episode_id = random.randrange(sys.maxsize)


    def next_level(self, level=None, level_counts=None, game=None, world=None, stage=None):
        
        if self.random_parameters:
            self.cur_gammas =       {k:random.random() * (self.gamma_ranges[k][1] - self.gamma_ranges[k][0]) + self.gamma_ranges[k][0] for k in self.gamma_ranges}
            self.cur_mcts_rewards = {k:random.random() * (self.reward_ranges[k][1] - self.reward_ranges[k][0]) + self.reward_ranges[k][0] for k in self.reward_ranges}
            self.cur_tau =          {k:random.random() * (self.tau_ranges[k][1] - self.tau_ranges[k][0]) + self.tau_ranges[k][0] for k in self.tau_ranges}
        else:
            self.cur_gammas =       self.gammas_halflife.copy()
            self.cur_mcts_rewards = self.mcts_rewards.copy()
            self.cur_tau =          self.mcts_tau.copy()

        # if level_counts is not None:
        #     print(level_counts)

        # print("Gammas:", self.cur_gammas, end="\n\n")
        # print("Rewards:", self.cur_mcts_rewards)

        self.probs_max = None
        self.probs_mean = None
        self.probs_std = None

        i = 0
        file_name = f'outputs\output_{self.game}_{self.world}_{self.stage}_{i}.mp4'
        while os.path.isfile(file_name):
            i += 1
            file_name = f'outputs\output_{self.game}_{self.world}_{self.stage}_{i}.mp4'

        if game is not None and world is not None and stage is not None:
            self.game = game
            self.world = world
            self.stage = stage
        else:
            if level is not None:
                self.level = self.levels[level % len(self.levels)]
            else:
                if self.random_levels:
                    if level_counts is not None:
                        level_counts = level_counts.copy()
                        m = min([level_counts[i] for i in self.levels])
                        self.level = random.choice([i for i in self.levels if level_counts[i] == m])
                    else:
                        self.level = random.choice([i for i in self.levels])
                else:
                    self.level += 1
                    while self.level <= max(self.levels) and self.level not in self.levels:
                        self.level += 1
                    if self.level > max(self.levels):
                        self.level = self.levels[0]

            self.game = self.games[self.level // 32]
            self.world = self.worlds[(self.level % 32) // 4]
            self.stage = self.stages[self.level % 4]

        self.delay = self.start_delay
        self.is_done_delay = self.end_delay

        def create_video_from_numpy_array(frames, filename, fps=30):
            """
            Creates a video file from a sequence of NumPy array frames.

            Args:
                frames (list): A list of NumPy arrays representing video frames.
                filename (str): The output video filename.
                fps (int): Frames per second for the output video.
            """

            with imageio.get_writer(filename, fps=fps) as writer:
                for frame in frames:
                    writer.append_data(frame)

        # print(None if self.replay_frames is None else len(self.replay_frames))
        if self.replay_frames and len(self.replay_frames) > 5:

            create_video_from_numpy_array(self.replay_frames, file_name, 60)
            
        self.replay_frames = []

        self.is_done = False
        self.returns = None

        self.previous_states = []
        self.action_list = []

        self.time = 0
        self.x_pos = 0
        self.y_pos = 0
        self.furthest_x = -np.inf
        self.ground_time = 0
        self.frame = 1
        self.life = 3
        self.coins = 0
        self.score = 0
        self.substep = 0
        self.progress = self.base_progress
        self.reward_totals = {k:0 for k in self.mcts_rewards}
        self.probs = None
        self.vals = None
        
        k = f'{self.world}-{self.stage}'
        # print("\t\t\t", k)
        
        if self.use_env_dict:
            if k not in self.env_dict:
                self.env_dict[k] = self.make_env(self.game, self.world, self.stage)
            self.env = self.env_dict[k]
        else:
            if self.env is not None:
                self.env.close()
            self.env = self.make_env(self.game, self.world, self.stage)

        # self.episode_id = random.randint(~sys.maxsize, sys.maxsize)
        self.gen_episode_id()

        self.action_space = self.env.action_space
        self.observation_space = self.env.observation_space

        self.action_history = np.zeros((self.history_dim, self.action_dim))
        self.position_history = np.zeros((self.history_dim, 2))
        self.movement_history = np.zeros((self.history_dim, 2))
        self.acceleration_history = np.zeros((self.history_dim, 2))
        self.reward_history = np.zeros((self.history_dim, len(self.mcts_rewards)))

        return self.env.reset()


    def reset_level(self):
        self.level -= 1
        return self.next_level()


    def one_hot(self, hot, n):
        v = [0]*n
        v[hot] = 1
        # self.report(v)
        return v
    
    def calc_progress_rate(self):
        return self.progress / self.frame * self.progress_rate

    def make_info_vector(self, info):
        info_vector = [
            *self.action_history.reshape(self.history_dim * self.action_dim),
            (info['coins'] - self.coins),
            info['coins'],
            (1 if info['flag_get'] else 0),
            info['life'] - self.life,
            # self.true_lives,
            1 if self.is_done else 0,
            (info['score'] - self.score),
            *self.one_hot(self.level, self.num_levels),
            *[self.reward_totals[k] for k in self.mcts_rewards],
            (1 if info['status'] == 'fireball' else 0),
            (1 if info['status'] == 'tall' else 0),
            (1 if info['status'] == 'small' else 0),
            (1 if info['status'] == 'fireball' and self.status in ['tall', 'small'] else 0),
            (1 if info['status'] == 'tall' and self.status == 'small' else 0),
            *self.position_history.reshape(self.history_dim * 2),
            *self.movement_history.reshape(self.history_dim * 2),
            *self.acceleration_history.reshape(self.history_dim * 2),
            *self.reward_history.reshape(self.history_dim * len(self.mcts_rewards)),
            info['x_pos'],
            info['y_pos'],
            info['time'],
            self.frame,
            self.calc_progress_rate(),
            # 0, # encoder version
        ]
        return info_vector

    def update_self_info(self, info):
        self.coins = info['coins']
        self.life = int(info['life'])
        self.score = info['score']
        self.status = info['status']
        self.x_pos = info['x_pos']
        self.y_pos = info['y_pos']
        self.time = info['time']
    
    def step(self, action, probs=None, vals=None):
        return self.main_step(action, probs=probs, vals=vals)
    
    # def sub_step(self, action):
    #     pass

    def main_step(self, super_action, probs=None, vals=None):
        
        action_queue = self.actions[super_action].copy()
        num_steps = len(action_queue)
        assert num_steps > 0

        reward = {k:0 for k in self.mcts_rewards}

        while action_queue:

            action_key = action_queue.pop(0)

            self.frame += 1
            
            if probs is not None and vals is not None:
                self.probs = probs
                self.vals = vals

            if self.pbar is not None:
                self.pbar.update(1)
                # self.timekeeper.update("step")

            action = self.basic_actions.index(action_key)

            if self.delay > 0:
                action = self.basic_actions.index(['NOOP'])
                # action = action

            if self.is_done:
                
                next_state, reward, _, done, info_vector, _, lose, win, _, _ = self.returns

                self.frame += 1

                self.is_done_delay -= 1
                if self.is_done_delay > 0:
                    done = False
                    self.returns = next_state, reward, self.reward_totals.copy(), done, info_vector, self.frame, lose, win, self.episode_id, self.level
                elif self.is_done_delay == 0:
                    done = True
                    self.returns = next_state, reward, self.reward_totals.copy(), done, info_vector, self.frame, lose, win, self.episode_id, self.level
                    break
            
            else:
            
                self.action_list.append(action)
                self.previous_action = action

                # print("action", action)
                next_state, _, done, info = self.env.step(int(action))
                self.previous_states.append(next_state) # For display (render)

                # self.timekeeper.update("b")

                self.action_history[1:] = self.action_history[:-1]
                action_vector = np.zeros(self.action_dim)
                action_vector[action] = 1
                self.action_history[0] = action_vector

                # print(info['x_pos'], info['y_pos'], action, type(self))

                self.position_history[1:] = self.position_history[:-1]
                self.position_history[0] = (info['x_pos'] / 10, info['y_pos'] / 10)
                self.movement_history[1:] = self.movement_history[:-1]
                self.movement_history[0] = ((info['x_pos'] - self.x_pos) / 10, (info['y_pos'] - self.y_pos) / 10)
                self.acceleration_history[1:] = self.acceleration_history[:-1]
                self.acceleration_history[0] = self.movement_history[0] - self.movement_history[1]
                self.reward_history[1:] = self.reward_history[:-1]

                assert len(self.position_history) == self.history_dim and len(self.movement_history) == self.history_dim and len(self.acceleration_history) == self.history_dim

                # self.timekeeper.update("b")

                info_vector = self.make_info_vector(info)

                # self.timekeeper.update("c")

                if self.delay > 0:
                    self.delay -= 1
                    self.update_self_info(info)
                    reward = np.array([reward[k] for k in self.mcts_rewards])
                    reward_total = reward
                    self.returns = next_state, reward, reward_total, done, info_vector, self.frame, False, False, self.episode_id, self.level
                    return self.returns
                
                # coins	    int	The number of collected coins
                # flag_get	bool	True if Mario reached a flag or ax
                # life	    int	The number of lives left, i.e., {3, 2, 1}
                # score	    int	The cumulative in-game score
                # stage	    int	The current stage, i.e., {1, ..., 4}
                # status    str	Mario's status, i.e., {'small', 'tall', 'fireball'}
                # time	    int	The time left on the clock
                # world	    int	The current world, i.e., {1, ..., 8}
                # x_pos	    int	Mario's x position in the stage (from the left)
                # y_pos	    int	Mario's y position in the stage (from the bottom)

                # reward += ((info['x_pos'] - self.x_pos) if info['x_pos'] > self.x_pos else 0) / 100
                
                max_x = 13
                # max_y = 50

                progressed = False
                if info['x_pos'] > self.furthest_x:
                    self.furthest_x = info['x_pos']
                    progressed = True

                x = (info['x_pos'] - self.x_pos)
                y = (info['y_pos'] - self.y_pos)

                if y == 0:
                    self.ground_time += 1
                else:
                    self.ground_time = 0
                
                if abs(x) > max_x:
                    self.report('\tdx', (info['x_pos'] - self.x_pos), 'dy', (info['y_pos'] - self.y_pos), '| x_n-1', self.x_pos, 'y_n-1', self.y_pos, 'x_n', info['x_pos'], 'y_n', info['y_pos'], '| frame:', self.frame, '| done:', done)
                
                # if abs(y) > max_y:
                #     self.report('\tdy', (info['y_pos'] - self.y_pos), 'dx', (info['x_pos'] - self.x_pos), '| y_n-1', self.y_pos, 'x_n-1', self.x_pos, 'y_n', info['y_pos'], 'x_n', info['x_pos'], '| frame:', self.frame, '| done:', done)

                if (abs(x) > max_x) and not done: # pipe
                    if ((self.game, self.world, self.stage) in [("SuperMarioBros2", '3','4'), ("SuperMarioBros", '4','4'), ("SuperMarioBros", '7','4'), ("SuperMarioBros", '8','4')] and x < 0 and self.x_pos < 5119) or abs(x) > 6000:
                        # self.report('\tbad loop!')
                        reward["loop"] += 1
                    else:
                        self.report('\twarp!')
                        reward["warp"] += 1

                self.progress = self.furthest_x + self.base_progress

                # reward["sp0"] = (1 if x <= 0 else 0)
                reward["sp4"] += (1 if x >= 4 else 0)
                reward["sp10"] += (1 if x >= 10 else 0)

                # reward["weird"] += (0 if np.all(self.action_history[0] == self.action_history[1]) and np.all(self.action_history[0] == self.action_history[2]) else 1)
                # reward["weird"] = 1.0
                if np.any(self.action_history[0] != self.action_history[1]) or np.any(self.action_history[1] != self.action_history[2]) or np.any(self.action_history[0] != self.action_history[2]):
                    if np.all(self.action_history[0] == self.action_history[1]) or np.all(self.action_history[1] == self.action_history[2]) or np.all(self.action_history[0] == self.action_history[2]):
                        reward["weird"] += 0.3
                    else:
                        reward["weird"] += 1.0

                # if self.ground_time in range(1, 5+1) and "A" in self.actions[action]:
                #     reward["weird"] = 1
                
                # reward["direction"] = (0 if 'left' in self.actions[action] else 1 if 'right' in self.actions[action] else 0)

                reward["powerup"] += (1 if info['status'] != self.status and info['status'] != "small" else 0)

                # reward["tall"] = (1 if info['status'] == 'tall' and self.status == 'small' else 0)

                reward["tall"] += (1 if info['status'] in ['tall', 'fire'] else 0)

                # if info['status'] != self.status:
                #     print(info['status'])

                if info['status'] != self.status:
                    self.report(f"\t\t{info['status']}, x: {info['x_pos']}, y: {info['y_pos']}, frame: {self.frame}")

                reward["score"] += min(1, max(0, (info['score'] - self.score) / 8000))

                reward["coins"] += 1 if info['coins'] > self.coins else 0
                # self.report("reward", reward)

                if info['life'] > self.life:
                    self.report("\t\tlife +", int(info['life']) - self.life)
                    reward["powerup"] += 1
                    self.true_lives += int(info['life']) - self.life

                self.update_self_info(info)

                if info['time'] < 100:
                    done = True

                # self.report(self.progress, self.x_pos, x)

                # self.timekeeper.update("d")
                
                progress_req = 1
                if self.calc_progress_rate() < progress_req:
                    self.report(f"\tprogress: {self.progress} / {self.frame}")
                    done = True

                # episode_id = self.episode_id
                
                win = lose = False
                if done == True:
                    self.is_done = True
                    if info['flag_get']:
                        self.report("\tFlag get!: level:", (self.world, self.stage), "x:", self.x_pos, "frames:", self.frame)
                        reward["warp"] += 1
                        self.is_done = "flag_get"
                        win = True
                    elif self.calc_progress_rate() < progress_req:
                        self.report("\tTime Out: level:", (self.world, self.stage), "x:", self.x_pos, "frames:", self.frame)
                        self.is_done = "dead"
                        lose = True
                    else:
                        self.true_lives -= 1
                        self.report("\tDead: lives:", self.true_lives, "level:", (self.world, self.stage), "x:", self.x_pos, "frames:", self.frame)
                        reward["dead"] += 1
                        self.is_done = "dead"
                        lose = True
                    
                    self.report(f"\tself.level:{self.level+1}, self.world:{self.world}, self.stage:{self.stage}, win:{win}, lose:{lose}")

                for k in self.mcts_rewards:
                    self.reward_totals[k] += reward[k]

                if self.end_delay > 0:
                    done = False

                self.returns = next_state, reward, self.reward_totals.copy(), done, info_vector, self.frame, lose, win, self.episode_id, self.level

        next_state, reward, _, done, info_vector, _, lose, win, _, _ = self.returns

        _reward = np.array([reward[k] for k in self.mcts_rewards])
        reward_total = np.array([self.reward_totals[k] for k in self.reward_totals])
        self.reward_history[0] = _reward

        return next_state, _reward/num_steps, reward_total, done, info_vector, self.frame, lose, win, self.episode_id, self.level


    def render(self, logger=None, silent=False, recon_frame=None):
        # sleep(0.06)
        if logger is not None:
            while logger.plt_lock == True:
                sleep(0.01)
            logger.plt_lock = True

            c_dict = {}
            for c in range(1, 11):
                c_dict[c] = np.array([0,20,20]) * (10-c)/9 + np.array([0,120,120]) * (c-1)/9
            for c in range(11, 20):
                c_dict[c] = np.array([0,120,120]) * (20-c)/10 + np.array([255,255,0]) * (c-10)/10
            c_dict[20] = np.array([255,255,255])
            c_dict[0] = np.array([0,20,20])

            c_dict_2 = {}
            for c in range(1, 11):
                c_dict_2[c] = np.array([0,20,20]) * (10-c)/9 + np.array([0,120,120]) * (c-1)/9
            for c in range(11, 20):
                c_dict_2[c] = np.array([0,120,120]) * (20-c)/10 + np.array([255,0,255]) * (c-10)/10
            c_dict_2[20] = np.array([255,255,255])
            c_dict_2[0] = np.array([0,20,20])

            # c_dict = {}
            # for c in range(1, 10):
            #     c_dict[c] = np.array([255,0,0]) * (9-c)/8 + np.array([255,255,0]) * (c-1)/8
            # for c in range(10, 16):
            #     c_dict[c] = np.array([255,255,0]) * (15-c)/5 + np.array([0,255,0]) * (c-10)/5
            # for c in range(16, 20):
            #     c_dict[c] = np.array([0,255,0]) * (20-c)/4 + np.array([0,255,255]) * (c-16)/4
            # c_dict[20] = np.array([255,255,255])

            while self.previous_states:
                previous_state = self.previous_states.pop(0)

                for a in range(0, 12, 3):
                    b = a+3

                    if recon_frame is not None:
                        new_frame = (np.transpose(previous_state[0][a:b],[1,2,0])*255).astype(np.uint8).repeat(6, axis=0).repeat(6, axis=1)
                        new_frame = np.concatenate([new_frame, (np.transpose(recon_frame[0][a:b],[1,2,0])*255).astype(np.uint8).repeat(6, axis=0).repeat(6, axis=1)], axis=1)
                    
                    else:
                        new_frame = (np.transpose(previous_state[0][a:b],[1,2,0])*255).astype(np.uint8).repeat(8, axis=0).repeat(8, axis=1)

                        ox0 = new_frame.shape[1]

                        template = self.template.copy()
                        template[:new_frame.shape[0], :new_frame.shape[1]] = new_frame
                        new_frame = template

                        if self.vals is not None:

                            vals, v_ranks = self.vals[0].squeeze(0), self.vals[1].squeeze(0)

                            oy1, ox1 = 22, 19
                            oy2, ox2 = 27, 17

                            ox4 = 2736

                            sy, sx = 42, 26

                            for yi in range(20):

                                oy = oy1 + (yi)*oy2 + yi*sy

                                for xi in range(10):

                                    ox = ox4 + ox1 + (xi)*ox2 + xi*sx

                                    new_frame[oy+int((sy-2)*(1-vals[yi,xi])):oy+sy, ox:ox+sx] = c_dict[int(v_ranks[yi, xi])]

                                ox = ox0 + ox1
                                _ox = ox4 + ox1 + 10*ox2 + 10*sx
                                if yi == self.previous_action:
                                    boarder_outer = 12
                                    boarder_inner = 6
                                    tmp = new_frame[oy-boarder_inner:oy+sy+boarder_inner, ox-boarder_inner:_ox+boarder_inner].copy()
                                    new_frame[oy-boarder_outer:oy+sy+boarder_outer, ox-boarder_outer:_ox+boarder_outer] = (255,255,255)
                                    new_frame[oy-boarder_inner:oy+sy+boarder_inner, ox-boarder_inner:_ox+boarder_inner] = tmp

                                ox = ox0 + ox1 + (10)*ox2 + 10*sx
                                new_frame[oy:oy+sy, ox:ox+int((ox2+sx*2-3)*vals[yi,10]+3)] = c_dict_2[int(v_ranks[yi, 10])]


                            if a == 0:
                                probs, p_ranks = self.probs[0].squeeze(0), self.probs[1].squeeze(0)

                                alpha = 0.01
                                new_max = probs.amax(dim=0, keepdim=True)
                                new_mean = probs.mean(dim=0, keepdim=True)
                                new_std = probs.std(dim=0, keepdim=True)

                                if self.probs_max is None:
                                    self.probs_max = new_max * 0 + 1
                                    self.probs_mean = new_mean * 0 + 1
                                    self.probs_std = new_std * 0 + 1
                                else:
                                    # self.probs_max = self.probs_max * (1-alpha) + new_max * alpha
                                    pass

                                torch.maximum(self.probs_max, new_max, out=self.probs_max)
                                self.probs_mean = self.probs_mean * self.probs_gamma + new_mean * (1 - self.probs_gamma)
                                self.probs_std = self.probs_std * self.probs_gamma + new_std * (1 - self.probs_gamma)

                                probs /= self.probs_max
                                # probs = ((probs - self.probs_mean) * self.probs_std)
                                # for i,k in enumerate(list(self.mcts_rewards.keys())):
                                #     probs[i] = self.mcts_rewards[k]
                                # probs = torch.softmax(probs, dim=1)

                            for yi in range(20):

                                oy = oy1 + (yi)*oy2 + yi*sy

                                for xi in range(10):

                                    ox = ox0 + ox1 + (xi)*ox2 + xi*sx

                                    new_frame[oy+int((sy-2)*(1-probs[yi,xi])):oy+sy, ox:ox+sx] = c_dict_2[int(p_ranks[yi, xi])]

                                # ox = ox4 + ox1 + (10)*ox2 + 10*sx
                                # new_frame[oy:oy+sy, ox:ox+int((ox2+sx*2-3)*probs[yi,10]+3)] = c_dict_2[int(p_ranks[yi, 10])]

                    self.replay_frames.append(new_frame)

            # plt.imshow(np.transpose(self.previous_state[0][0:3],[1,2,0]))
            # plt.savefig('_eval_step.png')
            # plt.figure().clear()
            # plt.close()
            # plt.cla()
            # plt.clf()

            logger.plt_lock = False

        if not silent:
            self.env.render()


    def clone(self):
        new_env = BlankMarioEnv(self, random_levels=self.random_levels, verbose=False, use_env_dict=False)

        for k in self.__dict__:
            if k == 'env':
                new_env.__dict__[k] = self.make_env(self.game, self.world, self.stage)
                new_env.__dict__[k].reset()
            elif k in {'use_env_dict', 'random_levels', 'verbose'}:
                pass
            elif k in {'pbar', 'replay_frames', 'env_dict'}:
                new_env.__dict__[k] = None
            # elif k in {'stages', 'worlds', 'actions', 'rewards', 'eval_rewards', 'gammas_halflife', 'levels', 'level', 'delay'}:
            #     new_env.__dict__[k] = self.__dict__[k]
            else:
                new_env.__dict__[k] = deepcopy(self.__dict__[k])

        return new_env
    

    def restore_to(self, env):
        for k in self.__dict__:
            if k == 'env':
                pass
            elif k in {'use_env_dict', 'random_levels', 'verbose'}:
                pass
            elif k in {'pbar', 'replay_frames', 'env_dict'}:
                self.__dict__[k] = None
            # elif k in {'stages', 'worlds', 'actions', 'rewards', 'eval_rewards', 'gammas_halflife', 'levels', 'level', 'delay'}:
            #     self.__dict__[k] = env.__dict__[k]
            else:
                self.__dict__[k] = deepcopy(env.__dict__[k])
    
    
class BlankMarioEnv(MarioEnv):

    def __init__(self, from_env, random_levels=False, verbose=True, use_env_dict=True):
        # super().__init__(random_levels, verbose, use_env_dict)
        self.random_levels = random_levels
        self.verbose = verbose
        self.use_env_dict = use_env_dict

        for k in from_env.__dict__:
            self.__dict__[k] = None