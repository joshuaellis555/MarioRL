from time import sleep, time
import gym
from gym import spaces
import gym_super_mario_bros
from gym.wrappers import FrameStack, GrayScaleObservation, TransformObservation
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

from itertools import permutations

import time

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

    def __init__(self, random_levels=False, verbose=True, use_env_dict=True):
        super(MarioEnv, self).__init__()
        # Define action and observation space
        # They must be gym.spaces objects

        # self.timekeeper = timekeeper(save_path="env")

        self.template = np.array(Image.open("Mario_overlay_template_3.png"))[:,:,:3]

        self.worlds = ['1','2','3','4','5','6','7','8']
        self.stages = ['1','2','3','4']

        self.env = None
        self.env_dict = {}
        self.use_env_dict = use_env_dict

        self.actions = [
            ['NOOP'],
            *[  
                UD + LR + A + B
                for LR in [[], ['left'], ['right']]
                for UD in [[],['down'],]
                for A in [[],['A']]
                for B in [[],['B']]
                if len(UD + LR + A + B) > 0 and ('left' not in LR or 'down' not in UD)
            ],
        ]

        self.rewards =         {"sp1":1, "sp4":2, "sp8":3,  "sp12":4,  "sp0":-3, "score":1, "coins":3, "hang_time":4,  "flag_get":20, "dead":-5}
        self.gammas_halflife = {"sp1":6, "sp4":8, "sp8":12, "sp12":16, "sp0":6,  "score":8, "coins":8, "hang_time":16, "flag_get":12, "dead":8}

        self.levels = [i for i in range(32) if (self.worlds[i // 4], self.stages[i % 4]) not in [('4','4'), ('5','4'), ('7','4'), ('8','4')]]

        # self.levels = [self.levels[i] for i in [0]]#,1,2,3,5,6]]

        self.replay_frames = []

        self.random_levels = random_levels
        # self.max_level = 30
        self.verbose = verbose

        self.action_dim = len(self.actions)
        self.history_dim = 12

        self.base_progress = 100

        self.start_delay = 7
        self.end_delay = 5

        self.frame_skip = 4

        # self.action_stack = permutations()

        self.level = None
        self.delay = None
        self.returns = None
        self.done_delay = None
        self.life = None
        self.frame = None
        self.progress = None
        self.done = None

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

        self.render_predictions = None

        self.previous_state = None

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
        env = JoypadSpace(env, self.actions)
        # env = FrameStack(env, num_stack=4)
        env = StackFrames(env, num_stack=4)  
        env = SkipFrame(env, skip=4)
  
        env = StackChannels(env)
        env = DelTop(env, border_size=32)
        env = DelBottom(env, border_size=16)
        env = NegateBorder(env, border_size=8)
        env = NormalizeObservation(env)
        
        return env


    def make_env(self, world, stage):
        env = gym_super_mario_bros.make(f'SuperMarioBros-{world}-{stage}-v0')
        env = self.wrap_env(env)

        return env


    def reset(self, level=None, level_counts=None):
        self.level = -1

        # self.max_level = max_level

        self.true_lives = 3
        self.status = 'small'
        self.previous_action = 0

        # if self.pbar is not None:
        #     self.pbar.reset(total = 0)

        return self.next_level(level=level, level_counts=level_counts)
    

    def gen_episode_id(self):
        self.episode_id = random.randrange(sys.maxsize)


    def next_level(self, level=None, level_counts=None):

        i = 0
        file_name = f'outputs\output_{self.level}_{self.world}_{i}.mp4'
        while os.path.isfile(file_name):
            i += 1
            file_name = f'outputs\output_{self.level}_{self.world}_{i}.mp4'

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

        self.world = self.worlds[self.level // 4]
        self.stage = self.stages[self.level % 4]

        self.delay = self.start_delay
        self.done_delay = self.end_delay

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

        if self.replay_frames:

            create_video_from_numpy_array(self.replay_frames, file_name, 60)
            
        self.replay_frames = []

        self.done = False
        self.returns = None

        self.time = 0
        self.x_pos = 0
        self.y_pos = 0
        self.furthest_x = -np.inf
        self.hang_time = 0
        self.frame = 1
        self.life = 3
        self.coins = 0
        self.score = 0
        self.substep = 0
        self.progress = self.base_progress
        self.reward_totals = {k:0 for k in self.rewards}
        self.probs = None
        self.vals = None
        
        k = f'{self.world}-{self.stage}'
        
        if self.use_env_dict:
            if k not in self.env_dict:
                self.env_dict[k] = self.make_env(self.world, self.stage)
            self.env = self.env_dict[k]
        else:
            if self.env is not None:
                self.env.close()
            self.env = self.make_env(self.world, self.stage)

        # self.episode_id = random.randint(~sys.maxsize, sys.maxsize)
        self.gen_episode_id()

        self.action_space = self.env.action_space
        self.observation_space = self.env.observation_space

        self.action_history = np.zeros((self.history_dim, self.action_dim))
        self.position_history = np.zeros((self.history_dim, 2))
        self.movement_history = np.zeros((self.history_dim, 2))
        self.acceleration_history = np.zeros((self.history_dim, 2))
        self.reward_history = np.zeros((self.history_dim, len(self.rewards)))

        return self.env.reset()


    def reset_level(self):
        self.level -= 1
        return self.next_level()


    def one_hot(self, hot, n):
        v = [0]*n
        v[hot] = 1
        # self.report(v)
        return v

    def make_info_vector(self, info):
        info_vector = [
            *self.action_history.reshape(self.history_dim * self.action_dim),
            (info['coins'] - self.coins),
            info['coins'],
            (1 if info['flag_get'] else 0),
            info['life'] - self.life,
            # self.true_lives,
            1 if self.done else 0,
            (info['score'] - self.score),
            *self.one_hot(self.level, 32),
            *[self.reward_totals[k] for k in self.rewards],
            (1 if info['status'] == 'fireball' else 0),
            (1 if info['status'] == 'tall' else 0),
            (1 if info['status'] == 'small' else 0),
            (1 if info['status'] == 'fireball' and self.status in ['tall', 'small'] else 0),
            (1 if info['status'] == 'tall' and self.status == 'small' else 0),
            *self.position_history.reshape(self.history_dim * 2),
            *self.movement_history.reshape(self.history_dim * 2),
            *self.acceleration_history.reshape(self.history_dim * 2),
            *self.reward_history.reshape(self.history_dim * len(self.rewards)),
            info['x_pos'],
            info['y_pos'],
            info['time'],
            self.frame,
            self.progress/self.frame,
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

    def main_step(self, action, probs=None, vals=None):
        self.frame += 1

        self.probs = probs
        self.vals = vals

        if self.pbar is not None:
            self.pbar.update(1)
            # self.timekeeper.update("step")

        if self.delay > 0:
            action = self.actions.index(['right'])

        if self.done:
            # next_state, reward, reward_total, done, info_vector, self.frame, lose, win, self.episode_id
            next_state, reward, reward_total, done, info_vector, frame, lose, win, episode_id, level = self.returns

            next_state[:,0:3] = next_state[:,3:6] = next_state[:,6:9] = next_state[:,9:12]

            # reward = np.array([1 if k=="dead" and self.done == "dead" else (1 if k=="flag_get" and self.done == "flag_get" else 0) for k in self.rewards])
            reward = np.array([0 for k in self.rewards])
            frame += 1
            
            self.done_delay -= 1
            if self.done_delay > 0:
                done = False
            elif self.done_delay == 0:
                done = True
                if not self.random_levels:
                    if self.done == "flag_get":
                        self.next_level()
                    if self.done == "dead":
                        self.reset_level()
            else:
                raise
            
            self.returns = next_state, reward, reward_total, done, info_vector, frame, lose, win, episode_id, level

            return self.returns

        next_state, _, done, info = self.env.step(int(action))
        self.previous_state = next_state # For display (render)

        # self.timekeeper.update("b")

        self.action_history[1:] = self.action_history[:-1]
        action_vector = np.zeros(self.action_dim)
        action_vector[action] = 1
        self.action_history[0] = action_vector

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

        reward = {k:0 for k in self.rewards}

        if self.delay > 0:
            self.delay -= 1
            self.update_self_info(info)
            reward = np.array([reward[k] for k in self.rewards])
            reward_total = reward.copy()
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
        max_y = 50

        progressed = False
        if info['x_pos'] > self.furthest_x:
            self.furthest_x = info['x_pos']
            progressed = True

        x = (info['x_pos'] - self.x_pos)
        y = (info['y_pos'] - self.y_pos)

        if y != 0:
            self.hang_time += 1
        else:
            self.hang_time = 0
        
        if abs(x) > max_x:
            self.report('\tdx', (info['x_pos'] - self.x_pos), 'dy', (info['y_pos'] - self.y_pos), '| x_n-1', self.x_pos, 'y_n-1', self.y_pos, 'x_n', info['x_pos'], 'y_n', info['y_pos'], '| frame:', self.frame, '| done:', done)
        
        if abs(y) > max_y:
            self.report('\tdy', (info['y_pos'] - self.y_pos), 'dx', (info['x_pos'] - self.x_pos), '| y_n-1', self.y_pos, 'x_n-1', self.x_pos, 'y_n', info['y_pos'], 'x_n', info['x_pos'], '| frame:', self.frame, '| done:', done)

        if (abs(y) > max_y or abs(x) > max_x) and not done: # pipe
            self.report('\twarp!')
            self.furthest_x = -np.inf
            reward["flag_get"] = 1

        self.progress += (x if abs(x) <= max_x else 0)

        reward["sp0"] = (1 if x <= 0 or not progressed else 0)
        reward["sp1"] = (1 if x >= 1 and progressed else 0)
        reward["sp4"] = (1 if x >= 4 and progressed else 0)
        reward["sp8"] = (1 if x >= 8 and progressed else 0)
        reward["sp12"] = (1 if x >= 12 and progressed else 0)

        reward["hang_time"] = (1 if self.hang_time > 5 else 0)
        
        # reward["direction"] = (0 if 'left' in self.actions[action] else 1 if 'right' in self.actions[action] else 0)

        # reward["fireball"] = (1 if info['status'] == 'fireball' and self.status in ['tall', 'small'] else 0)

        # reward["tall"] = (1 if info['status'] == 'tall' and self.status == 'small' else 0)

        # if info['status'] != self.status:
        #     print(info['status'])

        if info['status'] != self.status:
            self.report(f"\t\t{info['status']}, x: {info['x_pos']}, y: {info['y_pos']}, frame: {self.frame}")

        reward["score"] = 1 if info['score'] > self.score else 0

        reward["coins"] = 1 if info['coins'] > self.coins else 0
        # self.report("reward", reward)

        if info['life'] > self.life:
            self.report("\t\tlife +", int(info['life']) - self.life)
            # reward["life"] = 1
            self.true_lives += int(info['life']) - self.life

        self.update_self_info(info)

        if info['time'] < 100:
            done = True

        # self.report(self.progress, self.x_pos, x)

        # self.timekeeper.update("d")
        
        progress_req = 1
        if self.progress / self.frame < progress_req:
            self.report(f"\tprogress: {self.progress} / {self.frame} = {self.progress / self.frame} < {progress_req}")
            done = True


        # episode_id = self.episode_id
        
        win = lose = False
        if done == True:
            self.done = True
            if info['flag_get']:
                self.report("\tFlag get!: level:", (self.world, self.stage), "x:", self.x_pos, "frames:", self.frame)
                reward["flag_get"] = 1
                
                if self.level < max(self.levels) or self.random_levels:
                    # self.next_level()
                    self.done = "flag_get"
                else:
                    win = True
                    self.report("win!", win)

            else:
                self.true_lives -= 1
                self.report("\tDead: lives:", self.true_lives, "level:", (self.world, self.stage), "x:", self.x_pos, "frames:", self.frame)
                reward["dead"] = 1
                if self.true_lives > 0:
                    # self.reset_level()
                    self.done = "dead"
                else:
                    lose = True
            
            self.report(f"\tself.level:{self.level+1}, self.world:{self.world}, self.stage:{self.stage}, win:{win}, lose:{lose}")

        for k in self.rewards:
            self.reward_totals[k] += reward[k]
        
        reward = np.array([reward[k] for k in self.rewards])
        reward_total = np.array([self.reward_totals[k] for k in self.rewards])
        self.reward_history[0] = reward
        # reward = math.tanh(reward) 
        self.previous_action = action

        if self.end_delay > 0:
            done = False

        self.returns = returns = next_state, reward, reward_total, done, info_vector, self.frame, lose, win, self.episode_id, self.level

        if self.end_delay == 0:
            if not self.random_levels:
                if self.done == "flag_get":
                    self.next_level()
                if self.done == "dead":
                    self.reset_level()

        return returns


    def render(self, logger=None, silent=False):
        # sleep(0.06)
        if logger is not None:
            while logger.plt_lock == True:
                sleep(0.01)
            logger.plt_lock = True

            c_dict = {}
            for c in range(1, 11):
                c_dict[c] = np.array([0,0,0]) * (10-c)/9 + np.array([0,120,120]) * (c-1)/9
            for c in range(11, 20):
                c_dict[c] = np.array([0,120,120]) * (20-c)/10 + np.array([255,255,0]) * (c-10)/10
            c_dict[20] = np.array([255,255,255])
            c_dict[0] = np.array([0,0,0])

            c_dict_2 = {}
            for c in range(1, 11):
                c_dict_2[c] = np.array([0,0,0]) * (10-c)/9 + np.array([0,120,120]) * (c-1)/9
            for c in range(11, 20):
                c_dict_2[c] = np.array([0,120,120]) * (20-c)/10 + np.array([255,0,255]) * (c-10)/10
            c_dict_2[20] = np.array([255,255,255])
            c_dict_2[0] = np.array([0,0,0])

            # c_dict = {}
            # for c in range(1, 10):
            #     c_dict[c] = np.array([255,0,0]) * (9-c)/8 + np.array([255,255,0]) * (c-1)/8
            # for c in range(10, 16):
            #     c_dict[c] = np.array([255,255,0]) * (15-c)/5 + np.array([0,255,0]) * (c-10)/5
            # for c in range(16, 20):
            #     c_dict[c] = np.array([0,255,0]) * (20-c)/4 + np.array([0,255,255]) * (c-16)/4
            # c_dict[20] = np.array([255,255,255])

            for a in range(0, 12, 3):
                b = a+3

                new_frame = (np.transpose(self.previous_state[0][a:b],[1,2,0])*255).astype(np.uint8).repeat(8, axis=0).repeat(8, axis=1)

                ox0 = new_frame.shape[1]

                template = self.template.copy()
                template[:new_frame.shape[0], :new_frame.shape[1]] = new_frame
                new_frame = template

                if self.vals is not None:

                    vals, v_ranks = self.vals[0].squeeze(0), self.vals[1].squeeze(0)

                    oy1, ox1 = 22, 19
                    oy2, ox2 = 27, 17

                    sy, sx = 42, 26

                    for yi in range(20):

                        oy = oy1 + (yi)*oy2 + yi*sy

                        for xi in range(10):

                            ox = ox0 + ox1 + (xi)*ox2 + xi*sx

                            new_frame[oy+int((sy-2)*(1-vals[yi,xi])):oy+sy, ox:ox+sx] = c_dict[int(v_ranks[yi, xi])]

                        ox = ox0 + ox1 + (10)*ox2 + 10*sx
                        new_frame[oy:oy+sy, ox:ox+int((ox2+sx*2-3)*vals[yi,10]+3)] = c_dict[int(v_ranks[yi, 10])]

                    ox4 = 2736

                    probs, p_ranks = self.probs[0].squeeze(0), self.probs[1].squeeze(0)

                    for yi in range(20):

                        oy = oy1 + (yi)*oy2 + yi*sy

                        for xi in range(10):

                            ox = ox4 + ox1 + (xi)*ox2 + xi*sx

                            new_frame[oy+int((sy-2)*(1-probs[yi,xi])):oy+sy, ox:ox+sx] = c_dict_2[int(p_ranks[yi, xi]*2)]

                        # ox = ox4 + ox1 + (10)*ox2 + 10*sx
                        # new_frame[oy:oy+sy, ox:ox+int((ox2+sx*2-3)*probs[yi,10]+3)] = c_dict_2[int(p_ranks[yi, 10])]

                self.replay_frames.append(new_frame)

            plt.imshow(np.transpose(self.previous_state[0][0:3],[1,2,0]))
            plt.savefig('_eval_step.png')
            plt.figure().clear()
            plt.close()
            plt.cla()
            plt.clf()

            logger.plt_lock = False

        if not silent:
            self.env.render()
