import os

# from scipy.stats.morestats import Variance
os.environ['KMP_DUPLICATE_LIB_OK']='True'

import random
from pathlib import Path
import torch

import gym
import gym_super_mario_bros
from gym.wrappers import FrameStack, GrayScaleObservation, TransformObservation
from nes_py.wrappers import JoypadSpace

from mario_env import MarioEnv
# from mcts import mcts_env

from agent import Agent
from metrics import MetricLogger
# from wrappers import ResizeObservation, SkipFrame

import pickle
import os
import shutil, datetime
from threading import Thread
# import multiprocessing as mp
# mp.
import numpy as np
from time import sleep

from collections import deque

from actors import actor_primary, actor_secondary, actor_player_driven, actor_render, actor_double_render, bot_learn, bot_recall, bot_save

# import warnings
# warnings.filterwarnings('ignore')

# Backup Code
code_files = [file for file in os.listdir() if file.endswith('.py')]

# Initialize primary environment
env = MarioEnv(True)
print("env.info_dim", env.info_dim)

save_dir = Path('checkpoints') / datetime.datetime.now().strftime('%Y-%m-%dT%H-%M-%S')
checkpoint = None

# save_dir = Path('checkpoints') / ''
# save_dir = Path('checkpoints') / '2022-11-10T11-59-14'
# save_dir = Path('checkpoints') / '2022-12-18T20-40-52'
# save_dir = Path('checkpoints') / '2022-12-19T15-38-30'
# save_dir = Path('checkpoints') / '2022-12-23T13-30-19'
# save_dir = Path('checkpoints') / '2022-12-29T18-14-28'
# save_dir = Path('checkpoints') / '2022-12-30T21-40-10'
# save_dir = Path('checkpoints') / '2023-01-01T20-24-03'
# save_dir = Path('checkpoints') / '2023-01-02T16-00-45'
# save_dir = Path('checkpoints') / '2023-01-07T13-33-08'
# save_dir = Path('checkpoints') / '2023-01-27T16-36-37'
# save_dir = Path('checkpoints') / '2023-01-29T13-38-45'
# save_dir = Path('checkpoints') / '2023-02-19T13-14-26'
# save_dir = Path('checkpoints') / '2023-03-01T19-15-31'
# save_dir = Path('checkpoints') / '2023-03-22T19-47-20' 
# save_dir = Path('checkpoints') / '2023-03-26T11-49-16'
# save_dir = Path('checkpoints') / '2023-03-28T15-24-52'
# save_dir = Path('checkpoints') / '2023-04-12T19-18-24'
# save_dir = Path('checkpoints') / '2023-04-18T19-52-47'
# save_dir = Path('checkpoints') / '2023-04-23T14-38-48'
# save_dir = Path('checkpoints') / '2023-04-25T20-07-16'
# save_dir = Path('checkpoints') / '2023-07-31T20-42-14'
# save_dir = Path('checkpoints') / '2023-08-10T14-45-56'
# save_dir = Path('checkpoints') / '2023-09-04T15-36-04'
# save_dir = Path('checkpoints') / '2023-09-08T18-49-42'
# save_dir = Path('checkpoints') / '2023-10-01T19-07-52'
# save_dir = Path('checkpoints') / '2023-10-27T19-22-02'
# save_dir = Path('checkpoints') / '2023-10-29T00-24-09'
# save_dir = Path('checkpoints') / '2023-10-31T15-14-14'
# save_dir = Path('checkpoints') / '2024-05-03T17-16-42'
# save_dir = Path('checkpoints') / '2024-05-08T23-15-01'
# save_dir = Path('checkpoints') / '2024-05-12T04-45-28'
# save_dir = Path('checkpoints') / '2024-05-20T18-08-20'
# save_dir = Path('checkpoints') / '2024-05-27T15-04-32'
# save_dir = Path('checkpoints') / '2024-06-08T12-40-27'
# save_dir = Path('checkpoints') / '2024-06-23T12-29-08'
# save_dir = Path('checkpoints') / '2024-07-14T03-46-52'
# save_dir = Path('checkpoints') / '2024-09-07T14-42-25'
# save_dir = Path('checkpoints') / '2024-10-01T00-28-48'
# save_dir = Path('checkpoints') / '2024-10-03T10-57-27'
# save_dir = Path('checkpoints') / '2024-10-15T10-32-12'
# save_dir = Path('checkpoints') / '2024-10-28T20-11-14'
# save_dir = Path('checkpoints') / '2024-11-09T13-50-20'
# save_dir = Path('checkpoints') / '2024-11-20T21-08-54'
# save_dir = Path('checkpoints') / '2024-11-26T18-39-45'
# save_dir = Path('checkpoints') / '2024-12-01T13-06-03'
# save_dir = Path('checkpoints') / '2024-12-03T20-11-12'
# save_dir = Path('checkpoints') / '2024-12-15T14-15-11'
# save_dir = Path('checkpoints') / '2025-01-23T14-37-33'
# save_dir = Path('checkpoints') / '2025-03-10T16-36-34'
save_dir = Path('checkpoints') / '2025-04-01T18-07-50'
# save_dir = Path('checkpoints') / ''
# save_dir = Path('checkpoints') / ''
# save_dir = Path('checkpoints') / ''
# save_dir = Path('checkpoints') / ''

# checkpoint = save_dir.joinpath("_mario_net_encoder_backup.chkpt")
# checkpoint = save_dir.joinpath("_mario_net_training_start.chkpt")
checkpoint = save_dir.joinpath("_mario_net_277.chkpt")

expert_episodes = [
    # save_dir.joinpath("_player_episodes1.1.1.states"),
    # save_dir.joinpath("_player_episodes1.2.1.states"),
    # save_dir.joinpath("_player_episodes1.3.1.states"),
    # save_dir.joinpath("_player_episodes1.4.1.states"),
    # save_dir.joinpath("_player_episodes2.2.1.states"),
]

training = True
# training = False
# training = "player"

if training:
    if not os.path.isdir(save_dir):
        save_dir.mkdir(parents=True)
        (save_dir / "_code_backups").mkdir(parents=True)

    backup_dir = save_dir / "_code_backups" / ('_code_backup_'+datetime.datetime.now().strftime('%Y-%m-%dT%H-%M-%S'))
    backup_dir.mkdir(exist_ok=True)
    [shutil.copyfile(file, backup_dir/file) for file in code_files]

num_historic_models, model_history_len = 1, 5

agent = Agent(
    state_dim=(12, 240-32-16, 256),
    action_dim=env.action_dim,
    info_dim=env.info_dim,
    # latent_dim=(1024*12,),
    latent_dim=(768, 6, 8),
    save_dir=save_dir,
    env=env,
    checkpoint=checkpoint,
    cuda=True,
    num_historic_models=num_historic_models,
    model_history_len=model_history_len,
    starting_level=30,
    load_archive=training,
    testing=not training,
    expert_episodes=expert_episodes,
)
# agent.env = mcts_env(agent)

# agent.current_level = 1

# agent.sync_overseer.learning_burnin = 200

print ("Model #Params: %dK" % (sum([x.nelement() for x in agent.net.models["learning"].parameters()]) / 1000,))
print ("AEnc #Params: %dK" % (sum([x.nelement() for x in agent.net.models["auto_encoder"].parameters()]) / 1000,))


new_logger = MetricLogger(save_dir)
new_logger.__dict__.update(agent.logger.__dict__)
new_logger.plt_lock = False
# new_logger.history.reward = agent.logger.ep_rewards
# new_logger.history.length = agent.logger.ep_lengths
# new_logger.history.loss = agent.logger.ep_avg_losses  
# new_logger.history.AEnc_loss = agent.logger.ep_avg_AEnc_losses
# new_logger.history.q = agent.logger.ep_avg_qs
# new_logger.history.sd_loss = [0 for _ in agent.logger.ep_avg_losses]
# new_logger.history.sd_AEnc_loss = [0 for _ in agent.logger.ep_avg_AEnc_losses]
# new_logger.history.sd_q = [0 for _ in agent.logger.ep_avg_qs]
new_logger.reset_time()
agent.logger = new_logger
agent.logger.init_episode()
# agent.logger.curr_ep["reward_total"] = []
# agent.logger.history["reward_total"] = [None]
# agent.logger.history["sd_reward_total"] = [None]
# agent.logger.history["q"] = agent.logger.history["q"][:-5]
# agent.logger.history["sd_q"] = agent.logger.history["sd_q"][:-5]
# agent.logger.reset()
agent.logger.plot()


# agent.exploration_rate = agent.exploration_rate_min

# agent.logger.reset()
# agent.exploration_rate = agent.exploration_rate_max


# agent.reset_network()
# agent.reset_archive()
# agent.logger.reset()
# agent.sync_overseer.learning_burnin = agent.initial_burnin
# agent.exploration_rate = agent.exploration_rate_max
# agent.exploration_rate = agent.exploration_rate_min
# agent.episode = agent.AEnc_first_sync
# # agent.episode_no = 60
# agent.last_save = 0
# agent.last_sync = 0
# agent.curr_step = 0
# agent.net.times_synced = 1
# agent.last_save_path = None
# agent.AEnc_burnin = False
# # agent.AEnc_burnin = True
# agent.net.encoder_synced = True
# agent.inactive_episodes = set()

# # agent.net.times_synced = 0
# # agent.AEnc_burnin = True
# # agent.net.encoder_synced = False

# agent.logger.reset()
# agent.exploration_rate = agent.exploration_rate_max






print("Starting Actors:")

num_agents = 4
num_random = 3

num_random = min(num_agents-1, num_random)

if training:
    # actor_primary, actor_secondary, actor_render, bot_cycle, bot_learn, bot_recall, bot_save
    if training == "player":
        print("player")
        agent.reset_archive()
        primary = actor_player_driven(agent, num_historic_models)
        Thread(target=primary.run).start()
    else:
        print("primary")
        primary = actor_primary(agent, num_historic_models)
        # primary = actor_primary(agent, num_historic_models, random_levels=True)
        Thread(target=primary.run).start()
        print("secondary")
        for _ in range(num_agents-num_random-1):
            secondary = actor_secondary(agent, 1.0)
            Thread(target=secondary.run).start()
        for _ in range(num_random):
            secondary = actor_secondary(agent, 1.0, True)
            Thread(target=secondary.run).start()

    print("learn")
    learn = bot_learn(agent)
    Thread(target=learn.run).start()
    # print("cycle")
    # cycle = bot_cycle(agent)
    # Thread(target=cycle.run).start()
    print("recall")
    recall = bot_recall(agent)
    Thread(target=recall.run).start()
    # print("save")
    # save = bot_save(agent)
    # Thread(target=save.run).start()

if training == "player":
    while True:
        primary.render(logger=agent.logger)

if not training:
    agent.exploration_rate_min = 0.01
    agent.exploration_rate = agent.exploration_rate_min

    render = actor_render(agent, random_levels=True, silent=training)

    while True:
        render.render(logger=agent.logger)
