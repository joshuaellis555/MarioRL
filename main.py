import os

# from scipy.stats.morestats import Variance
os.environ['KMP_DUPLICATE_LIB_OK']='True'

import random
from pathlib import Path
import torch

import gym
import gym_super_mario_bros
# from gym.wrappers import FrameStackObservation, GrayScaleObservation, TransformObservation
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

from actors import actor_primary, actor_secondary, actor_player_driven, actor_render, actor_mcts, bot_learn, bot_recall, bot_save

# import warnings
# warnings.filterwarnings('ignore')

# Backup Code
code_files = [file for file in os.listdir() if file.endswith('.py')]

# Initialize primary environment

save_dir = Path('checkpoints') / datetime.datetime.now().strftime('%Y-%m-%dT%H-%M-%S')
checkpoint = None

# save_dir = Path('checkpoints') / '2025-04-01T18-07-50'
# save_dir = Path('checkpoints') / '2025-06-30T01-55-23'
# save_dir = Path('checkpoints') / '2025-07-04T11-31-37'
save_dir = Path('checkpoints') / '2026-03-01T12-51-59'
# save_dir = Path('checkpoints') / ''
# save_dir = Path('checkpoints') / ''
# save_dir = Path('checkpoints') / ''
# save_dir = Path('checkpoints') / ''
# save_dir = Path('checkpoints') / ''

# checkpoint = save_dir.joinpath("_mario_net_encoder_backup.chkpt")
# checkpoint = save_dir.joinpath("_mario_net_training_start.chkpt")
checkpoint = save_dir.joinpath("_mario_net_10.chkpt")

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

# if training:
if not os.path.isdir(save_dir):
    save_dir.mkdir(parents=True)
    (save_dir / "_code_backups").mkdir(parents=True)

backup_dir = save_dir / "_code_backups" / ('_code_backup_'+datetime.datetime.now().strftime('%Y-%m-%dT%H-%M-%S')+("" if training else "_eval"))
backup_dir.mkdir(exist_ok=True)
[shutil.copyfile(file, backup_dir/file) for file in code_files]

num_historic_models, model_history_len = 1, 5

env = MarioEnv(True, random_parameters=training)
print("env.info_dim", env.info_dim)

agent = Agent(
    state_dim=(12, 240, 256),
    action_dim=env.action_dim,
    info_dim=env.info_dim,
    latent_dim=(1024*16,),
    save_dir=save_dir,
    env=env,
    checkpoint=checkpoint,
    cuda=True,
    num_historic_models=num_historic_models,
    model_history_len=model_history_len,
    starting_level=48,
    load_archive=training,
    testing=not training,
    expert_episodes=expert_episodes,
)


print ("Model #Params: %dK" % (sum([x.nelement() for x in agent.net.models["learning"].parameters()]) / 1000,))
print ("AEnc Encoder #Params: %dK" % (sum([x.nelement() for x in agent.net.models["auto_encoder"].encoder.parameters()]) / 1000,))
print ("AEnc Decoder #Params: %dK" % (sum([x.nelement() for x in agent.net.models["auto_encoder"].decoder.parameters()]) / 1000,))


new_logger = MetricLogger(save_dir)
new_logger.__dict__.update(agent.logger.__dict__)
new_logger.plt_lock = False
new_logger.reset_time()
agent.logger = new_logger
agent.logger.init_episode()



agent.logger.reset()
# agent.epsilon = agent.epsilon_max
# agent.target_epsilon = agent.epsilon
# agent.reset_archive()

# agent.epsilon = agent.epsilon_min
# agent.epsilon = 1.1
# agent.target_epsilon = agent.epsilon


# agent.reset_network()
# agent.reset_archive()
# agent.logger.reset()
# agent.sync_overseer.learning_burnin = agent.initial_burnin
# agent.epsilon = agent.epsilon_max
# agent.epsilon = agent.epsilon_min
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
# agent.epsilon = agent.epsilon_max




print("Starting Actors:")

num_agents = 4

if training:
    # actor_primary, actor_secondary, actor_render, bot_cycle, bot_learn, bot_recall, bot_save
    if training == "player":
        print("player")
        agent.reset_archive()
        primary = actor_player_driven(agent, num_historic_models)
        Thread(target=primary.run).start()
    else:
        print("primary")
        # primary = actor_primary(agent, num_historic_models)
        primary = actor_mcts(agent, 1.0, True, True, render=True, primary=True)
        # primary = actor_primary(agent, num_historic_models, random_levels=True)
        Thread(target=primary.run).start()
        print("secondary")
        for _ in range(num_agents-1):
            secondary = actor_mcts(agent, 1.0, True, True, render=True)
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
        primary.run_step()

if not training:
    # agent.epsilon_min = 0.00
    agent.epsilon = agent.epsilon_min
    # agent.tau_noise = 0.01
    # agent.rank_noise = 0.01

    # render = actor_render(agent, silent=training, random_levels=True)
    render = actor_mcts(agent, 1, training, training, True, display=not training)
    # render = actor_mcts(agent, 1, training, training, False, display=False)

    while True:
        render.run_step()
