import os

# from scipy.stats.morestats import Variance
os.environ['KMP_DUPLICATE_LIB_OK']='True'

import random, datetime
from pathlib import Path
import torch

import gym
import gym_super_mario_bros
from gym.wrappers import FrameStack, GrayScaleObservation, TransformObservation
from nes_py.wrappers import JoypadSpace

from mario_env import MarioEnv

from agent import Agent
from metrics import MetricLogger
# from wrappers import ResizeObservation, SkipFrame

import pickle
import os
import shutil

import numpy as np

# import neural_latconv2

# Backup Code
code_files = [file for file in os.listdir() if file.endswith('.py')]

# Initialize  environment
env = MarioEnv()

save_dir = Path('checkpoints') / datetime.datetime.now().strftime('%Y-%m-%dT%H-%M-%S')
save_dir = Path('checkpoints') / '2022-06-09T03-36-52'
# 
checkpoint = None
checkpoint = save_dir.joinpath("mario_net_35.chkpt")


if not os.path.isdir(save_dir):
    save_dir.mkdir(parents=True)

backup_dir = save_dir / ('_code_backup_'+datetime.datetime.now().strftime('%Y-%m-%dT%H-%M-%S'))
backup_dir.mkdir(exist_ok=True)
[shutil.copyfile(file, backup_dir/file) for file in code_files]


agent = Agent(
    state_dim=(4, 84, 84),
    action_dim=env.action_dim,
    info_dim=env.info_dim,
    latent_dim=(64, 5, 5),
    save_dir=save_dir,
    env=env,
    checkpoint=checkpoint,
    cuda=False,
)

# agent.net.next_AEnc = neural_latconv2.SnakeVAEnc(
#     input_dim=(4, 84, 84),
#     action_dim=env.action_dim,
#     info_dim=env.info_dim,
#     latent_dim=(64, 5, 5),
# )
# from torchinfo import summary
# summary(agent.net.next_AEnc, input_size=(3000,)+(4, 84, 84))

new_logger = MetricLogger(save_dir)
new_logger.__dict__.update(agent.logger.__dict__)
agent.logger = new_logger

# agent.logger.curr_ep_AEnc_loss_length = agent.logger.curr_ep_loss_length

# agent.logger.moving_avg_ep_avg_losses = [np.log10(v) for v in agent.logger.moving_avg_ep_avg_losses]
# agent.logger.moving_avg_ep_avg_losses = [0 if not v else 1 for v in agent.logger.moving_avg_ep_avg_losses]
# agent.logger.moving_avg_ep_avg_AEnc_losses = [np.log10(v) for v in agent.logger.moving_avg_ep_avg_AEnc_losses]
# agent.logger.moving_avg_ep_avg_AEnc_losses = [0 if not v else 1 for v in agent.logger.moving_avg_ep_avg_AEnc_losses]


episodes = 4000000

series_len = 200

pred_state = None

# state = env.reset(agent.current_level, agent.current_level, 3) #Places game into starting empty state
state = agent.next_episode()
previous_state = state
previous_action = 0
second_previous_action = 0
reward = 0
previous_reward = 0

# agent.reset()

# logger.reset()

# agent.exploration_rate = 0.2 # 0.50

# torch.autograd.set_detect_anomaly(True)

### for Loop that train the model num_episodes times by playing the game
playing_game = True
while playing_game:
    
    playing_episode = True

    # Play the game!
    while playing_episode:

        # 3. Show environment (the visual)
        # agent.env.render()
        # env.render(pred_state, constant=True)

        # 4. Run agent on the state
        action, _, pred_state, next_latent = agent.act(state, previous_action)

        # agent.env.render(torch.tensor(state).view(1,2,84,84))
        agent.env.render(pred_state)

        # 5. Agent performs action
        next_state, next_reward, done, info, step, previous_action, second_previous_action, lose, win = agent.env.step(action)
        # print(reward)
        
        # 7. Remember
        agent.cache(
            previous_state=previous_state,
            state=state,
            next_state=next_state,
            
            second_previous_action=second_previous_action,
            previous_action=previous_action,
            action=action,
            action_history=agent.env.action_history,
            
            next_reward=next_reward,
            reward=reward,
            previous_reward=previous_reward,

            done=done,
            info=info,
            step=step,
        )

        # # 8. Learn
        # mem = agent.learn()

        # # 9. Logging
        # agent.logger.log_step(reward, np.log10(mem.loss) if mem.loss else None, np.log10(mem.AEnc_loss) if mem.AEnc_loss else None, mem.q)

        # 10. Update state and latent
        previous_state = state
        state = next_state
        previous_reward = reward
        reward = next_reward
        # previous_action = action

        # 6. Check if end of game
        if lose or win:
            if win:
                print("\t\tWin!!!")

            stage = agent.env.stage
            world = agent.env.world

            next_state = agent.next_episode()
            state = next_state
            reward = 0
            previous_reward = 0
            frame = 1

            playing_episode = False


    # agent.logger.log_episode()

    # if agent.episode % 1 == 0:
    #     agent.logger.record(
    #         episode=agent.episode-1,
    #         epsilon=agent.exploration_rate*agent.exploration_modifier,
    #         learningrate=agent.optimizer_learningrate*agent.learningrate_modifier,
    #         memory=(len(agent.memory),len(agent.archive)),
    #         level=(world, stage),
    #         step=agent.curr_step,
    #         save_dir=agent.save_dir,
    #     )

