import numpy as np
import torch
from time import sleep

from mario_env import MarioEnv

from agent import Agent

import torch

from tools import timekeeper

import pygame

class actor():
    def __init__(self, agent:Agent, action_ratio=1):
        self.agent = agent

        self.reward_vals = self.agent.reward_vals.cpu().squeeze().numpy()

        self.state = None
        self.next_state = None
        self.action = 0
        self.reward = 0
        self.info = None
        self.next_info = None
        self.q = None
        self.hidden_state = None
        self.next_reward_total = None

        self.probs = None
        self.vals = None

        self.done = None
        self.previous_done = None
        self.episode_id = None
        self.previous_episode_id = None

        self.env = None

        self.world = None
        self.stage = None
        self.level = None

        self.playing_game = True

        self.action_ratio = action_ratio
        self.action_furlough = 0
        self.action_steps = 0

    # def sync_with_train(self):
    #     sleep(0.01)
    #     while self.action_steps and self.agent.train_steps / self.action_steps < self.agent.train_steps_per_frame:
    #         sleep(0.01)
    #     if self.action_steps / self.action_ratio > self.agent.action_steps:
    #         self.action_steps = self.agent.action_steps * self.action_ratio

    #     self.action_steps += 1 / self.action_ratio

    def act(self, maintain_sync=True):
        if self.info is not None:

            self.action, self.q, self.probs, self.vals, _, self.hidden_state = self.agent.act(self.next_state, self.info, self.level, maintain_sync=maintain_sync, hidden_state=self.hidden_state)
  
        else:
            self.q = None

    def env_step(self, env:MarioEnv, probs=None, vals=None):
        
        self.state = self.next_state
        self.info = self.next_info

        self.previous_done = self.done
        self.previous_episode_id = self.episode_id

        self.next_state, self.next_reward, self.next_reward_total, self.done, self.next_info, self.step, self.lose, self.win, self.episode_id, self.level = env.step(self.action, probs=probs, vals=vals)

        # if self.previous_episode_id is not None and self.previous_episode_id != self.episode_id:
        #     assert self.previous_done == True
        
        self.next_state = self.agent.cache_state(self.next_state)
    
    def log_step(self):
        self.agent.logger.log_step(np.sum(self.next_reward * self.reward_vals), *self.agent.learn_results())

    def cache_step(self):
        if self.state is not None:
            self.agent.cache(
                    state=self.state,
                    next_state=self.next_state,
                    
                    action=self.action,
                    
                    next_reward=self.next_reward,

                    next_reward_total=self.next_reward_total,

                    done=self.done,

                    next_info=self.next_info,
                    info=self.info,

                    step=self.step,

                    episode_id=self.episode_id,

                    level=self.level,
                )

    def log_episode(self):
        if sum([len(self.agent.episodes[k]) for k in self.agent.episodes]) + len(self.agent.archive) < self.agent.burnin and not self.agent.AEnc_burnin:
            self.agent.logger.init_episode()
            return

        self.agent.logger.log_episode()

        # if self.agent.sync_overseer.training:
        self.agent.logger.record(
            episode=self.agent.episode_no-1,
            epsilon=self.agent.exploration_rate,
            learningrate=self.agent.learningrate+self.agent.learningrate_modifier,
            memory=(sum([len(self.agent.episodes[k]) for k in self.agent.episodes]) + len(self.agent.archive)),
            level=(self.world, self.stage),
            cur_level=self.agent.current_level,
            step=self.agent.curr_step,
            save_dir=self.agent.save_dir,
        )

    def run(self):
        print("Run method not implimented for base actor class")


class actor_player_driven(actor):
    def __init__(self, agent: Agent, action_ratio=1, random_levels=False):
        super().__init__(agent, action_ratio)
        self.env = MarioEnv(random_levels=random_levels, verbose=False, use_env_dict=False)

        pygame.init()
        self.screen = pygame.display.set_mode(tuple((agent.state_dim[-2:])))

        self.key_state = set()
        self.pause = False
        

    def render(self, logger=None):
        # self.sync_with_train()
        # sleep(0.1)

        for event in pygame.event.get():
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_LEFT:
                    self.key_state.add('left')
                if event.key == pygame.K_RIGHT:
                    self.key_state.add('right')
                if event.key == pygame.K_DOWN:
                    self.key_state.add('down')
                if event.key == pygame.K_z:
                    self.key_state.add('A')
                if event.key == pygame.K_x:
                    self.key_state.add('B')
                if event.key == pygame.K_RETURN:
                    self.pause = not self.pause
                if event.key == pygame.K_ESCAPE:
                    self.agent.future_batches = []
                    self.agent.recall()
                    while self.agent.archive_lock:
                        sleep(0.01)
                    self.agent.archive_lock = "player"
                    torch.save(self.agent.episodes, "_player_episodes.states")
                    print(f"Episodes saved: {len(self.agent.episodes)}")
                    self.agent.archive_lock = None
                    self.pause = True

            elif event.type == pygame.KEYUP:
                if event.key == pygame.K_LEFT:
                    self.key_state.remove('left')
                if event.key == pygame.K_RIGHT:
                    self.key_state.remove('right')
                if event.key == pygame.K_DOWN:
                    self.key_state.remove('down')
                if event.key == pygame.K_z:
                    self.key_state.remove('A')
                if event.key == pygame.K_x:
                    self.key_state.remove('B')

        k = 0
        for i,action in enumerate(self.env.actions):
            if len(self.key_state) == len(action) and len(self.key_state.difference(action)) == 0:
                k=i
        self.action = k

        # print(k, self.key_state)

        if not self.pause:

            self.env_step(self.env)

            # 3. Show environment (the visual)
            self.env.render(logger=logger)
            # pixels = pygame.PixelArray(self.screen)
            # for x in range()

            # 7. Remember
            self.log_step()
            self.cache_step()

            if self.done == True:
                self.hidden_state = None

            # 6. Check if end of game
            if (self.lose or self.win) and self.done:

                self.stage = self.env.stage
                self.world = self.env.world

                self.env.reset(level_counts = None if self.agent.testing else self.agent.level_counts)
                self.next_state = None
                self.state = self.next_state
                self.reward = 0

                self.frame = 1

                self.info = None

                self.action = 0

                self.playing_episode = False

    
class actor_render(actor):
    def __init__(self, agent: Agent, action_ratio=1, random_levels=False, silent=False):
        super().__init__(agent, action_ratio)
        self.silent = silent
        self.env = MarioEnv(random_levels=random_levels, verbose=False, use_env_dict=False)
        self._cur_level = 0
        self.env.reset(level=0)
        self.random_levels = random_levels

    def render(self, logger=None):
        # self.sync_with_train()
        sleep(0.1)

        self.act(maintain_sync=False)

        self.env_step(self.env, self.probs, self.vals)

        # print(
        #     {k:r for k,r in zip(self.env.rewards, self.next_reward)},
        #     {k:r for k,r in zip(self.env.rewards, self.next_reward_total)},
        #     end="\n\n", sep='\n'
        # )

        # print(agent.train_steps, agent.action_steps, agent.train_steps_per_frame)

        # 4. Run agent on the state

        # 3. Show environment (the visual)
        self.env.render(logger=logger, silent=self.silent)

        # self.env.render(self.next_state, self.agent.mesure_atn(self.next_state, self.next_info))

        # agent.env.render(pred_state)
        # agent.env.render(torch.tensor(state).view(1,2,56,56))

        # 7. Remember
        

        if self.done == True:
            self.hidden_state = None

        # print('end')
        # 6. Check if end of game
        if self.done:
            # if self.win:
            #     print("\t\tWin!!!")

            self.stage = self.env.stage
            self.world = self.env.world

            self._cur_level+=1
            self.env.reset(level=self._cur_level if self.random_levels else None)
            self.next_state = None
            self.state = self.next_state
            # self.target_next_state = None
            # self.target_state = self.target_next_state
            self.reward = 0

            self.frame = 1

            self.info = None

            self.action = 0

            self.playing_episode = False



class actor_double_render(actor_render):
    def __init__(self, agent: Agent, action_ratio=1):
        super().__init__(agent, action_ratio, False)
        self.second_render = actor_render(agent, action_ratio, True)

    def render(self, logger=None):

        self.second_render.render(logger=logger)

        # self.sync_with_train()
        sleep(0.1)

        self.act(maintain_sync=False)

        self.env_step(self.env)

        # print(agent.train_steps, agent.action_steps, agent.train_steps_per_frame)

        # 4. Run agent on the state

        # 3. Show environment (the visual)
        self.env.render(logger=logger)
        # self.env.render(pred_state, self.agent.mesure_atn(pred_state))
        # agent.env.render(pred_state)
        # agent.env.render(torch.tensor(state).view(1,2,56,56))

        # 7. Remember

        if self.done == True:
            self.hidden_state = None

        # print('end')
        # 6. Check if end of game
        if (self.lose or self.win) and self.done:
            # if self.win:
            #     print("\t\tWin!!!")

            self.stage = self.env.stage
            self.world = self.env.world

            self.env.reset(level_counts = None if self.agent.testing else self.agent.level_counts)
            self.next_state = None
            self.state = self.next_state
            # self.target_next_state = None
            # self.target_state = self.target_next_state
            self.reward = 0

            self.frame = 1

            self.info = None

            self.action = 0

            self.playing_episode = False


class actor_primary(actor):
    def __init__(self, agent: Agent, num_historic_models=1):
        super().__init__(agent, 1)

        self.agent.sync_overseer.register_actor(self)
        self.env = agent.env

    def run(self):
        assert self.action_ratio == 1

        ### for Loop that train the model num_episodes times by playing the game
        while self.playing_game:
            
            self.playing_episode = True

            # Play the game!
            while self.playing_episode:

                # self.sync_with_train()
                self.agent.sync_overseer.sync_actors(self)

                self.act(maintain_sync=True)

                self.env_step(self.env)

                # 7. Remember
                self.log_step()

                self.cache_step()

                if self.done == True:
                    self.hidden_state = None

                # 6. Check if end of game
                if self.done:
                # if (self.lose or self.win) and self.done:
                    if self.win:
                        print("\t\tWin!!!")

                    self.stage = self.env.stage
                    self.world = self.env.world

                    self.env.reset(level_counts = None if self.agent.testing else self.agent.level_counts)
                    self.next_state = None
                    self.state = self.next_state
                    self.reward = 0
                    self.frame = 1

                    self.info = None

                    self.action = 0

                    self.playing_episode = False
                

class actor_secondary(actor):
    def __init__(self, agent: Agent, action_ratio=1, random_levels = False):
        super().__init__(agent, action_ratio)
        self.random_levels = random_levels

        self.env = MarioEnv(random_levels=random_levels, verbose=False)

        self.agent.sync_overseer.register_actor(self)

    def run(self):

        ### for Loop that train the model num_episodes times by playing the game
        while self.playing_game:
            
            self.playing_episode = True

            # Play the game!
            while self.playing_episode:

                # self.sync_with_train()
                self.agent.sync_overseer.sync_actors(self)

                self.act(maintain_sync=False)

                self.env_step(self.env)

                # 7. Remember
                self.log_step()

                self.cache_step()

                if self.done == True:
                    self.hidden_state = None

                # 6. Check if end of game
                if (self.lose or self.win or self.random_levels) and self.done:

                    self.stage = self.env.stage
                    self.world = self.env.world

                    self.env.reset(level_counts = None if self.agent.testing else self.agent.level_counts)
                    self.next_state = None
                    self.state = self.next_state
                    self.reward = 0
                    self.frame = 1

                    self.info = None

                    self.action = 0

                    self.playing_episode = False




class bot():
    def __init__(self, agent:Agent):
        self.playing_game = True
        self.agent = agent


class bot_learn(bot):
    def run(self):
        while self.playing_game:
            # print("learn", playing_game)
            # 8. Learn
            sleep(0.01)
            mem = self.agent.learn()

            # # 9. Logging
            self.agent.last_loss, self.agent.last_AEnc_loss, self.agent.last_q = (
                np.log10(mem.loss) if mem.loss else None,
                np.log10(mem.AEnc_loss) if mem.AEnc_loss else None,
                mem.q,
            )


# class bot_cycle(bot):
#     def run(self):
#         while self.playing_game:
#             self.agent.cycle_AEnc()
#             while not self.agent.begin_cycle:
#                 sleep(0.01)
#                 self.agent.cycle_AEnc()
#             self.agent.sync_overseer.sync_cycle()
#             self.agent.begin_cycle = False
#             # print("cycle")
#             self.agent.cycle()
#             # print("cycle end")


class bot_recall(bot):
    def run(self):
        while True:
            while not (len(self.agent.future_batches) <= 1 and sum([len(self.agent.episodes[k]) for k in self.agent.episodes]) + len(self.agent.archive) + len(self.agent.transfer_queue) > self.agent.burnin):
                self.agent.sync_overseer.time_waiting["recall"] += 1
                sleep(0.01)
            # print("recall", len(self.agent.future_batches))
            self.agent.recall()
            # print("recall end")


class bot_save(bot):
    def run(self):
        while self.playing_game:
            # print("save", playing_game)
            while self.agent.save_dict is None:
                sleep(0.01)
            print("\tSaving...")
            self.agent.save()