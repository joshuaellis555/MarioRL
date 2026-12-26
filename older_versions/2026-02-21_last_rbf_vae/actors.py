import numpy as np
import torch
from torch import Tensor
from time import sleep

from mario_env import MarioEnv
import gym_super_mario_bros

from agent import Agent

from tools import timekeeper

import pygame

import sys, math

from copy import deepcopy

import random


class actor():
    def __init__(self, agent:Agent, action_ratio=1):
        self.agent = agent

        self.reward_eval_vals = self.agent.reward_eval_vals.cpu().squeeze().numpy()

        self.state = None
        self.next_state = None
        self.action = 0
        self.reward = 0
        self.info = None
        self.next_info = None
        self.q = None
        self.hidden_state = None
        self.next_reward_cumulative = None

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

        self.reward_vals = None
        self.gamma_vals = None
        self.tau_vals = None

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

    def act(self, maintain_sync=True, model="act", explore=True):
        if self.next_state is not None:
            
            # print(self.hidden_state[0].shape if self.hidden_state else None)
            self.action, self.q, self.probs, self.vals, _, self.hidden_state = self.agent.act(self.next_state, self.reward_vals, self.gamma_vals, self.tau_vals, maintain_sync=maintain_sync, hidden_state=self.hidden_state, explore=explore)
  
        else:
            self.q = None

    def env_step(self, env:MarioEnv, probs=None, vals=None):
        
        self.state = self.next_state
        self.info = self.next_info

        self.previous_done = self.done
        self.previous_episode_id = self.episode_id

        self.next_state, self.next_reward, self.next_reward_cumulative, self.done, self.next_info, self.step, self.lose, self.win, self.episode_id, self.level = env.step(self.action, probs=probs, vals=vals)

        # if self.previous_episode_id is not None and self.previous_episode_id != self.episode_id:
        #     assert self.previous_done == True
        
        self.next_state = self.agent.cache_state(self.next_state)
        # print(self.next_state.shape)
    
    def log_step(self):
        self.agent.logger.log_step(np.sum(self.next_reward * self.reward_eval_vals), *self.agent.learn_results())

    def cache_step(self):
        if self.state is not None:
            self.agent.cache(
                    state=self.state,
                    next_state=self.next_state,
                    
                    action=self.action,
                    
                    next_reward=self.next_reward,

                    next_reward_cumulative=self.next_reward_cumulative,

                    done=self.done,

                    next_info=self.next_info,
                    info=self.info,

                    reward_vals = self.reward_vals,
                    gamma_vals = self.gamma_vals,
                    tau_vals = self.tau_vals,

                    step=self.step,
                    train_step=self.agent.net.models["target"].train_step,

                    episode_id=self.episode_id,

                    level=self.level,
                )

    def log_episode(self):
        if sum([len(self.agent.episodes[k]) for k in self.agent.episodes]) < self.agent.min_train_samples and not self.agent.AEnc_burnin:
            self.agent.logger.init_episode()
            return

        self.agent.logger.log_episode()

        # if self.agent.sync_overseer.training:
        self.agent.logger.record(
            episode=self.agent.episode_no-1,
            epsilon=self.agent.epsilon,
            learningrate=self.agent.learningrate+self.agent.learningrate_modifier,
            memory=(sum([len(self.agent.episodes[k]) for k in self.agent.episodes])),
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
        

    def run(self):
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
            self.env.render(logger=self.agent.logger)
            # pixels = pygame.PixelArray(self.screen)
            # for x in range()

            # 7. Remember
            self.log_step()
            self.cache_step()

            if self.done == True:
                self.hidden_state = None

            # 6. Check if end of game
            if self.done:

                self.stage = self.env.stage
                self.world = self.env.world

                self.env.reset(level_counts = None if self.agent.testing else self.agent.level_counts)
                self.reward_vals = self.agent._to_cuda(torch.tensor([[self.env.cur_mcts_rewards[k] for k in self.env.cur_mcts_rewards]], dtype=torch.float32))
                self.gamma_vals = self.agent._to_cuda(torch.tensor([[self.env.cur_gammas[k] for k in self.env.cur_gammas]], dtype=torch.float32))
                self.tau_vals = self.agent._to_cuda(torch.tensor([[self.env.cur_tau[k] for k in self.env.cur_tau]], dtype=torch.float32))
                self.next_state = None
                self.state = self.next_state
                self.reward = 0

                self.frame = 1

                self.info = None

                self.action = 0

                self.playing_episode = False

    
class actor_render(actor):
    def __init__(self, agent: Agent, action_ratio=1, random_levels=False, silent=False, model="act"):
        super().__init__(agent, action_ratio)
        self.silent = silent
        self.env = MarioEnv(random_levels=random_levels, verbose=False, use_env_dict=False)
        self._cur_level = 0
        self.env.reset(level=0)
        self.reward_vals = self.agent._to_cuda(torch.tensor([[self.env.cur_mcts_rewards[k] for k in self.env.cur_mcts_rewards]], dtype=torch.float32))
        self.gamma_vals = self.agent._to_cuda(torch.tensor([[self.env.cur_gammas[k] for k in self.env.cur_gammas]], dtype=torch.float32))
        self.tau_vals = self.agent._to_cuda(torch.tensor([[self.env.cur_tau[k] for k in self.env.cur_tau]], dtype=torch.float32))
        self.random_levels = random_levels
        self.model = model

    def run(self):
        # self.sync_with_train()
        sleep(0.1)

        self.act(maintain_sync=False, model=self.model)

        self.env_step(self.env, self.probs, self.vals)

        # print(
        #     {k:r for k,r in zip(self.env.rewards, self.next_reward)},
        #     {k:r for k,r in zip(self.env.rewards, self.next_reward_cumulative)},
        #     end="\n\n", sep='\n'
        # )

        # print(agent.train_steps, agent.action_steps, agent.train_steps_per_frame)

        # 4. Run agent on the state

        # 3. Show environment (the visual)
        self.env.render(logger=self.agent.logger, silent=self.silent)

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
            self.reward_vals = self.agent._to_cuda(torch.tensor([[self.env.cur_mcts_rewards[k] for k in self.env.cur_mcts_rewards]], dtype=torch.float32))
            self.gamma_vals = self.agent._to_cuda(torch.tensor([[self.env.cur_gammas[k] for k in self.env.cur_gammas]], dtype=torch.float32))
            self.tau_vals = self.agent._to_cuda(torch.tensor([[self.env.cur_tau[k] for k in self.env.cur_tau]], dtype=torch.float32))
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

                    self.stage = self.env.stage
                    self.world = self.env.world

                    self.env.reset(level_counts = None if self.agent.testing else self.agent.level_counts)
                    self.reward_vals = self.agent._to_cuda(torch.tensor([[self.env.cur_mcts_rewards[k] for k in self.env.cur_mcts_rewards]], dtype=torch.float32))
                    self.gamma_vals = self.agent._to_cuda(torch.tensor([[self.env.cur_gammas[k] for k in self.env.cur_gammas]], dtype=torch.float32))
                    self.tau_vals = self.agent._to_cuda(torch.tensor([[self.env.cur_tau[k] for k in self.env.cur_tau]], dtype=torch.float32))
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
                if self.done:

                    self.stage = self.env.stage
                    self.world = self.env.world

                    self.env.reset(level_counts = None if self.agent.testing else self.agent.level_counts)
                    self.reward_vals = self.agent._to_cuda(torch.tensor([[self.env.cur_mcts_rewards[k] for k in self.env.cur_mcts_rewards]], dtype=torch.float32))
                    self.gamma_vals = self.agent._to_cuda(torch.tensor([[self.env.cur_gammas[k] for k in self.env.cur_gammas]], dtype=torch.float32))
                    self.tau_vals = self.agent._to_cuda(torch.tensor([[self.env.cur_tau[k] for k in self.env.cur_tau]], dtype=torch.float32))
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
            while not len(self.agent.future_batches) <= 1:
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


### ====================== MCTS ====================== ###

MAX_SIZE = sys.maxsize >> 4

class mcts_node:
    
    # possibly add a depth limitation here
    def __init__(self, reward, total_reward, q, done, action_dim:int, valid_actions, parent = None, priorAction = None, win=None, lose=None):
        self.parent:mcts_node = parent    # parent is a node

        self.u = reward
        # print(reward)
        self.cumulative_u = total_reward
        self.n = 1
        self.q = q
        
        # print(self.terminal_value)

        self.valid_actions = valid_actions

        self.done = done
        self.win = win
        self.lose = lose
        self.leaf = True
        self.depth = 1 if parent is None else parent.depth + 1

        self.adsf = None

        self.terminal_value = (MAX_SIZE/self.depth if win else (-MAX_SIZE/self.depth if lose else 0)) + total_reward + q

        # self.blank = False
        
        self.children = [None for i in range(action_dim)]
        [mcts_blank_node(self, i) for i in range(action_dim)]

        # print(self.parent)

        if self.parent is not None:
            self.parent.children[priorAction] = self

        self.priorAction = priorAction # what action leads to this node?

    # backpropagation should return the parent node with updated score
    # the high score action should be based on average score for that move. 
    def backprop(self, u=None, n=None):
        if u is None or n is None:
            u = self.u
            n = 1

        if self.parent is not None: #check if the node has parent
            
            self.parent.n += 1
            self.parent.u += u
            # self.parent.max_u = max(u, self.parent.max_u)
            # self.parent.max_q = max(max_q, self.parent.max_q)
            # self.parent.q += q

            self.parent.backprop(u, n)

    def decay(self, decay):
        self.n *= decay
        self.u *= decay
        [None if isinstance(child, mcts_blank_node) else child.decay(decay) for child in self.children]

    def gather_leaves(self, min_depth, root=None):
        if isinstance(root, mcts_blank_node):
            return None
        if root is None:
            root = self
            min_depth += self.depth

        self_value = self.terminal_value if self.depth >= min_depth or self.win else self.terminal_value/(min_depth-self.depth+1)/10
        
        if self is root:
            return torch.tensor([-MAX_SIZE if isinstance(child, mcts_blank_node) else child.gather_leaves(min_depth, root) for child in self.children], dtype=torch.float64)
        elif not self.leaf:
            # return max([-MAX_SIZE if isinstance(child, mcts_blank_node) else child.gather_leaves(min_depth, root) for child in self.children])
            return max(max([-MAX_SIZE if isinstance(child, mcts_blank_node) else child.gather_leaves(min_depth, root) for child in self.children]), self_value)
        else:
            # print(self.terminal_value, self.depth, min_depth, self.depth >= min_depth)
            return self_value
        
    def ucb(self, C=1.4, blank_value=MAX_SIZE):
        # return MAX_SIZE if self.n == 0 else self.q + self.u/self.n + C * np.sqrt(np.log(self.parent.n) / self.n)
        # print([child.n for child in self.children], self.n)
        if len(self.children) == 0:
            return torch.tensor(0.0, dtype=torch.float)
        ret = torch.tensor([-torch.inf if i not in self.valid_actions or child.lose else (blank_value if child.n == 0 else child.u/(child.n) + C * np.sqrt(np.log(self.n) / (child.n) )) for i,child in enumerate(self.children)], dtype=torch.float)
        # print("u", torch.tensor([child.u for i,child in enumerate(self.children) if i in self.valid_actions], dtype=torch.float),
        #     "n", torch.tensor([child.n for i,child in enumerate(self.children) if i in self.valid_actions], dtype=torch.float),
        #     "u/n", torch.tensor([child.u/child.n if child.n>0 else torch.inf for i,child in enumerate(self.children) if i in self.valid_actions], dtype=torch.float),
        # )
        return ret
    
    def yield_std(self, ret_list:list=[]):
        for child in [child for child in self.children if not isinstance(child, mcts_blank_node)]:
            ret_list.append(child.cumulative_u - self.cumulative_u)
            child.yield_std(ret_list)
        if self.parent is None:
            return np.std(ret_list.copy())
        else:
            return ret_list
    
    def child_max_u(self):
        # print([child.n for child in self.children], self.n)
        return torch.tensor([child.max_u for child in self.children], dtype=torch.float)
    
    def child_max_q(self):
        # print([child.n for child in self.children], self.n)
        return torch.tensor([child.max_q for child in self.children], dtype=torch.float)
    
    def child_n(self):
        # print([child.n for child in self.children], self.n)
        return torch.tensor([child.n for child in self.children], dtype=torch.float)
    

class mcts_blank_node(mcts_node):

    def __init__(self, parent, priorAction):

        self.parent:mcts_node = parent    # parent is a node

        self.u = 0
        self.max_u = self.u
        self.n = 0
        self.q = 0
        self.max_q = 0

        self.done = None
        self.win = None
        self.lose = None
        self.leaf = False

        self.depth = np.nan

        # self.blank = True

        self.adsf = None
        
        self.children = []

        if self.parent is not None:
            self.parent.children[priorAction] = self

        self.priorAction = priorAction


class actor_mcts(actor):
    def __init__(self, agent: Agent, action_ratio=1, random_levels=True, register=False, render=False, display=False, primary=False):
        super().__init__(agent, action_ratio)
        self.silent = not display
        self.to_render = render
        self.register = register
        self.random_levels = random_levels
        self.primary = primary

        if self.primary:
            self.env = agent.env
        else:
            self.env = MarioEnv(random_levels=self.random_levels, verbose=False, use_env_dict=False, random_parameters=agent.env.random_parameters)
        self._cur_level = 0
        self.env.reset(level=0)
        self.reward_vals = self.agent._to_cuda(torch.tensor([[self.env.cur_mcts_rewards[k] for k in self.env.cur_mcts_rewards]], dtype=torch.float32))
        self.gamma_vals = self.agent._to_cuda(torch.tensor([[self.env.cur_gammas[k] for k in self.env.cur_gammas]], dtype=torch.float32))
        self.tau_vals = self.agent._to_cuda(torch.tensor([[self.env.cur_tau[k] for k in self.env.cur_tau]], dtype=torch.float32))
        self.model = "act"

        short_C = 3
        long_C = 1
        short_blank_value = MAX_SIZE
        long_blank_value = 0

        self.expected_usd = 10
        self.running_usd = self.expected_usd
        self.gamma = math.log(2) / 6

        self.u_decay = 1 - math.log(2) / 3.5

        self.repititions = [ 
            # (num_sims, depth, C, blank_value)
            (10,2,short_C,short_blank_value),
            # (4,2,short_C,short_blank_value),(4,2,short_C,short_blank_value),(4,2,short_C,short_blank_value),
            (10,22,long_C,long_blank_value),
            # (12,15,long_C,long_blank_value),#(10,105,long_C,long_blank_value),(10,105,long_C,long_blank_value),
        ]
        self.num_simulations = max([r[0] for r in self.repititions])
        # self.min_mcts_depth = 30
        self.min_mcts_depth = 15
        
        self.temperature_1 = 12 # Model density variance
        self.temperature_2 = 3 # Model based variance
        self.temperature_3 = 0 # Random noise
        self.temperature_4 = 32 # Stocastic search

        self.valid_actions = [i for i in range(len(self.env.actions))]# if i not in self.agent.zero_actions]

        temps = np.array([1, self.temperature_1, self.temperature_2, self.temperature_3])

        self.temperature_0, self.temperature_1, self.temperature_2, self.temperature_3 = tuple(temps/(np.sum(temps)))

        # self.reward_vals = agent.reward_mcts_vals.cpu()[0][0]

        self.mcts_next_state = self.agent._to_cuda(torch.zeros((self.num_simulations,) + self.agent.state_dim))
        self.mcts_info = self.agent._to_cuda(torch.zeros((self.num_simulations, self.agent.info_dim)))
        self.mcts_level = self.agent._to_cuda(torch.cat([torch.tensor(0, dtype=torch.float).unsqueeze(0)] * self.num_simulations))
        self.mcts_done = [False for _ in range(self.num_simulations)]
        self.mcts_hidden_state = None if self.hidden_state is None else [self.agent._to_cuda(torch.cat([self.hidden_state[i]] * self.num_simulations)) for i in range(len(self.hidden_state))]
        self.mcts_root = None
        self.mcts_cur_node = [self.mcts_root for _ in range(self.num_simulations)]

        self.make_mcts_sims()
        self.reset_all(level=None if self.random_levels else self._cur_level, level_counts=self.agent.level_counts)
        # self.restore_mcts_sims()

        if self.register:
            self.agent.sync_overseer.register_actor(self)
                

    def _unwrap_env(self, env):
        x = env
        while not isinstance(x, gym_super_mario_bros.SuperMarioBrosEnv):
            x = x.env
        return x

    def _backup_env(self, env, i):
        # env.step(0)
        a = self._unwrap_env(env)
        # print(a._x_position, a.done, self.mcts_done[i])
        a._backup()

    def _validate_env(self, env, i):
        a = self._unwrap_env(env)
        b = self._unwrap_env(self.env)

        fields = [attr for attr in dir(b) if not callable(getattr(b, attr)) and not attr.startswith('_')]

        # for field in fields:
        #     if field not in {"is_single_stage_env", "unwrapped", "viewer"}:
        #         if not self.mcts_desynced[i]:
        #             print(f"\t\t\t\t MCTS Desynced !!! ({a._x_position} != {b._x_position} or {a._y_position} != {b._y_position}) at frame {self.env.frame}")
        #         self.mcts_desynced[i] = True
        
        if not (a._x_position == b._x_position and a._y_position == b._y_position):
            # if not self.mcts_desynced[i]:
            #     print(f"\t\t\t\t MCTS Desynced !!! ({a._x_position} != {b._x_position} or {a._y_position} != {b._y_position}) at frame {self.env.frame}")
            self.mcts_desynced[i] = True

    def _restore_env(self, env, i):
        a = self._unwrap_env(env)
        b = self._unwrap_env(self.env)

        # print("_restore_env")

        # print(a.done, self.mcts_done[i], f"{a._x_position} != {b._x_position}")

        # fields = [attr for attr in dir(b) if not callable(getattr(b, attr)) and not attr.startswith('_')]

        # for field in fields:
        #     if field in {"done"}: # and not restore_fields:
        #         a.__setattr__(field, deepcopy(b.__getattribute__(field)))
        #     # elif field in {"done", "_x_position", "_y_position"} and restore_fields:
        #     #     a.__setattr__(field, deepcopy(b.__getattribute__(field)))

        a._restore()
        a.done = b.done

        self._validate_env(env, i)


    def make_mcts_sims(self):

        self.mcts_envs = [self.env.clone() for _ in range(self.num_simulations)]

        # print("make_mcts_sims")

    def backup_mcts_sims(self):

        [self._backup_env(env, i) for i,env in enumerate(self.mcts_envs)]
        # [env.restore_to(self.env) for env in self.mcts_envs]

        # print("backup_mcts_sims")


    def reset_all(self, **args):
        self.env.reset(**args)
        self.reward_vals = self.agent._to_cuda(torch.tensor([[self.env.cur_mcts_rewards[k] for k in self.env.cur_mcts_rewards]], dtype=torch.float32))
        self.gamma_vals = self.agent._to_cuda(torch.tensor([[self.env.cur_gammas[k] for k in self.env.cur_gammas]], dtype=torch.float32))
        self.tau_vals = self.agent._to_cuda(torch.tensor([[self.env.cur_tau[k] for k in self.env.cur_tau]], dtype=torch.float32))
        
        for env in self.mcts_envs:
            env.reset(game=self.env.game, world=self.env.world, stage=self.env.stage)
            env.cur_gammas = self.env.cur_gammas
            env.cur_mcts_rewards = self.env.cur_mcts_rewards
            env.cur_tau = self.env.cur_tau

        self.mcts_root = None
        self.mcts_desynced = [False for _ in range(self.num_simulations)]
        self.running_usd = self.expected_usd

        # self.mcts_next_state = self.agent._to_cuda(torch.cat([torch.zeros(self.agent.latent_dim)] * self.num_simulations))
        # # print(self.info)
        # self.mcts_info = self.agent._to_cuda(torch.cat([torch.zeros(self.agent.info_dim, dtype=torch.float).unsqueeze(0)] * self.num_simulations))
        self.mcts_level = self.agent._to_cuda(torch.cat([torch.zeros((1,), dtype=torch.float).unsqueeze(0)] * self.num_simulations))
        self.mcts_done = [False for _ in range(self.num_simulations)]

        self.mcts_hidden_state = None

        # self.restore_mcts_sims()
        self.backup_mcts_sims()

        [self._restore_env(env,i) for i,env in enumerate(self.mcts_envs)]
        [env.restore_to(self.env) for env in self.mcts_envs]

        # print("reset_all")


    def restore_mcts_sims(self):
        
        [self._restore_env(env,i) for i,env in enumerate(self.mcts_envs)]
        [env.restore_to(self.env) for env in self.mcts_envs]

        # print("reset", self.env.delay, [env.delay for env in self.mcts_envs])
        if self.next_state is not None:
            self.mcts_next_state = self.agent._to_cuda(torch.cat([self.next_state] * self.num_simulations))
        # if self.next_info is not None:
        #     self.mcts_info = self.agent._to_cuda(torch.cat([torch.tensor(self.next_info, dtype=torch.float).unsqueeze(0)] * self.num_simulations))
        # self.mcts_level = self.agent._to_cuda(torch.cat([torch.tensor(self.level, dtype=torch.float).unsqueeze(0)] * self.num_simulations))
        self.mcts_done = [self._unwrap_env(self.env).done for _ in range(self.num_simulations)]

        self.mcts_hidden_state = None if self.hidden_state is None else [self.agent._to_cuda(torch.cat([self.hidden_state[i]] * self.num_simulations)) for i in range(len(self.hidden_state))]

        if self.mcts_root is None:
            # print(self.next_reward_cumulative, self.reward_vals)
            # print(self.next_reward_cumulative.shape, self.reward_vals.shape)
            # reward_cumulative = torch.sum(torch.tensor(self.next_reward_cumulative, dtype=torch.float) * self.reward_vals).item()
            self.mcts_root = mcts_node(0, 0, 0, self.done, self.agent.action_dim, self.valid_actions)

        self.mcts_cur_node = [self.mcts_root for _ in range(self.num_simulations)]

        a, bs = self._unwrap_env(self.env), [self._unwrap_env(env) for env in self.mcts_envs]

        # print("restore_mcts_sims", (a._x_position, [b._x_position for b in bs]), (a._y_position, [b._y_position for b in bs]))


    def sim_mcts(self):
        with torch.no_grad():
            if self.mcts_root is not None:
                usd = self.mcts_root.yield_std()
            else:
                usd = self.expected_usd

            if self.mcts_root is None or isinstance(self.mcts_root, mcts_blank_node):
                self.mcts_root = mcts_node(0, 0, 0, self.done, self.agent.action_dim, self.valid_actions)
                self.mcts_cur_node = [self.mcts_root for _ in range(self.num_simulations)]

            self.running_usd = (1-self.gamma) * self.running_usd + self.gamma * usd

            # print("var", usd, self.running_usd)
            # print("sim", self.env.delay, [env.delay for env in self.mcts_envs])

            # new_frames = []

            for num_sims, max_depth, C, blank_value in self.repititions:
                
                # print("reset_1")
                self.restore_mcts_sims()
            
                for depth in range(max_depth):
                    trainstep = torch.tensor([[1]]*num_sims, dtype=torch.int64, device=self.gamma_vals.device) #* (random.random() * 0.1 + 0.9)
                    _tau_vals = self.tau_vals.repeat(num_sims,1)
                    _tau_vals = _tau_vals #+ torch.randn_like(_tau_vals) * self.agent.tau_noise
                    q, self.mcts_hidden_state, reward, q_var, q_var_2, remainder, *_ = self.agent.net([self.mcts_next_state[:num_sims], self.reward_vals.repeat(num_sims,1), self.gamma_vals.repeat(num_sims,1), _tau_vals, trainstep , None if self.mcts_hidden_state is None else [self.mcts_hidden_state[0][:num_sims]]], model="act")
                    q_var = torch.clip((torch.exp(q_var) - 1), 0)
                    q = torch.clip((torch.exp(q) - 1), 0)
                    remainder = torch.clip((torch.exp(remainder) - 1), 0)

                    # q_var = q_var_2 = q = reward = self.agent._to_cuda(torch.rand((num_sims,20,10)))

                    if depth == 0:
                        q_0 = q.mean(dim=0).mean(dim=-1)

                    q_var_2 = torch.clip((torch.exp(q_var_2) - 1), 0)
                    # q = ((q_var_2 * self.agent.variance_weight + q * (1 - self.agent.variance_weight)).cpu() * self.reward_vals).sum(dim=2)
                    q = (((q * self.temperature_0 + q_var_2 * self.temperature_1 + q_var * self.temperature_2 + torch.rand_like(q) * self.temperature_3) ) * self.reward_vals).cpu().sum(dim=2)
                    # q = (q_var_2.cpu() * self.reward_vals).sum(dim=2)
                    # print(q.shape)

                    remainder = (remainder * self.reward_vals).cpu().sum(dim=2)#*0
                    # q = remainder

                    for i in range(num_sims):
                        if i>0:
                            assert self.mcts_envs[i].env is not self.mcts_envs[i-1].env
                        if not (self.mcts_done[i] or self.mcts_desynced[i]):

                            ucb = self.mcts_cur_node[i].ucb(C * self.running_usd, blank_value * self.running_usd)
                            
                            # if i==self.num_simulations-1:
                            #     # print("ucb", ucb, self.mcts_cur_node[i].q)
                            #     n = self.mcts_cur_node[i].child_n()
                            #     # print(f"ucb: {i}, {depth}", [('_'.join(k),round(float(u),2),n) for k,h,u,n in zip(self.env.actions, range(len(self.env.actions)), ucb, n) if h not in self.agent.zero_actions])

                            # print(ucb, self.mcts_cur_node[i].q)
                            q_ucb = (ucb.double() + q[i].double())

                            # q_ucb[self.agent.zero_actions] = -torch.inf

                            
                            action = int(torch.argmax(torch.softmax(q_ucb, dim=0) * (1 + torch.rand_like(q_ucb)*self.temperature_4), dim=0))
                            # action = int(torch.argmax(torch.softmax(q_ucb, dim=0) + torch.rand_like(q_ucb)*self.temperature_4, dim=0))
                            # print(action)

                            next_state, next_reward, next_reward_cumulative, done, next_info, step, lose, win, episode_id, level = self.mcts_envs[i].step(action)

                            next_state = self.agent.cache_state(next_state)

                            self.mcts_next_state[i:i+1] = self.agent._to_cuda(next_state)
                            # self.mcts_info[i] = self.agent._to_cuda(torch.tensor(next_info, dtype=torch.float))
                            self.mcts_done[i] = self._unwrap_env(self.mcts_envs[i]).done or self.mcts_envs[i].is_done
                            # if self.mcts_done[i]:
                            #     print(self.mcts_done[i])

                            if isinstance(self.mcts_cur_node[i].children[action], mcts_blank_node):
                                # print(next_reward_cumulative, next_reward_cumulative.shape)
                                reward_cumulative = torch.sum(torch.tensor(next_reward_cumulative, dtype=torch.float) * self.reward_vals.cpu()) #+ q[i] - torch.mean(self.mcts_root.q)
                                reward = torch.sum(torch.tensor(next_reward, dtype=torch.float) * self.reward_vals.cpu()) #+ q[i] - torch.mean(self.mcts_root.q)
                                self.mcts_cur_node[i].leaf = False
                                # self.mcts_cur_node[i] = mcts_node(reward, reward_cumulative, torch.amax(q[i]), self.mcts_done[i], self.agent.action_dim, self.valid_actions, self.mcts_cur_node[i], action, win=win, lose=lose)
                                mcts_node(reward, reward_cumulative, torch.amax(remainder[i]), self.mcts_done[i], self.agent.action_dim, self.valid_actions, self.mcts_cur_node[i], action, win=win, lose=lose)

                                # self.mcts_cur_node[i].adsf = {k:self.mcts_envs[i].__dict__[k] for k in self.mcts_envs[i].__dict__}
                                # self.mcts_cur_node[i].children[action].adsf = (self._unwrap_env(self.mcts_envs[i])._x_position, self._unwrap_env(self.mcts_envs[i])._y_position)
                                
                                # if depth + 1 >= self.min_mcts_depth:
                                #     new_frames.append(self.mcts_cur_node[i].terminal_value)

                                # if self.mcts_cur_node[i].parent is not None:
                                #     u, n = self.mcts_cur_node[i].parent.u, self.mcts_cur_node[i].parent.n
                                self.mcts_cur_node[i].children[action].backprop()
                                # if self.mcts_cur_node[i].parent is not None:
                                #     print(".parent u, n:", u, n, self.mcts_cur_node[i].parent.u, self.mcts_cur_node[i].parent.n, self.mcts_cur_node[i].u, self.mcts_cur_node[i].n)

                            # else:
                                # if self.mcts_cur_node[i].adsf is not None:
                                #     pass
                                    # print(torch.all(self.mcts_cur_node[i].adsf[0] == self.mcts_next_state[i].cpu()), torch.all(self.mcts_cur_node[i].adsf[1] == self.mcts_info[i].cpu()))
                                    # print(self.mcts_cur_node[i].adsf[1] - self.mcts_info[i].cpu())
                                # self.mcts_cur_node[i] = self.mcts_cur_node[i].children[action]

                            self.mcts_cur_node[i] = self.mcts_cur_node[i].children[action]

                            if self.mcts_cur_node[i].adsf is not None:
                                # print("\n".join([f"{k}:({self.mcts_envs[i].__dict__[k]}, {self.mcts_cur_node[i].adsf[k]})" for k in self.mcts_envs[i].__dict__]), end="\n\n")
                                # a, b = self.mcts_cur_node[i].adsf, (self._unwrap_env(self.mcts_envs[i])._x_position, self._unwrap_env(self.mcts_envs[i])._y_position) 
                                # if a!=b:
                                #     print(a, b, a==b)
                                pass
                            else:
                                self.mcts_cur_node[i].adsf = (self._unwrap_env(self.mcts_envs[i])._x_position, self._unwrap_env(self.mcts_envs[i])._y_position)

            if isinstance(self.mcts_root, mcts_blank_node):
                return
            max_q = self.mcts_root.gather_leaves(self.min_mcts_depth) + q_0.cpu()

            # print(max_q)

            if max_q.amax() == 0 and self.min_mcts_depth > 0:
                max_q = torch.zeros_like(max_q) + self.mcts_root.ucb(0,-MAX_SIZE)
                # max_q = self.mcts_root.gather_leaves(0)

            # print(self.mcts_root.done)

            if not self.mcts_root.done:
                vals:Tensor = max_q + torch.rand_like(max_q)*1e-2
                # print(vals == -torch.inf)
                # vals = vals.where(vals == -torch.inf, -MAX_SIZE)

                # vals[self.agent.zero_actions] = -torch.inf

                self.action = int(torch.argmax(vals, dim=0))

                # print(vals)
                # print(max_q)

                # assert self.action not in self.agent.zero_actions

                # n = self.mcts_root.child_n()

                # ucb = self.mcts_root.ucb(C * self.running_usd, blank_value)

                # print([('_'.join(k),round(float(q),2),n,u) for k,i,q,n,u in zip(self.env.actions, range(len(self.env.actions)), max_q, n, ucb) if i not in self.agent.zero_actions])
                # print(self.action, '_'.join(self.env.actions[self.action]), vals[self.action].item(), max(new_frames) if new_frames else None)

            else:
                pass
                # print("Root is Done")

    def run(self):
        self.playing_game = True
        while self.playing_game:
            self.run_step()

    def run_step(self):
        # self.sync_with_train()
        if self.register:
            # print("sync_actors")
            self.agent.sync_overseer.sync_actors(self)

        # sleep(0.1)

        # print("run_step", self.env.delay, [env.delay for env in self.mcts_envs])

        # assert all([self.env.delay == env.delay for env in self.mcts_envs])
        # assert all([self.env.frame == env.frame for env in self.mcts_envs])

        self.act(maintain_sync=self.primary, model=self.model, explore=False)

        # print("act", self.env.delay, [env.delay for env in self.mcts_envs])
        
        # used_mcts = False
        if ((self.agent.AEnc_burnin or self.agent.is_burnin or self.agent.epsilon>=1) and not self.agent.testing):
            self.action = random.choice([a for a in range(len(self.env.actions)) if a not in self.agent.zero_actions])
        elif self.env.delay <= 0 and (False in [self.mcts_desynced[i] for i,env in enumerate(self.mcts_envs)]) and self.next_info is not None and self.next_state is not None:
            # print("sim_mcts")
            self.sim_mcts()
            # print("reset_2")
            self.restore_mcts_sims()
            # used_mcts = True

        if np.random.rand() < self.agent.epsilon * self.agent.exploration_ratio * self.agent.epsilon_modifier:
            self.action = random.choice([a for a in range(len(self.env.actions)) if a not in self.agent.zero_actions])

        # print("mcts_step")
        [env.step(self.action) for env in self.mcts_envs]
        # print("env_step")
        self.env_step(self.env, self.probs, self.vals)

        if self.mcts_root is not None:
            if self.action in range(len(self.mcts_root.children)):
                self.mcts_root = self.mcts_root.children[self.action]
                self.mcts_root.parent = None
                self.mcts_root.decay(self.u_decay)

                # a, b = self.mcts_root.adsf, (self._unwrap_env(self)._x_position, self._unwrap_env(self)._y_position) 
                # if a!=b:
                #     print("Main", a, b, a==b)
            else:
                self.mcts_root = None


        # print("env_step", self.env.delay, [env.delay for env in self.mcts_envs])

        # if not self.done:
        #     [self._validate_env(env,i) for i,env in enumerate(self.mcts_envs)]

        # print("validate", self.env.delay, [env.delay for env in self.mcts_envs])

        # if used_mcts:
        #     # print("backup")
        self.backup_mcts_sims()

        # print([self.mcts_desynced[i] for i,env in enumerate(self.mcts_envs)])

        # print(
        #     {k:r for k,r in zip(self.env.rewards, self.next_reward)},
        #     {k:r for k,r in zip(self.env.rewards, self.next_reward_cumulative)},
        #     end="\n\n", sep='\n'
        # )

        # print(agent.train_steps, agent.action_steps, agent.train_steps_per_frame)

        # 4. Run agent on the state

        # 3. Show environment (the visual)
        if self.to_render and not (self.agent.AEnc_burnin or self.agent.is_burnin):# or self.agent.epsilon>=1):
            # print("render")
            self.env.render(logger=self.agent.logger, silent=self.silent)
            # self.env.render(logger=self.agent.logger, silent=self.silent, recon_frame=self.agent.net.models["auto_encoder"].decoder(self.agent._to_cuda(self.next_state.unsqueeze(2).unsqueeze(3)).float(), -1).cpu().detach().numpy())
        # else:
        #     print("skip render")

        # self.env.render(self.next_state, self.agent.mesure_atn(self.next_state, self.next_info))

        # agent.env.render(pred_state)
        # agent.env.render(torch.tensor(state).view(1,2,56,56))

        # 7. Remember
        if not self.agent.testing:
            self.log_step()

            self.cache_step()
        # else:/")
        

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

            self.next_state = None
            self.state = self.next_state
            # self.target_next_state = None
            # self.target_state = self.target_next_state
            self.reward = 0

            self.frame = 1

            self.info = None

            self.action = 0

            self.playing_episode = False

            self.make_mcts_sims()
            self.reset_all(level=None if self.random_levels else self._cur_level, level_counts=self.agent.level_counts)
            self.restore_mcts_sims()

            # self.mcts_root = None
            # print("make_2")
            # self.make_mcts_sims()