import numpy as np

import torch
import torch.nn.functional as F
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

def print_full(name, x=None):
    if x is None:
        x, name = name, None
    # Save current options
    # opts = torch.get_printoptions()
    
    # Disable summarization and line wrapping
    torch.set_printoptions(threshold=float('inf'), linewidth=10**7)
    
    # try:
    print(f"{name}: " if name else "", end="")
    print(x)
    print()  # blank line for readability
    # finally:
    #     # Restore original options
    #     torch.set_printoptions(**opts)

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
        self.action_lengths = None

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
                self.action_lengths = self.agent._to_cuda(torch.tensor([[self.env.action_lengths[k]] for k in self.env.action_lengths], dtype=torch.float32))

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
        self.action_lengths = self.agent._to_cuda(torch.tensor([[self.env.action_lengths[k]] for k in self.env.action_lengths], dtype=torch.float32))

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
            self.action_lengths = self.agent._to_cuda(torch.tensor([[self.env.action_lengths[k]] for k in self.env.action_lengths], dtype=torch.float32))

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
                    self.action_lengths = self.agent._to_cuda(torch.tensor([[self.env.action_lengths[k]] for k in self.env.action_lengths], dtype=torch.float32))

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
    def __init__(self, reward, total_reward, remainder, done, action_dim:int, valid_actions, priors, action_length, parent = None, priorAction = None, win=None, lose=None):
        self.parent:mcts_node = parent    # parent is a node

        self.u = reward

        self.cumulative_u = total_reward
        self.n = 1
        self.remainder = remainder
        self.p = priors
        self.action_length = action_length

        self.valid_actions = valid_actions

        self.done = done
        self.win = win
        self.lose = lose
        self.leaf = True
        self.depth = 1 if parent is None else parent.depth + self.action_length

        self.adsf = None

        self.terminal_value = (MAX_SIZE/self.depth if win else (-MAX_SIZE/self.depth if lose else 0)) + total_reward + remainder
        
        self.children = [None for i in range(action_dim)]
        [mcts_blank_node(self, i) for i in range(action_dim)]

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

            self.parent.backprop(u, n)

    # def decay(self, decay):
    #     self.n *= decay
    #     self.u *= decay
    #     [None if isinstance(child, mcts_blank_node) else child.decay(decay) for child in self.children]

    def gather_leaves(self, min_depth, max_depth, root=None):
        if isinstance(root, mcts_blank_node):
            return None
        if root is None:
            root = self
            min_depth += self.depth
            max_depth += self.depth

        self_value = self.terminal_value if self.depth >= min_depth or self.win else self.terminal_value/(min_depth-self.depth+1)/10
        self.value = -MAX_SIZE if self.depth > min_depth else self_value
        
        if self is root:
            return torch.tensor([-MAX_SIZE if isinstance(child, mcts_blank_node) else child.gather_leaves(min_depth, max_depth, root) for child in self.children], dtype=torch.float64)
        elif not self.leaf:
            # return max([-MAX_SIZE if isinstance(child, mcts_blank_node) else child.gather_leaves(min_depth, root) for child in self.children])
            return max(max([-MAX_SIZE if isinstance(child, mcts_blank_node) else child.gather_leaves(min_depth, max_depth, root) for child in self.children]), self_value)
        else:
            # print(self.terminal_value, self.depth, min_depth, self.depth >= min_depth)
            return self_value
        
    def ucb(self, C=1.4, blank_value=MAX_SIZE):

        if len(self.children) == 0:
            return torch.tensor(0.0, dtype=torch.float)
        ret = torch.tensor([-torch.inf if i not in self.valid_actions or child.lose else (blank_value if child.n == 0 else child.u/(child.n) + C * child.p * np.sqrt(np.log(self.n) / (child.n) )) for i,child in enumerate(self.children)], dtype=torch.float)

        return ret
    
    def yield_std(self, ret_list:list=None):
        if ret_list is None:
            ret_list = []
        for child in [child for child in self.children if not isinstance(child, mcts_blank_node)]:
            ret_list.append(child.cumulative_u - self.cumulative_u)
            child.yield_std(ret_list)
        if self.parent is None:
            return (np.std(ret_list), len(ret_list))
        else:
            return ret_list
    
    def child_max_u(self):
        return torch.tensor([child.max_u for child in self.children], dtype=torch.float)
    
    def child_max_q(self):
        return torch.tensor([child.max_q for child in self.children], dtype=torch.float)
    
    def child_n(self):
        return torch.tensor([child.n for child in self.children], dtype=torch.float)


class mcts_blank_node(mcts_node):

    def __init__(self, parent, priorAction):

        self.parent:mcts_node = parent    # parent is a node

        self.u = 0
        self.max_u = self.u
        self.n = 0
        self.remainder = 0
        self.max_q = 0
        self.p = 0

        self.done = None
        self.win = None
        self.lose = None
        self.leaf = False

        self.depth = np.nan

        self.adsf = None
        
        self.children = []

        if self.parent is not None:
            self.parent.children[priorAction] = self

        self.priorAction = priorAction


def calc_ranks(q: Tensor, final: Tensor, remainder: Tensor):
    """
    q:         [20, 10]  per-action, per-reward
    leaves:    [20]      per-action tree value
    remainder: [20, 10]  per-action, per-reward

    returns:
      (probs, p_ranks): probs in (0,1], shape [20,10]; ranks [20,10]
      (vals,  v_ranks): vals in (0,1], shape [20,11]; ranks [20,11]
                        last column of vals is normalized max_q used for action selection
    """

    def rank(x: Tensor, dim: int = -1, reverse: bool = False) -> Tensor:
        x = x.clone()
        y = torch.zeros_like(x, dtype=torch.long)
        z = torch.ones_like(x, dtype=torch.long)
        for i in range(x.shape[dim]):
            idx = x.argmax(dim=dim, keepdim=True)
            x = x.scatter(dim, idx, z.to(x.dtype) - torch.inf)
            y = y.scatter(dim, idx, z * (i + 1))
        if reverse:
            return x.shape[dim] - y + 1
        return y

    eps = 1e-8

    # ---------- probs / p_ranks from remainder ----------
    # magnitude-based, per-reward normalization
    probs = remainder.abs()
    probs = F.softmax(probs, dim=0)  # across actions
    probs = probs / (probs.amax(dim=0, keepdim=True) + eps)
    probs = torch.clamp(probs, min=eps, max=1.0)
    p_ranks = rank(probs, dim=0, reverse=True)

    # ---------- vals / v_ranks from q and max_q ----------
    # first 10 columns: per-reward q magnitudes
    vals_q = q.abs()
    vals_q = F.softmax(vals_q, dim=0)  # across actions
    vals_q = vals_q / (vals_q.amax(dim=0, keepdim=True) + eps)
    vals_q = torch.clamp(vals_q, min=eps, max=1.0)  # [20,10]

    final = torch.clamp(final, 0).unsqueeze(1)  # [20,1]
    final = final / (final.amax(dim=0, keepdim=True) + eps)

    # concat: [20,11]
    # print(vals_q.shape, max_q_norm.shape, q.shape, leaves.shape, remainder.shape)
    vals = torch.cat([vals_q, final], dim=1)
    v_ranks = rank(vals, dim=0, reverse=True)

    return (probs, p_ranks), (vals, v_ranks)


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

        self.using_mcts = True
        
        long_C = 1.6

        short_C = 2.5
        short_prior_weight = 0
        short_blank_value = short_C

        self.expected_usd = self.reward_vals.abs().sum()
        # self.expected_usd = float(self.reward_vals.abs().sum().cpu()) * 0.1
        self.running_usd = self.expected_usd
        self.usd_gamma = math.log(2) / 6
        self.min_usd_samples = 8

        # self.u_decay = 1 - math.log(2) / 99

        self.repititions = [ 
            # (num_sims, depth, C, blank_value)
            (20, 1, short_C, short_prior_weight, short_blank_value),
            (10, 15, short_C, short_prior_weight, short_blank_value),
            (5, 30, short_C, short_prior_weight, short_blank_value),
        ]
        self.min_mcts_depth = 12
        self.max_mcts_depth = 60
        # self.repititions = [ 
        #     # (num_sims, depth, C, blank_value)
        #     (20, 2, short_C, short_prior_weight, short_blank_value),
        #     (10, 30, short_C, short_prior_weight, short_blank_value),
        #     (5, 60, short_C, short_prior_weight, short_blank_value),
        # ]
        # self.min_mcts_depth = 24
        # self.max_mcts_depth = 120

        self.num_simulations = max([r[0] for r in self.repititions])
        self.weight_0 = 0.01 # noise
        self.weight_1 = 1.0 # q value
        self.weight_2 = 0.0 # remainder/q mixing
        self.weight_3 = 1.0 # remaining reward

        self.valid_actions = [i for i in range(len(self.env.actions))]# if i not in self.agent.zero_actions]

        self.mcts_next_state = self.agent._to_cuda(torch.zeros((self.num_simulations,) + self.agent.state_dim))
        self.mcts_info = self.agent._to_cuda(torch.zeros((self.num_simulations, self.agent.info_dim)))
        self.mcts_level = self.agent._to_cuda(torch.cat([torch.tensor(0, dtype=torch.float).unsqueeze(0)] * self.num_simulations))
        self.mcts_done = [False for _ in range(self.num_simulations)]
        self.mcts_hidden_state = None if self.hidden_state is None else [self.agent._to_cuda(torch.cat([self.hidden_state[i]] * self.num_simulations)) for i in range(len(self.hidden_state))]
        self.mcts_root = None
        self.mcts_cur_node = [self.mcts_root for _ in range(self.num_simulations)]

        self.make_mcts_sims()
        self.reset_all(level=None if self.random_levels else self._cur_level, level_counts=self.agent.level_counts)

        if self.register:
            self.agent.sync_overseer.register_actor(self)
                

    def _unwrap_env(self, env):
        x = env
        while not isinstance(x, gym_super_mario_bros.SuperMarioBrosEnv):
            x = x.env
        return x

    def _backup_env(self, env, i):
        a = self._unwrap_env(env)
        a._backup()

    def _validate_env(self, env, i):
        a = self._unwrap_env(env)
        b = self._unwrap_env(self.env)

        fields = [attr for attr in dir(b) if not callable(getattr(b, attr)) and not attr.startswith('_')]
        
        if not (a._x_position == b._x_position and a._y_position == b._y_position):
            self.mcts_desynced[i] = True

    def _restore_env(self, env, i):
        a = self._unwrap_env(env)
        b = self._unwrap_env(self.env)

        a._restore()
        a.done = b.done

        self._validate_env(env, i)


    def make_mcts_sims(self):

        self.mcts_envs = [self.env.clone() for _ in range(self.num_simulations)]

    def backup_mcts_sims(self):

        [self._backup_env(env, i) for i,env in enumerate(self.mcts_envs)]

    def reset_all(self, **args):
        self.env.reset(**args)
        self.reward_vals = self.agent._to_cuda(torch.tensor([[self.env.cur_mcts_rewards[k] for k in self.env.cur_mcts_rewards]], dtype=torch.float32))
        self.gamma_vals = self.agent._to_cuda(torch.tensor([[self.env.cur_gammas[k] for k in self.env.cur_gammas]], dtype=torch.float32))
        self.tau_vals = self.agent._to_cuda(torch.tensor([[self.env.cur_tau[k] for k in self.env.cur_tau]], dtype=torch.float32))

        self.action_lengths = self.agent._to_cuda(torch.tensor([[self.env.action_lengths[k]] for k in self.env.action_lengths], dtype=torch.float32))
        
        for env in self.mcts_envs:
            env.reset(game=self.env.game, world=self.env.world, stage=self.env.stage)
            env.cur_gammas = self.env.cur_gammas
            env.cur_mcts_rewards = self.env.cur_mcts_rewards
            env.cur_tau = self.env.cur_tau

        self.mcts_root = None
        self.mcts_desynced = [False for _ in range(self.num_simulations)]
        self.running_usd = self.expected_usd

        self.mcts_level = self.agent._to_cuda(torch.cat([torch.zeros((1,), dtype=torch.float).unsqueeze(0)] * self.num_simulations))
        self.mcts_done = [False for _ in range(self.num_simulations)]

        self.mcts_hidden_state = None

        self.backup_mcts_sims()

        [self._restore_env(env,i) for i,env in enumerate(self.mcts_envs)]
        [env.restore_to(self.env) for env in self.mcts_envs]


    def restore_mcts_sims(self):
        
        [self._restore_env(env,i) for i,env in enumerate(self.mcts_envs)]
        [env.restore_to(self.env) for env in self.mcts_envs]

        if self.next_state is not None:
            self.mcts_next_state = self.agent._to_cuda(torch.cat([self.next_state] * self.num_simulations))
        self.mcts_done = [self._unwrap_env(self.env).done for _ in range(self.num_simulations)]

        self.mcts_hidden_state = None if self.hidden_state is None else [self.agent._to_cuda(torch.cat([self.hidden_state[i]] * self.num_simulations)) for i in range(len(self.hidden_state))]

        if self.mcts_root is None:
            self.mcts_root = mcts_node(0, 0, 0, self.done, self.agent.action_dim, self.valid_actions, 0, 1)

        self.mcts_cur_node = [self.mcts_root for _ in range(self.num_simulations)]

        a, bs = self._unwrap_env(self.env), [self._unwrap_env(env) for env in self.mcts_envs]


    def sim_mcts(self):
        with torch.no_grad():
            usd, usd_n = None, 0
            if self.mcts_root is not None and not isinstance(self.mcts_root, mcts_blank_node):
                usd, usd_n = self.mcts_root.yield_std()

            if self.mcts_root is None or isinstance(self.mcts_root, mcts_blank_node):
                self.mcts_root = mcts_node(0, 0, 0, self.done, self.agent.action_dim,
                                        self.valid_actions, 0, 1)
                self.mcts_cur_node = [self.mcts_root for _ in range(self.num_simulations)]

            # Only update the running scale when the tree has enough samples to
            # give a meaningful spread; otherwise keep the previous value.
            if usd_n >= self.min_usd_samples and np.isfinite(usd) and usd > 0:
                self.running_usd = (1 - self.usd_gamma) * self.running_usd + self.usd_gamma * usd

            for num_sims, max_depth, C, prior_weight, blank_value in self.repititions:
                
                # print("reset_1")
                self.restore_mcts_sims()
            
                for depth in range(max_depth):
                    trainstep = torch.tensor([[1]]*num_sims, dtype=torch.int64, device=self.gamma_vals.device) #* (random.random() * 0.1 + 0.9)
                    _tau_vals = self.tau_vals.repeat(num_sims,1)
                    _tau_vals = _tau_vals #+ torch.randn_like(_tau_vals) * self.agent.tau_noise
                    q, self.mcts_hidden_state, reward, priors, remainder, *_ = self.agent.net([self.mcts_next_state[:num_sims], self.reward_vals.repeat(num_sims,1), self.gamma_vals.repeat(num_sims,1), _tau_vals, trainstep , None if self.mcts_hidden_state is None else [self.mcts_hidden_state[0][:num_sims]]], model="act")
                    priors = torch.softmax(priors, dim=1).cpu()
                    q = (torch.expm1(torch.clip(q, 0)) * self.reward_vals.unsqueeze(0)).cpu()
                    reward = (torch.expm1(torch.clip(reward, 0)) * self.action_lengths.unsqueeze(0) * self.reward_vals.unsqueeze(0)).cpu()
                    remainder = (torch.expm1(torch.clip(remainder, 0)) * self.reward_vals.unsqueeze(0)).cpu()

                    priors = priors * prior_weight + torch.ones_like(priors) / priors.shape[1] * (1 - prior_weight)
                    q = q * self.weight_1 + reward * (1 - self.weight_1)
                    remainder = remainder * self.weight_3 + reward * (1 - self.weight_3)

                    remainder = remainder * self.weight_2 + q * (1 - self.weight_2)

                    if depth == 0:
                        q_0 = q.mean(dim=0).cpu()
                        remainder_0 = remainder.mean(dim=0).cpu()

                    q = q.sum(dim=2)

                    remainder = remainder.sum(dim=2)#*0

                    _reward_norm = self.reward_vals.cpu().abs().unsqueeze(1)
                    _reward_norm = _reward_norm / torch.sum(_reward_norm, dim=2, keepdim=True)
                    priors = (priors * _reward_norm).sum(dim=2)

                    for i in range(num_sims):
                        if i>0:
                            assert self.mcts_envs[i].env is not self.mcts_envs[i-1].env
                        if not (self.mcts_done[i] or self.mcts_desynced[i]):

                            ucb = self.mcts_cur_node[i].ucb(C * self.running_usd, blank_value * self.running_usd)
                            
                            q_ucb = (ucb.double() + q[i].double())
                            
                            action = int(torch.argmax(torch.softmax(q_ucb, dim=0) + torch.rand_like(q_ucb) * self.weight_0, dim=0))

                            next_state, next_reward, next_reward_cumulative, done, next_info, step, lose, win, episode_id, level = self.mcts_envs[i].step(action)

                            next_state = self.agent.cache_state(next_state)

                            self.mcts_next_state[i:i+1] = self.agent._to_cuda(next_state)
                            self.mcts_done[i] = self._unwrap_env(self.mcts_envs[i]).done or self.mcts_envs[i].is_done

                            if isinstance(self.mcts_cur_node[i].children[action], mcts_blank_node):
                                
                                true_reward_cumulative = torch.sum(torch.tensor(next_reward_cumulative, dtype=torch.float) * self.reward_vals[0].cpu()) #+ q[i] - torch.mean(self.mcts_root.q)
                                true_reward = torch.sum(torch.tensor(next_reward, dtype=torch.float) * self.reward_vals[0].cpu()) #+ q[i] - torch.mean(self.mcts_root.q)
                                self.mcts_cur_node[i].leaf = False
                                
                                mcts_node(true_reward, true_reward_cumulative, torch.sum(remainder[i]), self.mcts_done[i], self.agent.action_dim, self.valid_actions, priors[i][action], self.env.action_lengths[action], self.mcts_cur_node[i], action, win=win, lose=lose)

                                self.mcts_cur_node[i].children[action].backprop()

                            self.mcts_cur_node[i] = self.mcts_cur_node[i].children[action]

                            if self.mcts_cur_node[i].adsf is not None:
                                pass
                            else:
                                self.mcts_cur_node[i].adsf = (self._unwrap_env(self.mcts_envs[i])._x_position, self._unwrap_env(self.mcts_envs[i])._y_position)

            if isinstance(self.mcts_root, mcts_blank_node):
                return
            leaves = self.mcts_root.gather_leaves(self.min_mcts_depth, self.max_mcts_depth)

            _q_0 = q_0.sum(dim=-1)
            _remainder_0 = remainder_0.sum(dim=-1)
            vals = leaves + _q_0

            if vals.amax() == 0 and self.min_mcts_depth > 0:
                vals = torch.zeros_like(vals) + self.mcts_root.ucb(0,-MAX_SIZE)

            if not self.mcts_root.done:
                vals:Tensor = vals + torch.rand_like(vals)*1e-6

                assert not torch.any(vals.isnan())
                assert not torch.any(q_0.isnan())
                assert not torch.any(remainder_0.isnan())

                self.probs, self.vals = calc_ranks(q_0, vals, remainder_0)

                self.action = int(torch.argmax(vals, dim=0))

            else:
                pass

    def run(self):
        self.playing_game = True
        while self.playing_game:
            self.run_step()

    def run_step(self):
        if self.register and self.using_mcts:
            self.agent.sync_overseer.sync_actors(self)

        if self.agent.is_burnin:
            self.using_mcts = False
        
        # Calculate the current exploration rate by shifting the epsilon value into range [self.agent.exploration_min, self.agent.exploration_max]
        exploration_rate = (self.agent.epsilon - self.agent.exploration_min) / (self.agent.exploration_max - self.agent.exploration_min)
        if not self.using_mcts or ((self.agent.AEnc_burnin or self.agent.is_burnin or self.agent.epsilon>=1) and not self.agent.testing) or np.random.rand() < exploration_rate:
            self.action = random.choice([a for a in range(len(self.env.actions)) if a not in self.agent.zero_actions])
        elif self.env.delay <= 0 and (False in [self.mcts_desynced[i] for i,env in enumerate(self.mcts_envs)]) and self.next_info is not None and self.next_state is not None:
            self.sim_mcts()
            self.restore_mcts_sims()
    
        if self.using_mcts and self.primary:
            # decrease exploration_rate
            self.agent.sync_overseer.sync_actions()
            if self.agent.sync_overseer.training and not self.agent.is_burnin:
                self.agent.curr_step += 1
                self.agent.epsilon = self.agent.epsilon - self.agent.epsilon_decay
                self.agent.epsilon = max(self.agent.epsilon_min, self.agent.epsilon)
            self.agent.cur_save_step += 1

        if self.using_mcts:
            [env.step(self.action) for env in self.mcts_envs]
        
        self.env_step(self.env, self.probs, self.vals)

        # --- advance real-trajectory history ---
        if self.next_state is not None:
            self.hidden_state = self.agent.net(
                [self.next_state, self.hidden_state], model="advance_history"
            )

        if self.using_mcts and self.mcts_root is not None:
            if self.action in range(len(self.mcts_root.children)):
                self.mcts_root = self.mcts_root.children[self.action]
                self.mcts_root.parent = None
                # self.mcts_root.decay(self.u_decay)

            else:
                self.mcts_root = None

        if self.using_mcts:
            self.backup_mcts_sims()

        # 4. Run agent on the state

        # 3. Show environment (the visual)
        if self.to_render and not (self.agent.AEnc_burnin or self.agent.is_burnin):# or self.agent.epsilon>=1):
            self.env.render(logger=self.agent.logger, silent=self.silent)

        # 7. Remember
        if not self.agent.testing:
            self.log_step()

            self.cache_step()
        

        if self.done == True:
            self.hidden_state = None

        if self.done:

            self.stage = self.env.stage
            self.world = self.env.world

            self._cur_level+=1

            self.next_state = None
            self.state = self.next_state
            self.reward = 0

            self.frame = 1

            self.info = None

            self.action = 0

            self.playing_episode = False

            self.make_mcts_sims()
            self.reset_all(level=None if self.random_levels else self._cur_level, level_counts=self.agent.level_counts)
            self.restore_mcts_sims()
            self.using_mcts = True
