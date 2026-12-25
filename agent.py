import importlib

import os

import torch
from torch import nn, Tensor
from torch.nn import functional as F
import random, numpy as np

from matplotlib import pyplot as plt

from mario_env import MarioEnv

from neural_resnet import DeepQLearner
from metrics import MetricLogger

from collections import deque, OrderedDict
import copy
import math

from scipy.special import digamma

from time import sleep

from tools import mem_state, mem_stack, timekeeper

# from layers_new import set_moe_recursive, collect_moe_load_balance_loss, collect_all_expert_usage

# from sklearn.decomposition import IncrementalPCA


class sync_overseer():
    def __init__(self, ratio, swing=1, training=False):
        
        self.swing = swing

        self.training = training

        self.train_cycle_steps = 0
        self.train_steps = 0
        self.cycle_steps = 0
        self.action_steps = 0

        self.learning_burnin = 0

        self.mean_loss = np.inf

        self.actor_steps = {}

        self.ratio = ratio

        self.time_waiting = {"train":0, "train-batch":0, "cycle":0, "recall":0, "actors":0}

    def register_actor(self, actor):
        self.actor_steps[actor] = 0

    def sync_actions(self):
        if self.training:
            # print('actions',self)
            self.action_steps += 1

    def sync_train(self):
        self.train_cycle_steps += 1
        if self.training and self.learning_burnin <= 0:
            self.train_steps += 1
        else:
            sleep(0.01)
            # print('train',self)
        while False:#min(self.actor_steps.values()) < self.train_steps // self.ratio - self.swing:
            sleep(0.01)
            self.time_waiting["train"] += 1

    def sync_cycle(self):
        if self.training:
            self.cycle_steps += 1
            # print('cycle',self)
        while self.train_steps < self.cycle_steps - self.swing:
            sleep(0.01)
            self.time_waiting["cycle"] += 1

    def sync_actors(self, actor):
        # recovering = False
        if self.training:
            self.actor_steps[actor] += 1
            # print('actors',self)
        while self.training and (self.learning_burnin > 0 or self.train_steps <= int(self.actor_steps[actor] / actor.action_ratio * self.ratio) - self.swing):
            # print(6.3E-4 if recovering else 1E-3, recovering)
            sleep(0.01)
            # if self.mean_loss > 1E-3:
            #     recovering = True
            self.time_waiting["actors"] += 1

    def __repr__(self) -> str:
        return f"{self.__dict__}"


import torch.nn as nn

def create_solux_param_groups(model, base_lr, alpha_lr, weight_decay=0.0):
    """
    Separates SoLUX alpha parameters from the rest of the model to apply a custom learning rate.
    
    Args:
        model: The PyTorch model.
        base_lr: The default learning rate for all standard weights.
        alpha_lr_multiplier: How much faster alpha should learn (e.g., 10x base_lr).
        weight_decay: Standard weight decay for the model.
        
    Returns:
        A list of parameter group dictionaries for the optimizer.
    """
    alpha_params = []
    base_params = []
    
    # Iterate through every named module in the model
    for module_name, module in model.named_modules():
        
        # Check if the current module is our custom SoLUX layer
        # You can also check by class type: if isinstance(module, SoLUX):
        if module.__class__.__name__ == "SoLUX":
            for param_name, param in module.named_parameters():
                if param_name == "alpha":
                    alpha_params.append(param)
                else:
                    # Catch the bottleneck up/down projection weights
                    base_params.append(param)
                    
        # If it's a standard layer, collect its parameters, 
        # but ensure we don't double-count by checking if it has children
        elif len(list(module.children())) == 0:
            for param in module.parameters():
                base_params.append(param)

    # Sanity check: Ensure we found the alpha parameters
    print(f"Found {len(alpha_params)} SoLUX alpha parameters.")
    print(f"Found {len(base_params)} standard model parameters.")

    # Define the parameter groups
    optim_groups = [
        # Group 0: Standard model weights
        {"params": base_params, "lr": base_lr, "weight_decay": weight_decay},
        
        # Group 1: SoLUX Alpha scalars (Higher LR, usually no weight decay to let them grow)
        {"params": alpha_params, "lr": alpha_lr, "weight_decay": 0.0}
    ]
    
    return optim_groups


### ==================================================== INIT ==================================================== ###

class Agent:
    def __init__(self, state_dim, action_dim, info_dim, latent_dim, save_dir, env:MarioEnv, checkpoint=None, cuda=False, save=True, testing=False, starting_level = 0, num_historic_models=1, model_history_len=10, load_archive=True, expert_episodes=[]):
        
        # self.timekeeper = timekeeper(save_path="agent", transpose=True, locked=True)

        # torch.set_flush_denormal(True)

        ### --------- Hyper Parameters --------- ###

        # self.zero_actions = [0,1,2,3,4,5,6,7,8,9,10,11,12,14,16,17,18,19]
        self.zero_actions = [] #4,5,6,7,16,17,18,19]
        self.biased_actions = []
        self.biased_action_weight = 1.25

        
        self.archive_size = 200000
        self.temporal_window = 15
        self.long_temporal_window = 60
        self.batch_temporal_size = 60
        self.batch_temporal_stride = 1
        self.mini_batch_size = 6 * self.batch_temporal_size
        self.batch_size = 6 * self.mini_batch_size
        self.outer_batches = 8


        print("self.mini_batch_size", self.mini_batch_size)
        self.min_train_samples = 1 + self.batch_size*self.outer_batches * 2 # Minimum frames in archive before training starts
        assert self.min_train_samples < self.archive_size and self.min_train_samples > self.batch_size

        self.AEnc_frame = 0
        
        assert self.batch_temporal_size >= self.temporal_window
        
        self.AEnc_batch_size = 110
        self.AEnc_cache_size = 5000
        self.target_batch_size = self.batch_size

        self.epsilon_max = 3.5
        self.epsilon_min = -0.0
        self.exploration_max = 1.0
        self.exploration_min = 0.0
        self.shutter_min = 0.01
        self.epsilon_decay = math.log(2) / 5000 #halflife

        self.variance_weight = 1.0

        self.learn_range_episodes = 100

        self.sync_beta = math.log(2) / 16
        self.priors_beta = math.log(2) / 10
        self.KD_loss_weight = 0#2**8
        self.tau_noise = 0.0
        self.rank_noise = 0.0

        frames_per_actor = 500000 / self.outer_batches / self.batch_size
        num_agents = 4

        frames_per_sync = frames_per_actor
        # temporal_ratio = (self.batch_temporal_size - self.temporal_window + 1) / self.batch_temporal_size
        self.train_steps_per_frame = 1 / frames_per_sync * num_agents

        self.report_every = 50 * 4.2 * num_agents    # no. of frames between saving Agent Net
        self.AEnc_burnin_report_every = 1000 * num_agents

        self.first_sync = 1           # Episode of first Q_target & Q_learning sync
        self.AEnc_first_sync = 400       # Episode of first AEnc_sync sync

        self.initial_burnin = 0       # Occurs on episode 0
        self.learning_burnin = 0      # Occurs after sync_target

        self.first_reburn = 1         # Starts on this episode
        self.reburn_every = 1         # Occurs every x episodes
        self.learning_reburn = 0
        
        # self.search_steps = 5
        self.load_balance_alpha = 2**-8
        self.max_norm = 0.001
        self.learningrate = -5.3
        self.SoLUX_learningrate = -5.0
        self.AEnc_learningrate = -4.8
        self.learningrate_cycle = 8 # train_cycle_steps
        self.learningrate_modifier_range = [0.0, 0.0] # added [low, high]

        self.running_loss_gamma = 1 - math.log(2) / (self.outer_batches * (self.batch_temporal_size - self.temporal_window + 1) / self.batch_temporal_stride * 0.1)

        self.samples_to_cycle = 1
        self.num_historic_models, self.model_history_len = num_historic_models, model_history_len

        ### --------- Initialization --------- ###

        self.epsilon = self.epsilon_max
        self.target_epsilon = self.epsilon_max

        self.losses = [0 for _ in range(5)]
        self.loss_counts = [0 for _ in range(5)]
        
        self.learningrate_modifier = 0

        self.outer_batch = 0
        self.do_outer_batch_update = False
        self.partial_weights = None
        self.num_weights = 0

        self.times_reported = 0
        # self.report_done = False

        if cuda and torch.cuda.is_available():
            self.cuda = True
        else:
            self.cuda = False
        # self.cuda = False

        self.running_grad_weights = torch.ones(3, dtype=torch.float32)

        self.running_std = [torch.tensor(1, dtype=torch.float32) for _ in range(4)]
        self.running_std_min = 0.01

        self.loss_hist = deque([], 10)
        self.AEnc_loss_hist = deque([0], 10)

        self.reward_eval_vals = self._to_cuda(torch.tensor([[[env.eval_rewards[k] for k in env.eval_rewards]]], dtype=torch.float32))
        self.action_lengths = self._to_cuda(torch.tensor([[[env.action_lengths[k]] for k in env.action_lengths]], dtype=torch.float32))

        self.level_counts = {i:0 for i in env.levels}

        self.logger  = MetricLogger(save_dir)

        self.state_dim = state_dim
        self.action_dim = action_dim
        print("action_dim", action_dim)
        self.actions = self._to_cuda(torch.tensor([[1.0 if x==y else 0.0 for x in range(action_dim)] for y in range(action_dim)]))

        # self.memory = []
        # self.archive = deque([], maxlen=self.archive_size)
        self.episodes = OrderedDict()
        self.episodes_queue = {}
        self.expert_episodes = {}
        self.inactive_episodes = set()
        # self.trained_episodes = set()
        # self.trained_frames = {}
        # self.episode_frame_pairs = []
        self.in_progress_episodes = set()
        # self.episode_start_step

        self.transfer_queue = []
        self.rebuild_archive = False

        self.AEnc_cache = deque([], maxlen=self.AEnc_cache_size)
        self.AEnc_transfer_queue = []
        self.AEnc_last_train = 0
        self.AEnc_synced = False
        self.AEnc_burnin = True
        self.AEnc_cache_pointer = 0
        self.AEnc_cache_last_size = 0
        self.AEnc_train_step = 0
        self.AEnc_enc_partial_weights = None
        self.AEnc_dec_partial_weights = None
        self.AEnc_dec_num_weights = 0
        self.AEnc_enc_num_weights = 0
        
        self.archive_lock = False
        self.transfer_queue_lock = False
        self.train_lock = False
        # self.plt_lock = False
        self.eval_lock = 0 # (-1: "update", 0: "neutral", 1: "evaluating")
        # self.target_lock = False

        self.recall_trained_frames = set() # Frames trained on during the current batch

        self.loss_mean, self.loss_std = 0, 1

        self.state_dim, self.action_dim, self.info_dim, self.latent_dim = state_dim, action_dim, info_dim, latent_dim

        self.save_model=save
        self.env = env

        self.current_level = starting_level

        self.curr_step = 0
        self.last_sync = 0
        self.episode_no = 0
        
        self.sync_overseer = sync_overseer(self.train_steps_per_frame, 5*self.train_steps_per_frame, not testing)

        self.save_dir = save_dir
        self.save_dict = None
        self.testing = testing

        self.begin_cycle = False

        self.future_batches = []
        self.future_AEnc_batches = []

        self.last_loss, self.last_AEnc_loss, self.last_q = None, None, None

        # Agent's DNN to predict the most optimal action - we implement this in the Learn section

        self.net_args = (state_dim, action_dim, info_dim, len(env.mcts_rewards), latent_dim, self.env.history_dim, self.num_historic_models, self.model_history_len, (self.temporal_window, self.long_temporal_window), self.env.levels, self.action_lengths)
        self.net = DeepQLearner(*self.net_args, training=not testing, device="cuda:0" if self.cuda else "cpu")

        self.net = self._to_cuda(self.net)

        # param_groups = create_solux_param_groups(self.net.models['learning'], 10**self.learningrate, 10**self.SoLUX_learningrate)
        # self.optimizer = torch.optim.Adam(param_groups)
        self.optimizer = torch.optim.Adam(self.net.models['learning'].parameters(), lr=10**self.learningrate)
        self.optimizer_AEnc = torch.optim.Adam(self.net.models['auto_encoder'].parameters(), lr=10**self.AEnc_learningrate)

        ### --------- Load Checkpoint --------- ###

        if checkpoint:
            print("begin load")
            self.load(checkpoint, load_archive=load_archive)
            print("end load")

        if self.episode_no <= self.AEnc_first_sync:
            self.sync_overseer.learning_burnin = self.initial_burnin

        for eps in expert_episodes:
            episodes = torch.load(eps, "cpu")
            self.expert_episodes.update(episodes)
        for k in self.expert_episodes:
            self.episodes[k] = self.expert_episodes[k]
        print(f"{len(self.expert_episodes)} expert episodes loaded")

        self.net = self._to_cuda(self.net)

        self.loss_fn_AEnc = torch.nn.MSELoss()

        self.AEnc_last_sync = None
        self.last_reburn = None
        self.last_save = self.episode_no
        self.cur_save_step = self.curr_step
        self.last_save_path = None
        self.last_sync = self.curr_step

        self.cur_archive_size = sum([len(self.episodes[k]) for k in self.episodes])#+len(self.archive)
        self.starting_archive_size = self.cur_archive_size
        self.epochs = 0

        self.first_report = True        
        self.next_report = (self.AEnc_burnin_report_every if self.AEnc_burnin else self.report_every) + self.logger.frame
        if self.episode_no != 0:
            self.report(passive_report=True)

        if self.episode_no >= self.AEnc_first_sync or self.testing:
            self.AEnc_burnin = False

        self.is_burnin = False
        if self.cur_archive_size < self.min_train_samples and not self.testing:
            self.is_burnin = True


    def optimizer_to_cuda(self, optim):
        for param in optim.state.values():
            # Not sure there are any global tensors in the state dict
            if isinstance(param, torch.Tensor):
                param.data = self._to_cuda(param.data)
                if param._grad is not None:
                    param._grad.data = self._to_cuda(param._grad.data)
            elif isinstance(param, dict):
                for subparam in param.values():
                    if isinstance(subparam, torch.Tensor):
                        subparam.data = self._to_cuda(subparam.data)
                        if subparam._grad is not None:
                            subparam._grad.data = self._to_cuda(subparam._grad.data)

    
    def get_episode_frame_pairs(self):
        if len(self.episodes) == 0:
            return []
        
        ret_list = [(k,i,self.episodes[k][i].loss) for k in self.episodes for i in [_i for _i in self.episodes[k] if _i-self.batch_temporal_size+1 >= min(self.episodes[k])]]

        losses = torch.stack([l for k,i,l in ret_list]).cpu().numpy()
        self.loss_mean = np.mean(losses)
        self.loss_std = np.std(losses)

        return ret_list
    


    def sync_target(self):

        while self.eval_lock == True:
            sleep(0.01)
        self.eval_lock = True
        self.net.sync_target(0, beta=self.sync_beta)
        self.target_epsilon = self.target_epsilon * (1 - self.sync_beta) + self.epsilon * self.sync_beta
        self.eval_lock = False

        # self.inactive_episodes = set()
        self.epochs += 1

        while self.archive_lock:
            sleep(0.01)
        self.archive_lock = "target"

        self.archive_lock = False

        self.last_sync = self.curr_step


    def calc_target(self, next_reward:Tensor, remainder:Tensor, gamma_vals, done, target, shutter, action_lengths):
        with torch.no_grad():
            _gamma_vals = 1 - math.log(2) / gamma_vals
            _gamma_vals = torch.pow(_gamma_vals, action_lengths)

            full_target = torch.log1p((next_reward + ((1 - done.unsqueeze(1).float()) * _gamma_vals * torch.clip(torch.expm1(target), 0))))

            fr = torch.clip(torch.expm1(target), 0) * shutter
            q = (next_reward + ((1 - done.unsqueeze(1).float()) * _gamma_vals * fr))
            
            target = torch.log1p(q)
            reward = next_reward

            full_remainder = torch.log1p(torch.clip(remainder, 0))

            remainder = remainder * shutter + next_reward
            remainder = torch.log1p(torch.clip(remainder, 0))
        
        return target, reward, remainder, full_target, full_remainder
    

    def reset_network(self):
        self.net = DeepQLearner(*self.net_args)

    def reset_archive(self):
        while self.archive_lock:
            sleep(0.01)
        self.archive_lock = "reset"

        self.archive = deque([], maxlen=self.archive_size)
        self.episodes = OrderedDict()
        self.archive_pointer = 0
        # self.archive_indices = np.ones(shape=(0,), dtype=int)
        self.transfer_queue = []
        self.future_batches = []
        self.rebuild_archive = True

        self.archive_lock = False

        self.episode_no = self.AEnc_first_sync
        self.curr_step = 0 
        self.last_save = 0

        self.last_save_path = None

        
    
    def report(self, passive_report=False):
        print("\n")

        if passive_report or self.first_report:
            self.logger.report(
                episode=self.episode_no-1,
                epsilon=self.epsilon,
                target_epsilon=self.target_epsilon,
                learningrate=self.learningrate+self.learningrate_modifier,
                memory=(sum([len(self.episodes[k]) for k in self.episodes]) ),
                level=self.env.level,
                cur_level=self.current_level,
                step=self.curr_step,
            )
            if passive_report:
                return

        self.next_report = (self.AEnc_burnin_report_every if self.AEnc_burnin else self.report_every) + self.logger.frame

        if self.sync_overseer.training or self.AEnc_burnin:
            self.episode_no += 1

        # self.net.next_episode()

        # print('Sync Q-Target in:', self.sync_every - (self.curr_step - self.last_sync), 'frame(s)')
        print("Losses:", [math.log10((l/c)) for l,c in zip(self.losses, self.loss_counts) if l > 0])
        self.losses = [0 for _ in range(5)]
        self.loss_counts = [0 for _ in range(5)]

        print("Samples in memory:", self.cur_archive_size, len(self.transfer_queue), len(self.AEnc_cache), len(self.AEnc_transfer_queue))
        print('Save in:', 1 - (self.episode_no - self.last_save), 'frame(s)')

        print("self.sync_overseer", self.sync_overseer)

        if self.episode_no < self.AEnc_first_sync and self.times_reported > 0:
            self.begin_save("encoder_backup")
        self.times_reported += 1

        if sum([len(self.episodes[k]) for k in self.episodes]) < self.min_train_samples and not self.AEnc_burnin:
            self.logger.init_episode()
            return

        self.logger.log_episode()

        # if self.agent.sync_overseer.training:
        if not self.first_report:
            self.logger.record(
                episode=self.episode_no-1,
                epsilon=self.epsilon,
                target_epsilon=self.target_epsilon,
                learningrate=self.learningrate+self.learningrate_modifier,
                memory=(sum([len(self.episodes[k]) for k in self.episodes]) ),
                level=self.env.level,
                cur_level=self.current_level,
                step=self.curr_step,
                save_dir=self.save_dir,
            )
        self.first_report = False

        print("Epochs:", self.epochs, "Archive Growth:", self.cur_archive_size - self.starting_archive_size, "Rate:", (self.cur_archive_size - self.starting_archive_size) / self.epochs if self.epochs > 0 else 0)
    
    
    def learn_results(self):
        # if self.episode_no < 1 and self.last_loss is not None:
        # if self.last_loss is not None:
        #     while self.eval_lock == True:
        #         sleep(0.01)
        #     # self.eval_lock = True
        #     # self.net.sync_eval()
        #     # self.eval_lock = False
            
        results = self.last_loss, self.last_AEnc_loss, self.last_q
        self.last_loss, self.last_AEnc_loss, self.last_q = None, None, None
        return results


    def _to_cuda(self, tensor):
        if self.cuda:
            return tensor.cuda()
            # return tensor.cpu()
        else:
            return tensor.cpu()


### ==================================================== ACT ==================================================== ###

    @torch.no_grad()
    def act(self, state, reward_vals, gamma_vals, tau_vals, maintain_sync=True, explore=True, hidden_state=None, model="act"):
        """
        Given a state, choose an epsilon-greedy action and update value of step.

        Inputs:
        state(LazyFrame): A single observation of the current state, dimension is (state_dim)
        Outputs:
        action_idx (int): An integer representing which action Agent will perform
        """

        # self.timekeeper.update("act_start")
        time = hidden_state
        if time is not None:
            for i in range(len(time)):
                if time[i].size(1) < self.temporal_window:
                    time[i] = torch.cat([time[i][:,:1]] * (time[i].size(1) + self.temporal_window) + [time[i]], dim=1)

        # while self.eval_lock == True:
        #     sleep(0.01)

        # EXPLOIT
        # state = state.float()
        # state = state.unsqueeze(0)
        # info = torch.FloatTensor(info)
        # info = info.unsqueeze(0)
        # self.net.eval()

        # action_history = (torch.FloatTensor(self.env.action_history)).unsqueeze(0)

        if not self.AEnc_burnin and self.cur_archive_size + len(self.transfer_queue) < self.min_train_samples:

            while self.archive_lock:
                sleep(0.01)

            self.archive_lock = "learn"
            self.cur_archive_size = sum([len(self.episodes[k]) for k in self.episodes])#+len(self.archive)
            self.archive_lock = False

        # print(self.epsilon)
        
        while self.eval_lock == True:
            sleep(0.01)

        # state, info = self._to_cuda(state), self._to_cuda(info)
        state = self._to_cuda(state)

        trainstep = self._to_cuda(torch.tensor([[1]])) #* (random.random() * 0.1 + 0.9)
        _tau_vals = tau_vals #+ torch.randn_like(tau_vals) * self.tau_noise

        q, time, reward, q_max, remainder, *_ = self.net([state, reward_vals, gamma_vals, _tau_vals, trainstep, time], model=model)

        # q_var = torch.clip((torch.expm1(q_var)), 0)

        time = [t.detach() for t in time]
    
        q_var = q

        # q_var = q_var_2 = q = reward = torch.rand_like(q)

        # q_var:Tensor = q_var.detach()
        eps = max(min(self.epsilon, 1), 0)
        if (self.AEnc_burnin and not self.testing) or (explore and np.random.rand() < eps):
            q_var = self._to_cuda(torch.rand((1,20,10))) * 0.01
            q_var[:,self.biased_actions] *= self.biased_action_weight

        # q_var[:,self.zero_actions] = 0
        # q_var[:,self.zero_actions, -1] = 1

        # total:Tensor = total.detach()
        # rate:Tensor = rate.detach()

        def rank(x:Tensor, dim=-1, reverse=False) -> Tensor:
            x = x.clone()
            y = torch.zeros_like(x)
            z = torch.ones_like(x)
            for i in range(x.shape[dim]):
                idx = x.argmax(dim=dim, keepdim=True)
                x = x.scatter(dim, idx, z-torch.inf)
                y = y.scatter(dim, idx, z+i)

            if reverse:
                return x.shape[dim]-y+1
            return y

        # q_var = ((torch.expm1(torch.clip(q_var, 1e-4)) * reward_vals) + (torch.expm1(torch.clip(reward, 0)) * reward_vals)).cpu()
        q_var = (torch.expm1(torch.clip(q_var, 1e-4)) * reward_vals).cpu()
        remainder = (remainder * reward_vals).cpu()
        full:Tensor = q_var + remainder

        # p_ranks = rank(q_var.abs(), dim=2, reverse=True)

        vals = F.softmax(q_var, dim=1)
        vals = vals / torch.amax(vals, dim=1, keepdim=True)

        t_vals = rank(full.sum(dim=2, keepdim=True), dim=1, reverse=True)
        t_vals = t_vals / torch.amax(t_vals, dim=1, keepdim=True)

        vals = torch.cat([vals, t_vals], dim=2)
        v_ranks = rank(vals, dim=1, reverse=True)

        probs = F.softmax(remainder, dim=1)
        probs = probs / torch.amax(probs, dim=1, keepdim=True)
        p_ranks = rank(probs, dim=1, reverse=True)

        # q_var = rank(q_var.cpu().sum(dim=-1), reverse=True).float()
        # total = rank(total.cpu().sum(dim=-1), reverse=True).float()
        # rate = rank(rate.cpu().sum(dim=-1), reverse=True).float()

        # q_var = q_var + torch.rand_like(q_var) # For ties
        # total = total + torch.rand_like(total) # For ties
        # rate = rate + torch.rand_like(rate) # For ties

        q_var = q_var.sum(dim=-1)

        action_values = q_var #* self.action_alpha[0] + total * self.action_alpha[1] + rate * self.action_alpha[2]

        # action_values[:,self.zero_actions] = -torch.inf

        action_values = action_values.squeeze()
        action_idx = torch.argmax(action_values).item()

        action_values = action_values.numpy()

        # # EXPLORE
        # if explore:
        #     if np.random.rand() < self.epsilon:
        #         # print("Explore")
        #         # try:
        #         #     p = action_values.astype('float64')
        #         #     p += np.mean(p)
        #         #     p = np.clip(p, 0)
        #         #     if np.sum(p) > 0:
        #         #         p = p / np.sum(p)
        #         #     else:
        #         #         raise
        #         #     action_idx = np.random.choice(np.arange(self.action_dim), p=p)
        #         # except:
        #         action_idx = np.random.randint(0, self.action_dim)
        #     # self.timekeeper.update("explore")
        
        # pred_state = pred_state.cpu().squeeze().detach().numpy()
        
        action_value = action_values[action_idx]
        
        # latent = latent.cpu().squeeze().detach().numpy()

        # self.timekeeper.update("pre_maintain_sync")
        
        if maintain_sync:
            # decrease exploration_rate
            self.sync_overseer.sync_actions()
            if self.sync_overseer.training and not self.is_burnin:
                self.curr_step += 1
                self.epsilon = self.epsilon - self.epsilon_decay
                self.epsilon = max(self.epsilon_min, self.epsilon)
            self.cur_save_step += 1

        # self.timekeeper.update("maintain_sync")
        
        torch.cuda.empty_cache()

        return action_idx, action_value, (probs, p_ranks), (vals, v_ranks), action_values, time
        # return action_idx, action_value, pred_state, latent



### ==================================================== LEARN ==================================================== ###

    # def td_estimate(self, mem:mem_state):
    #     current_Q = self.net([mem.state, mem.info], model='learning') # Q_learning(s,a)

    #     return mem.merge(
    #         pred_state=None,
    #         pred_next_state=None,
    #         td_estimate=current_Q[np.arange(0,len(current_Q)), mem.action],
    #     )



    # @torch.no_grad()
    # def td_target(self, mem:mem_state):
    #     if self.episode_no <= self.first_sync:
    #         next_Q = self.net([mem.batch.target_next_state, mem.batch.next_info], model='zeros')
    #     else:
    #         next_Q = self.net([mem.batch.target_next_state, mem.batch.next_info], model='target').detach()

    #     next_Q = torch.amax(next_Q, dim=1)

    #     next_Q = mem.batch.next_reward + ((1 - mem.batch.done.float()) * self.gamma * (next_Q))
    #     # self.net.train()

    #     return mem.merge(
    #         td_target=next_Q.detach().float(),
    #     )



    def update_learning(self, mem:mem_state):
        loss = 0
        q_est = None

        # n_sampled = 0
        eps = (self.epsilon - self.epsilon_min) / (self.epsilon_max - self.epsilon_min)
        t_eps = (self.target_epsilon - self.epsilon_min) / (self.epsilon_max - self.epsilon_min)

        base_weights = copy.deepcopy(self.net.models['learning'].state_dict())

        r = mem.batch_ratio

        reward_est_tot = []

        for mb in range(0, math.ceil(1 / r)):

            time = None
            t_time = None
            ct_time = None

            batch_loss = []
            ref_loss = []
        
            for step, batch in enumerate(mem.batches):

                idx = np.arange(int(len(batch.state)*mb*r), int(len(batch.state)*(mb + 1)*r))

                eps = max(min(self.epsilon, 1), 0)
                shutter = max((1 - eps), self.shutter_min)
                t_eps = max(min(self.target_epsilon, 1), 0)
                target_shutter = max((1 - t_eps), self.shutter_min)

                rank = batch.self_rank[idx] + torch.randn_like(batch.self_rank[idx]) * self.rank_noise
                tau_vals = batch.tau_vals[idx] + torch.randn_like(batch.tau_vals[idx]) * self.tau_noise
                q_est, time, reward_est, q_max_est, remainder_est, _, mu, logvar, tau = self.net([batch.state[idx], batch.reward_vals[idx], batch.gamma_vals[idx], tau_vals, rank, time, shutter, batch.next_reward[idx], batch.action[idx]], model='learning') # Q_learning(s,a)

                q_est = q_est[np.arange(0, len(q_est)), batch.action[idx]]
                reward_est = reward_est[np.arange(0, len(reward_est)), batch.action[idx]]
                remainder_est = remainder_est[np.arange(0, len(remainder_est)), batch.action[idx]]
                tau:Tensor = tau[np.arange(0, len(remainder_est)), 0]

                tau = tau.where(batch.reward_vals[idx] >= 0, 1 - tau)

                rank = batch.self_rank[idx] + torch.randn_like(batch.self_rank[idx]) * self.rank_noise
                tau_vals = batch.tau_vals[idx] + torch.randn_like(batch.tau_vals[idx]) * self.tau_noise
                with torch.no_grad():
                    target, t_time, _, _ = self.net([batch.next_state[idx], batch.reward_vals[idx], batch.gamma_vals[idx], tau_vals, rank, t_time], model="target")[:4]
                    current_target, ct_time, _, _ = self.net([batch.state[idx], batch.reward_vals[idx], batch.gamma_vals[idx], tau_vals, rank, ct_time], model="target")[:4]

                target:Tensor = target.detach()

                target = target.amax(dim=1).where(batch.reward_vals[idx] >= 0, target.amin(dim=1))
                

                current_target = current_target * batch.reward_vals[idx].unsqueeze(1)
                current_target = F.one_hot(current_target.argmax(dim=1), num_classes=self.action_dim).permute(0, 2, 1).float()
                eps = float(np.clip(self.epsilon, 0.0, 1.0))
                soft_target = (1 - eps) * current_target + eps * torch.full_like(current_target, 1.0 / self.action_dim)

                soft_target = soft_target * self.priors_beta + (1 - self.priors_beta) * batch.priors[idx]

                k_s = batch.episode_id[idx].cpu()
                i_s = batch.step[idx].cpu()
                for k,i,p in zip(k_s, i_s, soft_target.cpu()):
                    k, i = int(k), int(i)
                    if k in self.episodes:
                        self.episodes[k][i].priors = p.unsqueeze(0)

                _action_lengths = self.action_lengths.repeat((len(idx), 1, 1))[np.arange(0, len(idx)), batch.action[idx]].float()
           
                target, reward_target, remainder_target, full_target, full_remainder = self.calc_target(batch.next_reward[idx], batch.reward_remainder[idx], batch.gamma_vals[idx], batch.done[idx], target, target_shutter, _action_lengths)

                target = target.reshape(q_est.shape)
                gt_reward = torch.clip(batch.next_reward[idx] / _action_lengths, 0, 1)
                assert torch.all(gt_reward >= 0) and torch.all(gt_reward <= 1)
                
                with torch.no_grad():
                    reward_est_tot.append(torch.sum(torch.clip(torch.expm1(target), 0) * batch.reward_vals[idx], dim=-1).mean().cpu().detach().item())

                if step >= self.temporal_window - 1 and (step - 1) % self.batch_temporal_stride == 0:
                    with torch.no_grad():
                        self.running_std[0] = torch.clip(self.running_std[0] * self.running_loss_gamma + reward_target.std(0, keepdim=True) * (1 - self.running_loss_gamma), self.running_std_min)
                        self.running_std[1] = torch.clip(self.running_std[1] * self.running_loss_gamma + full_target.std(0, keepdim=True) * (1 - self.running_loss_gamma), self.running_std_min)
                        self.running_std[2] = torch.clip(self.running_std[2] * self.running_loss_gamma + full_remainder.std(0, keepdim=True) * (1 - self.running_loss_gamma), self.running_std_min)
                        self.running_std[3] = torch.clip(self.running_std[3] * self.running_loss_gamma + current_target.std(0, keepdim=True) * (1 - self.running_loss_gamma), self.running_std_min)

                        _running_loss_weights = torch.tensor([w.mean() for i,w in enumerate(self.running_std) if i in [0,1]])
                        _running_loss_weights = torch.tensor([_running_loss_weights.mean() / w for w in _running_loss_weights])
                    
                    def quantile_huber_loss(input, target, tau, delta=1.0, reduction="none"):
                        
                        u = target - input

                        # Asymmetric weight: |tau - 1(u < 0)|
                        weight = torch.abs(tau - (u.detach() < 0).float())

                        # Huber loss per quantile
                        huber = F.huber_loss(input, target, reduction=reduction, delta=delta)

                        return (weight * huber)
                    
                    reward_loss = F.binary_cross_entropy(reward_est, gt_reward, reduction='none') * _running_loss_weights[0]

                    future_loss = quantile_huber_loss(q_est, target, tau, delta=2) * _running_loss_weights[1]

                    future_max_loss = F.kl_div(F.log_softmax(q_max_est, dim=1), soft_target, reduction='none') * 0 #_running_loss_weights[3]

                    remainder_loss = quantile_huber_loss(remainder_est, remainder_target, tau, delta=2) * 0

                    if step == len(mem.batches)-1:
                        asdf = 1
                    
                    reward_loss = reward_loss.mean() #* self.loss_weight[0]
                    future_loss = future_loss.mean() #* self.loss_weight[1]
                    future_max_loss = future_max_loss.mean() #* self.loss_weight[2]
                    remainder_loss = remainder_loss.mean() #* self.loss_weight[4]

                    self.losses[0] += reward_loss.detach().cpu().item()
                    self.losses[1] += future_loss.detach().cpu().item()
                    self.losses[2] += future_max_loss.detach().cpu().item()
                    self.losses[3] += remainder_loss.detach().cpu().item()

                    self.loss_counts = [c+1 for c in self.loss_counts]

                    KD_loss = 0
                    if logvar is None or mu is None:
                        KD_loss = 0
                    else:
                        for _mu, _logvar in zip(mu, logvar):
                            z = 1 + _logvar - _mu.pow(2) - _logvar.exp()
                            # while len(z.shape) > 1:
                            #     z = z.mean(dim=0)
                            KD_loss += -0.5 * torch.mean(z)

                    KD_loss = KD_loss * self.KD_loss_weight

                    ref_loss.append(torch.exp((torch.log(torch.clip(reward_loss, 1e-6)) + torch.log(torch.clip(future_loss, 1e-6))) / 2))

                    load_loss = 0

                    batch_loss.append(KD_loss + future_loss + reward_loss + future_max_loss + remainder_loss + load_loss) 

            self.optimizer.zero_grad()
            (sum(batch_loss)/len(batch_loss)).backward()
            loss += (sum(ref_loss)/len(ref_loss)).detach().cpu().item() * r
            # p = {name:({"mean":param.grad.mean(), "std":param.grad.std(), "min":param.grad.min(), "max":param.grad.max()} if param.grad is not None else None) for name, param in self.net.models["learning"].named_parameters()}
            torch.nn.utils.clip_grad_norm_(self.net.models["learning"].parameters(), self.max_norm)
            self.optimizer.step()

            self.partial_weights = add_weights(self.net.models['learning'], self.partial_weights)
            self.num_weights += 1
            load_weights(self.net.models['learning'], base_weights)

        self.outer_batch += 1
        if self.outer_batch >= min(self.outer_batches, math.ceil(self.cur_archive_size/(self.long_temporal_window*self.batch_size*self.outer_batch))):
            base_weights = norm_weights(self.partial_weights, self.num_weights)
            state_to(base_weights, "cuda:0" if self.cuda else "cpu")
            load_weights(self.net.models['learning'], base_weights)
            self.partial_weights = None
            self.num_weights = 0
            self.do_outer_batch_update = True
                
        self.optimizer.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()

        return mem.merge(
            loss = mem.loss + loss,
            td_estimate = np.mean(reward_est_tot),
        ) 


    def train_AEnc(self):

        if not len(self.future_AEnc_batches):
            return None
        
        x:Tensor = self.future_AEnc_batches.pop()
        x = x.float()

        _pixel_weights = []

        with torch.no_grad():
            for i in range(0, 12, 3):
                r = 6

                pixel_weights =(x[:,i:i+3]*256).long().permute(0,2,3,1)

                s = pixel_weights.shape
                _, pixel_weights = torch.unique(pixel_weights.reshape((np.prod(s[:3]), s[3])), dim=0, return_inverse=True)
                pixel_weights = F.one_hot(pixel_weights.reshape(s[:3])).float()

                pixel_weights = pixel_weights * np.prod(pixel_weights.shape[:3]) / (pixel_weights.size(3) + pixel_weights.sum(0, keepdim=True).sum(1, keepdim=True).sum(2, keepdim=True))
                pixel_weights = pixel_weights.sum(3).unsqueeze(1)

                h, w = pixel_weights.shape[2:4]
                for ox in range(-r, r+1):
                    for oy in range(-r, r+1):
                        if ox==0 and oy==0:
                            continue
                        torch.max(pixel_weights[:,:,r:-r,r:-r], pixel_weights[:,:,r+oy:h-r+oy,r+ox:w-r+ox])
                pixel_weights = pixel_weights / pixel_weights.sum(2, keepdim=True).sum(3, keepdim=True) * np.prod(x.shape[2:4]) / 4

                _ = pixel_weights.mean()
                beta = 2**-3
                pixel_weights = pixel_weights * beta + (1-beta)
                pixel_weights = pixel_weights.repeat((1,3,1,1))
                _pixel_weights.append(pixel_weights)
        pixel_weights = torch.cat(_pixel_weights, dim=1)
        # pixel_weights = 1

        self.AEnc_train_step +=  1

        outer_batch_len = 4
        enc_train_frames = [0,3]
        if self.AEnc_train_step % outer_batch_len not in enc_train_frames:
            for p in self.net.models["auto_encoder"].encoder.parameters():
                p.requires_grad = False

        # for _ in range(5):    
        #     _x = x
        #     y, latent, encoder_residuals, decoder_residuals = self.net.models["auto_encoder"](_x, -1)

        #     loss = self.loss_fn_AEnc(_x, y)

        #     loss 

        #     self.optimizer_AEnc.zero_grad()
        #     loss.backward()
        #     torch.nn.utils.clip_grad_norm_(self.net.models["auto_encoder"].parameters(), self.max_norm)
        #     self.optimizer_AEnc.step()


        base_weights = copy.deepcopy(self.net.models['auto_encoder'].state_dict())
        img_idx = None

        # i = random.randint(2,4)
        # for stop_at in [0,1,2,3,4,5]:
        for stop_at in [5]:
            
            _x = x
            
            # latent, mu, logvar = self.net.models["auto_encoder"].encoder._forward(_x, stop_at)
            # # latent = self.net.models["auto_encoder"].encoder._forward(_x)

            # # latent:Tensor = latent - (latent - latent.half().float()).detach()

            y, latent, encoder_residuals, decoder_residuals = self.net.models["auto_encoder"](_x, stop_at)

            # KLD = - 0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
            # KLD = torch.mean(-0.5 * torch.sum(1 + logvar - mu ** 2 - logvar.exp(), dim = 1))

            # print(torch.max(y), torch.min(y), torch.max(x), torch.min(x))

            # _y = torch.concat([y[0,0:3], x[0,0:3], y[0,3:6], x[0,3:6]], dim=-1)
            if img_idx is None:
                img_idx = random.choice(range(len(y)))
            _y = torch.concat([x[img_idx,0:3], y[img_idx,0:3]], dim=-1)

            try:
                while self.logger.plt_lock == True:
                    sleep(0.01)
                self.logger.plt_lock = True

                plt.imshow(_y.transpose(1,-1).transpose(0,-1).detach().cpu())
                plt.savefig('_AEnc_step.png')
                plt.figure().clear()
                plt.close()
                plt.cla()
                plt.clf()

                self.logger.plt_lock = False
            except:
                self.logger.plt_lock = False   

            # y = torch.multiply(y, mask)
            # x = torch.multiply(x, mask) 
            
            beta = 2**-8
            loss1 = (F.mse_loss(_x, y, reduction='none') * pixel_weights).mean()
            loss2 = 0
            # loss1 = self.loss_fn_AEnc(_x, y)
            # if stop_at == 5:
            #     loss2 = sum([F.mse_loss(e,d) for e,d in zip(encoder_residuals, decoder_residuals)]) / len(encoder_residuals) * beta
            # else:
            #     loss2 = 0
            #     loss1 = loss1 * beta
            # loss2 = KLD

            loss = loss1 + loss2

            self.optimizer_AEnc.zero_grad()
            loss.backward()
            p = {name:({"mean":param.grad.mean(), "std":param.grad.std(), "min":param.grad.min(), "max":param.grad.max()} if param.grad is not None else None) for name, param in self.net.models["auto_encoder"].named_parameters()}
            torch.nn.utils.clip_grad_norm_(self.net.models["auto_encoder"].parameters(), self.max_norm)
            self.optimizer_AEnc.step()
            self.optimizer_AEnc.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()

            self.AEnc_dec_partial_weights = add_weights(self.net.models['auto_encoder'], self.AEnc_dec_partial_weights)
            self.AEnc_dec_num_weights += 1

            if self.AEnc_train_step % outer_batch_len in enc_train_frames:
                self.AEnc_enc_partial_weights = add_weights(self.net.models['auto_encoder'].encoder, self.AEnc_enc_partial_weights)
                self.AEnc_enc_num_weights += 1

            load_weights(self.net.models['auto_encoder'], base_weights)
        
        if self.AEnc_train_step % outer_batch_len == 0:
            new_weights = norm_weights(self.AEnc_dec_partial_weights, self.AEnc_dec_num_weights)
            state_to(new_weights, "cuda:0" if self.cuda else "cpu")
            load_weights(self.net.models['auto_encoder'], new_weights)

            new_weights = norm_weights(self.AEnc_enc_partial_weights, self.AEnc_enc_num_weights)
            state_to(new_weights, "cuda:0" if self.cuda else "cpu")
            load_weights(self.net.models['auto_encoder'].encoder, new_weights)

            self.AEnc_enc_partial_weights = None
            self.AEnc_dec_partial_weights = None
            self.AEnc_dec_num_weights = 0
            self.AEnc_enc_num_weights = 0

        for p in self.net.models["auto_encoder"].encoder.parameters():
            p.requires_grad = True

        return loss.item()


    def learn(self):

        self.sync_overseer.sync_train()
        self.begin_cycle = True

        mem = mem_state(q=None, loss=None, AEnc_loss=None)

        episode = self.episode_no - self.AEnc_first_sync

        if self.next_report <= self.logger.frame:
            self.report()

        while self.archive_lock:
            sleep(0.01)

        self.archive_lock = "learn"
        self.cur_archive_size = sum([len(self.episodes[k]) for k in self.episodes])#+len(self.archive)
        self.archive_lock = False

        if not self.AEnc_burnin:

            if episode >= self.first_reburn and self.last_reburn != self.episode_no and (episode - self.first_reburn) % self.reburn_every == 0:
                self.last_reburn = self.episode_no
                self.sync_overseer.learning_burnin = max(self.learning_reburn, self.sync_overseer.learning_burnin)

            elif self.last_sync - self.curr_step > 0:
                self.last_sync = self.curr_step

        if self.AEnc_burnin and self.episode_no >= self.AEnc_first_sync and self.AEnc_last_sync != self.episode_no:
            self.AEnc_burnin = False
            self.AEnc_last_sync = self.episode_no

            self.begin_save("encoder_backup")
            self.reset_archive()
            
            print('\tEncoder Synced!!!')

            self.sync_overseer.learning_burnin = max(self.initial_burnin, self.sync_overseer.learning_burnin)

        while self.train_lock == True:
            sleep(0.01)
        self.train_lock = True

        if self.AEnc_burnin:
        # if True:
            for _ in range(4):
                # Sample from memory
                self.cycle_AEnc()
                if len(self.future_AEnc_batches)!=0:
                    mem.AEnc_loss = self.train_AEnc()
                    torch.cuda.empty_cache()

                    self.last_save = self.cur_save_step
        else:
            self.AEnc_cache = []
            self.AEnc_transfer_queue = []

        # print(len(self.memory), self.min_train_samples)
        if self.cur_archive_size + len(self.transfer_queue) > self.min_train_samples and not self.AEnc_burnin:

            if self.is_burnin:
                # self.sync_target(beta=1.0)
                # print("\tFull Sync!!!")
                sleep(1)
                while self.archive_lock:
                    sleep(0.01)
                self.begin_save("training_start")
                self.is_burnin = False

            self.sync_overseer.training = True
            self.rebuild_archive = False

            self.learningrate_modifier = (math.cos(2*math.pi*int(self.sync_overseer.train_cycle_steps/self.outer_batches)/self.learningrate_cycle)/2+0.5)*(self.learningrate_modifier_range[1]-self.learningrate_modifier_range[0])+self.learningrate_modifier_range[0]
            for g in self.optimizer.param_groups:
                g['lr'] = 10**(self.learningrate + self.learningrate_modifier)

            # Sample from memory
            while len(self.future_batches)==0:
                self.sync_overseer.time_waiting["train-batch"] += 1
                sleep(0.01)
                # print('\twait1')
            # print("train")
            mem = self.future_batches.pop(0).merge(loss=0, AEnc_loss=mem.AEnc_loss)

            mem = self.update_learning(mem)

            del mem.batches
            torch.cuda.empty_cache()

            mem.q = mem.td_estimate.mean().item()

            self.loss_hist.append(mem.loss)
            self.sync_overseer.mean_loss = np.mean(self.loss_hist)
            self.sync_overseer.learning_burnin -= 1

            if self.do_outer_batch_update:
                self.do_outer_batch_update = False
                self.recall_trained_frames = set()
                self.sync_target()

                if self.save_model and self.episode_no >= self.last_save + 1:
                    print("\tBegin Save")
                    self.begin_save()
                
        else:
            self.sync_overseer.training = False
            self.is_burnin = True

        self.train_lock = False

        return mem



    


### ==================================================== CACHE/RECAL ==================================================== ###

    def cache(self, **args):
        """
        Store the experience to self.memory (replay buffer)

        Inputs:
        TODO: update
        """

        if args["step"] <= 2:
            return

        mem = mem_state(
            state        = args["state"].unsqueeze(0).cpu(),
            next_state   = args["next_state"].unsqueeze(0).cpu(),

            action       = torch.tensor([args["action"]], dtype=torch.long),

            next_reward  = torch.as_tensor(args["next_reward"], dtype=torch.float32).unsqueeze(0),
            reward_cumulative = torch.as_tensor(args["next_reward_cumulative"], dtype=torch.float32).unsqueeze(0),

            info         = torch.as_tensor(args["info"], dtype=torch.float32).unsqueeze(0),
            next_info    = torch.as_tensor(args["next_info"], dtype=torch.float32).unsqueeze(0),

            done         = torch.as_tensor(args["done"], dtype=torch.bool).unsqueeze(0),
            step         = torch.as_tensor(args["step"], dtype=torch.long).unsqueeze(0),
            train_step   = torch.as_tensor(args["train_step"], dtype=torch.long).unsqueeze(0),

            reward_vals  = args["reward_vals"].clone().cpu(),
            gamma_vals   = args["gamma_vals"].clone().cpu(),
            tau_vals     = args["tau_vals"].clone().cpu(),
            
            episode_id   = torch.as_tensor(args["episode_id"], dtype=torch.long).unsqueeze(0),
            level        = torch.as_tensor(args["level"], dtype=torch.long).unsqueeze(0),

            loss         = torch.ones((1,), dtype=torch.float32),
            self_rank    = torch.zeros((1,), dtype=torch.float32),
        )


        k = int(mem.episode_id)

        # if mem.done == True:
        #     a=1

        # if k not in self.in_progress_episodes:
        #     b=1

        # self.in_progress_episodes.add(k)

        if not self.AEnc_burnin:
            # self.inactive_episodes.add(k)
            self.transfer_queue.append((k, mem))
            # print("self.transfer_queue.append((k, mem))", len(self.transfer_queue))
            self.level_counts[args["level"]] += 1


    def cycle_AEnc(self):

        # if len(self.future_AEnc_batches)>1:
        #     return
        
        if not self.AEnc_burnin:
            self.future_AEnc_batches = []
            return

        self.AEnc_transfer_queue, transfer = [], self.AEnc_transfer_queue
        
        for state in transfer:
            # if random.random() < 0.2:
            self.AEnc_cache.append(state.cpu())
            # print("self.AEnc_cache.append(state.cpu())", len(self.AEnc_cache))

        if len(self.AEnc_cache) < self.AEnc_batch_size:
            return

        idx = list(range(len(self.AEnc_cache)))
        random.shuffle(idx)
        idx = idx[:min(len(self.AEnc_cache), self.AEnc_batch_size)]

        y = np.zeros(len(self.AEnc_cache))
        y[idx] = 1
        batch = torch.stack([x for i,x in enumerate(self.AEnc_cache) if y[i]==1], 0)
        batch = torch.squeeze(batch)
        self.future_AEnc_batches.append(self._to_cuda(batch))

        
    def cache_state(self, state):
        # self.timekeeper.update("a")
        state = torch.FloatTensor(state)
        state = state[:,0:12,:,:]

        # self.timekeeper.update("b")
        if self.AEnc_burnin and (random.random() < 0.01 or len(self.AEnc_cache) < self.AEnc_batch_size and random.random() < 0.2):
            self.AEnc_transfer_queue.append(state.cpu())

        # self.timekeeper.update("c")
        while len(self.AEnc_transfer_queue) > 100:
            self.AEnc_transfer_queue.pop(random.randint(0,99))

        state = self._to_cuda(state.float())

        # plt.imshow(_state[0].transpose(1, -1).transpose(0, -1))
        # plt.savefig('asdf.png')

        # self.timekeeper.update("e")
        x = self.net([state, -1], model='encoder').detach().requires_grad_(False).reshape(1,-1)

        x = x.half()

        self.AEnc_frame += 1

        torch.cuda.empty_cache()

        return x


    def recall(self):
        """
        Retrieve a batch of experiences from memory 
        """

        if self.is_burnin and self.cur_archive_size + len(self.transfer_queue) < self.min_train_samples:
            sleep(1)
            return

        while self.archive_lock:
            sleep(0.01)

        self.archive_lock = "recall"

        # reward_eval_vals = self.reward_eval_vals[0].cpu()

        transfer, self.transfer_queue = self.transfer_queue, []

        batch_size = self.batch_size
        batch_ratio = (self.mini_batch_size / self.batch_size)

        # --- ingest new frames into episodes_queue, finalize finished episodes ---
        for k, mem in transfer:

            if k in self.episodes_queue:
                mem.step = mem.step * 0 + max(self.episodes_queue[k]) + 1
                self.episodes_queue[k][int(mem.step)] = mem
            else:
                mem.step = mem.step * 0
                self.episodes_queue[k] = {int(mem.step): mem}

            if mem.done == True:
                # self.in_progress_episodes.remove(k)

                for i in range(max(self.temporal_window,
                                self.batch_temporal_size - len(self.episodes_queue[k]))):
                    first_frame = self.episodes_queue[k][min(self.episodes_queue[k])]
                    c = copy.deepcopy(first_frame)
                    c.step = first_frame.step - 1
                    c.action = first_frame.action.clone()
                    c.state = c.state.clone()
                    c.next_state = c.state
                    c.next_reward = torch.zeros_like(c.next_reward)
                    self.episodes_queue[k][int(c.step)] = c

                assert len(self.episodes_queue[k]) >= self.batch_temporal_size

                self.episodes[k] = {}
                for i in range(min(self.episodes_queue[k]), max(self.episodes_queue[k]) + 1):
                    self.episodes[k][i] = self.episodes_queue[k][i]
                    self.episodes[k][i].priors = torch.ones((1, self.action_dim, len(self.env.mcts_rewards)), dtype=torch.float32) * 1/self.action_dim
                del self.episodes_queue[k]

                self.logger.log_step(
                    reward_total=float(torch.sum(
                        self.episodes[k][max(self.episodes[k])].reward_cumulative #* reward_eval_vals
                    ))
                )

                for i in reversed(range(min(self.episodes[k]), max(self.episodes[k]) + 1)):
                    self.episodes[k][i].reward_remainder = self.episodes[k][max(self.episodes[k])].reward_cumulative - self.episodes[k][i].reward_cumulative
                    self.episodes[k][i].reward_total = self.episodes[k][max(self.episodes[k])].reward_cumulative

        if sum(len(self.episodes[k]) for k in self.episodes) < self.min_train_samples:
            self.archive_lock = False
            return

        eps_ids = list(self.episodes.keys())

        if sum(len(self.episodes[k]) for k in eps_ids) < batch_size:
            self.archive_lock = False
            return

        # --- per‑level episode lists and scalar rewards ---

        batches = [[] for _ in range(self.batch_temporal_size)]

        # group episodes by level
        level_episodes = {level: [] for level in self.env.levels}
        for k in eps_ids:
            level = int(self.episodes[k][max(self.episodes[k])].level)
            if level in level_episodes:
                level_episodes[level].append(k)

        # compute a scalar episode reward per level, normalize within level
        level_episode_scores = {level: {} for level in self.env.levels}
        for level in self.env.levels:
            eps_at_level = level_episodes[level]
            if not eps_at_level:
                continue

            scores = []
            for k in eps_at_level:
                final_step = max(self.episodes[k])
                ep = self.episodes[k][final_step]
                score = float((ep.reward_total * ep.reward_vals.abs()).sum()) # score frames based on their effect on the total reward
                scores.append(score)

            scores = torch.tensor(scores, dtype=torch.float32)
            s_min, s_max = scores.min(), scores.max()
            if (s_max - s_min) <= 1e-6:
                norm_scores = torch.ones_like(scores)
            else:
                norm_scores = (scores - s_min) / (s_max - s_min)

            for k, s in zip(eps_at_level, norm_scores):
                level_episode_scores[level][k] = float(s.item())

        # --- build all candidate (episode, start_index) windows with reward weights ---

        windows_per_batch = batch_size // self.batch_temporal_size
        episode_frame_candidates = []  # (start_idx, episode_id, level, weight)

        for k in eps_ids:
            ep = self.episodes[k]
            level = int(ep[max(ep)].level)
            if level not in level_episode_scores or k not in level_episode_scores[level]:
                continue
            ep_weight = level_episode_scores[level][k]

            start_min = min(ep)
            start_max = max(ep) - self.batch_temporal_size + 1
            if start_max < start_min:
                continue

            for j in range(start_min, start_max + 1):
                weight = ep_weight + 1e-6
                episode_frame_candidates.append((j, k, level, weight))

        if len(episode_frame_candidates) < windows_per_batch:
            self.archive_lock = False
            return

        # --- sample windows, roughly balanced across levels, using reward weights,
        #     and block overlapping frames within this outer batch ---

        # group candidates by level
        candidates_by_level = {level: [] for level in self.env.levels}
        for j, k, level, w in episode_frame_candidates:
            if level in candidates_by_level:
                candidates_by_level[level].append((j, k, w))

        # only consider levels that actually have data
        active_levels = [level for level in self.env.levels
                        if len(candidates_by_level[level]) > 0]
        if not active_levels:
            self.archive_lock = False
            return

        # precompute per‑level probability vectors, masking windows whose frames are already used
        probs_by_level = {}
        for level in active_levels:
            cand = candidates_by_level[level]
            ws = []
            for idx, (j, k, w) in enumerate(cand):
                blocked = False
                for t in range(self.batch_temporal_size):
                    step_idx = j + t
                    if (step_idx, k) in self.recall_trained_frames:
                        blocked = True
                        break
                ws.append(0.0 if blocked else float(w))

            ws = np.array(ws, dtype=np.float64)
            if ws.sum() <= 0:
                probs_by_level[level] = None
            else:
                ws = ws / ws.sum()
                probs_by_level[level] = ws

        episode_frame_pairs = []  # (start_idx, episode_id, level)

        li = random.randrange(len(active_levels))
        while len(episode_frame_pairs) < windows_per_batch:
            level = active_levels[li]
            ws = probs_by_level[level]

            if ws is None or ws.sum() <= 0:
                li = (li + 1) % len(active_levels)
                if li == 0 and len(episode_frame_pairs) == 0:
                    self.archive_lock = False
                    return
                if li == 0:
                    break
                continue

            cand = candidates_by_level[level]
            idx = np.random.choice(len(cand), p=ws)
            j, k, w = cand[idx]

            # defensive overlap check
            blocked = False
            for t in range(self.batch_temporal_size):
                step_idx = j + t
                if (step_idx, k) in self.recall_trained_frames:
                    blocked = True
                    break
            if blocked:
                ws[idx] = 0.0
                s = ws.sum()
                if s > 0:
                    ws /= s
                    probs_by_level[level] = ws
                else:
                    probs_by_level[level] = None
                continue

            # accept this window
            episode_frame_pairs.append((j, k, level))

            # mark all frames in this window as used for this outer batch
            for t in range(self.batch_temporal_size):
                step_idx = j + t
                self.recall_trained_frames.add((step_idx, k))

            # zero this window and renormalize
            ws[idx] = 0.0
            s = ws.sum()
            if s > 0:
                ws /= s
                probs_by_level[level] = ws
            else:
                probs_by_level[level] = None

            li = (li + 1) % len(active_levels)

        # --- materialize batches from chosen windows ---

        for j, k, _level in episode_frame_pairs:
            for t, batch in enumerate(batches):
                step_idx = j + t
                batch.append(self.episodes[k][step_idx])

        # --- archive trimming by level ---

        episodes_by_level = {level: [] for level in self.env.levels}
        for level in self.env.levels:
            episodes_by_level[level] = [
                k for k in self.episodes
                if self.episodes[k][min(self.episodes[k])].level == level
            ]

        while sum(len(self.episodes[k]) for k in self.episodes) > self.archive_size:
            max_level = self.env.levels[0]
            max_count = sum(len(self.episodes[k]) if k in self.episodes else 0
                            for k in episodes_by_level[max_level])

            for level in self.env.levels[1:]:
                new_count = sum(len(self.episodes[k]) if k in self.episodes else 0
                                for k in episodes_by_level[level])
                if new_count > max_count:
                    max_count = new_count
                    max_level = level

            k = episodes_by_level[max_level].pop(0)
            if k not in self.expert_episodes:
                del self.episodes[k]

        self.cur_archive_size = sum(len(self.episodes[k]) for k in self.episodes)

        self.archive_lock = False

        mem_batches = []
        for batch in batches:
            mem = mem_stack(batch)
            vars = mem.vars()
            for k in vars:
                vars[k] = self._to_cuda(torch.stack(vars[k]).squeeze()).contiguous()
                if "state" in k:
                    vars[k] = vars[k].float()
            mem_batches.append(mem)

        self.future_batches.append(mem_state(batches=mem_batches, batch_ratio=batch_ratio))
        # self.archive_lock = False


### ==================================================== SAVE/LOAD ==================================================== ###

    def begin_save(self, save_path=None):
        self.save_dict = dict(
                model=self.net.state_dict(),
                running_weights_dict=copy.deepcopy(self.net.running_weights_dict),
                exploration_rate=self.epsilon,
                target_epsilon=self.target_epsilon,
                curr_step=self.curr_step,
                last_sync=self.last_sync,
                episode=self.episode_no,
                episodes=self.episodes,
                inactive_episodes=self.inactive_episodes,
                current_level=self.current_level,
                logger=copy.deepcopy(self.logger),
                model_histories=(self.net.best_historic, self.net.historic_performance, self.net.learning_performance),
                running_loss_weights=self.running_std,
                times_synced = self.net.times_synced,
                AEnc_cache = list(self.AEnc_cache),
                encoder=self.net.models["auto_encoder"].state_dict(),
                optimizer_state = self.optimizer.state_dict(),
                optimizer_AEnc_state = self.optimizer_AEnc.state_dict(),
                save_path=save_path
            )
        
        self.save()
        self.last_save = self.episode_no


    def save(self):
        i=int(self.save_dict['episode'] - self.AEnc_first_sync)

        save_path = self.save_dict["save_path"]

        del_save_path = False
        if save_path is None:
            save_path = self.save_dir / f"_mario_net_{i}.chkpt"
            del_save_path = True
        else:
            save_path = self.save_dir / f"_mario_net_{save_path}.chkpt"
        
        _save_dict, self.save_dict = self.save_dict, None

        overwrite = False
        original_save_path = save_path
        while os.path.isfile(save_path):
            save_path = list(str(save_path).split('.'))
            save_path[-2] = save_path[-2] + "(1)"
            save_path = ".".join(save_path)
            overwrite = True

        torch.save(
            _save_dict,
            save_path
        )

        if del_save_path:
            try:
                if i>1 and self.last_save_path and os.path.isfile(self.last_save_path):
                    os.remove(self.last_save_path)
            except:
                pass
            try:
                if i>1 and self.last_save_path and os.path.isfile(self.last_save_path):
                    os.remove(str(self.last_save_path)+".wts")
            except:
                pass

            self.last_save_path = original_save_path

        if overwrite:
            try:
                os.remove(original_save_path)
            except:
                pass
            os.rename(save_path, original_save_path)
            save_path = original_save_path

        torch.save(
            {k:_save_dict[k] for k in  ['optimizer_AEnc_state', 'optimizer_state', 'model', 'encoder', 'exploration_rate', 'running_weights_dict']},
            str(save_path)+".wts"
        )

        print(f"\tAgentNet saved to {save_path} at step {self.curr_step}")

        del _save_dict


    def load(self, load_path, load_archive = True):
        if not load_path.exists():
            raise ValueError(f"{load_path} does not exist")

        if load_archive:
            ckp = torch.load(load_path, map_location=("cpu"))

            self.epsilon = ckp.get('exploration_rate')
            self.target_epsilon = ckp.get('target_epsilon') if 'target_epsilon' in ckp else 1.0
            self.curr_step = ckp.get('curr_step')
            self.last_sync = ckp.get('last_sync')
            self.episode_no = ckp.get('episode')
            self.net.models["target"].train_step = self.net.models["learning"].train_step = self.net.times_synced = ckp.get('times_synced')
            self.current_level = ckp.get('current_level')

            self.AEnc_cache = deque(ckp.get('AEnc_cache'), maxlen=self.AEnc_cache_size)
            self.inactive_episodes = ckp.get('inactive_episodes')

            if ckp.get('running_loss_weights') is not None:
                self.running_std = [self._to_cuda(w) for w in ckp.get('running_loss_weights')]
 
            self.net.best_historic, self.net.historic_performance, self.net.learning_performance = ckp.get('model_histories')

            self.logger = ckp.get('logger')

            print(f"Loading model at {load_path} with exploration rate {self.epsilon} at {self.curr_step}")

            self.episodes = ckp.get('episodes')

            self.cur_archive_size = sum([len(self.episodes[k]) for k in self.episodes])#+len(self.archive)

            print("len(self.episodes):", len(self.episodes))
            print("sum(len(self.self.episodes)):", self.cur_archive_size)

            wts = ckp

        # wts = torch.load(str(load_path), map_location=("cpu"))
        wts = torch.load(str(load_path)+".wts", map_location=("cpu"))

        try:
            # raise
            self.optimizer_AEnc.load_state_dict(wts.get('optimizer_AEnc_state'))
            self.optimizer.load_state_dict(wts.get('optimizer_state'))

            self.net.load_state_dict(wts.get('model'), strict=True)
            # self.net.initialize_model(, strict=False) #Load Weights

            sdT = self.net.models["target"].state_dict()
            device = self.net.target_device

            # running_weights_dict = ckp.get('running_weights_dict')
            running_weights_dict = wts.get('running_weights_dict')

            for key in running_weights_dict:
                self.net.running_weights_dict[key] = running_weights_dict[key]
                if key in sdT:
                    sdT[key] = self.net.running_weights_dict[key].to(device).float()

            # Recreate model and load averaged state_dict (or use modelA/B)
            self.net.models["target"].load_state_dict(sdT)

            pass
        except:
            print("!!! Unable to load net weights !!!")

        try:
            self.net.models["auto_encoder"].load_state_dict(wts.get('encoder'))
            # self.net.models["auto_encoder"] = self.net.models["auto_encoder"]#.half()
        except:
            print("!!! Unable to load AEnc weights !!!")
            raise

        # for n,p in self.net.named_parameters():
        #     if 'gate_proj_scale' in n:
        #         p.data *= 0
        #         p.data += 0.02

        self.epsilon = wts.get('exploration_rate')

        for p in self.net.models["target"].parameters():
            p.requires_grad = False

        if self.episode_no >= self.AEnc_first_sync-1:
            self.AEnc_burnin = False
            self.net.encoder_synced = True
        else:
            self.AEnc_burnin = True
            self.net.encoder_synced = False
        
        for k in self.episodes:
            for j in self.episodes[k]:
                for h in self.episodes[k][j]:
                    if 'state' in h:
                        self.episodes[k][j][h] = self.episodes[k][j][h].half()

        






def append_weights(model, weights_list):
    new_weights = model.state_dict()
    state_to(new_weights, "cpu")
    weights_list.append(new_weights)
    # print("weights_list.append(new_weights)", len(weights_list))

def add_weights(model, weights=None):
    new_weights = copy.deepcopy(model.state_dict())
    state_to(new_weights, "cpu")
    weights_as(new_weights, torch.float64)
    if weights is None:
        weights = new_weights
    else:
        for k in new_weights:
            weights[k] += new_weights[k]
    return weights

def norm_weights(weights, n):
    w = copy.deepcopy(weights)
    n = torch.tensor(n, dtype=torch.float64)
    assert n != 0
    for k in w:
        w[k] = (w[k] / n).to(w[k].dtype)
    return weights_as(w, torch.float32)

def zero_weights(weights):
    for k in weights:
        weights[k] *= 0

def sum_and_norm_weights(weights_list):
    for i in range(0,len(weights_list)):
        weights_list[i] = weights_as(weights_list[i], torch.float64)
    w = sum_weights(weights_list)
    w = norm_weights(w, len(weights_list))
    return w

def sum_weights(weights_list):
    w = copy.deepcopy(weights_list[0])
    for i in range(1,len(weights_list)):
        for k in w:
            w[k] += weights_list[i][k]
    return w

def weights_as(weights, dtype):
    w = copy.deepcopy(weights)
    for k in w:
        if torch.is_floating_point(w[k]):
            w[k] = weights[k].type(dtype)
    return w

def load_weights(model, weights, strict=True):
    model.load_state_dict(weights, strict=strict)

def state_to(state, device, k=None):
    _state = state
    if k is not None:
        _state = state[k]

    if isinstance(_state, dict):
        for k in _state:
            state_to(_state, device, k)
    elif type(_state) in (list, tuple):
        for i in range(len(_state)):
            state_to(_state, device, i)
    else:
        try:
            if k is not None:
                state[k] = state[k].to(device)
            else:
                state = state.to(device)
        except:
            pass