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

from time import sleep

from tools import mem_state, mem_stack, timekeeper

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


### ==================================================== INIT ==================================================== ###

class Agent:
    def __init__(self, state_dim, action_dim, info_dim, latent_dim, save_dir, env:MarioEnv, checkpoint=None, cuda=False, save=True, testing=False, starting_level = 0, num_historic_models=1, model_history_len=10, load_archive=True, expert_episodes=[]):
        
        # self.timekeeper = timekeeper(save_path="agent", transpose=True, locked=True)

        # torch.set_flush_denormal(True)

        ### --------- Hyper Parameters --------- ###

        # self.zero_actions = [0,1,2,3,4,5,6,7,8,9,10,11,12,14,16,17,18,19]
        self.zero_actions = [] #4,5,6,7,16,17,18,19]
        self.biased_actions = [2,3,12,13,14,15]
        self.biased_action_weight = 1.25

        
        self.archive_size = 1000000
        self.temporal_window = 15
        self.long_temporal_window = 60
        self.batch_temporal_size = 120
        self.batch_temporal_stride = 2
        self.mini_batch_size = 14 * self.batch_temporal_size
        self.batch_size = self.mini_batch_size * 14
        self.outer_batches = 30
        print("self.mini_batch_size", self.mini_batch_size)
        self.min_train_samples = self.batch_size*2+1 # Minimum frames in archive before training starts
        assert self.min_train_samples < self.archive_size and self.min_train_samples > self.batch_size

        self.AEnc_frame = 0

        # self.end_sample_rate = 0.0
        # self.high_reward_sample_rate = 0.0
        
        assert self.batch_temporal_size >= self.temporal_window
        
        self.AEnc_batch_size = 110
        self.AEnc_cache_size = 5000
        # self.AEnc_train_every = 6
        self.target_batch_size = self.batch_size

        self.epsilon_modifier_cycle = 8 # episodes
        self.epsilon_modifier = 1
        self.epsilon_modifier_range = [1.0, 1.0] # multiplier [low, high]
        self.epsilon_max = 2.0
        self.exploration_ratio = 0.5
        self.epsilon = self.epsilon_max
        self.epsilon_decay = math.log(2) / 16000 #halflife
        self.epsilon_min = 0.0

        self.variance_weight = 0.5

        self.learn_range_episodes = 100

        # self.sync_every = self.outer_batches          # no. of Frames between Q_target & Q_learning sync

        # # self.gamma = 1 - math.log(2) / 64 #halflife
        # self.gamma = torch.tensor([[1-math.log(2)/env.gammas_halflife[k] for k in env.mcts_rewards]], dtype=torch.float32, requires_grad=False)
        self.sync_beta = math.log(2) / 30
        self.KD_loss_weight = 2**8
        self.target_tau = 0.85
        # self.loss_weight = np.array([1,1,1,1,1])
        # self.loss_weight = self.loss_weight / self.loss_weight.sum() * len(self.loss_weight)
        
        self.sample_balancing = 0.8
        self.new_sample_bias = 10

        
        # epochs_per_sync = 1
        frames_per_actor = 15
        # num_levels = 28
        num_agents = 4

        frames_per_sync = frames_per_actor
        # temporal_ratio = (self.batch_temporal_size - self.temporal_window + 1) / self.batch_temporal_size
        self.train_steps_per_frame = 1 / frames_per_sync * num_agents

        self.report_every = 310 * num_agents
        self.AEnc_burnin_report_every = 1000 * num_agents

        self.first_sync = 1           # Episode of first Q_target & Q_learning sync
        # self.target_eps = 1
        # self.target_beta = 1.0
        self.AEnc_first_sync = 400       # Episode of first AEnc_sync sync
        # self.AEnc_sync_every = np.inf      # no. of Episodes between AEnc_sync (Not used)

        self.initial_burnin = 0       # Ocures on episode 0
        self.learning_burnin = 0      # Ocures after sync_target

        self.first_reburn = 1         # Starts on this episode
        self.reburn_every = 1         # Ocures every x episodes
        self.learning_reburn = 0

        self.save_every = 1#frames_per_actor * 20 - 5     # no. of frames between saving Agent Net
        
        # self.search_steps = 5

        self.max_norm = 0.001
        self.learningrate = -5.3
        self.AEnc_learningrate = -4.8
        self.learningrate_cycle = 8 # train_cycle_steps
        self.learningrate_modifier_range = [0.0, 0.0] # added [low, high]

        self.running_loss_gamma = 1 - math.log(2) / (self.outer_batches * (self.batch_temporal_size - self.temporal_window + 1) / self.batch_temporal_stride * 0.1)

        self.samples_to_cycle = 1
        self.num_historic_models, self.model_history_len = num_historic_models, model_history_len

        ### --------- Initialization --------- ###

        # env.base_delay = self.temporal_window
        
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

        self.running_std = [torch.tensor(1, dtype=torch.float32) for _ in range(3)]
        self.running_std_min = 0.01

        # self.gamma = self._to_cuda(self.gamma)

        self.loss_hist = deque([], 10)
        self.AEnc_loss_hist = deque([0], 10)

        # self.reward_vals = self._to_cuda(torch.tensor([[[env.mcts_rewards[k] for k in env.mcts_rewards]]], dtype=torch.float32))
        self.reward_eval_vals = self._to_cuda(torch.tensor([[[env.eval_rewards[k] for k in env.eval_rewards]]], dtype=torch.float32))
        # self.reward_mcts_vals = self._to_cuda(torch.tensor([[[env.mcts_rewards[k] for k in env.eval_rewards]]], dtype=torch.float32))
        # self.max_reward = self._to_cuda(torch.tensor(40, dtype=torch.float32))
        # self.min_reward = self._to_cuda(torch.tensor(-1, dtype=torch.float32))
        # self.reward_range = self.max_reward - self.min_reward

        # self.max_total = self._to_cuda(torch.tensor(500, dtype=torch.float32))
        # self.min_total = self._to_cuda(torch.tensor(-10, dtype=torch.float32))
        # self.total_range = self.max_total - self.min_total

        self.level_counts = {i:0 for i in env.levels}

        self.logger  = MetricLogger(save_dir)

        self.state_dim = state_dim
        self.action_dim = action_dim
        print("action_dim", action_dim)
        self.actions = self._to_cuda(torch.tensor([[1.0 if x==y else 0.0 for x in range(action_dim)] for y in range(action_dim)]))

        # self.memory = []
        # self.archive = deque([], maxlen=self.archive_size)
        self.episodes = OrderedDict()
        self.episodes_queue = OrderedDict()
        self.expert_episodes = {}
        self.inactive_episodes = set()
        self.trained_episodes = set()
        self.trained_frames = {}
        self.episode_frame_pairs = []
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
        
        self.sync_overseer = sync_overseer(self.train_steps_per_frame, 1*self.train_steps_per_frame, not testing)

        self.save_dir = save_dir
        self.save_dict = None
        self.testing = testing

        self.begin_cycle = False

        self.future_batches = []
        self.future_AEnc_batches = []

        self.last_loss, self.last_AEnc_loss, self.last_q = None, None, None

        # Agent's DNN to predict the most optimal action - we implement this in the Learn section

        self.net_args = (state_dim, action_dim, info_dim, len(env.mcts_rewards), latent_dim, self.env.history_dim, self.num_historic_models, self.model_history_len, (self.temporal_window, self.long_temporal_window), self.env.levels)
        self.net = DeepQLearner(*self.net_args, training=not testing)

        self.net = self._to_cuda(self.net)
        # self.net.models["learning"] = self._to_cuda(self.net.models["learning"])
        # self.net.models["target"] = self._to_cuda(self.net.models["target"])
        # self.net.models["auto_encoder"] = self._to_cuda(self.net.models["auto_encoder"])
        # self.optimizer_to_cuda(self.optimizer)
        # self.optimizer_to_cuda(self.optimizer_AEnc)

        self.optimizer = torch.optim.Adam(self.net.models['learning'].parameters(), lr=10**self.learningrate, amsgrad=False)
        self.optimizer_AEnc = torch.optim.Adam(self.net.models['auto_encoder'].parameters(), lr=10**self.AEnc_learningrate, amsgrad=False)

        ### --------- Load Checkpoint --------- ###

        if checkpoint:
            print("begin load")
            self.load(checkpoint, load_archive=load_archive)
            print("end load")

            # if "_0." in str(checkpoint):
            #     self.reset_archive()
            #     self.net.sync_encoder(beta=1.0)
            #     print('\tEncoder Synced!!!')

            #     self.sync_target(beta=1.0)
            #     self.sync_overseer.learning_burnin = max(self.initial_burnin, self.sync_overseer.learning_burnin)
        if self.episode_no <= self.AEnc_first_sync:
            self.sync_overseer.learning_burnin = self.initial_burnin

        for eps in expert_episodes:
            episodes = torch.load(eps, "cpu")
            self.expert_episodes.update(episodes)
        for k in self.expert_episodes:
            self.episodes[k] = self.expert_episodes[k]
        print(f"{len(self.expert_episodes)} expert episodes loaded")

        for k in self.episodes:
            for j in self.episodes[k]:
                self.episodes[k][j].next_reward[self.episodes[k][j].next_reward != 0.] = 1.

        # self.logger.agent = self

        self.net = self._to_cuda(self.net)
        # self.net.models["learning"] = self._to_cuda(self.net.models["learning"])
        # self.net.models["target"] = self._to_cuda(self.net.models["target"])
        # self.net.models["auto_encoder"] = self._to_cuda(self.net.models["auto_encoder"])
        # self.net.models["cpu_target"] = copy.deepcopy(self.net.models["target"]).cpu()
        # self.optimizer_to_cuda(self.optimizer)
        # self.optimizer_to_cuda(self.optimizer_AEnc)

        # self.optimizer = torch.optim.Adam(self.net.models['learning'].parameters(), lr=10**self.learningrate, amsgrad=False)
        # self.optimizer_AEnc = torch.optim.Adam(self.net.models['auto_encoder'].parameters(), lr=10**self.AEnc_learningrate, amsgrad=True)
        # self.optimizer = torch.optim.SGD(self.net.models['learning'].parameters(), lr=10**self.learningrate)
        # self.optimizer_AEnc = torch.optim.SGD(self.net.models['auto_encoder'].parameters(), lr=10**self.AEnc_learningrate)
        # self.loss_fn = torch.nn.SmoothL1Loss()
        self.loss_fn_AEnc = torch.nn.MSELoss()

        self.AEnc_last_sync = None
        self.last_reburn = None
        self.last_save = self.episode_no
        self.cur_save_step = self.curr_step
        self.last_save_path = None
        self.last_sync = self.curr_step

        # if self.last_sync is None or self.inactive_episodes is None:
        #     self.last_sync = 0
        #     self.inactive_episodes = set()

        # self.revaluate_targets_means()

        # self.net = self._to_cuda(self.net)

        # self.sync_overseer.learning_burnin = self.learning_burnin

        self.cur_archive_size = sum([len(self.episodes[k]) for k in self.episodes])#+len(self.archive)

        self.first_report = True        
        self.next_report = (self.AEnc_burnin_report_every if self.AEnc_burnin else self.report_every) + self.logger.frame
        # if self.episode_no != 0:
        #     self.report()

        if self.episode_no >= self.AEnc_first_sync or self.testing:
            self.AEnc_burnin = False

        self.is_burnin = False
        if self.cur_archive_size < self.min_train_samples and not self.testing:
            self.is_burnin = True

        # if self.testing:
        #     self.net.eval()

        self.losses = [0 for _ in range(5)]
        self.loss_counts = [0 for _ in range(5)]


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

    
    # def get_episodes(self):

    #     ep_ref = [int(x.episode_id) for x in self.archive]

    #     eps_ids = sorted(list(set(ep_ref)))
    #     episodes = {k:[] for k in eps_ids}

    #     for i,(k, x) in enumerate(zip(ep_ref, self.archive)):
    #         episodes[k].append(x)

    #     self.inactive_episodes = set()

    #     active_episodes = set(episodes.keys()) - self.inactive_episodes
    #     eps_ids = active_episodes
    #     episodes = {k:episodes[k] for k in eps_ids}

    #     # self.archive = deque([], maxlen=self.archive_size)
    #     # self.archive = deque([x for i,x in enumerate(self.archive) if i not in to_del], maxlen=self.archive_size)
    #     # self.archive = deque([x for x in self.archive if int(x.episode_id) in self.inactive_episodes], maxlen=self.archive_size)

    #     for k in episodes:
    #         if k in self.episodes:
    #             self.episodes[k].extend(episodes[k])
    #         else:
    #             self.episodes[k] = episodes[k]

    #     # for k in ep_ref:
    #     #     episodes[k] = list(sorted(episodes[k], key=lambda x:int(x.step)))
    #     self.verify_episodes_seq()

    #     return list(self.episodes.keys()), self.episodes
    
    def get_episode_frame_pairs(self):
        if len(self.episodes) == 0:
            return []
        
        ret_list = [(k,i,self.episodes[k][i].loss) for k in self.episodes for i in [_i for _i in self.episodes[k] if _i-self.batch_temporal_size+1 >= min(self.episodes[k])]]

        losses = torch.stack([l for k,i,l in ret_list]).cpu().numpy()
        self.loss_mean = np.mean(losses)
        self.loss_std = np.std(losses)

        return ret_list
    
    # def verify_archive_seq(self):
    #     # Verify order of archive
    #     last = None
    #     for next in self.archive:
    #         if last is not None:
    #             if not (last.episode_id < int(next.episode_id) or last.step < int(next.step)):
    #                 # print("\tResequencing Archive!!")
                    
    #                 self.archive = list(self.archive)
    #                 self.archive = sorted(self.archive, key=lambda x:(int(x.episode_id), int(x.step)))
    #                 self.archive = deque(self.archive, maxlen=self.archive_size)
    #                 break
    #         last = next


    # def verify_episodes_seq(self):
    #     # Verify order of archive
    #     repaired_k = set()
    #     invalid_k = set()

    #     for k in list(self.episodes.keys()):
    #         last = None
    #         i = min(self.episodes[k])
    #         while i <= max(self.episodes[k]):
    #             next = self.episodes[k][i]
    #             if last is not None:
    #                 if not last.step == int(next.step)-1:
    #                     # print("\tResequencing Archive!!")
    #                     print(f"\tEpisode {k} skips {(int(last.step), int(next.step))} {k in repaired_k}")
    #                     if k not in repaired_k:
    #                         repaired_k.add(k)
    #                         last = None
    #                         i = 0
    #                     else:
    #                         invalid_k.add(k)
    #                         break
    #                     self.episodes[k] = sorted(self.episodes[k], key=lambda x:int(x.step))
    #             last = next
    #             i+=1
        
    #     if invalid_k:
    #         print(f"invalid_k: {invalid_k}")
    #     for k in invalid_k:
    #         del self.episodes[k]


    def sync_target(self):

        while self.eval_lock == True:
            sleep(0.01)
        self.eval_lock = True
        self.net.sync_target(0, beta=self.sync_beta)
        self.eval_lock = False

        # self.inactive_episodes = set()

        while self.archive_lock:
            sleep(0.01)
        self.archive_lock = "target"

        # self.episode_frame_pairs = self.get_episode_frame_pairs()

        self.archive_lock = False

        # self.level_counts = {i:0 for i in self.level_counts}
        # for k in self.episodes:
            
        #     i = int(self.episodes[k][min(self.episodes[k])].level)
        #     if i in self.level_counts:
        #         self.level_counts[i] += len(self.episodes[k]) - self.temporal_window + 1
            
        # print('\tSync Q-Target!!!')#, Replaced:', hi)
        self.last_sync = self.curr_step
        # self.is_burnin = False
        # self.sync_overseer.learning_burnin = max(self.learning_burnin, self.sync_overseer.learning_burnin)
        
        # self.verify_archive_seq()


    def calc_target(self, next_reward:Tensor, remainder:Tensor, gamma_vals, done, target):

        _gamma_vals = 1 - math.log(2) / gamma_vals

        shutter = ((1 - min(1, self.epsilon)) / (1 - self.epsilon_min))

        full_target = torch.log((next_reward + ((1 - done.unsqueeze(1).float()) * _gamma_vals * torch.clip(torch.exp(target) - 1, 0))) + 1)

        fr = torch.clip(torch.exp(target) - 1, 0) * shutter
        q = (next_reward + ((1 - done.unsqueeze(1).float()) * _gamma_vals * fr))
        
        target = torch.log(q + 1)
        reward = next_reward

        full_remainder = torch.log(torch.clip(remainder, 0) + 1)

        remainder = remainder * shutter + next_reward * (1 - shutter)
        remainder = torch.log(torch.clip(remainder, 0) + 1)
        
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

        
    
    def report(self):
        print("\n")

        self.next_report = (self.AEnc_burnin_report_every if self.AEnc_burnin else self.report_every) + self.logger.frame

        if self.sync_overseer.training or self.AEnc_burnin:
            self.episode_no += 1
        self.epsilon_modifier = (math.cos(2*math.pi*self.episode_no/self.epsilon_modifier_cycle)/2+0.5)*(self.epsilon_modifier_range[1]-self.epsilon_modifier_range[0])+self.epsilon_modifier_range[0]

        # self.net.next_episode()

        # print('Sync Q-Target in:', self.sync_every - (self.curr_step - self.last_sync), 'frame(s)')
        print("Losses:", [math.log10((l/c)) for l,c in zip(self.losses, self.loss_counts) if l > 0])
        self.losses = [0 for _ in range(5)]
        self.loss_counts = [0 for _ in range(5)]

        print("Samples in memory:", self.cur_archive_size, len(self.transfer_queue), len(self.AEnc_cache), len(self.AEnc_transfer_queue))
        print('Save in:', self.save_every - (self.episode_no - self.last_save), 'frame(s)')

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
                learningrate=self.learningrate+self.learningrate_modifier,
                memory=(sum([len(self.episodes[k]) for k in self.episodes]) ),
                level=self.env.level,
                cur_level=self.current_level,
                step=self.curr_step,
                save_dir=self.save_dir,
            )
        self.first_report = False
    
    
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

        q, time, reward, q_var, q_var_2, remainder, *_ = self.net([state, reward_vals, gamma_vals, tau_vals, trainstep, time], model=model)

        q_var = torch.clip((torch.exp(q_var) - 1), 0)
        q = torch.clip((torch.exp(q) - 1), 0)
        q_var_2 = torch.clip((torch.exp(q_var_2) - 1), 0)

        time = [t.detach() for t in time]
    
        q_var = q_var_2 * self.variance_weight + q * (1 - self.variance_weight)

        # q_var = q_var_2 = q = reward = torch.rand_like(q)

        q_var:Tensor = q_var.detach()

        if (self.AEnc_burnin and not self.testing) or (explore and np.random.rand() < self.epsilon * self.epsilon_modifier):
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

        q_var = (q_var * reward_vals).cpu()
        remainder = (remainder * reward_vals).cpu()
        full:Tensor = q_var + remainder

        # p_ranks = rank(q_var.abs(), dim=2, reverse=True)

        vals = F.softmax(q_var.abs(), dim=1)
        vals = vals / torch.amax(vals, dim=1, keepdim=True)

        t_vals = rank(full.sum(dim=2, keepdim=True), dim=1, reverse=True)
        t_vals = t_vals / torch.amax(t_vals, dim=1, keepdim=True)

        vals = torch.cat([vals, t_vals], dim=2)
        v_ranks = rank(vals, dim=1, reverse=True)

        probs = F.softmax(remainder.abs(), dim=1)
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
        #     if np.random.rand() < self.epsilon * self.epsilon_modifier:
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
                # self.epsilon = (self.epsilon - self.epsilon_min) * self.epsilon_decay + self.epsilon_min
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
        # AEnc_loss = []
        # print(1)
        q_est = None

        # n_sampled = 0

        base_weights = copy.deepcopy(self.net.models['learning'].state_dict())
        # if self.outer_batch % self.outer_batches == 0:

        r = (self.mini_batch_size / self.batch_size)

        # done = (mem.batches[0].done * 0).bool()
        
        # gamas_low = torch.tensor([self.env.gamma_ranges[k][0] for k in self.env.gamma_ranges], dtype=torch.float32, device=done.device).unsqueeze(0)
        # gamas_high = torch.tensor([self.env.gamma_ranges[k][1] for k in self.env.gamma_ranges], dtype=torch.float32, device=done.device).unsqueeze(0)
        # gamas = math.log(2) / (torch.rand_like(mem.batches[0].reward_next) * (gamas_high - gamas_low) + gamas_low)

        # rewards_low = torch.tensor([self.env.reward_ranges[k][0] for k in self.env.reward_ranges], dtype=torch.float32, device=done.device).unsqueeze(0)
        # rewards_high = torch.tensor([self.env.reward_ranges[k][1] for k in self.env.reward_ranges], dtype=torch.float32, device=done.device).unsqueeze(0)
        # rewards = (torch.rand_like(mem.batches[0].reward_next) * (rewards_high - rewards_low) + rewards_low)

        reward_est_tot = []

        for mb in range(0, math.ceil(1 / r)):

            time = None
            t_time = None

            batch_loss = []
            ref_loss = []

            # torch.autograd.set_detect_anomaly(True)
        
            for step, batch in enumerate(mem.batches):

                idx = np.arange(int(len(batch.state)*mb*r), int(len(batch.state)*(mb + 1)*r))

                q_est, time, reward_est, q_var_est, q_var_est_2, remainder_est, _, mu, logvar, tau = self.net([batch.state[idx], batch.reward_vals[idx], batch.gamma_vals[idx], batch.tau_vals[idx], batch.self_rank[idx], time], model='learning') # Q_learning(s,a)
                # h, c = h[:,-self.batch_temporal_size:], c[:,-self.batch_temporal_size:]

                q_est = q_est[np.arange(0, len(q_est)), batch.action[idx]]
                reward_est = reward_est[np.arange(0, len(reward_est)), batch.action[idx]]
                q_var_est = q_var_est[np.arange(0, len(q_var_est)), batch.action[idx]]
                q_var_est_2 = q_var_est_2[np.arange(0, len(q_var_est)), batch.action[idx]]
                remainder_est = remainder_est[np.arange(0, len(remainder_est)), batch.action[idx]]
                tau:Tensor = tau[np.arange(0, len(remainder_est)), batch.action[idx]]
                # rate_est = rate_est[np.arange(0, len(rate_est)), batch.action[idx]]

                tau = tau.where(batch.reward_vals[idx] >= 0, 1 - tau)

                trainstep = torch.zeros_like(batch.train_step[idx]) + 1 #* (random.random() * 0.1 + 0.9)
                target, t_time, _, target_var = self.net([batch.next_state[idx], batch.reward_vals[idx], batch.gamma_vals[idx], batch.tau_vals[idx], trainstep, t_time], model="target")[:4]

                target:Tensor = target.detach()
                target_var:Tensor = target_var.detach()
                # t_time = [t.detach() for t in t_time]

                # target = torch.amax(target, dim=1)

                # target_idx = torch.argmax((torch.clip((torch.exp(target) - 1), 0) * self.reward_vals).sum(dim=-1), dim=1)
                # target = target[np.arange(0, len(reward_est)), target_idx]

                # target[:,self.zero_actions] = 0
                # target[:,self.zero_actions,-1] = 1
                target = target.amax(dim=1).where(batch.reward_vals[idx] >= 0, target.amin(dim=1))

                # target_var[:,self.zero_actions] = 0
                # target_var[:,self.zero_actions,-1] = 1
                target_var = target_var.amax(dim=1).where(batch.reward_vals[idx] >= 0, target_var.amin(dim=1))
                
                target, reward_target, remainder_target, full_target, full_remainder = self.calc_target(batch.next_reward[idx], batch.reward_remainder[idx], batch.gamma_vals[idx], batch.done[idx], target)
                target_var, *_ = self.calc_target(batch.next_reward[idx], batch.reward_remainder[idx], batch.gamma_vals[idx], batch.done[idx], target_var)

                target = target.reshape(q_est.shape)
                target_var = target_var.reshape(q_est.shape)

                with torch.no_grad():
                    reward_est_tot.append(torch.sum(torch.clip(torch.exp(target) - 1, 0) * batch.reward_vals[idx], dim=-1).mean().cpu().detach().item())

                if step >= self.temporal_window - 1 and (step - 1) % self.batch_temporal_stride == 0:
                    with torch.no_grad():
                        self.running_std[0] = torch.clip(self.running_std[0] * self.running_loss_gamma + reward_target.std(0, keepdim=True) * (1 - self.running_loss_gamma), self.running_std_min)
                        self.running_std[1] = torch.clip(self.running_std[1] * self.running_loss_gamma + full_target.std(0, keepdim=True) * (1 - self.running_loss_gamma), self.running_std_min)
                        self.running_std[2] = torch.clip(self.running_std[2] * self.running_loss_gamma + full_remainder.std(0, keepdim=True) * (1 - self.running_loss_gamma), self.running_std_min)

                        _running_loss_weights = torch.clamp(torch.tensor([w.mean() for i,w in enumerate(self.running_std) if i in [0,1,2]]), 1)
                        _running_loss_weights = torch.tensor([_running_loss_weights.mean() / (w * 3) for w in _running_loss_weights])
                    
                    def quantile_huber_loss(input, target, tau, delta=1.0, reduction="none"):
                        
                        u = target - input

                        # Asymmetric weight: |tau - 1(u < 0)|
                        weight = torch.abs(tau - (u.detach() < 0).float())

                        # Huber loss per quantile
                        huber = F.huber_loss(input, target, reduction=reduction, delta=delta)

                        return (weight * huber)
                    
                    reward_loss = F.binary_cross_entropy(reward_est, reward_target) * _running_loss_weights[0]

                    future_loss = quantile_huber_loss(q_est, target, tau, delta=2) * _running_loss_weights[1]
                    future_var_loss = quantile_huber_loss(q_var_est, target, tau, delta=2) * _running_loss_weights[1]
                    future_var_loss_2 = quantile_huber_loss(q_var_est_2, target_var, tau, delta=2) * _running_loss_weights[1]

                    remainder_loss = quantile_huber_loss(remainder_est, remainder_target, tau, delta=2) * _running_loss_weights[2]

                    # if self.epsilon > 1:
                    #     future_loss = future_var_loss = future_var_loss_2 = remainder_loss = reward_loss

                    if step == len(mem.batches)-1:
                        asdf = 1
                    
                    # rate_loss = self.loss_fn(rate_est, rate_target)

                    # # future_loss, reward_loss, info_loss, total_loss, rate_loss = future_loss.mean(dim=-1), reward_loss.mean(dim=-1), info_loss.mean(dim=-1), total_loss.mean(dim=-1), rate_loss.mean(dim=-1)    
                    # future_loss, reward_loss = future_loss.mean(dim=-1), reward_loss.mean(dim=-1)
                    # future_var_loss = future_var_loss.mean(dim=-1)
                    # total_loss = total_loss.mean(dim=-1)
                    # rate_loss = rate_loss.mean(dim=-1)

                    # rl = torch.exp((torch.log(future_loss) + torch.log(reward_loss) + torch.log(future_var_loss) + torch.log(total_loss) + torch.log(rate_loss)) / 5).cpu()
                    # # rl = torch.exp((torch.log(future_loss) + torch.log(reward_loss) + torch.log(total_loss)) / 3).cpu()
                    rl = torch.exp((torch.log(future_loss) + torch.log(reward_loss) + torch.log(future_var_loss) + torch.log(future_var_loss_2) + torch.log(remainder_loss)) / 5).mean(dim=-1).cpu()

                    # # future_loss, reward_loss, info_loss, total_loss, rate_loss = future_loss.mean(), reward_loss.mean(), info_loss.mean(), total_loss.mean(), rate_loss.mean()
                    reward_loss = reward_loss.mean() #* self.loss_weight[0]
                    future_loss = future_loss.mean() #* self.loss_weight[1]
                    future_var_loss = future_var_loss.mean() #* self.loss_weight[2]
                    future_var_loss_2 = future_var_loss_2.mean() #* self.loss_weight[3]
                    remainder_loss = remainder_loss.mean() #* self.loss_weight[4]
                    # rate_loss = rate_loss.mean()

                    self.losses[0] += reward_loss.detach().cpu().item()
                    self.losses[1] += future_loss.detach().cpu().item()
                    self.losses[2] += future_var_loss.detach().cpu().item()
                    self.losses[3] += future_var_loss_2.detach().cpu().item()
                    self.losses[4] += remainder_loss.detach().cpu().item()

                    self.loss_counts = [c+1 for c in self.loss_counts]

                    k_s = batch.episode_id[idx].cpu()
                    i_s = batch.step[idx].cpu()
                    for k,i,l in zip(k_s, i_s, rl):
                        k, i = int(k), int(i)
                        if k in self.episodes:
                            self.episodes[k][i].loss = torch.log10(l.unsqueeze(0).detach())
                            assert self.episodes[k][i].loss.shape == (1,)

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

                    # ref_loss.append(torch.exp((torch.log(future_loss) + torch.log(reward_loss) + torch.log(future_var_loss) + torch.log(total_loss) + torch.log(rate_loss)) / 5))
                    ref_loss.append(torch.exp((torch.log(reward_loss) + torch.log(future_loss) + torch.log(future_var_loss) + torch.log(future_var_loss_2) + torch.log(remainder_loss)) / 5))

                    batch_loss.append(KD_loss + future_loss + reward_loss + future_var_loss + future_var_loss_2 + remainder_loss) # + total_loss + remainder_loss)

                # elif torch.any(torch.logical_and(batch.step[idx] == step, done[idx] == False)):
                #     _idx = torch.where(torch.logical_and(batch.step[idx] == step, done[idx] == False))

                #     mb_loss = F.mse_loss(td_estimate[_idx], target[_idx], reduction='none').sum() / len(idx)
                #     if logvar is None or mu is None:
                #         KD_loss = 0
                #     else:
                #         KD_loss = -0.5 * torch.sum(1 + logvar[_idx] - mu[_idx].pow(2) - logvar[_idx].exp()) / len(idx)

                #     ref_loss.append(mb_loss)
                #     batch_loss.append(KD_loss + mb_loss)

                # done[idx] = torch.logical_or(done[idx], batch.done[idx])

                # n_sampled += len(target)
                
                # loss += self.loss_fn(mem.pred_info, mem.info)
                # print(mem.td_estimate.shape, mem.td_target.shape)

                # for k in batch:
                #     batch[k] = batch[k].cpu()

            # if n_sampled >= self.mini_batch_size or t_step >= len(mem.batches)-1:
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
            state_to(base_weights, "cuda:0")
            load_weights(self.net.models['learning'], base_weights)
            self.partial_weights = None
            self.num_weights = 0
            self.do_outer_batch_update = True
                
        self.optimizer.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()

        return mem.merge(
            loss = mem.loss + loss,
            # AEnc_loss = None,#np.mean(AEnc_loss),
            # td_estimate = (torch.exp(q_est) - 1) * self.reward_vals,
            td_estimate = np.mean(reward_est_tot),
        ) 


    def train_AEnc(self):

        if not len(self.future_AEnc_batches):
            return None
        
        x:Tensor = self.future_AEnc_batches.pop()
        x = x.float()

        # ox, oy = np.random.randint(-8,8), np.random.randint(-8,8)

        # ox = 0

        # if ox < 0:
        #     ox = -ox
        #     x = F.pad(x, (ox,0,0,0), value=0.0)[:,:,:,:-ox]
        # elif ox > 0:
        #     x = F.pad(x, (0,ox,0,0), value=0.0)[:,:,:,ox:]
        # if oy < 0:
        #     oy = -oy
        #     x = F.pad(x, (0,0,oy,0), value=0.0)[:,:,:-oy,:]
        # elif oy > 0:
        #     x = F.pad(x, (0,0,0,oy), value=0.0)[:,:,oy:,:]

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
            state_to(new_weights, "cuda:0")
            load_weights(self.net.models['auto_encoder'], new_weights)

            new_weights = norm_weights(self.AEnc_enc_partial_weights, self.AEnc_enc_num_weights)
            state_to(new_weights, "cuda:0")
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
                # print("\tReburn!!!")
                self.last_reburn = self.episode_no
                self.sync_overseer.learning_burnin = max(self.learning_reburn, self.sync_overseer.learning_burnin)
                # self.sync_overseer.learning_burnin = 1000
                
            # if episode >= self.first_sync and self.last_sync + self.sync_every <= self.curr_step:
            #     if self.save_model and self.cur_save_step > self.last_save + self.save_every and not self.AEnc_burnin:
            #         print("\tBegin Save")
            #         self.begin_save()

                # self.sync_target(beta=self.sync_beta)
                # print("\tTarget Synced!!!")
            elif self.last_sync - self.curr_step > 0:
                self.last_sync = self.curr_step

            # self.AEnc_cache = []
            # self.AEnc_transfer_queue = []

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
            # mem = mem.merge(loss=0, AEnc_loss=None)

            ### Train the network
            # mem = self.td_target(mem)
            mem = self.update_learning(mem)

            del mem.batches
            torch.cuda.empty_cache()

            # vars = mem.vars()
            # for k in vars:
            #     if hasattr(vars[k], "cpu"):
            #         vars[k].cpu()
            # mem.state, mem.next_state, mem.info = None, None, None
            # if mem.td_estimate is not None:
            mem.q = mem.td_estimate.mean().item()

            self.loss_hist.append(mem.loss)
            self.sync_overseer.mean_loss = np.mean(self.loss_hist)
            self.sync_overseer.learning_burnin -= 1

            if self.do_outer_batch_update:
                self.do_outer_batch_update = False
                self.recall_trained_frames = set()
                self.sync_target()

                if self.save_model and self.episode_no >= self.last_save + self.save_every:
                    print("\tBegin Save")
                    self.begin_save()
            
            # if self.sync_overseer.learning_burnin > 0:
            #     # p = [p.cpu().item() for p in self.net.models["learning"].scale]
            #     print(f"burnin:{self.sync_overseer.learning_burnin} loss:{np.mean(np.log10(self.loss_hist))}, sd:{np.std(np.log10(self.loss_hist))}")
                
        else:
            self.sync_overseer.training = False
            self.is_burnin = True

        # if mem.AEnc_loss is not None:
        #     self.AEnc_loss_hist.append(mem.AEnc_loss)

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
            # previous_state = None, #self._to_cuda(torch.ByteTensor(args["previous_state"])),
            state = args["state"].unsqueeze(0).cpu(),
            next_state = args["next_state"].unsqueeze(0).cpu(),

            action = torch.LongTensor([args["action"]]),
            
            next_reward = torch.FloatTensor([args["next_reward"]]),

            reward_cumulative = torch.FloatTensor([args["next_reward_cumulative"]]),
            reward_total = None,
            reward_remainder = None,

            info = torch.FloatTensor([args["info"]]),
            next_info = torch.FloatTensor([args["next_info"]]),

            done = torch.BoolTensor([args["done"]]),
            step = torch.LongTensor([args["step"]]),
            train_step = torch.LongTensor([args["train_step"]]),

            reward_vals = args["reward_vals"].clone().cpu(),
            gamma_vals = args["gamma_vals"].clone().cpu(),
            tau_vals = args["tau_vals"].clone().cpu(),

            episode_id = torch.LongTensor([args["episode_id"]]),

            level = torch.LongTensor([args["level"]]),

            loss = torch.ones((1,), dtype=torch.float32),
        )

        k = int(mem.episode_id)

        # if mem.done == True:
        #     a=1

        # if k not in self.in_progress_episodes:
        #     b=1

        self.in_progress_episodes.add(k)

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
        # print("self.future_AEnc_batches.append(self._to_cuda(batch))", len(self.future_AEnc_batches))

        # idx = list(range(len(self.AEnc_cache)))
        # random.shuffle(idx)

        # self.future_AEnc_batches.append(self._to_cuda(self.AEnc_cache[idx[:self.AEnc_batch_size]]))
        # self.AEnc_cache = self.AEnc_cache[:self.AEnc_cache_size]


    # @torch.no_grad()
    # def cycle(self):

    #     transfer, self.transfer_queue = self.transfer_queue, []

    #     for i in range(len(transfer)-1):
    #         if not (transfer[i].episode_id < int(transfer[i+1].episode_id) or transfer[i].step < int(transfer[i+1].step)):
    #             transfer = sorted(transfer, key=lambda x:(x.episode_id, x.step))
    #             break

    #     while self.archive_lock:
    #         sleep(0.01)
    #     self.archive_lock = True
        
    #     for x in transfer:
    #         for k in x:
    #             if isinstance(x[k], torch.Tensor):
    #                 x[k] = x[k].cpu()
    #         self.archive.append(x)

    #     self.archive_lock = False

        
    def cache_state(self, state):
        # self.timekeeper.update("a")
        state = torch.FloatTensor(state)
        state = state[:,0:12,:,:]

        # self.timekeeper.update("b")
        if self.AEnc_burnin and (random.random() < 0.01 or len(self.AEnc_cache) < self.AEnc_batch_size and random.random() < 0.2):
            self.AEnc_transfer_queue.append(state.cpu())
            # print("self.AEnc_transfer_queue.append(state.cpu())", len(self.AEnc_transfer_queue))

        # self.timekeeper.update("c")
        while len(self.AEnc_transfer_queue) > 100:
            self.AEnc_transfer_queue.pop(random.randint(0,99))

        state = self._to_cuda(state.float())

        # plt.imshow(_state[0].transpose(1, -1).transpose(0, -1))
        # plt.savefig('asdf.png')

        # self.timekeeper.update("e")
        x = self.net([state, -1], model='encoder').detach().requires_grad_(False).reshape(1,-1)
        # x, _, _ = self.net.models["auto_encoder"].encoder._forward(state, stop_at=3)

        # x = x.half()

        self.AEnc_frame += 1

        # if self.AEnc_burnin and self.AEnc_frame % 10000 == 0:
        #     print(f"\t\tAEnc Frame {self.AEnc_frame} !!!")
   
        # self.timekeeper.update("f")
        z = None#self.net([_state], model='encoder').detach().requires_grad_(False).cpu()[0]#.half()
  
        # self.timekeeper.update("g")
        torch.cuda.empty_cache()

        # assert x.shape[-3:] == self.latent_dim
        # assert z.shape[-3:] == self.latent_dim

        return x
        # return x.view(x.shape[1:]), z.view(x.shape[1:])


    def log_reward(self, reward, model='learning'):
        pass
        # if model=='learning':
        #     self.net.learning_episode_performance.append(reward)
        # else:
        #     self.net.historic_episode_performances[model].append(reward)



    def recall(self):
        """
        Retrieve a batch of experiences from memory 
        """
        
        while self.archive_lock:
            sleep(0.01)
            # print('\twait 4')

        # reward_vals = self.reward_vals[0].cpu()
        reward_eval_vals = self.reward_eval_vals[0].cpu()

        transfer, self.transfer_queue = self.transfer_queue, []

        if len(transfer) < 1:
            return
        
        self.archive_lock = "recall"
        
        for k, mem in transfer:
            if k in self.episodes_queue:
                ep = self.episodes_queue[k]
                self.episodes_queue[k][int(mem.step)] = mem
                assert int(mem.step) - 1 in self.episodes_queue[k]
            else:
                self.episodes_queue[k] = {int(mem.step):mem}

            if mem.done == True:
                self.in_progress_episodes.remove(k)

                for i in range(max(self.temporal_window, self.batch_temporal_size - len(self.episodes_queue[k]))):
                    c = self.episodes_queue[k][min(self.episodes_queue[k])]
                    c.step = c.step - 1
                    c.action = c.action * 0
                    c.state = torch.zeros_like(c.state)
                    if i == 0:
                        c.next_state = c.state
                    else:
                        c.state = torch.zeros_like(c.next_state)
                    c.next_reward = c.next_reward * 0
                    self.episodes_queue[k][int(c.step)] = c

                if len(self.episodes_queue[k]) >= self.batch_temporal_size:
                    self.episodes[k] = {}
                    for i in range(min(self.episodes_queue[k]), max(self.episodes_queue[k])+1):
                        self.episodes[k][i] = self.episodes_queue[k][i]
                    del self.episodes_queue[k]

                    self.logger.log_step(reward_total = float(torch.sum(self.episodes[k][max(self.episodes[k])].reward_cumulative*reward_eval_vals)))

                    for i in reversed(range(min(self.episodes[k]), max(self.episodes[k])+1)):
                        # self.episodes[k][i].reward_cumulative = self.episodes[k][i].reward_cumulative
                        self.episodes[k][i].reward_remainder = self.episodes[k][max(self.episodes[k])].reward_cumulative - self.episodes[k][i].reward_cumulative
                        self.episodes[k][i].reward_total = self.episodes[k][max(self.episodes[k])].reward_cumulative

            # i = len(self.episodes[k])-self.batch_temporal_size
            # if i >= 0 and self.cur_archive_size > 0 and random.random() < len(self.episode_frame_pairs) / self.cur_archive_size:
            #     self.episode_frame_pairs.append((k, i))

        if sum([len(self.episodes[k]) for k in self.episodes]) < self.min_train_samples:
            self.archive_lock = None
            return

        # for k in self.episodes:
        #     while self.episodes[k][0].step < 1:
        #         self.episodes[k] = self.episodes[k][1:]

        # eps_ids, episodes = self.get_episodes()

        eps_ids = list(self.episodes.keys())

        # self.verify_episodes_seq()

        self.inactive_episodes = set()

        # self.trained_episodes = self.trained_episodes.intersection(eps_ids)

        # zero_frame = copy.deepcopy(episodes[eps_ids[0]][-1])
        # for k2 in zero_frame:
        #     if k2 == "done":
        #         zero_frame[k2] = (zero_frame[k2] * 0 + 1).bool()
        #     else:
        #         zero_frame[k2] = torch.zeros_like(zero_frame[k2])

        # for k in self.episodes:
        #     for i in self.episodes[k]:
        #         a = self.episodes[k][i].loss[0]
        #         if a != 1:
        #             a=1
        a = np.array([float(self.episodes[k][i].loss[0]) for k in self.episodes for i in list(sorted(list(self.episodes[k].keys())))[self.temporal_window:] if self.episodes[k][i].loss[0] != 1]).mean()
        b = np.array([1 if self.episodes[k][i].loss[0] == 1 else 0 for k in self.episodes for i in list(sorted(list(self.episodes[k])))[self.temporal_window:]]).mean()

        inactive_episodes = self.in_progress_episodes.union(self.inactive_episodes)

        valid_ids = set()

        for k in eps_ids:
            if k not in inactive_episodes:
                ep = self.episodes[k]
                if not (len(ep) >= self.batch_temporal_size - self.temporal_window + 1) or not (ep[max(ep)].done == True):
                    del self.episodes[k]
                else:
                    valid_ids.add(k)

        if sum([len(self.episodes[k]) for k in valid_ids]) < self.batch_size:
            valid_ids = set(self.episodes.keys()).difference(self.in_progress_episodes)

        # batch_pairs=[]

        # # self.episode_frame_pairs = self.get_episode_frame_pairs()
        # while len(batch_pairs) < int(self.batch_size//self.batch_temporal_size) * 1:
        #     if len(self.episode_frame_pairs) < int(self.batch_size//self.batch_temporal_size):
        #         self.episode_frame_pairs = self.get_episode_frame_pairs()
        #     i = random.randrange(0, len(self.episode_frame_pairs))
        #     (k, i, l) = self.episode_frame_pairs.pop(i)
        #     if k in valid_ids and i + self.batch_temporal_size - 1 <= max(self.episodes[k]):
        #         batch_pairs.append((k, i, l))

        
        # random.shuffle(batch_pairs)

        # _batch_pairs, batch_pairs = batch_pairs[:int(self.batch_size//self.batch_temporal_size*0.34)], batch_pairs[int(self.batch_size//self.batch_temporal_size*0.34):]

        # batch_pairs = list(sorted(batch_pairs, key=lambda x: x[2], reverse=True))

        # _batch_pairs += batch_pairs[:int(self.batch_size//self.batch_temporal_size*0.34)]
        # batch_pairs = batch_pairs[int(self.batch_size//self.batch_temporal_size*0.34):]

        # batch_pairs = list(sorted(batch_pairs, key=lambda x: self.episodes[x[0]][x[1]].reward_total.sum(), reverse=True))

        # _batch_pairs += batch_pairs[:int(self.batch_size//self.batch_temporal_size*0.34)]
        # batch_pairs = batch_pairs[int(self.batch_size//self.batch_temporal_size*0.34):]

        # for k,i,l in batch_pairs:
        #     self.episodes[k][i].loss += self.loss_std * 0.2

        # batch_pairs = _batch_pairs

        # random.shuffle(batch_pairs)

        # batch_pairs = batch_pairs[:int(self.batch_size//self.batch_temporal_size)]

        batches = [[] for _ in range(self.batch_temporal_size)]

        # totals:Tensor = sum([self.episodes[k][j].next_reward for k in valid_ids for j in self.episodes[k]]) + 1
        # weights = (torch.sum(totals) / (totals.shape[-1] * totals)).to(torch.float64)

        # reward_vals = self.reward_vals.cpu()

        # level_rewards = {}
        # for k in self.episodes:
        #     ef = self.episodes[k][min(self.episodes[k])]
        #     l = int(ef.level)
        #     if l not in level_rewards:
        #         level_rewards[l] = [ef.reward_total]
        #     else:
        #         level_rewards[l].append(ef.reward_total)

        # mean_level_rewards = {}
        # for l in level_rewards:
        #     mean_level_rewards[l] = (sum(level_rewards[l])*reward_vals).sum() / len(level_rewards[l])


        # _mean_level_rewards = {}
        # for i in range(len(mean_level_rewards)):
        #     m = torch.inf
        #     ml = None

        #     for l in mean_level_rewards:
        #         if l in _mean_level_rewards:
        #             continue

        #         if mean_level_rewards[l] < m:
        #             ml = l
        #             m = mean_level_rewards[l]
            
        #     _mean_level_rewards[ml] = -i

        # for l,v in zip(list(_mean_level_rewards.keys()), torch.softmax(torch.tensor([_mean_level_rewards[k] for k in _mean_level_rewards], dtype=torch.float32), dim=0)):
        #     mean_level_rewards[l] = 
        
        level_episodes = {}
        for level in self.env.levels:
            level_episodes[level] = {}
        for k in valid_ids:
            level_episodes[int(self.episodes[k][max(self.episodes[k])].level)] = k
        for level in self.env.levels:
            rewards = torch.stack([self.episodes[k][max(self.episodes[k])].reward_total for k in level_episodes[level]])
            for i,k in enumerate(level_episodes[level]):
                self_rank = 1 - ((torch.argsort(torch.argsort(torch.sum(rewards * self.episodes[k][max(self.episodes[k])].reward_vals, dim=1))) + 1) / rewards.size(0))[i]
                for j in self.episodes[k]:
                    self.episodes[k][j]["self_rank"] = self_rank.unsqueeze(0)
            

        totals:Tensor = sum([self.episodes[k][j].next_reward for k in valid_ids for j in self.episodes[k]]) + 1
        weights = (torch.sum(totals) / (totals.shape[-1] * totals)).to(torch.float64)

        a = self.temporal_window-1

        new_sample_bias = torch.tensor([self.new_sample_bias], dtype=torch.float64)

        episode_frame_pairs = [(
            j,
            k,
            int(self.episodes[k][j].level),
            torch.sum(torch.amax(torch.stack([self.episodes[k][j+i].next_reward for i in range(a if j+a in self.episodes[k] else -j+min(self.episodes[k]), self.batch_temporal_size)])*weights, dim=0)).to(torch.float64) \
                if k not in self.expert_episodes else torch.sum(weights), # prob based on reward
            sum([(self.episodes[k][j+i].loss if self.episodes[k][j+i].loss!=1 else new_sample_bias) for i in range(a if j+a in self.episodes[k] else -j+min(self.episodes[k]), self.batch_temporal_size)])[0].to(torch.float64), # prob based on loss
            -torch.inf if (j,k) in self.recall_trained_frames else 1, # prob based on current batch
        ) for k in valid_ids for j in range(min(self.episodes[k]), max(self.episodes[k])-self.batch_temporal_size+2)]

        if len(episode_frame_pairs) < int(self.batch_size//self.batch_temporal_size):
            return
        
        a, b = self.sample_balancing, 1-self.sample_balancing

        li = random.randrange(len(self.env.levels))

        _episode_frame_pairs = {ll:[(j,k,l,s,p,v) for j,k,l,s,p,v in episode_frame_pairs if l==ll] for ll in self.env.levels}
        episode_frame_pairs = []
        probs={}


        for level in self.env.levels:
            total_s = sum([s for j,k,l,s,p,v in _episode_frame_pairs[level]])
            probs[level] = np.array([s*a/total_s + torch.tensor(1, dtype=torch.float64)*b/len(_episode_frame_pairs[level]) for j,k,l,s,p,v in _episode_frame_pairs[level]], dtype=np.float64)

            total_p = sum([p for j,k,l,s,p,v in _episode_frame_pairs[level]])
            _t = torch.tensor([p/total_p*v for j,k,l,s,p,v in _episode_frame_pairs[level]], dtype=torch.float64)
            assert not torch.any(torch.isnan(_t))
            probs[level] = torch.softmax(_t, dim=0).nan_to_num(nan=1) * probs[level]
            
            probs[level] = probs[level] / torch.sum(probs[level])

            probs[level] = probs[level].numpy()


        while len(episode_frame_pairs) < int(self.batch_size/self.batch_temporal_size):
            # if len(_episode_frame_pairs[level]) == 0:
            #     return
            level = self.env.levels[li]
            _probs = probs[level][:] + 1E-06
            _probs /= np.sum(_probs)
            i = np.random.choice(list(range(len(_episode_frame_pairs[level]))), p=_probs)
            probs[level][i] = 0
            j,k,l,s,p,v = _episode_frame_pairs[level][i]
            episode_frame_pairs.append((j,k,l,s,p,v))
            li = (li + 1) % len(self.env.levels)

        
        for j,k,l,s,_p,v in episode_frame_pairs:
            _p = _p
            for i,batch in enumerate(batches):
                batch.append(self.episodes[k][i+j])
                if i >= self.temporal_window:
                    self.recall_trained_frames.add((i+j,k))

        episodes_by_level = {level:[] for level in self.env.levels}
        for level in self.env.levels:
            episodes_by_level[level] = [k for k in self.episodes if self.episodes[k][min(self.episodes[k])].level==level]

        while sum([len(self.episodes[k]) for k in self.episodes]) > self.archive_size:
            max_level = self.env.levels[0]
            max_count = sum([len(self.episodes[k]) if k in self.episodes else 0 for k in episodes_by_level[max_level]])

            for level in self.env.levels[1:]:
                new_count = sum([len(self.episodes[k]) if k in self.episodes else 0 for k in episodes_by_level[level]])
                if new_count > max_count:
                    max_count = new_count
                    max_level = level

            k = episodes_by_level[max_level].pop(0)

            # k = random.choice(list(self.episodes.keys()))
            # if k not in self.expert_episodes:
            #     
            del self.episodes[k]
            # self.episodes.popitem(last=False)

        self.cur_archive_size = sum([len(self.episodes[k]) for k in self.episodes])#+len(self.archive)

        self.archive_lock = False

        a = np.array([float(batches[i][k].loss[0]) for k in range(len(batches[0])) for i in range(self.temporal_window-1, self.batch_temporal_size) if batches[i][k].loss[0] != 1]).mean()
        b = np.array([1 if batches[i][k].loss[0] == 1 else 0 for k in range(len(batches[0])) for i in range(self.temporal_window-1, self.batch_temporal_size)]).mean()

        mem_batches = []
        for batch in batches:
            mem = mem_stack(batch)

            vars = mem.vars()
            for k in vars:
                vars[k] = self._to_cuda(torch.stack(vars[k]).squeeze()).contiguous()
                if "state" in k:
                    vars[k] = vars[k].float()

            mem_batches.append(mem)
        self.future_batches.append(mem_state(batches=mem_batches))




### ==================================================== SAVE/LOAD ==================================================== ###

    def begin_save(self, save_path=None):
        self.save_dict = dict(
                model=self.net.state_dict(),
                running_weights_dict=copy.deepcopy(self.net.running_weights_dict),
                exploration_rate=self.epsilon,
                curr_step=self.curr_step,
                last_sync=self.last_sync,
                episode=self.episode_no,
                # max_reward=self.max_reward,
                # min_reward=self.min_reward,
                # max_total=self.max_total,
                # min_total=self.min_total,
                # memory=self.memory.copy(),
                # archive=list(self.archive),
                episodes=self.episodes,
                inactive_episodes=self.inactive_episodes,
                trained_episodes=self.trained_episodes,
                trained_frames=self.trained_frames,
                episode_frame_pairs=self.episode_frame_pairs,
                current_level=self.current_level,
                logger=copy.deepcopy(self.logger),
                model_histories=(self.net.best_historic, self.net.historic_performance, self.net.learning_performance),
                running_loss_weights=self.running_std,
                # historic_models=[h.state_dict() for h in self.net.historic_models],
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
        i=int(self.save_dict['episode'] - self.AEnc_first_sync // self.save_every)

        save_path = self.save_dict["save_path"]

        del_save_path = False
        if save_path is None:
            save_path = self.save_dir / f"_mario_net_{i}.chkpt"
            del_save_path = True
        else:
            save_path = self.save_dir / f"_mario_net_{save_path}.chkpt"
        
        _save_dict, self.save_dict = self.save_dict, None

        # if i == 0 and os.path.isfile(save_path):
        #     del _save_dict
        #     return

        # _memory = []
        # for _mem in _save_dict['memory']:
        #     _vals = _mem.vals()
        #     for k in _vals:
        #         _vals[k] = _vals[k].cpu()
        #     _memory.append(_mem)

        # _save_dict.update(memory=_memory)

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
            {k:_save_dict[k] for k in  ['optimizer_AEnc_state', 'optimizer_state', 'model', 'encoder', 'exploration_rate']},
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
            self.curr_step = ckp.get('curr_step')
            self.last_sync = ckp.get('last_sync')
            self.episode_no = ckp.get('episode')
            self.net.models["target"].train_step = self.net.models["learning"].train_step = self.net.times_synced = ckp.get('times_synced')
            self.current_level = ckp.get('current_level')

            self.AEnc_cache = deque(ckp.get('AEnc_cache'), maxlen=self.AEnc_cache_size)
            self.inactive_episodes = ckp.get('inactive_episodes')
            self.trained_episodes = ckp.get('trained_episodes')
            self.trained_frames = ckp.get('trained_frames')

            if ckp.get('running_weights_dict') is not None:
                self.net.running_weights_dict = ckp.get('running_weights_dict')
                for k in self.net.running_weights_dict:
                    self.net.running_weights_dict[k] = self._to_cuda(self.net.running_weights_dict[k]).to(torch.float64)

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
            
            # self.net.load_state_dict(wts.get('model')) #Load Weights
            self.net.initialize_model(wts.get('model'), strict=False) #Load Weights

            # self.net.models["learning"].out_q_var_2.load_state_dict(self.net.models["learning"].out_q_var.state_dict())
            # self.net.models["learning"].out_q_var_softplus_2.load_state_dict(self.net.models["learning"].out_q_var_softplus.state_dict())

            # self.net.models["target"].out_q_var_2.load_state_dict(self.net.models["target"].out_q_var.state_dict())
            # self.net.models["target"].out_q_var_softplus_2.load_state_dict(self.net.models["target"].out_q_var_softplus.state_dict())

            # state_dict = wts.get('model')
            # state_dict = {k:state_dict[k] for k in state_dict if "info_inject" not in k}
            # state_dict = {k:state_dict[k] for k in state_dict if "out_future" not in k}
            # state_dict = {k:state_dict[k] for k in state_dict if "out_reward" not in k}
            # state_dict = {k:state_dict[k] for k in state_dict if "out_info_next" not in k}
            # state_dict = {k:state_dict[k] for k in state_dict if "info_max" not in k}
            # state_dict = {k:state_dict[k] for k in state_dict if "info_min" not in k}
            # state_dict = {k:state_dict[k] for k in state_dict if "info_range" not in k}
            # self.net.load_state_dict(state_dict, strict=False) #Load Weights
            pass
        except:
            print("!!! Unable to load net weights !!!")

        try:
            self.net.models["auto_encoder"].load_state_dict(wts.get('encoder'))
            # self.net.models["auto_encoder"] = self.net.models["auto_encoder"]#.half()
        except:
            print("!!! Unable to load AEnc weights !!!")
            raise

        self.epsilon = wts.get('exploration_rate')

        # self.max_reward = wts.get('max_reward')
        # self.min_reward = wts.get('min_reward')
        # self.reward_range = self.max_reward - self.min_reward
        # self.max_total = wts.get('max_total')
        # self.min_total = wts.get('min_total')
        # self.total_range = self.max_total - self.min_total

        # self.net.info_range = self.net.info_max - self.net.info_min

        for p in self.net.models["target"].parameters():
            p.requires_grad = False

        # self.net.models["target64"] = copy.deepcopy(self.net.models["target"]).cpu().to(torch.float64)

        # self.net.models["target"].lstm.flatten_parameters()
        # self.net.models["learning"].lstm.flatten_parameters()

        # self.net.models['learning'].finish_encoder = torch.nn.Sequential(*[self.net.models['learning'].finish_encoder[i] for i in range(len(self.net.models['learning'].finish_encoder)) if i not in [1,4,7,10]])
        # self.net.models['target'].finish_encoder = torch.nn.Sequential(*[self.net.models['target'].finish_encoder[i] for i in range(len(self.net.models['target'].finish_encoder)) if i not in [1,4,7,10]])
        # self.optimizer = torch.optim.Adam(self.net.models['learning'].parameters(), lr=self.learningrate, amsgrad=False)

        # from torch import nn
        # m = list(self.net.models["learning"].out_action.children())
        # self.net.models["learning"].out_action = nn.Sequential(*(m[:-3]+[nn.BatchNorm1d(128*11)]+m[-3:]))
        # m = list(self.net.models["eval_model"].out_action.children())
        # n = nn.BatchNorm1d(128*11)
        # for p in n.parameters():
        #     p.requires_grad=False
        # self.net.models["eval_model"].out_action = nn.Sequential(*(m[:-3]+[n]+m[-3:]))
        # self.net.models["eval_model"].eval()

        if self.episode_no >= self.AEnc_first_sync-1:
            self.AEnc_burnin = False
            self.net.encoder_synced = True
        else:
            self.AEnc_burnin = True
            self.net.encoder_synced = False

        # del self.net.models["time_encoder"]
        
        # if self.cuda:
        #     self.net = self.net.to(device="cuda")
        # else:
        #     self.net = self.net.to(device="cpu")

        # self.net.train()

        # print("len(self.memory)",len(self.memory))

        # _memory = ckp.get('memory')
        # for _mem in _memory:
        #     # del _mem.previous_state
        #     _vals = _mem.vals()
        #     for k in _vals:
        #         _vals[k] = self._to_cuda(_vals[k])
        #     self.memory.append(_mem)
        #     # self.memory.append((self._to_cuda(_previous_state), self._to_cuda(_state), self._to_cuda(_next_state), self._to_cuda(_latent), self._to_cuda(_next_latent), self._to_cuda(_previous_action), self._to_cuda(_action), self._to_cuda(_reward), self._to_cuda(_done), self._to_cuda(_info)))

        
        # for _mem in self.archive:
        #     del _mem.previous_state

        # for k in self.episodes:
        #     for i in self.episodes[k]:

        #         self.episodes[k][i].tau_vals = self.episodes[k][i].tau_vals.reshape((1,))


        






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