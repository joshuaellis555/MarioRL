from cmath import e
from collections import deque
import random
from time import sleep
from torch import nn, Tensor
from torch.nn import functional as F
import torch
import torch
import copy
import math
import numpy as np

from scipy.stats import ttest_ind, t

from torchinfo import summary

from typing import Optional, Tuple

from tools import timekeeper

import layers

   
    



class MarioEnc(nn.Module):
    def __init__(self, input_dim, action_dim, info_dim, latent_dim):
        super().__init__()
        c, h, w = input_dim
        l = 12288

        f = 48

        self.encoder = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_channels=c, out_channels=f, kernel_size=(2,2), stride=(2,2), padding=(0,0)), # (3*32, 4*32)
                layers.ResNet_Blocks_Conv2d5x5(f, 2, f, 1),
                nn.GroupNorm(1, f),
                nn.ReLU(),
                nn.Conv2d(in_channels=f, out_channels=f*2, kernel_size=(2,2), stride=(2,2), padding=(0,0)), # (3*16, 4*16)
            ),
            nn.Sequential(
                layers.ResNet_Blocks_Conv2d5x5(f*2, 2, f*2, 1),
                nn.GroupNorm(1, f*2),
                nn.ReLU(),
                nn.Conv2d(in_channels=f*2, out_channels=f*4, kernel_size=(2,2), stride=(2,2), padding=(0,0)), # (3*8, 4*8)
            ),
            nn.Sequential(
                layers.ResNet_Blocks_Conv2d5x5(f*4, 2, f*4, 1),
                nn.GroupNorm(1, f*4),
                nn.ReLU(),
                nn.Conv2d(in_channels=f*4, out_channels=f*8, kernel_size=(2,2), stride=(2,2), padding=(0,0)), # (3*4, 4*4)
            ),
            nn.Sequential(
                layers.ResNet_Blocks_Conv2d5x5(f*8, 2, f*8, 1),
                nn.GroupNorm(1, f*8),
                nn.ReLU(),
                nn.Conv2d(in_channels=f*8, out_channels=f*16, kernel_size=(2,2), stride=(2,2), padding=(0,0)), # (3*2, 4*2)
            ),
            nn.Sequential(
                layers.ResNet_Blocks_Conv2d3x3(f*16, 2, f*16, 1),
                nn.GroupNorm(1, f*16),
                nn.ReLU(),
                nn.Conv2d(in_channels=f*16, out_channels=f*32, kernel_size=(2,2), stride=(2,2), padding=(0,0)), # (3*1, 4*1)
            ),
            nn.Sequential(
                layers.ResNet_Blocks_Conv2d3x3(f*32, 2, f*32, 1),
                nn.GroupNorm(1, f*32),
                nn.ReLU(),
                nn.Conv2d(in_channels=f*32, out_channels=l, kernel_size=(3,4), stride=(3,4), padding=(0,0)),
            )
        ])

        # self.vc2d = layers.Variational_Cell2d(l)
        # self.dc2d = layers.Discrete_Cell2d(l, 64, 64, 4)

    def forward(self, x, stop_at):
        z, mu, logvar = self._forward(x, stop_at)
        return z

    def _forward(self, x, stop_at=-1):

        for i in range(len(self.encoder) if stop_at < 0 else stop_at+1):
            x = self.encoder[i](x)

        z = x
    
        # z = self.dc2d(x)

        # return z, mu, logvar
        return z, None, None


class MarioDec(nn.Module):
    def __init__(self, input_dim, action_dim, info_dim, latent_dim):
        super().__init__()
        c, h, w = input_dim

        l = 12288

        f=48

        self.decoder = nn.ModuleList([
            nn.Sequential(
                nn.GroupNorm(1, l),
                nn.ReLU(),
                nn.ConvTranspose2d(in_channels=l, out_channels=f*32, kernel_size=(3,4), stride=(3,4), padding=(0,0)),
                layers.ResNet_Blocks_Conv2d3x3(f*32, 2, f*32, 1),
            ),
            nn.Sequential(
                nn.GroupNorm(1, f*32),
                nn.ReLU(),
                nn.ConvTranspose2d(in_channels=f*32, out_channels=f*16, kernel_size=(2,2), stride=(2,2), padding=(0,0)),
                layers.ResNet_Blocks_Conv2d3x3(f*16, 2, f*16, 1),
            ),
            nn.Sequential(
                nn.GroupNorm(1, f*16),
                nn.ReLU(),
                nn.ConvTranspose2d(in_channels=f*16, out_channels=f*8, kernel_size=(2,2), stride=(2,2), padding=(0,0)),
                layers.ResNet_Blocks_Conv2d5x5(f*8, 2, f*8, 1),
            ),
            nn.Sequential(
                nn.GroupNorm(1, f*8),
                nn.ReLU(),
                nn.ConvTranspose2d(in_channels=f*8, out_channels=f*4, kernel_size=(2,2), stride=(2,2), padding=(0,0)),
                layers.ResNet_Blocks_Conv2d5x5(f*4, 2, f*4, 1),
            ),
            nn.Sequential(
                nn.GroupNorm(1, f*4),
                nn.ReLU(),
                nn.ConvTranspose2d(in_channels=f*4, out_channels=f*2, kernel_size=(2,2), stride=(2,2), padding=(0,0)),
                layers.ResNet_Blocks_Conv2d5x5(f*2, 2, f*2, 1),
            ),
            nn.Sequential(
                nn.GroupNorm(1, f*2),
                nn.ReLU(),
                nn.ConvTranspose2d(in_channels=f*2, out_channels=f, kernel_size=(2,2), stride=(2,2), padding=(0,0)),
                layers.ResNet_Blocks_Conv2d5x5(f, 2, f, 1),
                nn.GroupNorm(1, f),
                nn.ReLU(),
                nn.ConvTranspose2d(in_channels=f, out_channels=c, kernel_size=(2,2), stride=(2,2), padding=(0,0)),
                nn.Sigmoid(),
            )
        ])

    def forward(self, z, stop_at=-1):
        # if stop_at != -1:
        #     a=1
        for i in range(0 if stop_at < 0 else len(self.decoder)-stop_at-1, len(self.decoder)):
            z = self.decoder[i](z)
        return z



class MarioAEnc(nn.Module):
    def __init__(self, input_dim, action_dim, info_dim, latent_dim, history_dim, resnet_blocks, resnet_cells_per_block, verbose=False):
        super().__init__()
        c, h, w = input_dim
        self.input_dim = input_dim
        self.action_dim = action_dim
        self.info_dim = info_dim
        self.latent_dim = latent_dim
        
        self.encoder = MarioEnc(input_dim, action_dim, info_dim, latent_dim)#.half()

        self.decoder = MarioDec(input_dim, action_dim, info_dim, latent_dim)#.half()

        self.train()

        if verbose:
            batch_size = 4
            print("AEnc_test_batch_size", batch_size)


    def forward(self, x, stop_at=-1):
        # assert not torch.any(torch.isnan(x))
        z = self.encoder(x, stop_at)
        # assert not torch.any(torch.isnan(x))
        # if self.training:
        #     x *= torch.normal(torch.ones_like(x.detach()), torch.ones_like(x.detach())*0.1)#, requires_grad=True)
        x = self.decoder(z, stop_at)
        # assert not torch.any(torch.isnan(x))

        return z,x






class View(nn.Module):
    def __init__(self, shape) -> None:
        super().__init__()
        self.shape = shape

    def forward(self, x:torch.Tensor):
        return x.view((x.shape[0],)+self.shape)

class Permute(nn.Module):
    def __init__(self, perm) -> None:
        super().__init__()
        self.perm = perm

    def forward(self, x:torch.Tensor):
        return x.permute(self.perm)
    
class Pad(nn.Module):
    def __init__(self, pad) -> None:
        super().__init__()
        self.pad = pad

    def forward(self, x:torch.Tensor):
        return F.pad(x, self.pad)

# from preact_resnet import PreActResNet50

class MarioNet(nn.Module):
    def __init__(self, input_dim, action_dim, info_dim, reward_dim, latent_dim, history_dim, resnet_blocks, resnet_cells_per_block, temporal_window, reward_vals=None, verbose=False):
        super().__init__()
        c, h, w = input_dim
        self.input_dim = input_dim
        self.action_dim = action_dim
        self.info_dim = info_dim
        self.reward_dim = reward_dim
        self.latent_dim = latent_dim

        self.reward_vals = nn.Parameter(torch.tensor(reward_vals.reshape((1,1,1,-1)).cpu().numpy(), dtype=torch.float32), requires_grad=False) if reward_vals is not None else 1
        
        self.time_dim = 32*32
        # self.noise_dim = self.time_dim

        self.time_lens = (temporal_window,)

        self.latent_neurons = self.time_dim

        self.output_shapes = None
        
        ###

        self.input_conv = nn.Sequential(
            # layers.ResNet_Conv2d5x5(latent_dim[0], 4, latent_dim[0]),
            nn.GroupNorm(1, latent_dim[0]),
            nn.Conv2d(latent_dim[0], int(self.time_dim/4), 1, 1),
        )

        self.convformer = nn.Sequential(
            layers.ResNet_Blocks_Convformer(int(self.time_dim/4), 6, 1, int(self.time_dim/4/32)),
            layers.Batch_Perm(
                [0,1], [2,3,4],
                nn.Sequential(
                    nn.GroupNorm(1, int(self.time_dim/4)),
                    nn.Conv2d(int(self.time_dim/4), int(self.time_dim/2), 2, 2),
                ),
            ),
            layers.ResNet_Blocks_Convformer(int(self.time_dim/2), 6, 1, int(self.time_dim/2/32)),
            layers.Batch_Perm(
                [0,1], [2,3,4],
                nn.Sequential(
                    nn.GroupNorm(1, int(self.time_dim/2)),
                    nn.Conv2d(int(self.time_dim/2), self.time_dim, (3,4)),
                ),
            )
        )
        
        self.info_inject = nn.Sequential(
            nn.Linear(self.info_dim, self.info_dim),
            nn.LayerNorm(self.info_dim),
            nn.Linear(self.info_dim, self.time_dim),
        )

        self.level_inject = nn.Sequential(
            nn.Embedding(32, self.info_dim),
            nn.LayerNorm(self.info_dim),
            nn.Linear(self.info_dim, self.time_dim),
        )

        self.merge_inputs = nn.Sequential(
            layers.Balanced_Merge(3),
            nn.LayerNorm(self.time_dim),
            nn.Linear(self.time_dim, self.time_dim),
        )

        self.tformer = layers.Transformer_Head(self.time_dim, int(self.time_dim/32),
            [
                nn.Sequential(
                    nn.Linear(self.time_dim, self.time_dim*4),
                    layers.SoLUX(self.time_dim*4),
                    nn.Linear(self.time_dim*4, self.time_dim),
                )
            for _ in range(8)],
            nn.Sequential(
                nn.Linear(self.time_dim, self.time_dim*4),
                layers.SoLUX(self.time_dim*4),
                nn.Linear(self.time_dim*4, self.time_dim),
            ),
            pad_right=True,
        )

        self.h_merge = nn.Sequential(
            nn.LayerNorm(self.time_dim),
            nn.Linear(self.time_dim, self.time_dim),
        )

        # self.x_merge = nn.Sequential(
        #     nn.LayerNorm(self.time_dim),
        #     nn.Linear(self.time_dim, self.time_dim),
        # )

        # self.b_merge = nn.Sequential(
        #     nn.LayerNorm(self.time_dim),
        #     nn.Linear(self.time_dim, self.time_dim),
        # )

        self.merge_latent = nn.Sequential(
            layers.Balanced_Merge(3),
            # nn.LayerNorm(self.time_dim),
            # nn.Linear(self.time_dim, self.time_dim),
        )

        self.latent = nn.Sequential(
            layers.ResNet_Blocks_Linear(self.time_dim, 4, self.time_dim, 1),
            nn.LayerNorm(self.time_dim),
            nn.Linear(self.time_dim, self.time_dim),
        )
        
        ### Out

        self.latent_reward = layers.ResNet_Blocks_Linear(self.time_dim, 4, self.time_dim, 1)

        self.out_reward = nn.Sequential(
            layers.ResNet_Linear(self.time_dim, 2, self.time_dim),
            layers.Dueling_Head(self.time_dim, self.action_dim, self.reward_dim),
        )

        self.merge_reward = nn.Sequential(
            nn.LayerNorm(self.time_dim),
            nn.Linear(self.time_dim, self.time_dim),
        )

        self.latent_future = layers.ResNet_Blocks_Linear(self.time_dim, 4, self.time_dim, 1)

        self.out_future = nn.Sequential(
            layers.ResNet_Linear(self.time_dim, 2, self.time_dim),
            layers.Dueling_Head(self.time_dim, self.action_dim, self.reward_dim, True, 0),
            # layers.Affine(self.reward_dim, 1, -5),
        )

        self.merge_future = nn.Sequential(
            nn.LayerNorm(self.time_dim),
            nn.Linear(self.time_dim, self.time_dim),
        )

        self.out_q_var = layers.Variational_Cell(self.time_dim,
            nn.Sequential(
                nn.LayerNorm(self.time_dim),
                nn.Linear(self.time_dim, self.time_dim),
                layers.ResNet_Blocks_Linear(self.time_dim, 4, self.time_dim, 1),
                layers.ResNet_Linear(self.time_dim, 2, self.time_dim),
                layers.Dueling_Head(self.time_dim, self.action_dim, self.reward_dim, True, 0),
            )
        )

        self.out_reward_scale = layers.Affine(self.reward_dim, 7.24, -5)


        self.out_q_softplus = layers.SoftplusW(self.reward_dim, 1)
        self.out_q_var_softplus = layers.SoftplusW(self.reward_dim, 1)

        # self.out_total_var = layers.Variational_Cell(self.time_dim,
        #     nn.Sequential(
        #         nn.LayerNorm(self.time_dim),
        #         nn.ReLU(),
        #         nn.Linear(self.time_dim, self.time_dim),
        #         layers.ResNet_Linear(self.time_dim, 4, self.time_dim),
        #         layers.Dueling_Head(self.time_dim, self.action_dim, self.reward_dim),
        #     )
        # )

        # self.out_rate_var = layers.Variational_Cell(self.time_dim,
        #     nn.Sequential(
        #         nn.LayerNorm(self.time_dim),
        #         nn.ReLU(),
        #         nn.Linear(self.time_dim, self.time_dim),
        #         layers.ResNet_Linear(self.time_dim, 4, self.time_dim),
        #         layers.Dueling_Head(self.time_dim, self.action_dim, self.reward_dim),
        #     )
        # )

        self.train()

        if verbose:
            print("latent_dim", latent_dim)

            batch_size = 10000

            x1 = torch.zeros((5,)+self.latent_dim, dtype=torch.float)
            x2 = torch.zeros((5, info_dim), dtype=torch.float)
            x3 = torch.zeros((5, 1), dtype=torch.int64)
            # h = torch.zeros((100, self.time_len, self.time_dim), dtype=torch.float)
            # c = torch.zeros((100, self.time_len, self.time_dim), dtype=torch.float)
            y = self(x1, x2, x3, None)[0]
            print('x1.shape, x2.shape, y.shape', x1.shape, x2.shape, x3.shape, y.shape)

            # summary(self.encoder, input_size=(batch_size,)+input_dim, dtypes=[torch.float])
            # summary(self.latent.blocks[0], input_size=(3000,)+latent_dim)
            # summary(self.latent, input_size=(3000,)+(latent_dim[0]+32,)+latent_dim[1:])
            # summary(self.in_info, input_size=(3000, info_dim))
            # summary(self.out_action, input_size=(batch_size, 1024*4 + info_dim), dtypes=[torch.float])

            # summary(self.finish_encoder, input_size=[(batch_size,) + self.latent_dim], dtypes=[torch.float])
            # summary(self, input_size=[(batch_size,) + self.latent_dim, (batch_size, info_dim), (batch_size, self.time_len, self.time_dim), (batch_size, self.time_len, self.time_dim)], dtypes=[torch.float, torch.float, torch.float, torch.float])


    def forward(self, input0, input1, level, time, beta=1.0, replicates=1, sd_ratio=1.0):
        # assert input0.shape[-3:] == self.latent_dim

        if time is None:
            time = [None]

        info = input1.float().contiguous()
        x = input0.float().contiguous()

        ### 1

        x = self.input_conv(x)

        if time[0] is None:
            time[0] = x.unsqueeze(1)
        else:
            time[0] = torch.cat([time[0], x.unsqueeze(1)], dim=1)
        time[0] = time[0][:,-self.time_lens[0]:].contiguous()
        x:Tensor = time[0]

        if self.output_shapes is not None and x.shape[1] < self.time_lens[0]:
            # ret_list = q, time, reward, q_var, total, rate, mu, logvar
            ret_list = [torch.rand((x.shape[0],)+s[1:], device=x.device, dtype=x.dtype) if s is not None else None for s in self.output_shapes]
            ret_list[1] = time
            return ret_list

        x = self.convformer(x)

        x = x.reshape(x.shape[:3])

        a = self.info_inject(info).reshape((x.shape[0],1,x.shape[2]))
        b = self.level_inject(level).reshape(a.shape)

        h = self.merge_inputs([a, b, x])
        
        h:Tensor = self.tformer(h)

        x = self.h_merge(h) + b[:,-1]
        # x = x[:,-1]
        # b = b[:,-1]

        # x = self.merge_latent([h,x,b])

        x = self.latent(x)

        mu, logvar = [], []

        ### Out

        z = self.latent_reward(x)
        reward:Tensor = torch.sigmoid(self.out_reward(z))
        _reward = self.out_reward_scale(torch.log(reward.detach() + 1))
        x = x + self.merge_reward(z)

        z = self.latent_future(x)
        q:Tensor = self.out_future(z) + _reward
        x = x + self.merge_future(z)

        z = x.unsqueeze(1).repeat([1,replicates,1])
        q_var, _mu, _logvar = self.out_q_var(z, beta=beta)
        mu.append(_mu), logvar.append(_logvar)
        q_var:Tensor = (q_var + q.detach().unsqueeze(1))#.median(dim=1)[0]

        # q, q_var = F.softplus(q, 4), F.softplus(q_var, 4)
        q, q_var = self.out_q_softplus(q), self.out_q_var_softplus(q_var)

        inf = float("inf")

        if replicates==1:
            q_var:Tensor = q_var.mean(dim=1)
        else:
            std = q_var.std(dim=1, keepdim=True).mean(dim=2,keepdim=True).unsqueeze(1) * sd_ratio
            # std = torch.where(std==0, 1, std)
            r = q_var.unsqueeze(1).repeat([1,replicates,1,1,1])
            dists = torch.abs(r - r.transpose(1,2))
            dists = torch.where(dists==0, inf, dists)
            # p_mas = ((dists / std) <= 1).float().sum(dim=1)
            p_mas = torch.exp(-0.5 * torch.pow(dists/std, 2)).sum(dim=1) + 1
            p_tot = p_mas.sum(dim=1, keepdim=True)
            # p_tot = torch.where(p_tot==0, 1, p_tot)
            # p_mas = torch.nan_to_num(p_mas / p_tot, 1/replicates, 1/replicates, 1/replicates)
            p_mas = p_mas / p_tot
            # idx = p_mas.topk(1, dim=1)[1]
            # q_var = torch.gather(q_var, 1, idx).squeeze(dim=1)
            q_var = (q_var * p_mas).sum(dim=1)

            # r = q_var.unsqueeze(1).repeat([1,replicates,1,1,1])
            # dists = -torch.abs(r - r.transpose(1,2))
            # dists = torch.topk(-dists, nearest+1, 1)[0].sum(dim=1)
            # idx = dists.topk(1, dim=1)[1]
            # q_var = torch.gather(q_var, 1, idx).squeeze(dim=1)

        total, rate = None, None

        assert q.shape == q_var.shape

        ret_list = q, time, reward, q_var, total, rate, mu, logvar

        if self.output_shapes is None:
            self.output_shapes = [r.size() if hasattr(r, "size") else None for r in ret_list]
        
        return ret_list


class DeepQLearner(nn.Module):
    def __init__(self, input_dim, action_dim, info_dim, reward_dim, latent_dim, history_dim, num_historic_models, history_len, temporal_window, levels, resnet_blocks = 3, resnet_cells_per_block = 22, reward_vals=None, training=True):
        super().__init__()

        self.is_training = training

        self.num_historic_models, self.history_len = num_historic_models, history_len

        self.historic_performance = [deque([0], maxlen=self.history_len) for _ in range(self.num_historic_models)]
        self.learning_performance = deque([0],maxlen=self.history_len)

        self.historic_episode_performances = [[] for _ in range(self.num_historic_models)]
        self.learning_episode_performance = []

        self.running_weights_dict = {}

        self.levels = levels

        self.times_synced = 0

        self.best_historic = 0

        self.encoder_synced = None

        self.input_dim, self.action_dim, self.info_dim, self.latent_dim, self.history_dim, self.resnet_blocks = input_dim, action_dim, info_dim, latent_dim, history_dim, resnet_blocks

        net = MarioNet(input_dim, action_dim, info_dim, reward_dim, latent_dim, history_dim, resnet_blocks, resnet_cells_per_block, temporal_window, reward_vals=reward_vals, verbose=True)
        auto_encoder = MarioAEnc(input_dim, action_dim, info_dim, latent_dim, history_dim, resnet_blocks, resnet_cells_per_block, verbose=True)
        self.models = nn.ModuleDict({
            'learning': copy.deepcopy(net),
            'target': copy.deepcopy(net),
            'auto_encoder': auto_encoder,
            # 'time_encoder': auto_encoder,
        })

        self.info_max = nn.Parameter(torch.ones((1, info_dim), dtype=torch.float32), requires_grad=False)
        self.info_min = nn.Parameter(torch.zeros((1, info_dim), dtype=torch.float32), requires_grad=False)
        self.info_range = self.info_max - self.info_min

        # sdT = self.models["target"].state_dict()
        # for key in sdT:
        #     sdT[key] = sdT[key]*0
        # self.models["target"].load_state_dict(sdT)

        # self.models["target"] = self.models["target"].half()

        self.encoder_synced = False

        # for p in self.models['learning'].parameters():
        #     p.requires_grad = True
        self.models['learning'].train()

        # for p in self.models['auto_encoder'].parameters():
        #     p.requires_grad = True
        self.models['auto_encoder'].train()

        for p in self.models["target"].parameters():
            p.requires_grad = False
        self.models["target"].eval()

        # self.models["target"].lstm.flatten_parameters()
        # self.models["learning"].lstm.flatten_parameters()

    # def load_state_dict(self, state_dict, strict:bool = True):
    #     r = super().load_state_dict(state_dict, strict)

    #     return r


    def next_episode(self):
        self.learning_performance.append(np.sum(self.learning_episode_performance))

        self.learning_episode_performance = []



    def sync_target(self, model, beta=0.001):

        if beta == 1:
            self.models["target"].load_state_dict(self.models["learning"].state_dict())

        else:
            sdT = self.models["target"].state_dict()
            sdO = self.models["learning"].state_dict()

            device = sdT[list(sdT.keys())[0]].device

            beta = torch.tensor(beta, dtype=torch.float64, device="cpu")

            # Average all parameters
            for key in sdT:
                if key not in self.running_weights_dict:
                    self.running_weights_dict[key] = sdT[key].to(torch.float64).cpu()
                
                self.running_weights_dict[key] = (self.running_weights_dict[key]*(1-beta) + sdO[key].to(torch.float64).cpu()*beta)

                sdT[key] = self.running_weights_dict[key].to(device).float()

            # Recreate model and load averaged state_dict (or use modelA/B)
            self.models["target"].load_state_dict(sdT)

        self.times_synced += 1

        self.models["target"].eval()
        for p in self.models["target"].parameters():
            p.requires_grad = False

        # print("target synced")


    def initialize_model(self, state_dict, strict=False):
        self.load_state_dict(state_dict, strict=strict)

        sdT = self.models["target"].state_dict()

        for key in sdT:
            self.running_weights_dict[key] = sdT[key].to(torch.float64).cpu()


    def forward(self, input, model):
        assert (len(input) <= 2 and 'encoder' in model) or len(input) in [4, 5]

        input = [i.float() if isinstance(i, torch.Tensor) else i for i in input]
        # device = input[0].device.type
        
        if 3 in range(len(input)) and isinstance(input[2], torch.Tensor):
            input[2] = input[2].to(torch.int64)

        if model != "encoder":
            torch.maximum(self.info_max, input[1].amax(dim=0), out=self.info_max)
            torch.minimum(self.info_min, input[1].amin(dim=0), out=self.info_min)
            self.info_max.requires_grad = False
            self.info_min.requires_grad = False
            self.info_range = self.info_max - self.info_min
            input[1] = ((input[1] - self.info_min) / self.info_range).detach()

        if model == "learning":
            return self.models[model](input[0], input[1], input[2], input[3], beta=1.0, replicates=1)
        
        elif model == "target":
            return self.models["target"](input[0], input[1], input[2], input[3], beta=1.0, replicates=1)
    
        elif model == "act":
            # return self.models["learning" if random.random() < 0.3 else "target"](input[0], input[1], input[2], beta=1.0)
            if self.is_training:
                return self.models["target"](input[0], input[1], input[2], input[3], beta=1.0, replicates=64, sd_ratio=2**-3)
            else:
                return self.models["target"](input[0], input[1], input[2], input[3], beta=1.0, replicates=64, sd_ratio=2**-3)

        elif model == 'random':
            x, time = self.models["target"](*input)[:2]
            return torch.rand_like(x), time

        elif model == 'zeros':
            x, time = self.models["target"](*input)[:2]
            return torch.zeros_like(x), time
        
        elif model == 'encoder':
            x = self.models["auto_encoder"](*input)[0]
            return x
        
        else:
            raise



            


