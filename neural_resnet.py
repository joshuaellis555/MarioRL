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

import layers_new

class Destack_Frames(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.d = d

    def forward(self, x:Tensor):
        x = x.unsqueeze(2)
        x = torch.cat([x[:,i:i+self.d] for i in range(0,x.shape[1],self.d)], dim=2)
        return x

class Stack_Frames(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x:Tensor):
        x = torch.cat([x[:,:,i] for i in range(0,x.shape[2])], dim=1)
        return x


class MarioEnc(nn.Module):
    def __init__(self, input_dim, action_dim, info_dim, latent_dim):
        super().__init__()
        c, h, w = input_dim
        l = latent_dim[0]

        self.f = f = 32

        self.affine = nn.Conv2d(in_channels=c, out_channels=c, kernel_size=1)

        self.discrete_cell = None #layers.Discrete_Cell2d(f*4, 32, 8, 4, f, beta=.05)

        self.encoder = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_channels=c, out_channels=f, kernel_size=(2,2), stride=(2,2), padding=(0,0)), # (3*32, 4*32)
                layers.ResNet_Blocks_Conv2d5x5(f, 2, f, 1),
                nn.GroupNorm(1, f),
                nn.ReLU(),
                nn.Conv2d(in_channels=f, out_channels=f*2, kernel_size=(2,2), stride=(2,2), padding=(0,0)), # (3*16, 4*16)
            ),
            nn.Sequential(
                layers.Position_Encoding2d(),
                layers.ResNet_Blocks_Conv2d5x5_Hybrid(f*2, 2, f*2, 1),
                nn.GroupNorm(1, f*2),
                # nn.ReLU(),
                nn.Conv2d(in_channels=f*2, out_channels=f*4, kernel_size=(2,2), stride=(2,2), padding=(0,0)), # (3*8, 4*8)
            ),
            nn.Sequential(
                # layers.Position_Encoding2d(stride=2),
                # nn.GroupNorm(1, f*4),
                # self.discrete_cell,
                layers.ResNet_Blocks_Conv2d5x5_Hybrid(f*4, 2, f*4, 1),
                nn.GroupNorm(1, f*4),
                # nn.ReLU(),
                nn.Conv2d(in_channels=f*4, out_channels=f*8, kernel_size=(2,2), stride=(2,2), padding=(0,0)), # (3*4, 4*4)
            ),
            nn.Sequential(
                # layers.Position_Encoding2d(stride=4),
                layers.ResNet_Blocks_Conv2d5x5_Hybrid(f*8, 2, f*8, 1),
                # nn.GroupNorm(1, f*8),
                # layers.Discrete_Cell2d(f*8, 16, 16, 4, 64),
                nn.GroupNorm(1, f*8),
                # nn.ReLU(),
                nn.Conv2d(in_channels=f*8, out_channels=f*16, kernel_size=(2,2), stride=(2,2), padding=(0,0)), # (3*2, 4*2)
            ),
            nn.Sequential(
                layers.ResNet_Blocks_Conv2d5x5(f*16, 2, f*16, 1),
                nn.GroupNorm(1, f*16),
                # nn.ReLU(),
                nn.Conv2d(in_channels=f*16, out_channels=f*32, kernel_size=(2,2), stride=(2,2), padding=(0,0)), # (3*1, 4*1)
            ),
            nn.Sequential(
                layers.ResNet_Blocks_Conv2d5x5(f*32, 2, f*32, 1),
                nn.GroupNorm(1, f*32),
                # nn.ReLU(),
                nn.Conv2d(in_channels=f*32, out_channels=f*64, kernel_size=(2,2), stride=(2,2), padding=(0,0)),
                layers.ResNet_Blocks_Conv2d5x5(f*64, 2, f*64, 1),
                nn.GroupNorm(1, f*64),
                # nn.ReLU(),
                nn.Conv2d(in_channels=f*64, out_channels=l, kernel_size=(2,2), stride=(2,2), padding=(0,0)),
                nn.GroupNorm(1, l),
                # layers.Discrete_Cell2d(l, 256, 8, 4, 256, beta=0.05),
            )
        ])

        # self.vc2d = layers.Variational_Cell2d(l)
        # self.dc2d = layers.Discrete_Cell2d(l, 64, 64, 4)

    def forward(self, x, stop_at):
        z, mu, logvar, _ = self._forward(x, stop_at)
        return z

    def _forward(self, x:Tensor, stop_at=-1):

        x = self.affine(x)

        residuals = []

        x = torch.concat([x, torch.zeros_like(x)[:,:,:16]], dim=2)

        for i in range(len(self.encoder) if stop_at < 0 else stop_at+1):
            x = self.encoder[i](x)
            residuals.append(x)

        z = x
    
        # z = self.dc2d(x)

        # return z, mu, logvar
        return z, None, None, residuals[:-1]


class MarioDec(nn.Module):
    def __init__(self, input_dim, action_dim, info_dim, latent_dim, encoder:MarioEnc):
        super().__init__()
        c, h, w = input_dim

        l = latent_dim[0]

        self.f = f = 48

        self.in_redims = nn.ModuleList([
            nn.Sequential(
                nn.GroupNorm(1, scale*encoder.f),
                # nn.ReLU(),
                layers.ResNet_Conv2d5x5(scale*encoder.f, 6, scale*f),
                # nn.GroupNorm(1, scale*f),
                # nn.Conv2d(scale*f, scale*f, 1, bias=False),
            ) for scale in [2, 4, 8, 16, 32]
        ])

        self.decoder = nn.ModuleList([
            nn.Sequential(
                nn.GroupNorm(1, l),
                # nn.ReLU(),
                nn.ConvTranspose2d(in_channels=l, out_channels=f*64, kernel_size=(2,2), stride=(2,2), padding=(0,0)),
                layers.ResNet_Blocks_Conv2d5x5(f*64, 2, f*64, 1),
                nn.GroupNorm(1, f*64),
                # nn.ReLU(),
                nn.ConvTranspose2d(in_channels=f*64, out_channels=f*32, kernel_size=(2,2), stride=(2,2), padding=(0,0)),
                layers.ResNet_Blocks_Conv2d5x5(f*32, 2, f*32, 1),
            ),
            nn.Sequential(
                nn.GroupNorm(1, f*32),
                # nn.ReLU(),
                nn.ConvTranspose2d(in_channels=f*32, out_channels=f*16, kernel_size=(2,2), stride=(2,2), padding=(0,0)),
                # layers.Position_Encoding2d(),
                layers.ResNet_Blocks_Conv2d5x5(f*16, 2, f*16, 1),
            ),
            nn.Sequential(
                nn.GroupNorm(1, f*16),
                # nn.ReLU(),
                nn.ConvTranspose2d(in_channels=f*16, out_channels=f*8, kernel_size=(2,2), stride=(2,2), padding=(0,0)),
                # nn.GroupNorm(1, f*8),
                # layers.Discrete_Cell2d(f*8, 16, 16, 4, 64),
                layers.Position_Encoding2d(stride=4),
                layers.ResNet_Blocks_Conv2d5x5_Hybrid(f*8, 2, f*8, 1),
            ),
            nn.Sequential(
                nn.GroupNorm(1, f*8),
                # nn.ReLU(),
                nn.ConvTranspose2d(in_channels=f*8, out_channels=f*4, kernel_size=(2,2), stride=(2,2), padding=(0,0)),
                layers.Position_Encoding2d(stride=2),
                layers.ResNet_Blocks_Conv2d5x5_Hybrid(f*4, 2, f*4, 1),
                # nn.GroupNorm(1, f*4),
                # nn.Conv2d(in_channels=f*4, out_channels=f*4, kernel_size=1, bias=False),
                # discrete_cell,
                # nn.Conv2d(in_channels=f*4, out_channels=f*4, kernel_size=1, bias=False),
            ),
            nn.Sequential(
                nn.GroupNorm(1, f*4),
                # nn.ReLU(),
                nn.ConvTranspose2d(in_channels=f*4, out_channels=f*2, kernel_size=(2,2), stride=(2,2), padding=(0,0)),
                layers.Position_Encoding2d(stride=1),
                layers.ResNet_Blocks_Conv2d5x5_Hybrid(f*2, 2, f*2, 1),
            ),
            nn.Sequential(
                nn.GroupNorm(1, f*2),
                # nn.ReLU(),
                nn.ConvTranspose2d(in_channels=f*2, out_channels=f, kernel_size=(2,2), stride=(2,2), padding=(0,0)),
                layers.ResNet_Blocks_Conv2d5x5(f, 2, f, 1),
                nn.GroupNorm(1, f),
                nn.ReLU(),
                nn.ConvTranspose2d(in_channels=f, out_channels=c, kernel_size=(2,2), stride=(2,2), padding=(0,0)),
                nn.Sigmoid(),
            )
        ])

    def forward(self, z, stop_at=-1):
        return self._forward(z, stop_at=stop_at)[0]

    def _forward(self, z, stop_at=-1):
        if stop_at < 0:
            stop_at = len(self.decoder) - 1

        residuals = []

        if stop_at != len(self.decoder) - 1:
            z = self.in_redims[stop_at](z)

        for i in range(0 if stop_at < 0 else len(self.decoder)-stop_at-1, len(self.decoder)):
            residuals.append(z)
            z = self.decoder[i](z)
        z = z[:,:,:240]
        return z, residuals[1:]



class MarioAEnc(nn.Module):
    def __init__(self, input_dim, action_dim, info_dim, latent_dim, history_dim, verbose=False):
        super().__init__()
        c, h, w = input_dim
        self.input_dim = input_dim
        self.action_dim = action_dim
        self.info_dim = info_dim
        self.latent_dim = latent_dim
        
        self.encoder = MarioEnc(input_dim, action_dim, info_dim, latent_dim)#.half()

        self.decoder = MarioDec(input_dim, action_dim, info_dim, latent_dim, self.encoder)#.half()

        self.train()

        if verbose:
            batch_size = 4
            print("AEnc_test_batch_size", batch_size)


    def forward(self, x, stop_at=-1):
        # assert not torch.any(torch.isnan(x))
        z, _, _, encoder_residuals = self.encoder._forward(x, stop_at)
        # assert not torch.any(torch.isnan(x))
        # if self.training:
        for i,(e,r) in enumerate(zip(encoder_residuals, self.decoder.in_redims)):
            encoder_residuals[i] = r(e)

        y, decoder_residuals = self.decoder._forward(z, stop_at)
        # assert not torch.any(torch.isnan(x))
        decoder_residuals = list(reversed(decoder_residuals))

        return y, z, encoder_residuals, decoder_residuals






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
    
def pad_prepend_zeros(tensor, pad_size, dim):
    """
    Prepend zeros to a tensor along the specified dimension.

    Parameters:
        tensor (torch.Tensor): Input tensor.
        pad_size (int): Number of zeros to prepend.
        dim (int): Dimension along which to pad.

    Returns:
        torch.Tensor: Padded tensor.
    """
    if pad_size == 0:
        return tensor  # No padding needed

    pad_shape = list(tensor.shape)
    pad_shape[dim] = pad_size
    zeros = torch.zeros(pad_shape, dtype=tensor.dtype, device=tensor.device)
    return torch.cat((zeros, tensor), dim=dim)


class StableMixFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, z, shutter):
        # stable positive remainder: expm1(x) but clipped at 0
        rem = torch.expm1(x).clamp_min(0)

        mixed = rem * shutter + z.detach()

        # stable log1p
        out = torch.log1p(mixed.clamp_min(0))

        # save only what backward actually needs
        ctx.save_for_backward(x, shutter, mixed)
        return out

    @staticmethod
    def backward(ctx, grad_output):
        x, shutter, mixed = ctx.saved_tensors

        # derivative of expm1(x).clamp_min(0)
        exp_val = torch.exp(x)

        # derivative of log1p(mixed.clamp_min(0))
        d_log = 1 / (1 + mixed.clamp_min(0))

        # chain rule:
        # rem = expm1(x)
        # mixed = rem * shutter + z
        # d(mixed)/d(x) = shutter * exp(x)
        grad_x = grad_output * d_log * (shutter * exp_val)

        # z was detached → no gradient
        grad_z = None

        # shutter is a scalar control value → no gradient
        grad_shutter = None

        return grad_x, grad_z, grad_shutter


remainder_MixFn = StableMixFn()

# from preact_resnet import PreActResNet50

class MarioNet(nn.Module):
    def __init__(self, input_dim, action_dim, info_dim, reward_dim, latent_dim, history_dim, temporal_window, action_lengths, verbose=False):
        super().__init__()
        self.agent = None
        c, h, w = input_dim
        self.input_dim = input_dim
        self.action_dim = action_dim
        self.info_dim = info_dim
        self.reward_dim = reward_dim
        self.latent_dim = latent_dim

        self.action_lengths = action_lengths
        
        self.time_dim = 128*10

        self.test_error = 0
        self.test_events = 0

        self.train_step = 0
        self.train_step_window = 2000

        self.time_lens = (temporal_window[0], temporal_window[1])

        self.latent_neurons = self.time_dim

        self.output_shapes = None
        
        ### Transformer

        self.input_project_1 = nn.Sequential(
            nn.LayerNorm(latent_dim[0]),
            nn.Linear(latent_dim[0], int(latent_dim[0]/2)),
            nn.LayerNorm(int(latent_dim[0]/2)),
            nn.ReLU(),
            nn.Linear(int(latent_dim[0]/2), self.time_dim),
        )

        self.input_project_2 = nn.Sequential(
            nn.LayerNorm(latent_dim[0]),
            nn.Linear(latent_dim[0], int(latent_dim[0]/2)),
            nn.LayerNorm(int(latent_dim[0]/2)),
            nn.ReLU(),
            nn.Linear(int(latent_dim[0]/2), self.time_dim),
            layers_new.Alpha(0.0),
        )

        self.tconv_base = layers_new.Temporal_Conv_Shell(
            feed_forward=nn.Sequential(
                nn.GroupNorm(1, self.time_dim),
                nn.ReLU(),
                nn.Conv1d(self.time_dim, self.time_dim*2, 2, 1),
                nn.GroupNorm(1, self.time_dim*2),
                nn.ReLU(),
                nn.Conv1d(self.time_dim*2, self.time_dim*4, 2, 2),
                nn.GroupNorm(1, self.time_dim*4),
                nn.ReLU(),
                nn.Conv1d(self.time_dim*4, self.time_dim*1, 1),
            ),
            pad_left=2,
        )

        self.tformer_long = nn.Sequential(
            layers_new.Transformer(self.time_dim,
                [
                    nn.Sequential(
                        nn.Linear(self.time_dim, self.time_dim*1),
                        layers_new.SoLUX(self.time_dim*1, 128),
                        nn.Linear(self.time_dim*1, self.time_dim),
                    )
                for _ in range(5)],
                feed_forward_head=None,
                linear=True,
                linear_ratio=0.4,
                pad_right=False,
                positional_encoder=layers_new.Position_Encoding(max_size=128, apply_pe=False, reverse=False),
            ),
            nn.LayerNorm(self.time_dim),
            nn.Linear(self.time_dim, self.time_dim),
        )

        self.tformer_short = nn.Sequential(
            layers_new.Transformer(self.time_dim,
                [
                    nn.Sequential(
                        nn.Linear(self.time_dim, self.time_dim*1),
                        layers_new.SoLUX(self.time_dim*1, 128),
                        nn.Linear(self.time_dim*1, self.time_dim),
                    )
                for _ in range(8)],
                nn.Sequential(
                    nn.Linear(self.time_dim, self.time_dim*1),
                    layers_new.SoLUX(self.time_dim*1, 128),
                    nn.Linear(self.time_dim*1, self.time_dim),
                ),
                num_heads=int(self.time_dim/64),
                pad_right=True,
                positional_encoder=layers_new.Position_Encoding(max_size=32, apply_pe=False, reverse=False),
            ),
            nn.LayerNorm(self.time_dim),
            nn.Linear(self.time_dim, self.time_dim),
        )
        
        ### Reward Head

        self.out_reward = nn.Sequential(
            layers_new.ResNet_ReZero_Linear(self.time_dim, 6, self.time_dim),
            layers_new.ResNet_Linear(self.time_dim, 2, self.time_dim),
            layers_new.Reinforcement_Head(self.time_dim, self.action_dim, self.reward_dim, -2.0, 2.0),
        )

        ### Inject

        self.rewards_inject = nn.Sequential(
            nn.Linear(self.reward_dim, self.reward_dim*2),
            nn.LayerNorm(self.reward_dim*2),
            nn.Linear(self.reward_dim*2, self.time_dim),
        )

        self.gammas_inject = nn.Sequential(
            nn.Linear(self.reward_dim, self.reward_dim*2),
            nn.LayerNorm(self.reward_dim*2),
            nn.Linear(self.reward_dim*2, self.time_dim),
        )

        self.stationary_tau_inject = nn.Sequential(
            nn.Linear(self.reward_dim, self.reward_dim*2),
            nn.LayerNorm(self.reward_dim*2),
            nn.Linear(self.reward_dim*2, self.time_dim),
        )

        self.stocahstic_tau_inject = nn.Sequential(
            layers_new.Reshape((self.reward_dim,)),
            nn.Linear(self.reward_dim, self.reward_dim*2),
            nn.LayerNorm(self.reward_dim*2),
            nn.Linear(self.reward_dim*2, self.time_dim),
        )

        self.merge_conditions = nn.Sequential(
            layers_new.Balanced_Merge(4),
            nn.LayerNorm(self.time_dim),
        )

        self.merge_beta = nn.Sequential(
            nn.Linear(self.time_dim, self.time_dim),
            layers_new.Alpha(0.0),
        )

        self.merge_gamma = nn.Sequential(
            nn.Linear(self.time_dim, self.time_dim),
            nn.Tanh(),
            layers_new.Alpha(0.0),
        )

        ### Future Heads

        self.out_future = nn.Sequential(
            layers_new.ResNet_ReZero_Linear(self.time_dim, 8, self.time_dim),
            layers_new.ResNet_Linear(self.time_dim, 2, self.time_dim),
            layers_new.Reinforcement_Head(self.time_dim, self.action_dim, self.reward_dim, -4.0, 1.0),
        )

        self.out_q_softplus = layers_new.SoftplusW(self.reward_dim, 3, -0.02)

        self.train()

        if verbose:
            print("latent_dim", latent_dim)

            batch_size = 5

            x1 = torch.zeros((batch_size,)+self.latent_dim, dtype=torch.float)
            x2 = torch.zeros((batch_size, reward_dim), dtype=torch.float)
            x3 = torch.zeros((batch_size, reward_dim), dtype=torch.float)
            x4 = torch.zeros((batch_size, reward_dim), dtype=torch.float)
            x5 = torch.zeros((batch_size,), dtype=torch.float)
            
            y = self(x1, x2, x3, x4, x5, None)[0]
            print('x1.shape, x2.shape, y.shape', x1.shape, x2.shape, x3.shape, x4.shape, y.shape)

    def forward(self, state, rewards, gammas, stationary_tau, self_rank, time, shutter=1, beta=1.0, replicates=1, sd_ratio=1.0, top=1, stochastic_tau=False, gt_reward=None, gt_action=None):
        # ---- Setup ----
        if time is None:
            time = [None]

        dtype = self.input_project_1[0].weight.dtype
        device = state.device

        shutter = torch.tensor(shutter, device=device, dtype=dtype)

        rewards = rewards.to(dtype=dtype).contiguous()
        gammas = gammas.to(dtype=dtype).contiguous()
        stationary_tau = stationary_tau.to(dtype=dtype).contiguous()

        x = state.to(dtype=dtype).contiguous()
        self_rank = self_rank.reshape((x.size(0), 1)).to(dtype=dtype).contiguous()

        # ---- Tau selection ----
        if stochastic_tau:
            stochastic_tau = torch.rand(
                (x.size(0), 1, self.reward_dim),
                dtype=dtype,
                device=device
            )
        else:
            stochastic_tau = stationary_tau.unsqueeze(1)

        # ---- Input projection ----
        _x = x.reshape(-1, self.latent_dim[0])
        x = self.input_project_1(_x)

        # ---- Time buffer update ----
        if time[0] is None:
            t0 = x.unsqueeze(1)
            time[0] = torch.cat([torch.zeros_like(t0)] * (self.time_lens[1] - 1) + [t0], dim=1)
        else:
            time[0] = torch.cat([time[0], x.unsqueeze(1).to(time[0].dtype)], dim=1)

        long_time = time[0] = time[0][:, -self.time_lens[1]:].to(dtype=dtype)

        # ---- Early exit if insufficient history ----
        if self.output_shapes is not None and long_time.shape[1] < self.time_lens[0]:
            ret = [
                torch.rand((x.shape[0],) + s[1:], device=device, dtype=dtype) * 0.01
                if s is not None else None
                for s in self.output_shapes
            ]
            ret[1] = time
            return ret

        # ---- Temporal convolution ----
        long_time = self.tconv_base(long_time) + long_time[:, (long_time.size(1) + 1) % 2 :: 2]

        pad_len = int(self.time_lens[1] / 2) - long_time.size(1)
        if pad_len > 0:
            pad = torch.zeros((long_time.size(0), pad_len, self.time_dim), device=device)
            long_time = torch.cat([pad, long_time], dim=1)

        # ---- Long transformer ----
        short_time = self.tformer_long(long_time)[:, -self.time_lens[0]:] + long_time[:, -self.time_lens[0]:]

        # ---- Short transformer ----
        x = self.tformer_short(short_time) + self.input_project_2(_x)

        # ---- Reward head ----
        reward = torch.sigmoid(self.out_reward(x))

        # ---- Condition injection ----
        inj_r = self.rewards_inject(rewards)
        inj_g = self.gammas_inject(gammas)
        inj_t = self.stationary_tau_inject(stationary_tau)
        inj_tau = self.stocahstic_tau_inject(stochastic_tau)

        conds = self.merge_conditions([inj_r, inj_g, inj_t, inj_tau])
        x = (1 + self.merge_gamma(conds)) * x + self.merge_beta(conds)

        mu, logvar = [], []

        # ---- Future Q ----
        q = self.out_future(x)

        q = self.out_q_softplus(q)

        rem = 0 * q.detach()

        with torch.no_grad():
            self.action_lengths = self.action_lengths.to(device=device, dtype=dtype)
            _reward = reward.clone().detach() * self.action_lengths
            if gt_reward is not None and gt_action is not None:
                _reward[np.arange(reward.shape[0]), gt_action.to(torch.int64)] = gt_reward

        # ---- Remainder mixing ----
        rem = remainder_MixFn.apply(rem, _reward, shutter)
        q = remainder_MixFn.apply(q, _reward, shutter)
        priors = torch.ones_like(q) / self.action_dim

        ret = (q.float(), time, reward.float(), priors.float(), rem.float(), None, mu, logvar, stochastic_tau)

        if self.output_shapes is None:
            self.output_shapes = [r.size() if hasattr(r, "size") else None for r in ret]

        return ret

    def advance_history(self, state, time=None):
        """
        Append one real-trajectory frame to the temporal buffer.

        Runs only input_project_1 — no transformers, no conditioning, no heads.
        Valid because the buffer stores pre-conditioning projections, so its
        contents don't depend on rewards/gammas/tau.

        state: (1, latent_dim[0])   time: [tensor] or None
        returns: [tensor] of shape (1, <=time_lens[1], time_dim)
        """
        with torch.no_grad():
            dtype = self.input_project_1[0].weight.dtype
            x = self.input_project_1(
                state.to(dtype=dtype).reshape(-1, self.latent_dim[0]).contiguous()
            )

            if time is None or time[0] is None:
                t0 = x.unsqueeze(1)
                return [torch.cat(
                    [torch.zeros_like(t0)] * (self.time_lens[1] - 1) + [t0], dim=1
                )]

            time[0] = torch.cat(
                [time[0], x.unsqueeze(1).to(time[0].dtype)], dim=1
            )[:, -self.time_lens[1]:]
            return time



class DeepQLearner(nn.Module):
    def __init__(self, input_dim, action_dim, info_dim, reward_dim,
                 latent_dim, history_dim, num_historic_models, history_len,
                 temporal_window, levels, action_lengths, training=True, device=None):
        super().__init__()

        self.is_training = training

        self.num_historic_models, self.history_len = num_historic_models, history_len
        self.historic_performance = [deque([0], maxlen=self.history_len) for _ in range(self.num_historic_models)]
        self.learning_performance = deque([0], maxlen=self.history_len)

        self.historic_episode_performances = [[] for _ in range(self.num_historic_models)]
        self.learning_episode_performance = []

        # Always CPU, float64
        self.running_weights_dict: dict[str, torch.Tensor] = {}

        self.levels = levels
        self.times_synced = 0
        self.best_historic = 0
        self.encoder_synced = None

        self.input_dim  = input_dim
        self.action_dim = action_dim
        self.info_dim   = info_dim
        self.latent_dim = latent_dim
        self.history_dim = history_dim

        # Single device, both models live here in float32
        device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device is None else device)
        self.training_device = device
        self.target_device   = device
        self.target_dtype    = torch.float32

        _learning = MarioNet(input_dim, action_dim, info_dim, reward_dim, latent_dim, history_dim, temporal_window, action_lengths, verbose=True).to(self.training_device).to(torch.float32)
        _target = MarioNet(input_dim, action_dim, info_dim, reward_dim, latent_dim, history_dim, temporal_window, action_lengths, verbose=True).to(self.training_device).to(torch.float32)
        _auto_encoder = MarioAEnc(input_dim, action_dim, info_dim, latent_dim, history_dim, verbose=True).to(self.training_device).to(torch.float32)

        _target.load_state_dict(_learning.state_dict())

        self.models = nn.ModuleDict({
            "learning": _learning,
            "target":   _target,
            "auto_encoder": _auto_encoder,
        })

        self.encoder_synced = False

        self.models["learning"].train()
        self.models["auto_encoder"].train()

        for p in self.models["target"].parameters():
            p.requires_grad = False
        self.models["target"].eval()

    def sync_target(self, model, beta=0.001):

        sdT = self.models["target"].state_dict() # GPU float32
        sdO = self.models["learning"].state_dict() # GPU float32

        beta = float(beta)

        for key in sdT:

            # Initialize running weights (CPU float64)
            if key not in self.running_weights_dict:
                self.running_weights_dict[key] = sdT[key].detach().cpu().double()

            # EMA update in float64 on CPU
            old = self.running_weights_dict[key]
            new = sdO[key].detach().cpu().double()
            self.running_weights_dict[key] = old * (1 - beta) + new * beta

            # Load back into target model as float32 on GPU
            sdT[key] = self.running_weights_dict[key].float().to(self.target_device)

        # Load updated weights into target model
        self.models["target"].load_state_dict(sdT)

        self.times_synced += 1
        self.models["target"].train_step = self.times_synced
        self.models["learning"].train_step = self.times_synced


    # def initialize_model(self, state_dict, strict=False):
    #     self.load_state_dict(state_dict, strict=strict)

    #     # After loading, rebuild running_weights_dict in float64 on CPU
    #     sdT = self.models["target"].state_dict()
    #     self.running_weights_dict = {key: sdT[key].detach().cpu().double() for key in sdT}


    def forward(self, input, model: str):
        assert (len(input) <= 2 and ("encoder" in model or "advance_history" in model)) or len(input) in [6, 9]

        if len(input) == 6:
            input.append(1)

        # Always work in float32
        input = [i.float() if isinstance(i, torch.Tensor) else i for i in input]

        if model == "learning":
            input = [i.to(self.training_device) if isinstance(i, torch.Tensor) else i for i in input]
            return self.models["learning"](
                input[0], input[1], input[2], input[3], input[4], input[5],
                shutter=input[6], beta=1.0, replicates=1, stochastic_tau=True, gt_reward=input[7], gt_action=input[8],
            )

        elif model == "target":
            # Target already lives on target_device in float32
            input = [i.to(self.target_device).to(dtype=self.target_dtype) if isinstance(i, torch.Tensor) else i
                     for i in input]
            r = self.models["target"](
                input[0], input[1], input[2], input[3], input[4], input[5],
                shutter=input[6], beta=1.0, replicates=1,
            )
            # Bring outputs back to training_device for consistency
            return [ri.to(self.training_device).float() if isinstance(ri, torch.Tensor) else ri for ri in r]

        elif model == "act":
            input = [i.to(self.target_device).to(dtype=self.target_dtype) if isinstance(i, torch.Tensor) else i
                     for i in input]
            r = self.models["target"](
                input[0], input[1], input[2], input[3], input[4], input[5],
                shutter=input[6], beta=1.0, replicates=128, sd_ratio=0.6, top=64
            )
            return [ri.to(self.training_device).float() if isinstance(ri, torch.Tensor) else ri for ri in r]

        elif model == "act_learning":
            input = [i.to(self.training_device) if isinstance(i, torch.Tensor) else i for i in input]
            return self.models["learning"](
                input[0], input[1], input[2], input[3], input[4], input[5],
                shutter=input[6], beta=1.0, replicates=128, sd_ratio=0.6, top=64
            )

        elif model == "encoder":
            # Autoencoder encoder lives on training_device
            input = [i.to(self.training_device) if isinstance(i, torch.Tensor) else i for i in input]
            x = self.models["auto_encoder"].encoder(*input)[0]
            return x

        elif model == "advance_history":
            input = [i.to(self.target_device).to(dtype=self.target_dtype)
                     if isinstance(i, torch.Tensor) else i for i in input]
            return self.models["target"].advance_history(input[0], input[1])

        else:
            raise ValueError(f"Unknown model mode: {model}")




            


