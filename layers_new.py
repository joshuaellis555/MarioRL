import torch
from torch import nn
import torch.nn.functional as F
import numpy as np

import math

from torch import Tensor
from typing import Optional, Tuple, List

from functools import reduce

from copy import deepcopy


import torch
import torch.nn as nn


### UTILITIES ###

def set_moe_recursive(root_module:nn.Module, epsilon:float, visited=None):
    """
    Recursively search through a module and all its submodules,
    including ModuleList, ModuleDict, Sequential, and arbitrary
    nested attributes, and set .epsilon on every LinearMoE.
    """

    # Initialize visited set on first call
    if visited is None:
        visited = set()

    # Prevent infinite recursion in case of graph-like module structures
    module_id = id(root_module)
    if module_id in visited:
        return
    visited.add(module_id)

    # --- Case 1: If this module itself is an LinearMoE ---
    if hasattr(root_module, "epsilon"):
        root_module.epsilon = epsilon

    # --- Case 2: Recurse into attributes stored in __dict__ ---
    for attr_name, attr_value in root_module.__dict__.items():

        # Direct submodule
        if isinstance(attr_value, nn.Module):
            set_moe_recursive(attr_value, epsilon, visited)

        # Containers: list, tuple
        elif isinstance(attr_value, (list, tuple)):
            for item in attr_value:
                if isinstance(item, nn.Module):
                    set_moe_recursive(item, epsilon, visited)

        # Containers: dict
        elif isinstance(attr_value, dict):
            for item in attr_value.values():
                if isinstance(item, nn.Module):
                    set_moe_recursive(item, epsilon, visited)

    # --- Case 3: Recurse into PyTorch-registered children ---
    # This catches modules stored in internal PyTorch structures
    for child in root_module.children():
        set_moe_recursive(child, epsilon, visited)


def collect_moe_load_balance_loss(model, alpha=1.0, return_list=False):
    """
    Recursively collects load-balancing losses from all LinearMoE layers.

    Args:
        model: nn.Module (your full network)
        alpha: scaling factor for each MoE layer's loss
        return_list: if True, return list of (layer, loss) instead of sum

    Returns:
        total_loss (scalar) or list of (layer, loss)
    """
    losses = []

    for module in model.modules():
        if isinstance(module, LinearMoE):
            if module.last_weights is not None:
                lb = module.load_balance_loss() * alpha
                losses.append((module, lb))

    # sum all losses into a single scalar
    if len(losses) == 0:
        return torch.tensor(0.0, device=next(model.parameters()).device)

    loss = sum(lb for _, lb in losses)
    if return_list:
        return loss, losses
    return loss


def collect_all_expert_usage(model, aggregate=True):
    usages = []
    for module in model.modules():
        if isinstance(module, LinearMoE):
            u = module.get_expert_usage(aggregate=aggregate)
            if u is not None:
                usages.append((module, u))
    return usages



### BASIC BLOCKS ###

class Reshape(nn.Module):
    def __init__(self, shape, last_dim=False) -> None:
        super().__init__()
        self.shape = shape
        self.last_dim = last_dim

    def forward(self, x:Tensor):
        if self.last_dim:
            return x.reshape(x.shape[:-1]+self.shape)
        else:
            return x.reshape(x.shape[:1]+self.shape)


### CONV_BLOCKS ###

class ResNet_Blocks_Conv2dDil3(nn.Module):
    def __init__(self, input_dim, cells_per_block, latent_dim, num_blocks, output_dim=None, dropout=None):
        super().__init__()

        self.num_blocks = num_blocks

        if output_dim is None:
            output_dim = latent_dim

        self.redim = nn.Sequential(
            nn.Conv2d(input_dim, output_dim, 1),
        ) if input_dim < output_dim else nn.Sequential(
            nn.Conv2d(input_dim, output_dim, 1),
        ) if input_dim > output_dim else nn.Identity()

        self.redim_latent = nn.Sequential(
            nn.Conv2d(input_dim, latent_dim, 1),
        ) if input_dim < latent_dim else nn.Sequential(
            nn.Conv2d(input_dim, latent_dim, 1),
        ) if input_dim > latent_dim else nn.Identity()

        self.redim_output = nn.Sequential(
            nn.Conv2d(latent_dim, output_dim, 1),
        ) if latent_dim < output_dim else nn.Sequential(
            nn.Conv2d(latent_dim, output_dim, 1),
        ) if latent_dim > output_dim else nn.Identity()

        self.blocks = nn.ModuleList()

        for _ in range(num_blocks):
            self.blocks.append(
                ResNet_Conv2dDil3(latent_dim, cells_per_block, latent_dim, dropout=dropout)
            )

        self.merge = nn.ParameterList([
            nn.Parameter(torch.tensor(1, dtype=torch.float),requires_grad = True) for _ in range(num_blocks)
        ]) 


    def forward(self, input):
        x = self.redim_latent(input)
        
        for i in range(self.num_blocks-1):
            _x = self.blocks[i](x)
            x = (x + _x) * self.merge[i]

        return (self.redim(input) + self.redim_output(self.blocks[-1](x))) * self.merge[-1]
    

class ResNet_Blocks_Conv2dDil2(nn.Module):
    def __init__(self, input_dim, cells_per_block, latent_dim, num_blocks, output_dim=None, dropout=None):
        super().__init__()

        self.num_blocks = num_blocks

        if output_dim is None:
            output_dim = latent_dim

        self.redim = nn.Sequential(
            nn.Conv2d(input_dim, output_dim, 1),
        ) if input_dim < output_dim else nn.Sequential(
            nn.Conv2d(input_dim, output_dim, 1),
        ) if input_dim > output_dim else nn.Identity()

        self.redim_latent = nn.Sequential(
            nn.Conv2d(input_dim, latent_dim, 1),
        ) if input_dim < latent_dim else nn.Sequential(
            nn.Conv2d(input_dim, latent_dim, 1),
        ) if input_dim > latent_dim else nn.Identity()

        self.redim_output = nn.Sequential(
            nn.Conv2d(latent_dim, output_dim, 1),
        ) if latent_dim < output_dim else nn.Sequential(
            nn.Conv2d(latent_dim, output_dim, 1),
        ) if latent_dim > output_dim else nn.Identity()

        self.blocks = nn.ModuleList()

        for _ in range(num_blocks):
            self.blocks.append(
                ResNet_Conv2dDil2(latent_dim, cells_per_block, latent_dim, dropout=dropout)
            )

        self.merge = nn.ParameterList([
            nn.Parameter(torch.tensor(1, dtype=torch.float),requires_grad = True) for _ in range(num_blocks)
        ]) 


    def forward(self, input):
        x = self.redim_latent(input)
        
        for i in range(self.num_blocks-1):
            _x = self.blocks[i](x)
            x = (x + _x) * self.merge[i]

        return (self.redim(input) + self.redim_output(self.blocks[-1](x))) * self.merge[-1]


class ResNet_Blocks_Conv2d1x1(nn.Module):
    def __init__(self, input_dim, cells_per_block, latent_dim, num_blocks, output_dim=None, dropout=None):
        super().__init__()

        self.num_blocks = num_blocks

        if output_dim is None:
            output_dim = latent_dim

        self.redim = nn.Sequential(
            nn.Conv2d(input_dim, output_dim, 1),
        ) if input_dim < output_dim else nn.Sequential(
            nn.Conv2d(input_dim, output_dim, 1),
        ) if input_dim > output_dim else nn.Identity()

        self.redim_latent = nn.Sequential(
            nn.Conv2d(input_dim, latent_dim, 1),
        ) if input_dim < latent_dim else nn.Sequential(
            nn.Conv2d(input_dim, latent_dim, 1),
        ) if input_dim > latent_dim else nn.Identity()

        self.redim_output = nn.Sequential(
            nn.Conv2d(latent_dim, output_dim, 1),
        ) if latent_dim < output_dim else nn.Sequential(
            nn.Conv2d(latent_dim, output_dim, 1),
        ) if latent_dim > output_dim else nn.Identity()

        self.blocks = nn.ModuleList()

        for _ in range(num_blocks):
            self.blocks.append(
                ResNet_Conv2d1x1(latent_dim, cells_per_block, latent_dim, dropout=dropout)
            )

        self.merge = nn.ParameterList([
            nn.Parameter(torch.tensor(1, dtype=torch.float),requires_grad = True) for _ in range(num_blocks)
        ]) 


    def forward(self, input):
        x = self.redim_latent(input)
        
        for i in range(self.num_blocks-1):
            _x = self.blocks[i](x)
            x = (x + _x) * self.merge[i]

        return (self.redim(input) + self.redim_output(self.blocks[-1](x))) * self.merge[-1]


class ResNet_Blocks_Conv2d5x5(nn.Module):
    def __init__(self, input_dim, cells_per_block, latent_dim, num_blocks, output_dim=None, dropout=None):
        super().__init__()

        self.num_blocks = num_blocks

        if output_dim is None:
            output_dim = latent_dim

        self.redim = nn.Sequential(
            nn.Conv2d(input_dim, output_dim, 1),
        ) if input_dim < output_dim else nn.Sequential(
            nn.Conv2d(input_dim, output_dim, 1),
        ) if input_dim > output_dim else nn.Identity()

        self.redim_latent = nn.Sequential(
            nn.Conv2d(input_dim, latent_dim, 1),
        ) if input_dim < latent_dim else nn.Sequential(
            nn.Conv2d(input_dim, latent_dim, 1),
        ) if input_dim > latent_dim else nn.Identity()

        self.redim_output = nn.Sequential(
            nn.Conv2d(latent_dim, output_dim, 1),
        ) if latent_dim < output_dim else nn.Sequential(
            nn.Conv2d(latent_dim, output_dim, 1),
        ) if latent_dim > output_dim else nn.Identity()

        self.blocks = nn.ModuleList()

        for _ in range(num_blocks):
            self.blocks.append(
                ResNet_Conv2d5x5(latent_dim, cells_per_block, latent_dim, dropout=dropout)
            )

        self.merge = nn.ParameterList([
            nn.Parameter(torch.tensor(1, dtype=torch.float),requires_grad = True) for _ in range(num_blocks)
        ]) 


    def forward(self, input):
        x = self.redim_latent(input)
        
        for i in range(self.num_blocks-1):
            _x = self.blocks[i](x)
            x = (x + _x) * self.merge[i]

        return (self.redim(input) + self.redim_output(self.blocks[-1](x))) * self.merge[-1]
    

class ResNet_Blocks_Conv2d3x3(nn.Module):
    def __init__(self, input_dim, cells_per_block, latent_dim, num_blocks, output_dim=None, dropout=None):
        super().__init__()

        self.num_blocks = num_blocks

        if output_dim is None:
            output_dim = latent_dim

        self.redim = nn.Sequential(
            nn.Conv2d(input_dim, output_dim, 1),
        ) if input_dim < output_dim else nn.Sequential(
            nn.Conv2d(input_dim, output_dim, 1),
        ) if input_dim > output_dim else nn.Identity()

        self.redim_latent = nn.Sequential(
            nn.Conv2d(input_dim, latent_dim, 1),
        ) if input_dim < latent_dim else nn.Sequential(
            nn.Conv2d(input_dim, latent_dim, 1),
        ) if input_dim > latent_dim else nn.Identity()

        self.redim_output = nn.Sequential(
            nn.Conv2d(latent_dim, output_dim, 1),
        ) if latent_dim < output_dim else nn.Sequential(
            nn.Conv2d(latent_dim, output_dim, 1),
        ) if latent_dim > output_dim else nn.Identity()

        self.blocks = nn.ModuleList()

        for _ in range(num_blocks):
            self.blocks.append(
                ResNet_Conv2d3x3(latent_dim, cells_per_block, latent_dim, dropout=dropout)
            )

        self.merge = nn.ParameterList([
            nn.Parameter(torch.tensor(1, dtype=torch.float),requires_grad = True) for _ in range(num_blocks)
        ]) 


    def forward(self, input):
        x = self.redim_latent(input)
        
        for i in range(self.num_blocks-1):
            _x = self.blocks[i](x)
            x = (x + _x) * self.merge[i]

        return (self.redim(input) + self.redim_output(self.blocks[-1](x))) * self.merge[-1]
    

class ResNet_Blocks_Conv2d5x5_Hybrid(nn.Module):
    def __init__(self, input_dim, cells_per_block, latent_dim, num_blocks, output_dim=None, dropout=None):
        super().__init__()

        self.num_blocks = num_blocks

        if output_dim is None:
            output_dim = latent_dim

        self.redim = nn.Sequential(
            nn.Conv2d(input_dim, output_dim, 1),
        ) if input_dim < output_dim else nn.Sequential(
            nn.Conv2d(input_dim, output_dim, 1),
        ) if input_dim > output_dim else nn.Identity()

        self.redim_latent = nn.Sequential(
            nn.Conv2d(input_dim, latent_dim, 1),
        ) if input_dim < latent_dim else nn.Sequential(
            nn.Conv2d(input_dim, latent_dim, 1),
        ) if input_dim > latent_dim else nn.Identity()

        self.redim_output = nn.Sequential(
            nn.Conv2d(latent_dim, output_dim, 1),
        ) if latent_dim < output_dim else nn.Sequential(
            nn.Conv2d(latent_dim, output_dim, 1),
        ) if latent_dim > output_dim else nn.Identity()

        self.blocks = nn.ModuleList()

        for _ in range(num_blocks):
            self.blocks.append(
                ResNet_Conv2d5x5_Hybrid(latent_dim, cells_per_block, latent_dim, dropout=dropout)
            )

        self.merge = nn.ParameterList([
            nn.Parameter(torch.tensor(1, dtype=torch.float),requires_grad = True) for _ in range(num_blocks)
        ]) 


    def forward(self, input):
        x = self.redim_latent(input)
        
        for i in range(self.num_blocks-1):
            _x = self.blocks[i](x)
            x = (x + _x) * self.merge[i]

        return (self.redim(input) + self.redim_output(self.blocks[-1](x))) * self.merge[-1]
    

class ResNet_Blocks_Conv2d_Spatial_Attn(nn.Module):
    def __init__(self, input_dim, cells_per_block, latent_dim, num_blocks, output_dim=None, dropout=None):
        super().__init__()

        self.num_blocks = num_blocks

        if output_dim is None:
            output_dim = latent_dim

        self.redim = nn.Sequential(
            nn.Conv2d(input_dim, output_dim, 1),
        ) if input_dim < output_dim else nn.Sequential(
            nn.Conv2d(input_dim, output_dim, 1),
        ) if input_dim > output_dim else nn.Identity()

        self.redim_latent = nn.Sequential(
            nn.Conv2d(input_dim, latent_dim, 1),
        ) if input_dim < latent_dim else nn.Sequential(
            nn.Conv2d(input_dim, latent_dim, 1),
        ) if input_dim > latent_dim else nn.Identity()

        self.redim_output = nn.Sequential(
            nn.Conv2d(latent_dim, output_dim, 1),
        ) if latent_dim < output_dim else nn.Sequential(
            nn.Conv2d(latent_dim, output_dim, 1),
        ) if latent_dim > output_dim else nn.Identity()

        self.blocks = nn.ModuleList()

        for _ in range(num_blocks):
            self.blocks.append(
                ResNet_Conv2d_Spatial_Attn(latent_dim, cells_per_block, latent_dim, dropout=dropout)
            )

        self.merge = nn.ParameterList([
            nn.Parameter(torch.tensor(1, dtype=torch.float),requires_grad = True) for _ in range(num_blocks)
        ]) 


    def forward(self, input):
        x = self.redim_latent(input)
        
        for i in range(self.num_blocks-1):
            _x = self.blocks[i](x)
            x = (x + _x) * self.merge[i]

        return (self.redim(input) + self.redim_output(self.blocks[-1](x))) * self.merge[-1]
    

class ResNet_Blocks_Videoformer(nn.Module):
    def __init__(self, latent_dim, cells_per_block, num_blocks, num_heads, dropout=None):
        super().__init__()

        self.num_blocks = num_blocks

        self.blocks = nn.ModuleList()

        for _ in range(num_blocks):
            self.blocks.append(
                ResNet_Videoformer(latent_dim, cells_per_block, num_heads, dropout)
            )

        # for _ in range(num_blocks):
        #     self.blocks.append(
        #         ResNet_Videoformer(latent_dim, cells_per_block, num_heads, dropout, True)
        #     )

        self.merge = nn.ParameterList([
            nn.Parameter(torch.tensor(1, dtype=torch.float),requires_grad = True) for _ in range(num_blocks)
        ]) 


    def forward(self, x):
        
        for i in range(self.num_blocks):
            _x = self.blocks[i](x)
            x = (x + _x) * self.merge[i]

        return x
    

class ResNet_Blocks_Linear(nn.Module):
    def __init__(self, input_dim, cells_per_block, latent_dim, num_blocks, output_dim=None, dropout=None):
        super().__init__()

        self.num_blocks = num_blocks

        if output_dim is None:
            output_dim = latent_dim

        self.redim = nn.Sequential(
            nn.Linear(input_dim, output_dim),
        ) if input_dim < output_dim else nn.Sequential(
            nn.Linear(input_dim, output_dim),
        ) if input_dim > output_dim else nn.Identity()

        self.redim_latent = nn.Sequential(
            nn.Linear(input_dim, latent_dim),
        ) if input_dim < latent_dim else nn.Sequential(
            nn.Linear(input_dim, latent_dim),
        ) if input_dim > latent_dim else nn.Identity()

        self.redim_output = nn.Sequential(
            nn.Linear(latent_dim, output_dim),
        ) if latent_dim < output_dim else nn.Sequential(
            nn.Linear(latent_dim, output_dim),
        ) if latent_dim > output_dim else nn.Identity()

        self.blocks = nn.ModuleList()

        for _ in range(num_blocks):
            self.blocks.append(
                ResNet_Linear(latent_dim, cells_per_block, latent_dim, dropout=dropout)
            )

        self.merge = nn.ParameterList([
            nn.Parameter(torch.tensor(1, dtype=torch.float),requires_grad = True) for _ in range(num_blocks)
        ]) 


    def forward(self, input):
        x = self.redim_latent(input)
        
        for i in range(self.num_blocks-1):
            _x = self.blocks[i](x)
            x = (x + _x) * self.merge[i]

        return (self.redim(input) + self.redim_output(self.blocks[-1](x))) * self.merge[-1]
    

class ResNet_Blocks_ReZero_Linear(nn.Module):
    def __init__(self, input_dim, cells_per_block, latent_dim, num_blocks, output_dim=None, dropout=None):
        super().__init__()

        self.num_blocks = num_blocks

        if output_dim is None:
            output_dim = latent_dim

        self.redim = nn.Linear(input_dim, output_dim) if input_dim != output_dim else nn.Identity()

        self.redim_latent = nn.Linear(input_dim, latent_dim) if input_dim != latent_dim else nn.Identity()

        self.redim_output = nn.Linear(latent_dim, output_dim) if latent_dim != output_dim else nn.Identity()

        self.blocks = nn.ModuleList()

        for _ in range(num_blocks):
            self.blocks.append(
                ResNet_ReZero_Linear(latent_dim, cells_per_block, latent_dim, dropout=dropout)
            )

        self.merge = nn.ParameterList([
            nn.Parameter(torch.tensor(1, dtype=torch.float),requires_grad = True) for _ in range(num_blocks)
        ]) 


    def forward(self, input):
        x = self.redim_latent(input)
        
        for i in range(self.num_blocks-1):
            _x = self.blocks[i](x)
            x = (x + _x) * self.merge[i]

        return (self.redim(input) + self.redim_output(self.blocks[-1](x))) * self.merge[-1]
    

class ResNet_Blocks_LinearMoE(nn.Module):
    def __init__(self, input_dim, cells_per_block, latent_dim, num_blocks, num_experts=16, num_groups=2, gate_rank=32, expert_rank=32, output_dim=None, dropout=None):
        super().__init__()

        self.num_blocks = num_blocks

        if output_dim is None:
            output_dim = latent_dim

        self.redim = nn.Sequential(
            nn.Linear(input_dim, output_dim),
        ) if input_dim > output_dim else nn.Sequential(
            nn.Linear(input_dim, output_dim),
        ) if input_dim < output_dim else nn.Identity()

        self.redim_latent = nn.Sequential(
            nn.Linear(input_dim, latent_dim),
        ) if input_dim > latent_dim else nn.Sequential(
            nn.Linear(input_dim, latent_dim),
        ) if input_dim < latent_dim else nn.Identity()

        self.redim_output = nn.Sequential(
            nn.Linear(latent_dim, output_dim),
        ) if latent_dim > output_dim else nn.Sequential(
            nn.Linear(latent_dim, output_dim),
        ) if latent_dim < output_dim else nn.Identity()

        self.blocks = nn.ModuleList()

        for _ in range(num_blocks):
            self.blocks.append(
                ResNet_LinearMoE(latent_dim, cells_per_block, latent_dim, num_experts=num_experts, num_groups=num_groups, gate_rank=gate_rank, expert_rank=expert_rank, dropout=dropout)
            )

        self.merge = nn.ParameterList([
            nn.Parameter(torch.tensor(1, dtype=torch.float),requires_grad = True) for _ in range(num_blocks)
        ]) 


    def forward(self, input):
        x = self.redim_latent(input)
        
        for i in range(self.num_blocks-1):
            _x = self.blocks[i](x)
            x = (x + _x) * self.merge[i]

        return (self.redim(input) + self.redim_output(self.blocks[-1](x))) * self.merge[-1]


### CONV ###

class ResNet_Conv2dDil3(nn.Module):
    def __init__(self, input_dim, cells_per_block, latent_dim, dropout=0.0):
        super().__init__()

        self.cells_per_block = cells_per_block
        self.bottleneck_dim = int(latent_dim/4)

        self.cells = nn.ModuleList()

        self.redim = nn.Sequential(
            nn.Conv2d(input_dim, latent_dim, 1),
        ) if input_dim < latent_dim else nn.Sequential(
            nn.Conv2d(input_dim, latent_dim, 1),
        ) if input_dim > latent_dim else nn.Identity()

        self.dropout = dropout

        for _ in range(cells_per_block):
            self.cells.append( nn.Sequential(
                nn.GroupNorm(1, latent_dim),
                nn.Dropout2d(dropout) if dropout is not None else nn.Identity(),
                nn.ReLU(),
                nn.Conv2d(latent_dim, self.bottleneck_dim, 1, bias=False),

                nn.GroupNorm(1, self.bottleneck_dim),
                nn.Dropout2d(dropout) if dropout is not None else nn.Identity(),
                nn.ReLU(),
                nn.Conv2d(self.bottleneck_dim, self.bottleneck_dim, 3, 1, 1, 1, bias=False),

                nn.GroupNorm(1, self.bottleneck_dim),
                nn.Dropout2d(dropout) if dropout is not None else nn.Identity(),
                nn.ReLU(),
                nn.Conv2d(self.bottleneck_dim, self.bottleneck_dim, 3, 1, 2, 2, bias=False),

                nn.GroupNorm(1, self.bottleneck_dim),
                nn.Dropout2d(dropout) if dropout is not None else nn.Identity(),
                nn.ReLU(),
                nn.Conv2d(self.bottleneck_dim, self.bottleneck_dim, 3, 1, 3, 3, bias=False),

                nn.GroupNorm(1, self.bottleneck_dim),
                nn.Dropout2d(dropout) if dropout is not None else nn.Identity(),
                nn.ReLU(),
                nn.Conv2d(self.bottleneck_dim, latent_dim, 1, bias=False),
            ) )

        self.merge = nn.ParameterList([
            nn.Parameter(torch.tensor(1, dtype=torch.float),requires_grad = True) for _ in range(cells_per_block)
        ]) 


    def forward(self, input):
        x = self.redim(input)
        
        for i in range(self.cells_per_block):
            _x = self.cells[i](x)
            x = (x + _x) * self.merge[i]

        return x

class ResNet_Conv2dDil2(nn.Module):
    def __init__(self, input_dim, cells_per_block, latent_dim, dropout=0.0):
        super().__init__()

        self.cells_per_block = cells_per_block
        self.bottleneck_dim = int(latent_dim/4)

        self.cells = nn.ModuleList()

        self.redim = nn.Sequential(
            nn.Conv2d(input_dim, latent_dim, 1),
        ) if input_dim < latent_dim else nn.Sequential(
            nn.Conv2d(input_dim, latent_dim, 1),
        ) if input_dim > latent_dim else nn.Identity()

        self.dropout = dropout

        for _ in range(cells_per_block):
            self.cells.append( nn.Sequential(
                nn.GroupNorm(1, latent_dim),
                nn.Dropout2d(dropout) if dropout is not None else nn.Identity(),
                nn.ReLU(),
                nn.Conv2d(latent_dim, self.bottleneck_dim, 1, bias=False),

                nn.GroupNorm(1, self.bottleneck_dim),
                nn.Dropout2d(dropout) if dropout is not None else nn.Identity(),
                nn.ReLU(),
                nn.Conv2d(self.bottleneck_dim, self.bottleneck_dim, 3, 1, 1, 1, bias=False),

                nn.GroupNorm(1, self.bottleneck_dim),
                nn.Dropout2d(dropout) if dropout is not None else nn.Identity(),
                nn.ReLU(),
                nn.Conv2d(self.bottleneck_dim, self.bottleneck_dim, 3, 1, 2, 2, bias=False),

                nn.GroupNorm(1, self.bottleneck_dim),
                nn.Dropout2d(dropout) if dropout is not None else nn.Identity(),
                nn.ReLU(),
                nn.Conv2d(self.bottleneck_dim, latent_dim, 1, bias=False),
            ) )

        self.merge = nn.ParameterList([
            nn.Parameter(torch.tensor(1, dtype=torch.float),requires_grad = True) for _ in range(cells_per_block)
        ]) 


    def forward(self, input):
        x = self.redim(input)
        
        for i in range(self.cells_per_block):
            _x = self.cells[i](x)
            x = (x + _x) * self.merge[i]

        return x


class ResNet_Conv2d1x1(nn.Module):
    def __init__(self, input_dim, cells_per_block, latent_dim, dropout=0.0):
        super().__init__()

        self.cells_per_block = cells_per_block

        self.cells = nn.ModuleList()

        self.redim = nn.Sequential(
            nn.Conv2d(input_dim, latent_dim, 1),
        ) if input_dim < latent_dim else nn.Sequential(
            nn.Conv2d(input_dim, latent_dim, 1),
        ) if input_dim > latent_dim else nn.Identity()

        self.dropout = dropout

        for _ in range(cells_per_block):
            self.cells.append( nn.Sequential(
                nn.GroupNorm(1, latent_dim),
                nn.Dropout2d(dropout) if dropout is not None else nn.Identity(),
                nn.ReLU(),
                nn.Conv2d(latent_dim, latent_dim, 1, bias=False),
            ) )

        self.merge = nn.ParameterList([
            nn.Parameter(torch.tensor(1, dtype=torch.float),requires_grad = True) for _ in range(cells_per_block)
        ]) 


    def forward(self, input):
        x = self.redim(input)
        
        for i in range(self.cells_per_block):
            _x = self.cells[i](x)
            x = (x + _x) * self.merge[i]

        return x


class ResNet_Conv2d5x5(nn.Module):
    def __init__(self, input_dim, cells_per_block, latent_dim, dropout=0.0):
        super().__init__()

        self.cells_per_block = cells_per_block
        self.bottleneck_dim = int(latent_dim/4)

        self.cells = nn.ModuleList()

        self.redim = nn.Sequential(
            nn.Conv2d(input_dim, latent_dim, 1),
        ) if input_dim < latent_dim else nn.Sequential(
            nn.Conv2d(input_dim, latent_dim, 1),
        ) if input_dim > latent_dim else nn.Identity()

        self.dropout = dropout

        for _ in range(cells_per_block):
            self.cells.append( nn.Sequential(
                nn.GroupNorm(1, latent_dim),
                nn.Dropout2d(dropout) if dropout is not None else nn.Identity(),
                nn.ReLU(),
                nn.Conv2d(latent_dim, self.bottleneck_dim, 1, bias=False),

                nn.GroupNorm(1, self.bottleneck_dim),
                nn.Dropout2d(dropout) if dropout is not None else nn.Identity(),
                nn.ReLU(),
                nn.Conv2d(self.bottleneck_dim, self.bottleneck_dim, 5, 1, 2, bias=False),

                nn.GroupNorm(1, self.bottleneck_dim),
                nn.Dropout2d(dropout) if dropout is not None else nn.Identity(),
                nn.ReLU(),
                nn.Conv2d(self.bottleneck_dim, latent_dim, 1, bias=False),
            ) )

        self.merge = nn.ParameterList([
            nn.Parameter(torch.tensor(1, dtype=torch.float),requires_grad = True) for _ in range(cells_per_block)
        ]) 


    def forward(self, input):
        x = self.redim(input)
        
        for i in range(self.cells_per_block):
            _x = self.cells[i](x)
            x = (x + _x) * self.merge[i]

        return x
    

class ResNet_Conv2d3x3(nn.Module):
    def __init__(self, input_dim, cells_per_block, latent_dim, dropout=0.0):
        super().__init__()

        self.cells_per_block = cells_per_block
        self.bottleneck_dim = int(latent_dim/4)

        self.cells = nn.ModuleList()

        self.redim = nn.Sequential(
            nn.Conv2d(input_dim, latent_dim, 1),
        ) if input_dim < latent_dim else nn.Sequential(
            nn.Conv2d(input_dim, latent_dim, 1),
        ) if input_dim > latent_dim else nn.Identity()

        self.dropout = dropout

        for _ in range(cells_per_block):
            self.cells.append( nn.Sequential(
                nn.GroupNorm(1, latent_dim),
                nn.Dropout2d(dropout) if dropout is not None else nn.Identity(),
                nn.ReLU(),
                nn.Conv2d(latent_dim, self.bottleneck_dim, 1, bias=False),

                nn.GroupNorm(1, self.bottleneck_dim),
                nn.Dropout2d(dropout) if dropout is not None else nn.Identity(),
                nn.ReLU(),
                nn.Conv2d(self.bottleneck_dim, self.bottleneck_dim, 3, 1, 1, bias=False),

                nn.GroupNorm(1, self.bottleneck_dim),
                nn.Dropout2d(dropout) if dropout is not None else nn.Identity(),
                nn.ReLU(),
                nn.Conv2d(self.bottleneck_dim, self.bottleneck_dim, 3, 1, 1, bias=False),

                nn.GroupNorm(1, self.bottleneck_dim),
                nn.Dropout2d(dropout) if dropout is not None else nn.Identity(),
                nn.ReLU(),
                nn.Conv2d(self.bottleneck_dim, latent_dim, 1, bias=False),
            ) )

        self.merge = nn.ParameterList([
            nn.Parameter(torch.tensor(1, dtype=torch.float),requires_grad = True) for _ in range(cells_per_block)
        ]) 


    def forward(self, input):
        x = self.redim(input)
        
        for i in range(self.cells_per_block):
            _x = self.cells[i](x)
            x = (x + _x) * self.merge[i]

        return x
    

class ResNet_Conv2d5x5_Hybrid(nn.Module):
    def __init__(self, input_dim, cells_per_block, latent_dim, dropout=0.0):
        super().__init__()

        self.cells_per_block = cells_per_block
        self.bottleneck_dim = int(latent_dim/4)

        self.cells = nn.ModuleList()

        self.redim = nn.Sequential(
            nn.Conv2d(input_dim, latent_dim, 1),
        ) if input_dim < latent_dim else nn.Sequential(
            nn.Conv2d(input_dim, latent_dim, 1),
        ) if input_dim > latent_dim else nn.Identity()

        self.dropout = dropout

        for _ in range(cells_per_block):
            self.cells.append( nn.Sequential(
                nn.GroupNorm(1, latent_dim),
                nn.Dropout2d(dropout) if dropout is not None else nn.Identity(),
                nn.ReLU(),
                nn.Conv2d(latent_dim, self.bottleneck_dim, 1, bias=False),

                nn.GroupNorm(1, self.bottleneck_dim),
                nn.Dropout2d(dropout) if dropout is not None else nn.Identity(),
                # nn.ReLU(),
                # nn.Conv2d(self.bottleneck_dim, self.bottleneck_dim, 5, 1, 2, bias=False),
                Conv2D_Hybrid(self.bottleneck_dim, self.bottleneck_dim, 5, padding=2, bias=False,
                    conv_act=nn.ReLU(),
                ),

                nn.GroupNorm(1, self.bottleneck_dim),
                nn.Dropout2d(dropout) if dropout is not None else nn.Identity(),
                nn.ReLU(),
                nn.Conv2d(self.bottleneck_dim, latent_dim, 1, bias=False),
            ) )

        self.merge = nn.ParameterList([
            nn.Parameter(torch.tensor(1, dtype=torch.float),requires_grad = True) for _ in range(cells_per_block)
        ]) 


    def forward(self, input):
        x = self.redim(input)
        
        for i in range(self.cells_per_block):
            _x = self.cells[i](x)
            x = (x + _x) * self.merge[i]

        return x
    

class ResNet_Conv2d_Spatial_Attn(nn.Module):
    def __init__(self, input_dim, cells_per_block, latent_dim, dropout=0.0):
        super().__init__()

        self.cells_per_block = cells_per_block
        self.bottleneck_dim = int(latent_dim/4)

        self.cells = nn.ModuleList()

        self.redim = nn.Sequential(
            nn.Conv2d(input_dim, latent_dim, 1),
        ) if input_dim < latent_dim else nn.Sequential(
            nn.Conv2d(input_dim, latent_dim, 1),
        ) if input_dim > latent_dim else nn.Identity()

        self.dropout = dropout

        for _ in range(cells_per_block):
            self.cells.append( nn.Sequential(
                nn.GroupNorm(1, latent_dim),
                nn.Dropout2d(dropout) if dropout is not None else nn.Identity(),
                nn.ReLU(),
                nn.Conv2d(latent_dim, self.bottleneck_dim, 1, bias=False),

                nn.GroupNorm(1, self.bottleneck_dim),
                nn.Dropout2d(dropout) if dropout is not None else nn.Identity(),
                # nn.ReLU(),
                # nn.Conv2d(self.bottleneck_dim, self.bottleneck_dim, 3, 1, 1, bias=False),
                Sequential_Residual(
                    Conv2D_Hybrid(self.bottleneck_dim, self.bottleneck_dim, 3, padding=1, bias=False,
                        use_conv=False,
                    ),
                    Conv2D_Hybrid(self.bottleneck_dim, self.bottleneck_dim, 3, padding=1, bias=False,
                        use_conv=False,
                    ),
                ),

                nn.GroupNorm(1, self.bottleneck_dim),
                nn.Dropout2d(dropout) if dropout is not None else nn.Identity(),
                nn.ReLU(),
                nn.Conv2d(self.bottleneck_dim, latent_dim, 1, bias=False),
            ) )

        self.merge = nn.ParameterList([
            nn.Parameter(torch.tensor(1, dtype=torch.float),requires_grad = True) for _ in range(cells_per_block)
        ]) 


    def forward(self, input):
        x = self.redim(input)
        
        for i in range(self.cells_per_block):
            _x = self.cells[i](x)
            x = (x + _x) * self.merge[i]

        return x
    

class ResNet_Videoformer(nn.Module):
    def __init__(self, latent_dim, cells_per_block, num_heads, dropout=None):
        super().__init__()

        self.cells_per_block = cells_per_block

        self.cells = nn.ModuleList()

        self.cells.append(
            Videoformer(latent_dim, num_heads, dropout, True)
        )

        for _ in range(cells_per_block-1):
            self.cells.append(
                Videoformer(latent_dim, num_heads, dropout, True)
            )

        self.merge = nn.ParameterList([
            nn.Parameter(torch.tensor(1, dtype=torch.float),requires_grad = True) for _ in range(cells_per_block)
        ]) 


    def forward(self, x):
        
        for i in range(self.cells_per_block):
            _x = self.cells[i](x)
            x = (x + _x) * self.merge[i]

        return x
    

class ResNet_Linear(nn.Module):
    def __init__(self, input_dim, cells_per_block, latent_dim, dropout=None):
        super().__init__()

        self.cells_per_block = cells_per_block

        self.cells = nn.ModuleList()

        self.redim = nn.Sequential(
            nn.Linear(input_dim, latent_dim),
        ) if input_dim < latent_dim else nn.Sequential(
            nn.Linear(input_dim, latent_dim),
        ) if input_dim > latent_dim else nn.Identity()

        self.dropout = dropout

        for _ in range(cells_per_block):
            self.cells.append( nn.Sequential(
                nn.LayerNorm(latent_dim),
                nn.Dropout1d(dropout) if dropout is not None else nn.Identity(),

                nn.ReLU(),
                nn.Linear(latent_dim, latent_dim),

                # nn.Linear(latent_dim, latent_dim*4),
                # SoLUX(latent_dim*4, 128),
                # nn.Linear(latent_dim*4, latent_dim),
            ) )

        self.merge = nn.ParameterList([
            nn.Parameter(torch.tensor(1, dtype=torch.float),requires_grad = True) for _ in range(cells_per_block)
        ]) 


    def forward(self, input):
        x = self.redim(input)
        
        for i in range(self.cells_per_block):
            _x = self.cells[i](x)
            x = (x + _x) * self.merge[i]

        return x


import torch
import torch.nn as nn
from torch.nn.utils.parametrizations import spectral_norm

class Spectral_ReZero_Block(nn.Module):
    def __init__(self, latent_dim, dropout=None):
        super().__init__()
        
        # Wrap the linear layer in spectral_norm
        self.linear = spectral_norm(nn.Linear(latent_dim, latent_dim))
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout) if dropout is not None else nn.Identity() 
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        # Spectral norm handles the division automatically under the hood
        _x = self.relu(self.linear(x))
        return x + self.alpha * _x
    

class ResNet_ReZero_Linear(nn.Module):
    def __init__(self, input_dim, cells_per_block, latent_dim, dropout=None):
        super().__init__()

        self.cells_per_block = cells_per_block

        self.cells = nn.ModuleList()

        self.redim = nn.Linear(input_dim, latent_dim) if input_dim != latent_dim else nn.Identity()

        for _ in range(cells_per_block):
            self.cells.append(Spectral_ReZero_Block(latent_dim, dropout))


    def forward(self, input):
        x = self.redim(input)
        
        for i in range(self.cells_per_block):
            x = self.cells[i](x)

        return x
    

class ResNet_LinearMoE(nn.Module):
    def __init__(self, input_dim, cells_per_block, latent_dim, num_experts=16, num_groups=2, gate_rank=32, expert_rank=32, dropout=None):
        super().__init__()

        self.cells_per_block = cells_per_block

        self.cells = nn.ModuleList()

        self.redim = nn.Sequential(
            nn.Linear(input_dim, latent_dim),
        ) if input_dim < latent_dim else nn.Sequential(
            nn.Linear(input_dim, latent_dim),
        ) if input_dim > latent_dim else nn.Identity()

        self.dropout = dropout

        for _ in range(cells_per_block):
            self.cells.append( nn.Sequential(
                nn.LayerNorm(latent_dim),
                nn.Dropout1d(dropout) if dropout is not None else nn.Identity(),

                nn.ReLU(),
                Balanced_Parallel(
                    LinearMoE(latent_dim, latent_dim, num_experts=num_experts, num_groups=num_groups, gate_rank=gate_rank, expert_rank=expert_rank),
                    nn.Linear(latent_dim, latent_dim),
                    d_ins=[num_experts, 1],
                ),

            ) )

        self.merge = nn.ParameterList([
            nn.Parameter(torch.tensor(1, dtype=torch.float),requires_grad = True) for _ in range(cells_per_block)
        ]) 


    def forward(self, input):
        x = self.redim(input)
        
        for i in range(self.cells_per_block):
            _x = self.cells[i](x)
            x = (x + _x) * self.merge[i]

        return x
    

### Hybrid Convolution ###


class Conv2D_Hybrid(nn.Module):

    def __init__(self, in_channels:int, out_channels:int, kernel_size, stride=1, padding=0, bias:bool=True, use_conv=True, conv_act=nn.Identity(), tformer_act=nn.Identity()):
        super().__init__()

        self.use_conv = use_conv

        self.stride = stride
        self.padding = int(padding - kernel_size/2)

        n = in_channels * kernel_size * kernel_size
        stdv = 1. / math.sqrt(n)
        self.bias = nn.Parameter((torch.rand((1, out_channels, 1, 1)) - 0.5) * 2 * stdv, requires_grad=True).float() if bias else 0

        self.tformer = nn.Sequential(
            tformer_act,
            Self_Attn_Cell(
                in_channels,
                Linear_Attn_Cell(
                    in_channels,
                    nn.Sequential(
                        nn.Linear(in_channels, in_channels*4),
                        SoLUX(in_channels*4, 128),
                        nn.Linear(in_channels*4, out_channels),
                    ),
                    ratio=0.5
                )
            ),
        )
        
        if self.use_conv:
            self.conv = nn.Sequential(
                conv_act,
                nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, bias=False),
            )

        self.merge = Balanced_Merge(2)

    def forward(self, x):

        if self.use_conv:
            c = self.conv(x)

        t = self.tformer(x.reshape(x.shape[:-2] + (x.shape[-1]*x.shape[-2],)).transpose(1,2))
        t = t.transpose(1,2).reshape((x.size(0), t.size(2), x.size(2), x.size(3)))
        if self.padding > 0:
            t = F.pad(t, (self.padding, self.padding), "constant", 0)
        elif self.padding < 0:
            t = t[:,:,-self.padding:self.padding,-self.padding:self.padding]
        if self.stride > 1:
            t = t[:,:,::self.stride,::self.stride]

        if self.use_conv:
            x = self.merge([c, t])

        return x + self.bias


### Videoformer ###


class Videoformer(nn.Module):
    def __init__(self, latent_dim, num_heads, dropout=None, positional_encoding=False):
        super().__init__()

        # self.bottleneck_dim = int(latent_dim/1)

        self.conv_x = Batch_Perm(
            [0,1], [2,3,4],
            nn.Sequential(
                # nn.GroupNorm(1, latent_dim),
                # nn.Dropout2d(dropout) if dropout is not None else nn.Identity(),
                # nn.ReLU(),
                # nn.Conv2d(latent_dim, self.bottleneck_dim, 1, bias=False),

                nn.GroupNorm(1, latent_dim),
                nn.Dropout2d(dropout) if dropout is not None else nn.Identity(),
                nn.ReLU(),
                nn.Conv2d(latent_dim, latent_dim, 5, 1, 2, bias=False),
                # nn.GroupNorm(1, latent_dim),

                # nn.Conv2d(latent_dim, latent_dim*4, 1),
                # SoLUX2d(latent_dim*4, 128),
                # nn.Conv2d(latent_dim*4, latent_dim, 1),


                # nn.GroupNorm(1, self.bottleneck_dim),
                # nn.Dropout2d(dropout) if dropout is not None else nn.Identity(),
                # nn.ReLU(),
                # nn.Conv2d(self.bottleneck_dim, latent_dim, 1, bias=False),
            ),
        )

        self.tformer_x = Batch_Perm(
            [0,3,4], [1,2],
            TEnc_Cell(latent_dim, num_heads, 2, positional_encoding=True, remove_pos=True),
        )

        self.merge = nn.Parameter(torch.tensor(1.0, dtype=torch.float),requires_grad = True)

        # self.balance = Balanced_Merge(2)

    def forward(self, x):
        return (self.tformer_x(self.conv_x(x)))


### Dueling Head ###

class Reinforcement_Head(nn.Module):
    def __init__(self, latent_dim, action_dim, reward_dim,
                magnitude=0.0, scale=0.0):
        super().__init__()

        self.action_dim = action_dim
        self.reward_dim = reward_dim

        # Normalize latent
        self.norm = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.ReLU(),
        )

        # Linear path
        self.lin = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.ReLU(),
        )

        # Cosine path (stabilized)
        self.cos = nn.Sequential(
            CosineEmbedding(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim),
        )

        # Learnable mixing coefficient
        self.alpha1 = nn.Parameter(torch.tensor(0.25))
        self.alpha2 = nn.Parameter(torch.tensor(scale))

        # Final projection
        self.out = nn.Linear(latent_dim, action_dim * reward_dim)

        with torch.no_grad():
            self.out.bias *= 0
            self.out.bias += magnitude

    def forward(self, x):
        x = self.norm(x)

        lin = self.lin(x)
        cos = self.cos(x)

        # Stable mixture
        x = lin + self.alpha1 * cos

        x = self.out(x)
        return x.reshape(x.shape[:-1] + (self.action_dim, self.reward_dim)) * self.alpha2


# class Reinforcement_Head(nn.Module):
#     def __init__(self, latent_dim, action_dim, time_dim, reward_dim,
#                 magnitude=0.0, scale=0.0):
#         super().__init__()

#         self.action_dim = action_dim
#         self.reward_dim = reward_dim
#         self.time_dim = time_dim

#         # Normalize latent
#         self.norm = nn.Sequential(
#             nn.LayerNorm(latent_dim),
#             nn.ReLU(),
#         )

#         # Linear path
#         self.lin = nn.Sequential(
#             nn.Linear(latent_dim, latent_dim),
#             nn.ReLU(),
#         )

#         # Cosine path (stabilized)
#         self.cos = nn.Sequential(
#             CosineEmbedding(latent_dim, latent_dim),
#             nn.LayerNorm(latent_dim),
#         )

#         # Learnable mixing coefficient
#         self.alpha1 = nn.Parameter(torch.tensor(0.25))
#         self.alpha2 = nn.Parameter(torch.tensor(scale))

#         # Final projection
#         self.out = nn.Linear(latent_dim, action_dim * time_dim * reward_dim)

#         with torch.no_grad():
#             self.out.bias *= 0
#             self.out.bias += magnitude

#     def forward(self, x):
#         x = self.norm(x)

#         lin = self.lin(x)
#         cos = self.cos(x)

#         # Stable mixture
#         x = lin + self.alpha1 * cos

#         x = self.out(x)
#         return x.reshape(x.shape[:-1] + (self.action_dim, self.time_dim, self.reward_dim)) * self.alpha2


### SoLUX ###

# class SoLUX(nn.Module):
#     def __init__(self, input_dim):
#         super().__init__()

#         self.input_dim = input_dim

#         self.a = nn.Linear(input_dim, input_dim, bias=False)
#         torch.nn.init.constant_(self.a.weight, 0)

#     def forward(self, x):

#         a = self.a(x)

#         a = torch.softmax(a, dim=-1) * self.input_dim

#         return x * a


# class SoLUX(nn.Module):
#     def __init__(self, input_dim):
#         super().__init__()

#         self.input_dim = input_dim

#         self.a = nn.Linear(input_dim, input_dim, bias=False)
        
#         self.alpha = nn.Parameter(torch.tensor(0.0, dtype=torch.float32), requires_grad=True)

#     def forward(self, x):

#         a = self.alpha * self.a(x)

#         a = torch.softmax(a, dim=-1) * self.input_dim

#         return x * a


class SoLUX(nn.Module):
    def __init__(self, input_dim, group_size=None, bottleneck_dim=None):
        super().__init__()

        if group_size is None:
            group_size = input_dim
        if bottleneck_dim is None:
            bottleneck_dim = math.ceil(input_dim / 8)

        if input_dim % group_size != 0:
            raise ValueError(f"input_dim ({input_dim}) must be cleanly divisible by group_size ({group_size}).")

        self.input_dim = input_dim
        self.group_size = group_size
        self.bottleneck_dim = bottleneck_dim

        self.down = nn.Linear(input_dim, bottleneck_dim, bias=False)
        self.up = nn.Linear(bottleneck_dim, input_dim, bias=False)
        
        self.alpha = nn.Parameter(torch.zeros(1, dtype=torch.float32), requires_grad=True)

    def forward(self, x):
        a = self.up(self.down(x))

        a = self.alpha * a

        original_shape = a.shape
        num_groups = self.input_dim // self.group_size
        
        a = a.view(*original_shape[:-1], num_groups, self.group_size)

        a = torch.softmax(a, dim=-1) * self.group_size

        a = a.view(original_shape)

        return x * a
    

class SoLUX2d(nn.Module):
    def __init__(self, input_dim):
        super().__init__()

        self.input_dim = input_dim

        self.a = nn.Conv2d(input_dim, input_dim, 1, bias=False)
        torch.nn.init.constant_(self.a.weight, 0)

        self.b = nn.Parameter(torch.tensor(input_dim, dtype=torch.float32), requires_grad=True)

    def forward(self, x):

        a = self.a(x)

        a = torch.softmax(a, dim=1) * self.b

        return x * a


class SoftplusW(nn.Module):
    def __init__(self, input_dim, beta, bias=None):
        super().__init__()

        self.input_dim = input_dim

        self.a = nn.Parameter(torch.tensor([beta for _ in range(input_dim)], dtype=torch.float32), requires_grad=True)
        self.b = nn.Parameter(torch.tensor([1/beta for _ in range(input_dim)], dtype=torch.float32), requires_grad=True)

        self.bias = nn.Parameter(torch.tensor([bias for _ in range(input_dim)], dtype=torch.float32), requires_grad=True) if bias is not None else 0.0

    def forward(self, x:Tensor):

        a = self.a.reshape(tuple(1 for _ in x.shape[:-1])+(self.a.shape[-1],))
        b = self.b.reshape(a.shape)

        y = b*torch.log(1+torch.exp(a*x)) + self.bias

        return y


class CosineEmbedding(nn.Module):
    """
    Fixed Fourier-style features for τ:
      φ(τ) = [cos(π i τ)]_{i=1..n}
    Followed by a learned linear projection and nonlinearity.
    """
    def __init__(self, input_dim:int, out_dim:int):
        super().__init__()
        
        self.w = nn.Linear(input_dim, input_dim)
        self.x = nn.Linear(input_dim, out_dim)

        # Precompute frequency indices i = 1..n as a buffer
        self.register_buffer("idx", math.pi * torch.arange(1, input_dim + 1, dtype=torch.float32).view(1, -1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        
        x = self.w(x)
        x = torch.cos(x * self.idx)
        return self.x(x)


# class Scale(nn.Module):
#     def __init__(self, input_dim):
#         super().__init__()

#         self.input_dim = input_dim

#         self.a = nn.Parameter(torch.tensor([1 for _ in range(input_dim)], dtype=torch.float32), requires_grad=True)

#     def forward(self, x:Tensor):

#         a = self.a.reshape(tuple(1 for _ in x.shape[:-1])+(self.a.shape[-1],))

#         y = a * x

#         return y


class Affine(nn.Module):
    def __init__(self, input_dim, a=1, b=0):
        super().__init__()

        self.input_dim = input_dim


        self.a = nn.Parameter(torch.tensor([a for _ in range(input_dim)], dtype=torch.float32), requires_grad=True) if a is not None else 1
        self.b = nn.Parameter(torch.tensor([b for _ in range(input_dim)], dtype=torch.float32), requires_grad=True) if b is not None else 0

    def forward(self, x:Tensor):

        a = self.a.reshape(tuple(1 for _ in x.shape[:-1])+(self.a.shape[-1],))
        b = self.b.reshape(a.shape)

        y = a * x + b

        return y


class Extend_Features(nn.Module):
    def __init__(self, features, dim=1):
        super().__init__()
        self.features = features
        self.dim = dim

    def forward(self, x):
        s = list(x.shape)
        s[self.dim] = self.features - s[self.dim]
        assert s[self.dim] >= 0

        t = torch.zeros(tuple(s), dtype=x.dtype, device=x.device)
        x = torch.cat([x, t], dim=self.dim)

        return x
    

class Global_Average_Pool(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return torch.mean(x.view(x.shape[:2]+(-1,)), -1)
    

class Sequential_Star(nn.Module):
    def __init__(self, *modules) -> None:
        super().__init__()

        self.mods = nn.ModuleList(modules)

    def forward(self, *args):

        for m in self.mods:
            args = m(*args)
            if not isinstance(args, tuple):
                args = (args,)
        return args if len(args) > 1 else args[0]


class Sequential_Residual(nn.Module):
    def __init__(self, *modules) -> None:
        super().__init__()

        self.mods = nn.ModuleList(modules)
        self.merge = nn.Parameter(torch.tensor(1, dtype=torch.float), requires_grad=True)

    def forward(self, x):
        _x = x

        for m in self.mods:
            _x = m(_x)
        return (x + _x) * self.merge
    

class Parallel(nn.Module):
    def __init__(self, *modules) -> None:
        super().__init__()

        self.mods = nn.ModuleList(modules)

    def forward(self, x):

        y = self.mods[0](x)
        for m in self.mods[1:]:
            y = y + m(x)
            
        return y   

class Balanced_Merge(nn.Module):
    def __init__(self, num_inputs, d_ins:List=None, mode="equal"):
        super().__init__()

        if mode == "equal":
            base = torch.ones(num_inputs, dtype=torch.float)
        elif mode == "din":
            assert d_ins is not None and len(d_ins) == num_inputs
            base = torch.tensor([d**0.5 for d in d_ins], dtype=torch.float)
        else:
            raise ValueError

        base = base / base.norm(p=2)  # sum(base**2) = 1

        self.merge = nn.ParameterList(
            [nn.Parameter(b.clone(), requires_grad=True) for b in base]
        )

    def forward(self, xs):
        return sum(x * m for x, m in zip(xs, self.merge))

class Balanced_Parallel(nn.Module):
    def __init__(self, *modules, d_ins:List=None, mode="equal") -> None:
        super().__init__()

        self.mods = nn.ModuleList(modules)
        self.merge = Balanced_Merge(len(modules), d_ins=d_ins, mode=mode)

    def forward(self, x):

        y = self.merge([m(x) for m in self.mods])
            
        return y 
    

class Alpha(nn.Module):
    def __init__(self, alpha) -> None:
        super().__init__()

        self.alpha = nn.Parameter(torch.tensor(alpha, dtype=torch.float), requires_grad=True)

    def forward(self, x):
            
        return x * self.alpha


class Expand_Latent(nn.Module):

    def __init__(self, expansion_size, feature_dim=1):
        super().__init__()
        self.feature_dim = feature_dim
        self.expansion_size = expansion_size

    def forward(self, x:Tensor):

        assert self.expansion_size >= x.shape[self.feature_dim]
        pad_shape = [0]*(len(x.shape) - 1) * 2
        pad_shape[(self.feature_dim - 1) * 2] = self.expansion_size - x.shape[self.feature_dim]
        pad_shape = tuple(reversed(pad_shape))
        return F.pad(x, pad_shape)
    

class Batch_Perm(nn.Module):

    def __init__(self, batch_dims, perms, feed_forward):
        super().__init__()
        assert all([i != j for i in batch_dims for j in perms])

        self.batch_dims = tuple(batch_dims)
        self.perms = tuple(perms)
        self.feed_forward = feed_forward

    def forward(self, x:Tensor):
        dims = tuple(range(len(x.shape)))
        shape = list(x.shape)
        assert tuple(sorted(self.batch_dims + self.perms)) == dims

        non_batch = tuple(i for i in dims if i not in self.batch_dims)
        idx = self.batch_dims + non_batch

        x = x.permute(idx).reshape((np.prod(tuple(shape[i] for i in self.batch_dims)),) + tuple(shape[i] for i in non_batch))

        batch_reverse_op = (list(shape[i] for i in self.batch_dims) + list(shape[i] for i in non_batch), tuple(idx.index(i) for i in dims))

        ###

        perms = (0,) + tuple(i-sum([1 for j in self.batch_dims if j < i])+1 for i in self.perms)

        dims = tuple(range(len(perms)))

        assert tuple(sorted(perms)) == dims

        x = x.permute(perms)

        reverse_op = tuple(perms.index(i) for i in dims)

        ###

        x = self.feed_forward(x)

        ###

        x = x.permute(reverse_op)

        new_shape = x.shape
        for i in range(1, len(new_shape)):
            batch_reverse_op[0][-i] = new_shape[-i]

        ###
        
        x = x.reshape(batch_reverse_op[0]).permute(batch_reverse_op[1])

        return x


class Sample_Dropout(nn.Module):

    def __init__(self, p=0.5):
        super().__init__()
        self.p = p

    def forward(self, x:Tensor):
        if not self.training:
            return x
        
        s = x.shape

        input_boolean_mask = (torch.rand(s[0], device=x.device) < self.p)
        idx = input_boolean_mask.nonzero()
        x[idx] = 0
        
        return x



class Variational_Cell(nn.Module):

    def __init__(self, features, feed_forward=None):
        super().__init__()
        self.norm = nn.Sequential(
            nn.LayerNorm(features),
        )
        self.mu = nn.Sequential(
            nn.Linear(features, features*4),
            SoLUX(features*4, 128),
            nn.Linear(features*4, features),
        )
        self.logvar = nn.Sequential(
            nn.Linear(features, features*4),
            SoLUX(features*4, 128),
            nn.Linear(features*4, features),
        )

        self.feed_forward = nn.Identity() if feed_forward is None else feed_forward

    def forward(self, x:Tensor, beta=1.0):
        x = self.norm(x)
        mu, logvar = self.mu(x), self.logvar(x)

        std = torch.exp(0.5*logvar)
        eps = torch.randn_like(std) * beta
        z = eps.mul(std).add_(mu)

        z = z + x

        return self.feed_forward(z), mu, logvar
    

import torch
import torch.nn as nn
import torch.nn.functional as F


class VectorQuantizer(nn.Module):
    """
    Minimal VQ layer:
      - z_e: encoder output (B, D)
      - codebook: K x D trainable embeddings
      - returns quantized z_q and commitment/codebook losses
    """

    def __init__(self, num_codes, code_dim, beta=0.25):
        super().__init__()
        self.num_codes = num_codes
        self.code_dim = code_dim
        self.beta = beta

        # Codebook: K x D
        self.codebook = nn.Parameter(torch.randn(num_codes, code_dim))

    def forward(self, z_e):
        """
        z_e: (B, D) continuous encoder output
        """

        # Compute distances to codebook entries
        # z_e: (B, 1, D), codebook: (1, K, D)
        dist = (
            z_e.unsqueeze(1) - self.codebook.unsqueeze(0)
        ).pow(2).sum(-1)  # (B, K)

        # Nearest code index
        indices = dist.argmin(dim=1)  # (B,)

        # Quantized vectors
        z_q = self.codebook[indices]  # (B, D)

        # Straight-through estimator
        z_q_st = z_e + (z_q - z_e).detach()

        # Losses
        commitment_loss = F.mse_loss(z_e.detach(), z_q)
        codebook_loss = F.mse_loss(z_e, z_q.detach())
        loss = codebook_loss + self.beta * commitment_loss

        return z_q_st, loss, indices
    


class MultiHeadVectorQuantizer(nn.Module):
    def __init__(self, num_codes, code_dim, k, beta=0.25):
        super().__init__()
        self.num_codes = num_codes
        self.code_dim = code_dim
        self.k = k
        self.beta = beta

        # Codebook: C x D
        self.codebook = nn.Parameter(torch.randn(num_codes, code_dim) * 0.1)

        # Multi-head projections
        self.keys = nn.Linear(code_dim, code_dim * k, bias=False)

        # Per-head scaling (1, K, 1) for clean broadcasting
        self.head_scale = nn.Parameter(torch.ones(1, k, 1))

    def forward(self, z_e):
        B = z_e.size(0)

        # Project into K heads
        z_heads = self.keys(z_e).view(B, self.k, self.code_dim)  # (B, K, D)

        # Compute distances: (B, K, 1, D) - (1, 1, C, D)
        dist = (z_heads.unsqueeze(2) - self.codebook.unsqueeze(0).unsqueeze(1)).pow(2).sum(-1)

        # Nearest code per head
        indices = dist.argmin(dim=2)  # (B, K)

        # Gather quantized vectors
        z_q = self.codebook[indices]  # (B, K, D)

        # Combine heads with learnable scaling
        z_q_combined = (z_q * self.head_scale).mean(dim=1)  # (B, D)

        # Straight-through estimator
        z_q_st = z_e + (z_q_combined - z_e).detach()

        # Per-head VQ losses (mean over all dims)
        commitment_loss = F.mse_loss(z_heads.detach(), z_q, reduction='mean')
        codebook_loss = F.mse_loss(z_heads, z_q.detach(), reduction='mean')
        loss = codebook_loss + self.beta * commitment_loss

        return z_q_st, loss, indices


class Swiglu(nn.Module):

    def __init__(self, latent_dim, hidden_dim=None):
        super(Swiglu, self).__init__()

        self.latent_dim = latent_dim
        if hidden_dim is None:
            # 8/3 x latent gives a 3-matrix GLU the parameter count of a 2-matrix 4x MLP
            hidden_dim = round(8 * latent_dim / 3)
        self.hidden_dim = hidden_dim

        self.gate = nn.Linear(latent_dim, self.hidden_dim)
        self.value = nn.Linear(latent_dim, self.hidden_dim)
        self.act = nn.SiLU()
        self.proj = nn.Linear(self.hidden_dim, latent_dim)

    def forward(self, x):
        gate = self.act(self.gate(x))
        x = self.value(x) * gate
        x = self.proj(x)
        return x


class EnGLUGate(torch.autograd.Function):
    """y = v * gate(logits). Saves only logits and v; recomputes the rest in fp32."""
 
    @staticmethod
    def parts(logits, alpha, gamma, G):
        x = logits.float().unflatten(-1, (-1, G))
        r = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
        z = x * r
        a, c = alpha.float()[:, None], gamma.float()[:, None]
        u = a * z
        p = torch.softmax(F.logsigmoid(u), dim=-1)
        t = torch.tanh(z)
        q = G * (t + 1) * z                      # gate = gamma * q * p
        return r, z, a, c, u, p, t, q
 
    @staticmethod
    def forward(ctx, logits, v, alpha, gamma, G):
        ctx.save_for_backward(logits, v, alpha, gamma)
        ctx.G = G
        *_, c, u, p, t, q = EnGLUGate.parts(logits, alpha, gamma, G)
        return v * (c * q * p).flatten(-2).to(v.dtype)
 
    @staticmethod
    def backward(ctx, dy):
        logits, v, alpha, gamma = ctx.saved_tensors
        r, z, a, c, u, p, t, q = EnGLUGate.parts(logits, alpha, gamma, ctx.G)
        per_group = lambda w: w.reshape(-1, *w.shape[-2:]).sum((0, 2))
 
        dg = (dy.float() * v.float()).unflatten(-1, (-1, ctx.G))
        dh = dg * p                                        # h = gamma * q
        dp = dg * c * q
        du = p * (dp - (p * dp).sum(-1, keepdim=True)) * torch.sigmoid(-u)
        dz = dh * c * ctx.G * (t + 1 + z * (1 - t * t)) + a * du
        dx = r * (dz - z * (dz * z).mean(-1, keepdim=True))
 
        dv = dy * (c * q * p).flatten(-2).to(v.dtype)
        return (dx.flatten(-2).to(logits.dtype), dv,
                per_group(du * z).to(alpha.dtype),
                per_group(dh * q).to(gamma.dtype), None)
 
class EnGLU(nn.Module):
 
    def __init__(self, latent_dim, hidden_dim=None, group_size=32,
                 alpha_init=0.2, gamma_init=0.4):
        super().__init__()
        if hidden_dim is None:
            # 8/3 x latent, rounded to a whole number of groups
            hidden_dim = round(8 * latent_dim / 3 / group_size) * group_size
        assert hidden_dim % group_size == 0
        num_groups = hidden_dim // group_size
 
        self.group_size = group_size
        self.gate = nn.Linear(latent_dim, hidden_dim, bias=False)
        self.value = nn.Linear(latent_dim, hidden_dim, bias=False)
        self.proj = nn.Linear(hidden_dim, latent_dim, bias=False)
        self.alpha = nn.Parameter(torch.full((num_groups,), float(alpha_init)))
        self.gamma = nn.Parameter(torch.full((num_groups,), float(gamma_init)))
 
    def forward(self, x):
        x = EnGLUGate.apply(self.gate(x), self.value(x),
                            self.alpha, self.gamma, self.group_size)
        return self.proj(x)


from torch.utils.checkpoint import checkpoint

def englu_gated(logits, v, alpha, gamma, G):
    """y = v * gate(logits), in plain autograd ops. The gate runs in fp32."""
    with torch.autocast(device_type=logits.device.type, enabled=False):
        x = logits.float().unflatten(-1, (-1, G))
        z = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
        p = torch.softmax(F.logsigmoid(alpha.float()[:, None] * z), dim=-1)
        q = G * (torch.tanh(z) + 1) * z                   # gate = gamma * q * p
        gate = gamma.float()[:, None] * q * p
        return v * gate.flatten(-2).to(v.dtype)


class EnGLU_ckp(nn.Module):
    """EnGLU FFN with the gate recomputed in backward (activation checkpointing).

    Only the gate's inputs (logits, v, alpha, gamma) are kept for backward; the
    fp32 gate chain is re-run during backward instead of being stored. Same
    math as the eager module; costs one extra gate forward per step.
    """

    def __init__(self, latent_dim, hidden_dim=None, group_size=32,
                 alpha_init=0.2, gamma_init=0.4, checkpoint_gate=True):
        super().__init__()
        if hidden_dim is None:
            # 8/3 x latent, rounded to a whole number of groups
            hidden_dim = round(8 * latent_dim / 3 / group_size) * group_size
        assert hidden_dim % group_size == 0
        num_groups = hidden_dim // group_size

        self.group_size = group_size
        self.checkpoint_gate = checkpoint_gate
        self.gate = nn.Linear(latent_dim, hidden_dim, bias=False)
        self.value = nn.Linear(latent_dim, hidden_dim, bias=False)
        self.proj = nn.Linear(hidden_dim, latent_dim, bias=False)
        self.alpha = nn.Parameter(torch.full((num_groups,), float(alpha_init)))
        self.gamma = nn.Parameter(torch.full((num_groups,), float(gamma_init)))

    def forward(self, x):
        args = (self.gate(x), self.value(x), self.alpha, self.gamma,
                self.group_size)
        # Checkpoint only when a backward will follow; eval runs it directly.
        if self.checkpoint_gate and torch.is_grad_enabled():
            y = checkpoint(englu_gated, *args, use_reentrant=False)
        else:
            y = englu_gated(*args)
        return self.proj(y)


class Self_Attn_Cell2d(nn.Module):

    def __init__(self, latent_dim, num_heads, feed_forward, positional_encoding=(512,512)):
        super(Self_Attn_Cell2d, self).__init__()

        self.p = Position_Encoding2d(positional_encoding, apply_pe=False) if positional_encoding else nn.Identity()

        self.norm = nn.GroupNorm(1, latent_dim)
        self.merge = nn.Parameter(torch.tensor(1, dtype=torch.float), requires_grad=True)

        self.attn = Attn_Cell(latent_dim, num_heads, feed_forward=feed_forward)

    def forward(self, x:Tensor):
        s = x.shape
        
        p = self.p(x)
        _x:Tensor = self.norm(x) + p
        
        x = _x.permute((0,2,3,1)).reshape((s[0], s[2]*s[3], s[1]))
        x = self.attn(x, x, x)
        x = x.reshape((s[0], s[2], s[3], s[1])).permute((0,3,1,2))

        return (x - p) * self.merge
    
    
class TEnc_Head(nn.Module):
    def __init__(self, latent_dim, num_heads, num_cells, max_size=5000, positional_encoding=True, read_from=None):
        super().__init__()

        self.read_from = read_from

        assert num_cells >= 2

        self.cells = TEnc_Cell(latent_dim, num_heads, num_cells-1, positional_encoding=positional_encoding, remove_pos=False)

        self.head = Attn_Head(latent_dim, num_heads,
            feed_forward=nn.Sequential(
                nn.Linear(latent_dim, latent_dim*4),
                SoLUX(latent_dim*4, 128),
                nn.Linear(latent_dim*4, latent_dim),
            )
        )

        self.norm = nn.LayerNorm(latent_dim)
        self.merge = nn.Parameter(torch.tensor(1, dtype=torch.float),requires_grad = True)
        self.null_vector = nn.Parameter(torch.rand((1,1,latent_dim), dtype=torch.float),requires_grad = True) if self.read_from is None else None

    def forward(self, x, mask=None):
    
        read_from = -1 if self.read_from is None else self.read_from

        x = self.cells(x, mask)

        if self.read_from is None:
            x = torch.cat([x, self.null_vector.repeat((x.shape[0],1,1))], dim=1)

        v = self.norm(x)
        _x = self.head(v,v,v, mask=mask)
        x = (_x + x[:,read_from]) * self.merge

        return x
    

class TEnc_Cell(nn.Module):
    def __init__(self, latent_dim, num_heads, num_cells, max_size=5000, positional_encoding=True, remove_pos=True):
        super().__init__()

        self.pos = Position_Encoding(max_size=max_size, apply_pe=False) if positional_encoding else None

        self.remove_pos = remove_pos

        self.cells = nn.ModuleList([
            Attn_Cell(latent_dim, num_heads,
                feed_forward=nn.Sequential(
                    nn.Linear(latent_dim, latent_dim*4),
                    SoLUX(latent_dim*4, 128),
                    nn.Linear(latent_dim*4, latent_dim),
                )
            )
        for _ in range(num_cells)])

        self.norms = nn.ModuleList([nn.LayerNorm(latent_dim) for _ in range(num_cells)])
        self.merge = nn.ParameterList([
            nn.Parameter(torch.tensor(1, dtype=torch.float),requires_grad = True) for _ in range(num_cells)
        ])

    def forward(self, x, mask=None):
        
        if self.pos is not None:
            p = self.pos(x)
            x = x + p

        for merge, cell, norm in zip(self.merge, self.cells, self.norms):
            v = norm(x)
            _x = cell(v,v,v, mask=mask)
            x = (_x + x) * merge

        if self.pos is not None and self.remove_pos:
            x = x - p * reduce(lambda a, b: a*b, self.merge).detach()

        return x 

    

class Transformer(nn.Module):
    def __init__(self, latent_dim, feed_forward_encs, feed_forward_head=None, positional_encoder=None, pad_right=False, num_heads=1, linear=False, rezero=False, linear_ratio=1.0):
        super().__init__()
        self.rezero = rezero
        self.positional_encoding = bool(positional_encoder)
        self.pos = positional_encoder if self.positional_encoding else None
        self.pad_right = pad_right
        self.padding_h = nn.Parameter((torch.rand((1,1,latent_dim), dtype=torch.float32)-0.5)*2/math.sqrt(latent_dim), requires_grad=True)

        # We still initialize LayerNorms just in case we aren't using ReZero
        self.lns = nn.ModuleList(
            [nn.LayerNorm(latent_dim) for _ in range(len(feed_forward_encs)+(1 if feed_forward_head else 0))]
        )

        # Fixed the boolean logic here
        if not rezero: 
            if linear:
                self.encs = nn.ModuleList([Linear_Attn_Cell(latent_dim, feed_forward_encs[i], ratio=linear_ratio) for i in range(len(feed_forward_encs))])
                self.head = Linear_Attn_Head(latent_dim, feed_forward_head, ratio=linear_ratio) if feed_forward_head else None
            else:
                self.encs = nn.ModuleList([Attn_Cell(latent_dim, num_heads, feed_forward_encs[i]) for i in range(len(feed_forward_encs))])
                self.head = Attn_Head(latent_dim, num_heads, feed_forward_head) if feed_forward_head else None
        else:
            if linear:
                self.encs = nn.ModuleList([ReZero_Linear_Attn_Cell(latent_dim, feed_forward_encs[i], ratio=linear_ratio) for i in range(len(feed_forward_encs))])
                self.head = ReZero_Linear_Attn_Head(latent_dim, feed_forward_head, ratio=linear_ratio) if feed_forward_head else None
            else:
                self.encs = nn.ModuleList([ReZero_Attn_Cell(latent_dim, num_heads, feed_forward_encs[i]) for i in range(len(feed_forward_encs))])
                self.head = ReZero_Attn_Head(latent_dim, num_heads, feed_forward_head) if feed_forward_head else None

    def forward(self, x):
        assert len(x.shape) == 3 and x.shape[1] != 0

        h = x + self.pos(x) if self.positional_encoding else x

        if self.pad_right:
            h = torch.cat([h, self.padding_h.repeat((x.shape[0],1,1))], dim=1)

        for i in range(len(self.encs)):
            if self.rezero:
                # Pure ReZero completely drops LayerNorm and handles its own residuals
                h = self.encs[i](h, h, h)
            else:
                # Standard Pre-Norm
                _h = self.lns[i](h)
                h = self.encs[i](_h, _h, _h) + h

        if self.head is not None:
            if self.rezero:
                h = self.head(h, h, h)
            else:
                _h = self.lns[-1](h)
                h = self.head(_h, _h, _h)

        return h


class Self_Attn_Cell(nn.Module):
    def __init__(self, latent_dim, attn_cell):
        super().__init__()

        self.attn_cell = attn_cell
        # self.norm = nn.LayerNorm(latent_dim)

    def forward(self, x):
        # x = self.norm(x)

        x = self.attn_cell(x, x, x, None)

        return x
    

class Attn_Cell(nn.Module):
    def __init__(self, latent_dim, num_heads, feed_forward):
        super().__init__()

        self.mha = MultiHeadAttention(latent_dim, num_heads=num_heads)
        self.feed_forward = feed_forward

    def forward(self, q, k, v, mask=None):
        x = v
        v = self.mha(q,k,v, mask)[0]

        x = self.feed_forward(v)
        return x
    

class Attn_Head(nn.Module):
    def __init__(self, latent_dim, num_heads, feed_forward, read_from=-1):
        super().__init__()

        self.mha = MultiHeadAttention(latent_dim, num_heads=num_heads)
        self.feed_forward = feed_forward
        self.read_from = read_from

    def forward(self, q, k, v, mask=None):
        x = v
        v = self.mha(q,k,v, mask)[0][:,self.read_from]
        # x = x[:,self.read_from]

        x = self.feed_forward(v)
        return x


class Linear_Attn_Cell(nn.Module):
    def __init__(self, latent_dim, feed_forward, ratio=1):
        super().__init__()

        self.mha = LinearAttention(latent_dim, ratio=ratio)
        self.feed_forward = feed_forward

    def forward(self, q, k, v, mask=None):
        x = v
        v = self.mha(q,k,v, mask)[0]

        x = self.feed_forward(v)
        return x
    

class Linear_Attn_Head(nn.Module):
    def __init__(self, latent_dim, feed_forward, read_from=-1, ratio=1):
        super().__init__()

        self.mha = LinearAttention(latent_dim, ratio=ratio)
        self.feed_forward = feed_forward
        self.read_from = read_from

    def forward(self, q, k, v, mask=None):
        x = v
        v = self.mha(q,k,v, mask)[0][:,self.read_from]
        x = x[:,self.read_from]

        x = self.feed_forward(v)
        return x


from torch.nn.utils.parametrizations import spectral_norm

class ReZero_Attn_Cell(nn.Module):
    def __init__(self, latent_dim, num_heads, feed_forward):
        super().__init__()

        self.mha = MultiHeadAttention(latent_dim, num_heads=num_heads)
        self.feed_forward = feed_forward
        
        self.alpha_attn = nn.Parameter(torch.zeros(1))
        self.alpha_ffn = nn.Parameter(torch.zeros(1))

    def forward(self, q, k, v, mask=None):
        # 1. Attention Branch
        v_attn = self.mha(q, k, v, mask)[0]
        x = q + self.alpha_attn * v_attn

        # 2. Feed-Forward Branch
        ffn_out = self.feed_forward(x)
        x = x + self.alpha_ffn * ffn_out
        
        return x


class ReZero_Linear_Attn_Cell(nn.Module):
    def __init__(self, latent_dim, feed_forward, ratio=1):
        super().__init__()

        self.mha = LinearAttention(latent_dim, ratio=ratio)
        self.feed_forward = feed_forward
        
        self.alpha_attn = nn.Parameter(torch.zeros(1))
        self.alpha_ffn = nn.Parameter(torch.zeros(1))

    def forward(self, q, k, v, mask=None):
        # 1. Attention Branch
        v_attn = self.mha(q, k, v, mask)[0]
        x = q + self.alpha_attn * v_attn

        # 2. Feed-Forward Branch
        ffn_out = self.feed_forward(x)
        x = x + self.alpha_ffn * ffn_out
        
        return x


class ReZero_Attn_Head(nn.Module):
    def __init__(self, latent_dim, num_heads, feed_forward, read_from=-1):
        super().__init__()

        self.mha = MultiHeadAttention(latent_dim, num_heads=num_heads)
        self.feed_forward = feed_forward
        self.read_from = read_from
        
        self.alpha_attn = nn.Parameter(torch.zeros(1))
        self.alpha_ffn = nn.Parameter(torch.zeros(1))

    def forward(self, q, k, v, mask=None):
        # Slice the residual to match the attention output slice
        x = q[:, self.read_from]
        
        # 1. Attention Branch
        v_attn = self.mha(q, k, v, mask)[0][:, self.read_from]
        x = x + self.alpha_attn * v_attn

        # 2. Feed-Forward Branch
        ffn_out = self.feed_forward(x)
        x = x + self.alpha_ffn * ffn_out
        
        return x


class ReZero_Linear_Attn_Head(nn.Module):
    def __init__(self, latent_dim, feed_forward, read_from=-1, ratio=1):
        super().__init__()

        self.mha = LinearAttention(latent_dim, ratio=ratio)
        self.feed_forward = feed_forward
        self.read_from = read_from
        
        self.alpha_attn = nn.Parameter(torch.zeros(1))
        self.alpha_ffn = nn.Parameter(torch.zeros(1))

    def forward(self, q, k, v, mask=None):
        # Slice the residual to match the attention output slice
        x = q[:, self.read_from]
        
        # 1. Attention Branch
        v_attn = self.mha(q, k, v, mask)[0][:, self.read_from]
        x = x + self.alpha_attn * v_attn

        # 2. Feed-Forward Branch
        ffn_out = self.feed_forward(x)
        x = x + self.alpha_ffn * ffn_out
        
        return x
    

class Temporal_Conv(nn.Module):
    def __init__(self, latent_dim, out_dim, kernel_size=2, stride=1, pad_left=0, pad_mod=0, bias=True):
        super().__init__()

        if out_dim is None:
            out_dim = latent_dim
        
        self.pad_left = pad_left
        self.pad_mod = pad_mod

        self.ln = nn.LayerNorm(latent_dim)
        self.x = nn.Conv1d(latent_dim, out_dim, kernel_size=kernel_size, stride=stride, padding=0, bias=bias)

    def forward(self, x):
        
        if self.pad_mod > 0 or self.pad_left > 0:
            p = torch.zeros_like(x[:,:1])
            if self.pad_mod > 0:
                x = torch.cat([p] * (-x.size(1) % self.pad_mod) + [x], dim=1)
            if self.pad_left > 0:
                x = torch.cat([p] * self.pad_left + [x], dim=1)
        
        x = self.x(x.transpose(1,2)).transpose(1,2)

        return x
    

class Temporal_Conv_Shell(nn.Module):
    def __init__(self, feed_forward:nn.Module, pad_left=0, pad_mod=0,):
        super().__init__()
        
        self.pad_left = pad_left
        self.pad_mod = pad_mod

        self.x = feed_forward

    def forward(self, x):
        
        if self.pad_mod > 0 or self.pad_left > 0:
            p = torch.zeros_like(x[:,:1])
            if self.pad_mod > 0:
                x = torch.cat([p] * (-x.size(1) % self.pad_mod) + [x], dim=1)
            if self.pad_left > 0:
                x = torch.cat([p] * self.pad_left + [x], dim=1)
        
        x = self.x(x.transpose(1,2)).transpose(1,2)

        return x

    

def position_encoding(seq_len, d, n=10000, device="cpu"):
    P = np.zeros((seq_len, d))
    for k in range(seq_len):
        for i in np.arange(int(d/2)):
            denominator = np.power(n, 2*i/d)
            P[k, 2*i] = np.sin(k/denominator)
            P[k, 2*i+1] = np.cos(k/denominator)
    return torch.tensor(P, dtype=torch.float32, requires_grad=False, device=device)


def position_encoding2d(seq_shape, d, n=10000, device="cpu"):
    with torch.no_grad():
        P = torch.zeros((d,)+seq_shape, dtype=torch.float64, requires_grad=False, device=device)
        Y = P.clone()
        X = P.clone()
        I = P.clone()
        for y in range(seq_shape[0]):
            Y[:,y] = y
        for x in range(seq_shape[1]):
            X[:,:,x] = x
        X, Y = X[::2], Y[1::2]

        for i in np.arange(int(d/2)):
            I[i] = i
        
        denominator = torch.pow(n+P, 2*I/d)
        P[::2] = torch.sin(Y/denominator[:len(Y)])
        P[1::2] = torch.cos(X/denominator[:len(X)])

        return P.float()
    

class Position_Encoding(nn.Module):
    def __init__(self, max_size=5000, apply_pe=True, reverse=False):
        super().__init__()

        self.positional_encoding = None
        self.max_size = max_size
        self.apply_pe = apply_pe
        self.reverse = reverse

    def forward(self, x):
        if self.positional_encoding is None or x.device != self.positional_encoding.device:
            self.positional_encoding = position_encoding(self.max_size, x.shape[2]).to(x.device).unsqueeze(0)
            self.positional_encoding.requires_grad = False
        elif self.positional_encoding.requires_grad:
            self.positional_encoding.requires_grad = False

        p = self.positional_encoding[:,:x.shape[1]]

        if self.reverse:
            p = p.flip(1)

        
        if not self.apply_pe:
            return p
        return x + p
    

class Learned_Position_Encoding(nn.Module):
    def __init__(self, latent_dim, max_size=5000, apply_pe=True, reverse=False, sinusoidal_weight=1, uniform_weight=0):
        super().__init__()

        self.max_size = max_size
        self.apply_pe = apply_pe
        self.reverse = reverse

        sinusoidal_weight = sinusoidal_weight / (sinusoidal_weight + uniform_weight)
        uniform_weight = uniform_weight / (sinusoidal_weight + uniform_weight)

        self.positional_encoding = nn.Parameter(position_encoding(self.max_size, latent_dim).unsqueeze(0) * sinusoidal_weight + torch.rand(1, self.max_size, latent_dim) * uniform_weight)

    def forward(self, x):

        p = self.positional_encoding[:,:x.shape[1]]

        if self.reverse:
            p = p.flip(1)
        
        if not self.apply_pe:
            return p
        return x + p
    

class Position_Encoding2d(nn.Module):
    def __init__(self, max_shape=(512,512), apply_pe=True, affine_dims=False, stride=1):
        super().__init__()

        self.positional_encoding = None
        self.max_shape = max_shape
        self.apply_pe = apply_pe
        self.affine = nn.Conv2d(affine_dims, affine_dims, 1, bias=False) if affine_dims else nn.Identity()
        self.stride = stride

    def forward(self, x):
        if self.positional_encoding is None or x.device != self.positional_encoding.device:
            self.positional_encoding = position_encoding2d(self.max_shape, x.shape[1], device=x.device).unsqueeze(0)
            self.positional_encoding.requires_grad = False
        elif self.positional_encoding.requires_grad:
            self.positional_encoding.requires_grad = False

        p = self.affine(self.positional_encoding[:,:,:x.shape[2]*self.stride:self.stride,:x.shape[3]*self.stride:self.stride])

        if not self.apply_pe:
            return p
        return x + p
        

class Attn_Mask(nn.Module):
    def __init__(self):
        super().__init__()

        self.mask = None

    def forward(self, x):
        batch_size, seq_len, _ = x.size()
        return torch.tril(torch.ones(seq_len, seq_len, device=x.device)).view(1, seq_len, seq_len).repeat(batch_size, 1, 1)
        
    

class ScaledDotProductAttention(nn.Module):
    """
    Scaled Dot-Product Attention proposed in "Attention Is All You Need"
    Compute the dot products of the query with all keys, divide each by sqrt(dim),
    and apply a softmax function to obtain the weights on the values

    Args: dim, mask
        dim (int): dimention of attention
        mask (torch.Tensor): tensor containing indices to be preserved

    Inputs: query, key, value, mask
        - **query** (batch, q_len, d_model): tensor containing projection vector for decoder.
        - **key** (batch, k_len, d_model): tensor containing projection vector for encoder.
        - **value** (batch, v_len, d_model): tensor containing features of the encoded input sequence.
        - **mask** (-): tensor containing indices to be preserved

    Returns: context, attn
        - **context**: tensor containing the context vector from attention mechanism.
        - **attn**: tensor containing the attention (alignment) from the encoder outputs.
    """
    def __init__(self, dim: int):
        super(ScaledDotProductAttention, self).__init__()
        self.sqrt_dim = nn.Parameter(torch.tensor(1/np.sqrt(dim), dtype=torch.float32), requires_grad=True)

    def forward(self, query: Tensor, key: Tensor, value: Tensor, mask: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        score = torch.bmm(query, key.transpose(1, 2)) * self.sqrt_dim

        if mask is not None:
            score.masked_fill_(mask.view(score.size()).logical_not(), -float('Inf'))

        attn = F.softmax(score, -1) 
        context = torch.bmm(attn, value)
        return context, attn



class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention proposed in "Attention Is All You Need"
    Instead of performing a single attention function with d_model-dimensional keys, values, and queries,
    project the queries, keys and values h times with different, learned linear projections to d_head dimensions.
    These are concatenated and once again projected, resulting in the final values.
    Multi-head attention allows the model to jointly attend to information from different representation
    subspaces at different positions.

    MultiHead(Q, K, V) = Concat(head_1, ..., head_h) · W_o
        where head_i = Attention(Q · W_q, K · W_k, V · W_v)

    Args:
        d_model (int): The dimension of keys / values / quries
        num_heads (int): The number of attention heads.

    Inputs: query, key, value, mask
        - **query** (batch, q_len, d_model): In transformer, three different ways:
            Case 1: come from previoys decoder layer
            Case 2: come from the input embedding
            Case 3: come from the output embedding (masked)

        - **key** (batch, k_len, d_model): In transformer, three different ways:
            Case 1: come from the output of the encoder
            Case 2: come from the input embeddings
            Case 3: come from the output embedding (masked)

        - **value** (batch, v_len, d_model): In transformer, three different ways:
            Case 1: come from the output of the encoder
            Case 2: come from the input embeddings
            Case 3: come from the output embedding (masked)

        - **mask** (-): tensor containing indices to be preserved

    Returns: output, attn
        - **output** (batch, output_len, dimensions): tensor containing the attended output features.
        - **attn** (batch * num_heads, v_len): tensor containing the attention (alignment) from the encoder outputs.
    """
    def __init__(self, d_model, num_heads):
        super(MultiHeadAttention, self).__init__()

        assert d_model % num_heads == 0, "d_model % num_heads should be zero."

        self.d_head = int(d_model / num_heads)
        self.num_heads = num_heads
        self.scaled_dot_attn = ScaledDotProductAttention(self.d_head)

        self.query_proj = nn.Linear(d_model, self.d_head * num_heads, bias=False)
        self.key_proj = nn.Linear(d_model, self.d_head * num_heads, bias=False)
        self.value_proj = nn.Linear(d_model, self.d_head * num_heads, bias=False)

    def forward(
            self,
            query: Tensor,
            key: Tensor,
            value: Tensor,
            mask: Optional[Tensor] = None
    ) -> Tuple[Tensor, Tensor]:
        batch_size = value.size(0)

        query = self.query_proj(query).view(batch_size, -1, self.num_heads, self.d_head)  # B x Q_LEN x N x D
        key = self.key_proj(key).view(batch_size, -1, self.num_heads, self.d_head)      # B x K_LENxNxD
        value = self.value_proj(value).view(batch_size, -1, self.num_heads, self.d_head)  # B x V_LEN x N x D

        query = query.permute(2, 0, 1, 3).contiguous().view(batch_size * self.num_heads, -1, self.d_head)  # BN x Q_LEN x D
        key = key.permute(2, 0, 1, 3).contiguous().view(batch_size * self.num_heads, -1, self.d_head)      # BN x K_LEN x D
        value = value.permute(2, 0, 1, 3).contiguous().view(batch_size * self.num_heads, -1, self.d_head)  # BN x V_LEN x D

        if mask is not None:
            mask = mask.unsqueeze(1).repeat(1, self.num_heads, 1, 1)  # B x N x Q_LEN x K_LEN

        context, attn = self.scaled_dot_attn(query, key, value, mask)

        context = context.view(self.num_heads, batch_size, -1, self.d_head)
        context = context.permute(1, 2, 0, 3).contiguous().view(batch_size, -1, self.num_heads * self.d_head)  # B x T x ND

        return context, attn
    

class MultiHeadAttention2d(nn.Module):
    """
    Multi-Head Attention proposed in "Attention Is All You Need"
    Instead of performing a single attention function with d_model-dimensional keys, values, and queries,
    project the queries, keys and values h times with different, learned linear projections to d_head dimensions.
    These are concatenated and once again projected, resulting in the final values.
    Multi-head attention allows the model to jointly attend to information from different representation
    subspaces at different positions.

    MultiHead(Q, K, V) = Concat(head_1, ..., head_h) · W_o
        where head_i = Attention(Q · W_q, K · W_k, V · W_v)

    Args:
        d_model (int): The dimension of keys / values / quries
        num_heads (int): The number of attention heads.

    Inputs: query, key, value, mask
        - **query** (batch, q_len, d_model): In transformer, three different ways:
            Case 1: come from previoys decoder layer
            Case 2: come from the input embedding
            Case 3: come from the output embedding (masked)

        - **key** (batch, k_len, d_model): In transformer, three different ways:
            Case 1: come from the output of the encoder
            Case 2: come from the input embeddings
            Case 3: come from the output embedding (masked)

        - **value** (batch, v_len, d_model): In transformer, three different ways:
            Case 1: come from the output of the encoder
            Case 2: come from the input embeddings
            Case 3: come from the output embedding (masked)

        - **mask** (-): tensor containing indices to be preserved

    Returns: output, attn
        - **output** (batch, output_len, dimensions): tensor containing the attended output features.
        - **attn** (batch * num_heads, v_len): tensor containing the attention (alignment) from the encoder outputs.
    """
    def __init__(self, d_model, num_heads, context_only=True):
        super().__init__()

        self.context_only = context_only

        assert d_model % num_heads == 0, "d_model % num_heads should be zero."

        self.d_head = int(d_model / num_heads)
        self.num_heads = num_heads
        self.scaled_dot_attn = ScaledDotProductAttention(self.d_head)

        self.query_proj = nn.Linear(d_model, self.d_head * num_heads, bias=False)
        self.key_proj = nn.Linear(d_model, self.d_head * num_heads, bias=False)
        self.value_proj = nn.Linear(d_model, self.d_head * num_heads, bias=False)

    def forward(
            self,
            query: Tensor,
            key: Tensor = None,
            value: Tensor = None,
            mask: Optional[Tensor] = None
    ) -> Tuple[Tensor, Tensor]:
        batch_size = query.size(0)

        y, x = query.shape[-2:]

        if key is None:
            key = query
        if value is None:
            value = query

        query = query.permute(0, 2, 3, 1).contiguous().view(query.shape[0], -1, query.shape[1])  # BN x Q_LEN x D
        key = key.permute(0, 2, 3, 1).contiguous().view(key.shape[0], -1, key.shape[1])      # BN x K_LEN x D
        value = value.permute(0, 2, 3, 1).contiguous().view(value.shape[0], -1, value.shape[1])  # BN x V_LEN x D

        query = self.query_proj(query).view(batch_size, -1, self.num_heads, self.d_head)  # B x Q_LEN x N x D
        key = self.key_proj(key).view(batch_size, -1, self.num_heads, self.d_head)      # B x K_LENxNxD
        value = self.value_proj(value).view(batch_size, -1, self.num_heads, self.d_head)  # B x V_LEN x N x D

        query = query.permute(2, 0, 1, 3).contiguous().view(batch_size * self.num_heads, -1, self.d_head)  # BN x Q_LEN x D
        key = key.permute(2, 0, 1, 3).contiguous().view(batch_size * self.num_heads, -1, self.d_head)      # BN x K_LEN x D
        value = value.permute(2, 0, 1, 3).contiguous().view(batch_size * self.num_heads, -1, self.d_head)  # BN x V_LEN x D

        if mask is not None:
            mask = mask.unsqueeze(1).repeat(1, self.num_heads, 1, 1)  # B x N x Q_LEN x K_LEN

        context, attn = self.scaled_dot_attn(query, key, value, mask)

        context = context.view(self.num_heads, batch_size, -1, self.d_head)
        context = context.permute(1, 0, 3, 2).contiguous().view(batch_size, self.num_heads * self.d_head, y, x)  # B x T x ND

        if self.context_only:
            return context
        else:
            return context, attn
        


class LinearAttention(nn.Module):
    """
    Multi-Head Attention proposed in "Attention Is All You Need"
    Instead of performing a single attention function with d_model-dimensional keys, values, and queries,
    project the queries, keys and values h times with different, learned linear projections to d_head dimensions.
    These are concatenated and once again projected, resulting in the final values.
    Multi-head attention allows the model to jointly attend to information from different representation
    subspaces at different positions.

    MultiHead(Q, K, V) = Concat(head_1, ..., head_h) · W_o
        where head_i = Attention(Q · W_q, K · W_k, V · W_v)

    Args:
        d_model (int): The dimension of keys / values / quries
        num_heads (int): The number of attention heads.

    Inputs: query, key, value, mask
        - **query** (batch, q_len, d_model): In transformer, three different ways:
            Case 1: come from previoys decoder layer
            Case 2: come from the input embedding
            Case 3: come from the output embedding (masked)

        - **key** (batch, k_len, d_model): In transformer, three different ways:
            Case 1: come from the output of the encoder
            Case 2: come from the input embeddings
            Case 3: come from the output embedding (masked)

        - **value** (batch, v_len, d_model): In transformer, three different ways:
            Case 1: come from the output of the encoder
            Case 2: come from the input embeddings
            Case 3: come from the output embedding (masked)

        - **mask** (-): tensor containing indices to be preserved

    Returns: output, attn
        - **output** (batch, output_len, dimensions): tensor containing the attended output features.
        - **attn** (batch * num_heads, v_len): tensor containing the attention (alignment) from the encoder outputs.
    """
    def __init__(self, d_model, ratio=1):
        super().__init__()

        self.d_scaled = self.d_model = d_model

        if ratio < 1:
            self.d_scaled = int(ratio * d_model)
        self.d_scaled = math.ceil(self.d_scaled / 128) * 128

        assert self.d_scaled > 0

        self.query_proj = nn.Sequential(
            nn.Linear(d_model, self.d_scaled, bias=False),
        )
        self.key_proj = nn.Sequential(
            nn.Linear(d_model, self.d_scaled, bias=False),
        )
        self.value_proj = nn.Sequential(
            nn.Linear(d_model, self.d_scaled, bias=False),
        )
        self.G_proj = nn.Sequential(
            nn.LayerNorm(self.d_scaled),
            SoLUX(self.d_scaled, 128),
        )

        self.up_scale = nn.Sequential(
            nn.Linear(self.d_scaled, d_model) if self.d_scaled != d_model else nn.Identity(),
            nn.LayerNorm(d_model),
        )

        self.scale1 = nn.Parameter(torch.tensor(1, dtype=torch.float),requires_grad = True)
        self.scale2 = nn.Parameter(torch.tensor(1, dtype=torch.float),requires_grad = True)

    def forward(
            self,
            query: Tensor,
            key: Tensor,
            value: Tensor,
            mask: Tensor, # not used
    ) -> Tuple[Tensor, Tensor]:

        query = self.query_proj(query) # B x T x D
        key = self.key_proj(key) # B x T x D
        value = self.value_proj(value) # B x T x D

        key = key.transpose(1, 2).contiguous() # B x D x T

        Ts = 1/key.shape[-1] * self.scale1
        Ds = 1/self.d_model * self.scale2

        G = torch.bmm(key, value) * Ts # B x D x D
        G = self.G_proj(G)
        
        E = torch.bmm(query, G) * Ds # B x T x D

        return self.up_scale(E), None



import torch
import torch.nn as nn
import torch.nn.functional as F


class LinearMoE(nn.Module):
    """
    Pure soft-routing MoE Linear layer with:

    - Epsilon-controlled softness (temperature)
    - Optional low-rank gating (U @ V)
    - Optional two-stage gating (coarse groups -> fine experts)
    - Optional low-rank experts (shared U, per-expert V)
    - Optional projection of routing pattern into output space
    - Optional load-balancing loss helper
    """

    def __init__(
        self,
        d_in,
        d_out,
        num_experts,
        noise_std=0.1,
        use_gate_projection=True,
        gate_proj_scale=0.01,
        min_softness=0.20,
        max_softness=1.0,
        min_epsilon=0.00,
        max_epsilon=1.0,
        # ---- Gating options ----
        use_low_rank_gating=True,
        gate_rank=None,
        use_two_stage_gating=True,
        num_groups=2,
        # ---- Expert low-rank option ----
        use_low_rank_experts=True,
        expert_rank=None,
    ):
        super().__init__()

        self.usage_history = []
        self.max_usage_history = 1000   # keep last N batches

        assert num_groups >= 1 and num_experts % num_groups == 0

        if gate_rank is None and use_low_rank_gating:
            gate_rank = min(16, d_in // 2)

        if expert_rank is None and use_low_rank_experts:
            expert_rank = min(16, d_in // 2, d_out // 2)

        self.d_in = d_in
        self.d_out = d_out
        self.num_experts = num_experts
        self.noise_std = noise_std

        self.use_gate_projection = use_gate_projection
        self.use_low_rank_gating = use_low_rank_gating
        self.use_two_stage_gating = use_two_stage_gating
        self.num_groups = num_groups
        self.experts_per_group = num_experts // num_groups

        self.use_low_rank_experts = use_low_rank_experts
        self.expert_rank = expert_rank

        # ---- Experts ----
        if use_low_rank_experts:
            # Shared U: (d_in, r)
            self.expert_U = nn.Parameter(torch.empty(d_in, expert_rank))
            # Per-expert V: (E, d_out, r)
            self.expert_V = nn.Parameter(torch.empty(num_experts, d_out, expert_rank))
            self.experts = None
        else:
            # Full experts: (E, d_in, d_out)
            self.experts = nn.Parameter(torch.empty(num_experts, d_in, d_out))
            self.expert_U = None
            self.expert_V = None

        # ---- Gating parameters ----
        # Coarse gate over groups
        if use_two_stage_gating and num_groups > 1:
            self.coarse_gate = nn.Parameter(torch.empty(d_in, num_groups))
            # scale to prevent coarse gate from dominating fine gate
            self.coarse_scale = nn.Parameter(torch.tensor(0.5))
        else:
            self.coarse_gate = None
            self.coarse_scale = None

        # Fine gate: full or low-rank
        if use_low_rank_gating:
            self.gate_u = nn.Parameter(torch.empty(d_in, gate_rank))
            self.gate_v = nn.Parameter(torch.empty(gate_rank, num_experts))
            self.gate = None
        else:
            self.gate = nn.Parameter(torch.empty(d_in, num_experts))
            self.gate_u = None
            self.gate_v = None

        # ---- Softness control ----
        self.epsilon = 1.0
        self.min_softness = float(min_softness)
        self.max_softness = float(max_softness)
        self.min_epsilon = float(min_epsilon)
        self.max_epsilon = float(max_epsilon)

        # ---- Optional projection of routing pattern ----
        if use_gate_projection:
            self.gate_proj = nn.Linear(num_experts, d_out)
            self.gate_proj_scale = nn.Parameter(torch.tensor(gate_proj_scale))
        else:
            self.gate_proj = None
            self.gate_proj_scale = None

        # for external load-balancing loss
        self.last_weights = None

        self.reset_parameters()

    def reset_parameters(self):
        # Experts
        if self.experts is not None:
            nn.init.xavier_uniform_(self.experts)
        if self.expert_U is not None:
            # orthogonal init to encourage diverse expert inputs
            nn.init.orthogonal_(self.expert_U)
        if self.expert_V is not None:
            nn.init.xavier_uniform_(self.expert_V)

        # Gating
        if self.gate is not None:
            nn.init.xavier_uniform_(self.gate)
        if self.gate_u is not None:
            nn.init.xavier_uniform_(self.gate_u)
        if self.gate_v is not None:
            nn.init.xavier_uniform_(self.gate_v)
        if self.coarse_gate is not None:
            nn.init.xavier_uniform_(self.coarse_gate)

        # Projection
        if self.gate_proj is not None:
            nn.init.xavier_uniform_(self.gate_proj.weight)
            nn.init.zeros_(self.gate_proj.bias)

    # -----------------------------------------------------
    # Softness schedule
    # -----------------------------------------------------
    def _compute_softness(self):
        eps = max(
            0.0,
            min(
                1.0,
                (float(self.epsilon) - self.min_epsilon)
                / (self.max_epsilon - self.min_epsilon),
            ),
        )
        return eps * (self.max_softness - self.min_softness) + self.min_softness

    # -----------------------------------------------------
    # Gating
    # -----------------------------------------------------
    def _compute_gate_scores(self, x, softness: float):
        B = x.size(0)

        # Fine gating
        if self.use_low_rank_gating:
            h = x @ self.gate_u          # (B, r)
            fine_scores = h @ self.gate_v  # (B, E)
        else:
            fine_scores = x @ self.gate  # (B, E)

        # Coarse gating
        if self.coarse_gate is not None:
            coarse_scores = x @ self.coarse_gate  # (B, G)

            fine_grouped = fine_scores.view(
                B, self.num_groups, self.experts_per_group
            )
            coarse_expanded = coarse_scores.unsqueeze(-1)

            combined = fine_grouped + self.coarse_scale * coarse_expanded
            gate_scores = combined.view(B, self.num_experts)
        else:
            gate_scores = fine_scores

        # scale noise by softness so it doesn't dominate when routing is sharp
        if self.training and self.noise_std > 0:
            effective_noise = self.noise_std * softness
            if effective_noise > 0:
                gate_scores = gate_scores + torch.randn_like(gate_scores) * effective_noise

        return gate_scores

    # -----------------------------------------------------
    # Forward
    # -----------------------------------------------------
    def forward(self, x):
        output_shape = None
        if x.dim() != 2:
            output_shape = x.shape[:-1]
            x = x.reshape(-1, x.size(-1))

        B = x.size(0)
        E = self.num_experts

        # ---- Softness ----
        softness = self._compute_softness()
        temp = max(softness, 1e-8)

        # ---- Gating ----
        gate_scores = self._compute_gate_scores(x, softness)
        weights = F.softmax(gate_scores / temp, dim=-1)  # (B, E)
        self.last_weights = weights  # for external load-balancing loss

        # ---- Track expert usage ----
        if self.training:
            with torch.no_grad():
                usage = weights.mean(dim=0)  # (E,)
                self.usage_history.append(usage.detach().cpu())
                if len(self.usage_history) > self.max_usage_history:
                    self.usage_history.pop(0)

        # ---- Expert application ----
        if self.use_low_rank_experts:
            # Shared U: (d_in, r)
            # Per-expert V: (E, d_out, r)
            # x @ U = (B, r)
            h = x @ self.expert_U  # (B, r)

            # expert_outputs[b, e, :] = h[b] @ V_e^T
            # (B, r) @ (E, d_out, r)^T -> (B, E, d_out)
            expert_outputs = torch.einsum("br,edr->bed", h, self.expert_V)
        else:
            # Full experts: (E, d_in, d_out)
            expert_outputs = torch.einsum("bd,edh->beh", x, self.experts)

        # Weighted sum
        y = (expert_outputs * weights.unsqueeze(-1)).sum(dim=1)

        # Optional projection
        if self.gate_proj is not None:
            y = y + self.gate_proj_scale * self.gate_proj(weights.detach())

        if output_shape is not None:
            y = y.view(*output_shape, self.d_out)

        return y

    # -----------------------------------------------------
    # Optional load-balancing loss helper
    # -----------------------------------------------------
    def load_balance_loss(self, weights=None):
        """
        Compute a simple load-balancing loss over experts.

        If `weights` is None, uses `self.last_weights` from the last forward pass.
        Returns a scalar loss (can be scaled and added to your main loss).
        """
        if weights is None:
            weights = self.last_weights
        if weights is None:
            raise RuntimeError("No routing weights available for load_balance_loss.")

        # weights: (B, E)
        importance = weights.mean(dim=0)  # (E,)
        # encourage high-entropy, non-collapsed expert usage
        loss = (importance * torch.log(importance + 1e-8)).sum()
        return loss
    # -----------------------------------------------------
    # Statistics gathering
    # -----------------------------------------------------
    def get_expert_usage(self, aggregate=True):
        """
        Returns expert usage statistics.

        If aggregate=True:
            returns the mean usage over the stored history (E,)
        Else:
            returns the full list of usage vectors (T, E)
        """
        if len(self.usage_history) == 0:
            return None

        hist = torch.stack(self.usage_history, dim=0)  # (T, E)

        if aggregate:
            return hist.mean(dim=0)
        return hist

