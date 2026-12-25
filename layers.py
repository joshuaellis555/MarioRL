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
            Expand_Latent(output_dim),
        ) if input_dim < output_dim else nn.Sequential(
            nn.Conv2d(input_dim, output_dim, 1),
        ) if input_dim > output_dim else nn.Identity()

        self.redim_latent = nn.Sequential(
            Expand_Latent(latent_dim),
        ) if input_dim < latent_dim else nn.Sequential(
            nn.Conv2d(input_dim, latent_dim, 1),
        ) if input_dim > latent_dim else nn.Identity()

        self.redim_output = nn.Sequential(
            Expand_Latent(output_dim),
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
            Expand_Latent(output_dim),
        ) if input_dim < output_dim else nn.Sequential(
            nn.Conv2d(input_dim, output_dim, 1),
        ) if input_dim > output_dim else nn.Identity()

        self.redim_latent = nn.Sequential(
            Expand_Latent(latent_dim),
        ) if input_dim < latent_dim else nn.Sequential(
            nn.Conv2d(input_dim, latent_dim, 1),
        ) if input_dim > latent_dim else nn.Identity()

        self.redim_output = nn.Sequential(
            Expand_Latent(output_dim),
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
            Expand_Latent(output_dim),
        ) if input_dim < output_dim else nn.Sequential(
            nn.Conv2d(input_dim, output_dim, 1),
        ) if input_dim > output_dim else nn.Identity()

        self.redim_latent = nn.Sequential(
            Expand_Latent(latent_dim),
        ) if input_dim < latent_dim else nn.Sequential(
            nn.Conv2d(input_dim, latent_dim, 1),
        ) if input_dim > latent_dim else nn.Identity()

        self.redim_output = nn.Sequential(
            Expand_Latent(output_dim),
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
            Expand_Latent(output_dim),
        ) if input_dim < output_dim else nn.Sequential(
            nn.Conv2d(input_dim, output_dim, 1),
        ) if input_dim > output_dim else nn.Identity()

        self.redim_latent = nn.Sequential(
            Expand_Latent(latent_dim),
        ) if input_dim < latent_dim else nn.Sequential(
            nn.Conv2d(input_dim, latent_dim, 1),
        ) if input_dim > latent_dim else nn.Identity()

        self.redim_output = nn.Sequential(
            Expand_Latent(output_dim),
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
            Expand_Latent(output_dim),
        ) if input_dim < output_dim else nn.Sequential(
            nn.Conv2d(input_dim, output_dim, 1),
        ) if input_dim > output_dim else nn.Identity()

        self.redim_latent = nn.Sequential(
            Expand_Latent(latent_dim),
        ) if input_dim < latent_dim else nn.Sequential(
            nn.Conv2d(input_dim, latent_dim, 1),
        ) if input_dim > latent_dim else nn.Identity()

        self.redim_output = nn.Sequential(
            Expand_Latent(output_dim),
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
            Expand_Latent(output_dim),
        ) if input_dim < output_dim else nn.Sequential(
            nn.Conv2d(input_dim, output_dim, 1),
        ) if input_dim > output_dim else nn.Identity()

        self.redim_latent = nn.Sequential(
            Expand_Latent(latent_dim),
        ) if input_dim < latent_dim else nn.Sequential(
            nn.Conv2d(input_dim, latent_dim, 1),
        ) if input_dim > latent_dim else nn.Identity()

        self.redim_output = nn.Sequential(
            Expand_Latent(output_dim),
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
            Expand_Latent(output_dim),
        ) if input_dim < output_dim else nn.Sequential(
            nn.Conv2d(input_dim, output_dim, 1),
        ) if input_dim > output_dim else nn.Identity()

        self.redim_latent = nn.Sequential(
            Expand_Latent(latent_dim),
        ) if input_dim < latent_dim else nn.Sequential(
            nn.Conv2d(input_dim, latent_dim, 1),
        ) if input_dim > latent_dim else nn.Identity()

        self.redim_output = nn.Sequential(
            Expand_Latent(output_dim),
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
            Expand_Latent(output_dim),
        ) if input_dim > output_dim else nn.Sequential(
            nn.Linear(input_dim, output_dim),
        ) if input_dim < output_dim else nn.Identity()

        self.redim_latent = nn.Sequential(
            Expand_Latent(latent_dim),
        ) if input_dim > latent_dim else nn.Sequential(
            nn.Linear(input_dim, latent_dim),
        ) if input_dim < latent_dim else nn.Identity()

        self.redim_output = nn.Sequential(
            Expand_Latent(output_dim),
        ) if latent_dim > output_dim else nn.Sequential(
            nn.Linear(latent_dim, output_dim),
        ) if latent_dim < output_dim else nn.Identity()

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
    

class ResNet_Blocks_LinearMoE(nn.Module):
    def __init__(self, input_dim, cells_per_block, latent_dim, num_blocks, num_experts=16, output_dim=None, dropout=None, max_epsilon=1.0):
        super().__init__()

        self.num_blocks = num_blocks

        if output_dim is None:
            output_dim = latent_dim

        self.redim = nn.Sequential(
            Expand_Latent(output_dim),
        ) if input_dim > output_dim else nn.Sequential(
            nn.Linear(input_dim, output_dim),
        ) if input_dim < output_dim else nn.Identity()

        self.redim_latent = nn.Sequential(
            Expand_Latent(latent_dim),
        ) if input_dim > latent_dim else nn.Sequential(
            nn.Linear(input_dim, latent_dim),
        ) if input_dim < latent_dim else nn.Identity()

        self.redim_output = nn.Sequential(
            Expand_Latent(output_dim),
        ) if latent_dim > output_dim else nn.Sequential(
            nn.Linear(latent_dim, output_dim),
        ) if latent_dim < output_dim else nn.Identity()

        self.blocks = nn.ModuleList()

        for _ in range(num_blocks):
            self.blocks.append(
                ResNet_LinearMoE(latent_dim, cells_per_block, latent_dim, num_experts=num_experts, dropout=dropout, max_epsilon=max_epsilon)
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
            Expand_Latent(latent_dim),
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
            Expand_Latent(latent_dim),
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
            Expand_Latent(latent_dim),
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
            Expand_Latent(latent_dim),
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
            Expand_Latent(latent_dim),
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
            Expand_Latent(latent_dim),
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
            Expand_Latent(latent_dim),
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
            Expand_Latent(latent_dim),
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
                # SoLUX(latent_dim*4),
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
    

class ResNet_LinearMoE(nn.Module):
    def __init__(self, input_dim, cells_per_block, latent_dim, num_experts=16, dropout=None, max_epsilon=1.0):
        super().__init__()

        self.cells_per_block = cells_per_block

        self.cells = nn.ModuleList()

        self.redim = nn.Sequential(
            Expand_Latent(latent_dim),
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
                    LinearMoE(latent_dim, latent_dim, num_experts=num_experts, max_epsilon=max_epsilon),
                    nn.Linear(latent_dim, latent_dim),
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
                        SoLUX(in_channels*4),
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
                # SoLUX2d(latent_dim*4),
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

class SoLUX(nn.Module):
    def __init__(self, input_dim):
        super().__init__()

        self.input_dim = input_dim

        self.a = nn.Linear(input_dim, input_dim, bias=False)
        torch.nn.init.constant_(self.a.weight, 0)

    def forward(self, x):

        a = self.a(x)

        a = torch.softmax(a, dim=-1) * self.input_dim

        return x * a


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


# class Variational_Cell2d(nn.Module):

#     def __init__(self, features):
#         super(Variational_Cell2d, self).__init__()
#         self.norm = nn.Sequential(
#             nn.GroupNorm(1, features),
#         )

#         self.mu = nn.Conv2d(features, features, 1, bias=False)
#         torch.nn.init.constant_(self.mu.weight, 0)
#         self.logvar = nn.Conv2d(features, features, 1, bias=False)
#         torch.nn.init.constant_(self.logvar.weight, 0)

#     def forward(self, x:Tensor, beta=1.0):
#         _x = self.norm(x)
#         mu, logvar = self.mu(_x), self.logvar(_x)

#         std = torch.exp(0.5*logvar)
#         eps = torch.randn_like(std) * beta
#         z = eps.mul(std).add_(mu)

#         z = z + x

#         return z, mu, logvar


class Variational_Cell(nn.Module):

    def __init__(self, features, feed_forward=None):
        super().__init__()
        self.norm = nn.Sequential(
            nn.LayerNorm(features),
        )
        self.mu = nn.Sequential(
            nn.Linear(features, features*4),
            SoLUX(features*4),
            nn.Linear(features*4, features),
        )
        self.logvar = nn.Sequential(
            nn.Linear(features, features*4),
            SoLUX(features*4),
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





# # class Expert_Layers2d(nn.Module):
# #     

# #     def __init__(self, in_features, out_features, n, k, dropout=0.0):
# #         super(Expert_Layers2d, self).__init__()
# #         self.out_features = out_features
# #         self.d = Expert_Layers(in_features, out_features, n, k, dropout=dropout)

# #     def forward(self, x:Tensor):
# #         s = x.shape
# #         x = x.permute((0,2,3,1)).reshape((s[0]*s[2]*s[3], s[1]))
# #         x = self.d(x)
# #         x = x.reshape((s[0], s[2], s[3], s[1])).permute((0,3,1,2))

# #         return x
    
# class Expert_Layers_Time(nn.Module):
    

#     def __init__(self, in_features, out_features, n, k, r, dropout=0.0):
#         super(Expert_Layers_Time, self).__init__()
#         self.out_features = out_features
#         self.d = Expert_Layers(in_features, out_features, n, k, r, dropout=dropout)

#     def forward(self, x:Tensor):
#         s = x.shape
#         x = x.reshape((s[0]*s[1], s[2]))
#         x = self.d(x)
#         x = x.reshape((s[0], s[1], self.out_features))

#         return x


# class Expert_Layers(nn.Module):
    

#     def __init__(self, in_features, out_features, n, k, r, dropout=0.0, bias=True):
#         super(Expert_Layers, self).__init__()
        
#         self.n = n
#         self.k = k
#         self.r = r
#         self.out_features = out_features
#         assert out_features % n == 0

#         self.norm = nn.Sequential(
#             nn.LayerNorm(in_features),
#             # nn.Tanh(),
#             # nn.ReLU(),
#         )

#         self.w1 = nn.Linear(in_features, n, bias=False)
#         stdv = 1. / math.sqrt(k)
#         self.w1.weight.data.uniform_(-stdv, stdv)
#         # self.w1.bias.data.uniform_(-stdv, stdv)

#         self.w2 = nn.Linear(in_features, out_features*r, bias=False)
#         stdv = 1. / math.sqrt(self.out_features//self.n*self.r)
#         self.w2.weight.data.uniform_(-stdv, stdv)
#         # self.w2.bias.data.uniform_(-stdv, stdv)

#         self.w3 = nn.Linear(self.out_features//self.n*r, out_features, bias=bias)
#         self.dropout = dropout 

#     def forward(self, x:Tensor):
#         _x = self.norm(x)
#         _x:Tensor = self.w1(_x)

#         if self.training and self.dropout > 0:
#             mask = torch.rand_like(_x) < self.dropout
#             _x = _x.masked_fill(mask, -torch.inf)

#         v, idx = torch.topk(_x, self.k, dim=-1)
#         v = torch.nan_to_num(v, neginf=0)
#         v = v.unsqueeze(1)
#         idx = idx.unsqueeze(1).repeat(1,self.out_features//self.n*self.r,1)

#         x = self.w2(x).reshape((x.shape[0], self.out_features//self.n*self.r, self.n)).gather(dim=-1, index=idx, sparse_grad=False)
#         x = torch.sum(x * v, dim=-1)

#         return self.w3(x)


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
    
# class Attn_Cell(nn.Module):
#     def __init__(self, latent_dim, num_heads, feed_forward):
#         super().__init__()

#         self.mha = MultiHeadAttention(latent_dim, num_heads=num_heads)
#         self.feed_forward = feed_forward

#     def forward(self, q, k, v, mask=None):
#         x = v
#         v = self.mha(q,k,v, mask)[0]
#         x = (x + v) 

#         _x = x
#         x = self.feed_forward(x)
#         x = (x + _x) 
#         return x
    
class TEnc_Head(nn.Module):
    def __init__(self, latent_dim, num_heads, num_cells, max_size=5000, positional_encoding=True, read_from=None):
        super().__init__()

        self.read_from = read_from

        assert num_cells >= 2

        self.cells = TEnc_Cell(latent_dim, num_heads, num_cells-1, positional_encoding=positional_encoding, remove_pos=False)

        self.head = Attn_Head(latent_dim, num_heads,
            feed_forward=nn.Sequential(
                nn.Linear(latent_dim, latent_dim*4),
                SoLUX(latent_dim*4),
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
                    SoLUX(latent_dim*4),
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
    def __init__(self, latent_dim, feed_forward_encs, feed_forward_head=None, positional_encoder=None, pad_right=False, num_heads=1, linear=False, linear_ratio=1.0):
        super().__init__()

        self.positional_encoding = bool(positional_encoder)
        self.pos = positional_encoder if self.positional_encoding else None

        self.pad_right = pad_right
        self.padding_h = nn.Parameter((torch.rand((1,1,latent_dim), dtype=torch.float32)-0.5)*2/math.sqrt(latent_dim), requires_grad=True)

        self.lns = nn.ModuleList(
            [nn.LayerNorm(latent_dim) for _ in range(len(feed_forward_encs)+(1 if feed_forward_head else 0))]
        )
        
        if linear:
            self.encs = nn.ModuleList(
                [Linear_Attn_Cell(latent_dim, feed_forward_encs[i], ratio=linear_ratio) for i in range(len(feed_forward_encs))]
            )
            self.head = Linear_Attn_Head(latent_dim, feed_forward_head, ratio=linear_ratio) if feed_forward_head else None
        else:
            self.encs = nn.ModuleList(
                [Attn_Cell(latent_dim, num_heads, feed_forward_encs[i]) for i in range(len(feed_forward_encs))]
            )
            self.head = Attn_Head(latent_dim, num_heads, feed_forward_head) if feed_forward_head else None
        
        # self.masker = Attn_Mask()
        # self.mmha = MultiHeadAttention(latent_dim, num_heads=num_heads)

        # self.merge = nn.ParameterList([
        #     nn.Parameter(torch.tensor(1, dtype=torch.float),requires_grad = True) for _ in range(len(feed_forward_encs))
        # ])

    def forward(self, x):
        assert len(x.shape) == 3 and x.shape[1] != 0

        if self.positional_encoding:
            h = x + self.pos(x)
        else:
            h = x

        if self.pad_right:
            h = torch.cat([h, self.padding_h.repeat((x.shape[0],1,1))], dim=1)

        for i in range(len(self.encs)):
            _h = self.lns[i](h)
            h = self.encs[i](_h, _h, _h) + h

        if self.head is not None:
            _h = self.lns[-1](h)
            h = self.head(_h, _h, _h)

        return h
    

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
    

class Self_Attn_Cell(nn.Module):
    def __init__(self, latent_dim, attn_cell):
        super().__init__()

        self.attn_cell = attn_cell
        # self.norm = nn.LayerNorm(latent_dim)

    def forward(self, x):
        # x = self.norm(x)

        x = self.attn_cell(x, x, x, None)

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


# class Transformer(nn.Module):
#     def __init__(self, latent_dim, num_heads, feed_forward_enc, feed_forward_dec, positional_encoding=True, pad_right=False):
#         super().__init__()

#         self.positional_encoding = positional_encoding
#         self.pos = Position_Encoding(apply_pe=False) if positional_encoding else None

#         self.pad_right = pad_right
#         self.padding_x = nn.Parameter((torch.ones((1,1,latent_dim), dtype=torch.float32)-0.5)*2/math.sqrt(latent_dim), requires_grad=True) if self.pad_right else None
#         self.padding_h = nn.Parameter((torch.ones((1,1,latent_dim), dtype=torch.float32)-0.5)*2/math.sqrt(latent_dim), requires_grad=True) if self.pad_right else None

#         self.ln1 = nn.LayerNorm(latent_dim)
#         self.ln2 = nn.LayerNorm(latent_dim)
#         self.ln3 = nn.LayerNorm(latent_dim)
#         self.ln4 = nn.LayerNorm(latent_dim)

#         self.enc = Attn_Cell(latent_dim, num_heads, feed_forward_enc)
        
#         # self.masker = Attn_Mask()
#         self.mmha = MultiHeadAttention(latent_dim, num_heads=num_heads)
#         self.dec = Attn_Head(latent_dim, num_heads, feed_forward_dec)

#     def forward(self, x, h, i):
#         assert len(x.shape) == 3 and x.shape[1] != 0 and x.shape == h.shape

#         if self.pad_right:
#             x = torch.cat([x, self.padding_x.repeat((x.shape[0],1,1))], dim=1)
#             h = torch.cat([h, self.padding_h.repeat((x.shape[0],1,1))], dim=1)

#         if self.positional_encoding:
#             p = self.pos(x)
#         else:
#             p = 0

#         res_from = -2 if self.pad_right else -1

#         _x = self.ln1(x) + p
#         _x = self.enc(_x, _x, _x) + x
#         _x = self.ln2(_x)

#         # mask = self.masker(h)
#         _h = self.ln3(h) + p
#         _h = self.mmha(_h,_h,_h)[0] + h
#         _h = self.ln4(_h)

#         h = self.dec(_h,_x,_x) + x[:,res_from] + h[:,res_from]

#         return h
    


# class Variational_Transformer(nn.Module):
#     def __init__(self, latent_dim, num_heads, feed_forward_enc, feed_forward_dec, positional_encoding=True):
#         super().__init__()

#         self.pos = Position_Encoding() if positional_encoding else nn.Identity()

#         self.ln1 = nn.LayerNorm(latent_dim)
#         self.ln2 = nn.LayerNorm(latent_dim)
#         self.ln3 = nn.LayerNorm(latent_dim)
#         self.ln4 = nn.LayerNorm(latent_dim)

#         self.enc = Attn_Cell(latent_dim, num_heads, feed_forward_enc)
#         self.var_enc = Variational_Cell(latent_dim)
        
#         self.masker = Attn_Mask()
#         self.mmha = MultiHeadAttention(latent_dim, num_heads=num_heads)
#         self.dec = Attn_Head(latent_dim, num_heads, feed_forward_dec)
#         self.var_dec = Variational_Cell(latent_dim)

#     def forward(self, x, h, beta=1.0):
#         assert x.shape == h.shape

#         x = self.pos(x)
#         _x = self.ln1(x)
#         x, mu, logvar = self.var_enc(self.enc(_x, _x, _x) + x, beta=beta)
#         _x = self.ln2(x)

#         mask = self.masker(h)
#         h = self.ln3(h)
#         h = self.mmha(h,h,h,mask)[0]
#         _h = self.ln4(h)

#         _h, mu_dec, logvar_dec = self.var_dec(self.dec(_h,_x,_x), beta=beta)
#         h = _h + x[:,-1] + h[:,-1]
#         mu = torch.cat([mu[:,-1:], mu_dec.unsqueeze(1)], dim=1)
#         logvar = torch.cat([logvar[:,-1:], logvar_dec.unsqueeze(1)], dim=1)

#         return h, mu, logvar

    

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
        # self.reversed = reversed
        # self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        if self.positional_encoding is None or x.device != self.positional_encoding.device:
            self.positional_encoding = position_encoding(self.max_size, x.shape[2]).to(x.device).unsqueeze(0)
            self.positional_encoding.requires_grad = False
        elif self.positional_encoding.requires_grad:
            self.positional_encoding.requires_grad = False

        # if self.reversed:
        #     p = torch.flip(self.drop(self.positional_encoding[:,:x.shape[1]]), dims=[1])
        # else:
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
        # assert not torch.any(torch.isnan(score))

        if mask is not None:
            score.masked_fill_(mask.view(score.size()).logical_not(), -float('Inf'))
            # score.masked_fill_(mask.view(score.size()).bool(), -float('Inf'))

        attn = F.softmax(score, -1) 
        # attn = torch.nan_to_num(attn, 0)
        context = torch.bmm(attn, value)
        # assert not torch.any(torch.isnan(context))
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

        # print(d_model, num_heads)

        assert d_model % num_heads == 0, "d_model % num_heads should be zero."

        self.d_head = int(d_model / num_heads)
        self.num_heads = num_heads
        self.scaled_dot_attn = ScaledDotProductAttention(self.d_head)
        # self.query_proj = nn.Linear(d_model, self.d_head * num_heads)
        # self.key_proj = nn.Linear(d_model, self.d_head * num_heads)
        # self.value_proj = nn.Linear(d_model, self.d_head * num_heads)

        self.query_proj = nn.Linear(d_model, self.d_head * num_heads, bias=False)
        self.key_proj = nn.Linear(d_model, self.d_head * num_heads, bias=False)
        self.value_proj = nn.Linear(d_model, self.d_head * num_heads, bias=False)

        # with torch.no_grad():
        #     list(self.query_proj.parameters())[0][:] = 1/self.d_head
        #     list(self.query_proj.parameters())[1][:] = 0
        #     list(self.key_proj.parameters())[0][:] = 1/self.d_head
        #     list(self.key_proj.parameters())[1][:] = 0
        #     list(self.value_proj.parameters())[0][:] = 1/self.d_head
        #     list(self.value_proj.parameters())[1][:] = 0

    def forward(
            self,
            query: Tensor,
            key: Tensor,
            value: Tensor,
            mask: Optional[Tensor] = None
    ) -> Tuple[Tensor, Tensor]:
        batch_size = value.size(0)

        query = self.query_proj(query).view(batch_size, -1, self.num_heads, self.d_head)  # B x Q_LEN x N x D
        # assert not torch.any(torch.isnan(query))
        key = self.key_proj(key).view(batch_size, -1, self.num_heads, self.d_head)      # B x K_LENxNxD
        # assert not torch.any(torch.isnan(key))
        value = self.value_proj(value).view(batch_size, -1, self.num_heads, self.d_head)  # B x V_LEN x N x D
        # assert not torch.any(torch.isnan(value))

        query = query.permute(2, 0, 1, 3).contiguous().view(batch_size * self.num_heads, -1, self.d_head)  # BN x Q_LEN x D
        key = key.permute(2, 0, 1, 3).contiguous().view(batch_size * self.num_heads, -1, self.d_head)      # BN x K_LEN x D
        value = value.permute(2, 0, 1, 3).contiguous().view(batch_size * self.num_heads, -1, self.d_head)  # BN x V_LEN x D

        if mask is not None:
            mask = mask.unsqueeze(1).repeat(1, self.num_heads, 1, 1)  # B x N x Q_LEN x K_LEN

        context, attn = self.scaled_dot_attn(query, key, value, mask)
        # assert not torch.any(torch.isnan(context))

        context = context.view(self.num_heads, batch_size, -1, self.d_head)
        context = context.permute(1, 2, 0, 3).contiguous().view(batch_size, -1, self.num_heads * self.d_head)  # B x T x ND
        # assert not torch.any(torch.isnan(context))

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

        # print(d_model, num_heads)
        self.context_only = context_only

        assert d_model % num_heads == 0, "d_model % num_heads should be zero."

        self.d_head = d_head = int(d_model / num_heads)
        self.num_heads = num_heads
        self.scaled_dot_attn = ScaledDotProductAttention(self.d_head)
        # self.query_proj = nn.Linear(d_model, self.d_head * num_heads)
        # self.key_proj = nn.Linear(d_model, self.d_head * num_heads)
        # self.value_proj = nn.Linear(d_model, self.d_head * num_heads)

        self.query_proj = nn.Linear(d_model, self.d_head * num_heads, bias=False)
        self.key_proj = nn.Linear(d_model, self.d_head * num_heads, bias=False)
        self.value_proj = nn.Linear(d_model, self.d_head * num_heads, bias=False)

        # with torch.no_grad():
        #     list(self.query_proj.parameters())[0][:] = 1/d_head
        #     list(self.query_proj.parameters())[1][:] = 0
        #     list(self.key_proj.parameters())[0][:] = 1/d_head
        #     list(self.key_proj.parameters())[1][:] = 0
        #     list(self.value_proj.parameters())[0][:] = 1/d_head
        #     list(self.value_proj.parameters())[1][:] = 0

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
        # assert not torch.any(torch.isnan(query))
        key = self.key_proj(key).view(batch_size, -1, self.num_heads, self.d_head)      # B x K_LENxNxD
        # assert not torch.any(torch.isnan(key))
        value = self.value_proj(value).view(batch_size, -1, self.num_heads, self.d_head)  # B x V_LEN x N x D
        # assert not torch.any(torch.isnan(value))

        query = query.permute(2, 0, 1, 3).contiguous().view(batch_size * self.num_heads, -1, self.d_head)  # BN x Q_LEN x D
        key = key.permute(2, 0, 1, 3).contiguous().view(batch_size * self.num_heads, -1, self.d_head)      # BN x K_LEN x D
        value = value.permute(2, 0, 1, 3).contiguous().view(batch_size * self.num_heads, -1, self.d_head)  # BN x V_LEN x D

        if mask is not None:
            mask = mask.unsqueeze(1).repeat(1, self.num_heads, 1, 1)  # B x N x Q_LEN x K_LEN

        context, attn = self.scaled_dot_attn(query, key, value, mask)
        # assert not torch.any(torch.isnan(context))

        context = context.view(self.num_heads, batch_size, -1, self.d_head)
        context = context.permute(1, 0, 3, 2).contiguous().view(batch_size, self.num_heads * self.d_head, y, x)  # B x T x ND
        # assert not torch.any(torch.isnan(context))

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

        assert self.d_scaled > 0

        self.query_proj = nn.Sequential(
            # nn.LayerNorm(d_model),
            # nn.ReLU(),
            # nn.Linear(d_model, d_model, bias=False),
            # nn.LayerNorm(d_model),
            # nn.ReLU(),
            nn.Linear(d_model, self.d_scaled, bias=False),
        )
        self.key_proj = nn.Sequential(
            # nn.LayerNorm(d_model),
            # nn.ReLU(),
            # nn.Linear(d_model, d_model, bias=False),
            # nn.LayerNorm(d_model),
            # nn.ReLU(),
            nn.Linear(d_model, self.d_scaled, bias=False),
        )
        self.value_proj = nn.Sequential(
            # nn.LayerNorm(d_model),
            # nn.ReLU(),
            # nn.Linear(d_model, d_model, bias=False),
            # nn.LayerNorm(d_model),
            # nn.ReLU(),
            nn.Linear(d_model, self.d_scaled, bias=False),
        )
        self.G_proj = nn.Sequential(
            nn.LayerNorm(self.d_scaled),
            SoLUX(self.d_scaled),
        )

        self.up_scale = nn.Sequential(
            nn.Linear(self.d_scaled, d_model) if self.d_scaled != d_model else nn.Identity(),
            nn.LayerNorm(d_model),
        )

        self.scale1 = nn.Parameter(torch.tensor(1, dtype=torch.float),requires_grad = True)
        self.scale2 = nn.Parameter(torch.tensor(1, dtype=torch.float),requires_grad = True)

        # with torch.no_grad():
        #     list(self.query_proj.parameters())[0][:] = 1/self.d_head
        #     list(self.query_proj.parameters())[1][:] = 0
        #     list(self.key_proj.parameters())[0][:] = 1/self.d_head
        #     list(self.key_proj.parameters())[1][:] = 0
        #     list(self.value_proj.parameters())[0][:] = 1/self.d_head
        #     list(self.value_proj.parameters())[1][:] = 0

    def forward(
            self,
            query: Tensor,
            key: Tensor,
            value: Tensor,
            mask: Tensor, # not used
    ) -> Tuple[Tensor, Tensor]:
        # batch_size = value.size(0)

        query = self.query_proj(query) # B x T x D
        # assert not torch.any(torch.isnan(query))
        key = self.key_proj(key) # B x T x D
        # assert not torch.any(torch.isnan(key))
        value = self.value_proj(value) # B x T x D
        # assert not torch.any(torch.isnan(value))

        key = key.transpose(1, 2).contiguous() # B x D x T

        Ts = 1/key.shape[-1] * self.scale1
        Ds = 1/self.d_model * self.scale2

        G = torch.bmm(key, value) * Ts # B x D x D
        G = self.G_proj(G)
        
        E = torch.bmm(query, G) * Ds # B x T x D

        return self.up_scale(E), None
    


# class LinearMoE(nn.Module):
#     """
#     Pure soft-routing MoE Linear layer with:

#     - Epsilon-controlled softness (temperature)
#     - Optional low-rank gating over experts
#     - Optional two-stage gating: coarse groups -> fine experts
#     - Optional projection of routing pattern into output space
#     """

#     def __init__(
#         self,
#         d_in,
#         d_out,
#         num_experts,
#         k=2,
#         noise_std=1.0,
#         use_gate_projection=True,
#         min_softness=0.01,
#         max_softness=1.0,
#         use_low_rank_gating=True,
#         gate_rank=64,
#         use_two_stage_gating=True,
#         num_groups=1,
#     ):
#         super().__init__()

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
    """

    def __init__(
        self,
        d_in,
        d_out,
        num_experts,
        noise_std=1.0,
        use_gate_projection=True,
        min_softness=0.01,
        max_softness=1.0,
        min_epsilon=0.0,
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
        else:
            self.coarse_gate = None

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
        else:
            self.gate_proj = None

        self.reset_parameters()

    def reset_parameters(self):
        # Experts
        if self.experts is not None:
            nn.init.xavier_uniform_(self.experts)
        if self.expert_U is not None:
            nn.init.xavier_uniform_(self.expert_U)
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
        eps = max(0.0, min(1.0, (float(self.epsilon)-self.min_epsilon) / (self.max_epsilon - self.min_epsilon)))
        return eps * self.max_softness + (1.0 - eps) * self.min_softness

    # -----------------------------------------------------
    # Gating
    # -----------------------------------------------------
    def _compute_gate_scores(self, x):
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

            combined = fine_grouped + coarse_expanded
            gate_scores = combined.view(B, self.num_experts)
        else:
            gate_scores = fine_scores

        if self.training and self.noise_std > 0:
            gate_scores = gate_scores + torch.randn_like(gate_scores) * self.noise_std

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

        # ---- Gating ----
        gate_scores = self._compute_gate_scores(x)
        softness = self._compute_softness()
        temp = max(softness, 1e-8)
        weights = F.softmax(gate_scores / temp, dim=-1)  # (B, E)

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
            y = y + self.gate_proj(weights)

        if output_shape is not None:
            y = y.view(*output_shape, self.d_out)

        return y
