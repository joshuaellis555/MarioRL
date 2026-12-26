'''SoLUX

Joshua Ellis
Softmax based variant of SiLUX
'''
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class SoLUX(nn.Module):
    def __init__(self, input_dim, dropout=0.0):
        super(SoLUX, self).__init__()

        self.input_dim = input_dim
        self.dropout = dropout

        self.a = nn.Linear(input_dim, input_dim, bias=False)
        torch.nn.init.constant_(self.a.weight, 0)

        self.b = nn.Parameter(torch.tensor(input_dim, dtype=torch.float32), requires_grad=True)

    def forward(self, x):

        if self.training and self.dropout > 0:
            with torch.no_grad():
                mask = torch.rand_like(x) <= self.dropout

        a = self.a(x)

        if self.training and self.dropout > 0:
            a = a.masked_fill(mask, -torch.inf)

        a = torch.softmax(a, dim=-1) * self.b

        a = torch.nan_to_num(a, 0) # Required for cases where dropout drops all features for a sample

        return x * a


class SoLUX2d(nn.Module):
    def __init__(self, input_dim, dropout=0.0):
        super(SoLUX2d, self).__init__()

        self.input_dim = input_dim
        self.dropout = dropout

        self.a = nn.Conv2d(input_dim, input_dim, 1, bias=False)
        torch.nn.init.constant_(self.a.weight, 0)

        self.b = nn.Parameter(torch.tensor(input_dim, dtype=torch.float32), requires_grad=True)

    def forward(self, x):

        if self.training and self.dropout > 0:
            with torch.no_grad():
                mask = (torch.rand_like(x[:,:,:1,:1]) <= self.dropout).repeat(1,1,*x.shape[-2:])

        a = self.a(x)

        if self.training and self.dropout > 0:
            a = a.masked_fill(mask, -torch.inf)

        a = torch.softmax(a, dim=1) * self.b

        a = torch.nan_to_num(a, 0) # Required for cases where dropout drops all features for a sample

        return x * a