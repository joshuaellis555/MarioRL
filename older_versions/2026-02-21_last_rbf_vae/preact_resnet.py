'''Pre-activation ResNet in PyTorch.

Reference:
[1] Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun
    Identity Mappings in Deep Residual Networks. arXiv:1603.05027
'''
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

import layers


# class PreActBlock_SoLUX(nn.Module):
#     '''Pre-activation version of the BasicBlock.'''
#     expansion = 1

#     def __init__(self, in_planes, planes, stride=1):
#         super(PreActBlock_SoLUX, self).__init__()
#         self.bn1 = nn.Identity()
#         self.bn1 = nn.GroupNorm(1, in_planes)
#         # self.bn1 = nn.BatchNorm2d(in_planes)
#         self.act1 = SoLUX2d(in_planes, dropout=0.3)
#         # self.act1 = GELUX2d(in_planes, dropout=0.3)
#         # self.act1 = nn.Dropout2d(0.3)
#         self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
#         # torch.nn.init.xavier_uniform_(self.conv1.weight, gain=math.sqrt(2)/2)

#         self.bn2 = nn.Identity()
#         self.bn2 = nn.GroupNorm(1, planes)
#         # self.bn2 = nn.BatchNorm2d(planes)
#         self.act2 = SoLUX2d(planes, dropout=0.3)
#         # self.act2 = GELUX2d(planes, dropout=0.3)
#         # self.act2 = nn.Dropout2d(0.3)
#         self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
#         # torch.nn.init.xavier_uniform_(self.conv2.weight, gain=2*math.sqrt(2)/2)

#         if stride != 1 or in_planes != self.expansion*planes:
#             self.shortcut = nn.Sequential(
#                 nn.Conv2d(in_planes, self.expansion*planes, kernel_size=1, stride=stride, bias=False)
#             )

#     def forward(self, x):
#         shortcut = self.shortcut(x) if hasattr(self, 'shortcut') else x

#         out = self.bn1(x)
#         # shortcut = self.shortcut(out) if hasattr(self, 'shortcut') else x
#         out = self.conv1(self.act1(out))
#         out = self.conv2(self.act2(self.bn2(out)))
#         out += shortcut
#         return out


class PreActBottleneck(nn.Module):
    '''Pre-activation version of the original Bottleneck module.'''
    expansion = 4

    def __init__(self, in_planes, planes, stride=1, attn_pooling=1):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.BatchNorm2d(in_planes),
            nn.ReLU(in_planes),
            # nn.Dropout2d(0.1),
            nn.Conv2d(in_planes, planes, kernel_size=1, bias=False),
        )

        self.attn_pooling = attn_pooling

        self.conv2 = nn.Sequential(
            nn.BatchNorm2d(planes),
            nn.ReLU(),
            # nn.Dropout2d(0.1),
            nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        )
        self.pool2_1 = nn.Sequential(
            nn.GroupNorm(1, planes),
            # nn.Dropout2d(0.1),
            nn.MaxPool2d(self.attn_pooling, self.attn_pooling, return_indices=True),
        )
        self.attn2 = layers.MultiHeadAttention2d(planes, 4)
        self.pool2_2 = layers.Sequential_Star(
            nn.MaxUnpool2d(self.attn_pooling, self.attn_pooling),
            # nn.Upsample(scale_factor=self.attn_pooling, mode='nearest'),
            nn.MaxPool2d(stride, stride),
        ) if self.attn_pooling != stride else lambda x,y: x
        
        self.conv3 = nn.Sequential(
            nn.BatchNorm2d(planes),
            nn.ReLU(),
            # nn.Dropout2d(0.1),
            nn.Conv2d(planes, self.expansion*planes, kernel_size=1, bias=False),
        )

        # self.sample_drop = layers.Sample_Dropout(0.1)

        if stride != 1 or in_planes != self.expansion*planes:
            self.shortcut = layers.Parallel_Sequential(
                nn.Sequential(
                    nn.MaxPool2d(stride, stride),
                    # layers.MaxNorm_Pooling2d(stride),
                    layers.Expand_Latent(self.expansion*planes, 1),
                    # nn.Conv2d(in_planes, self.expansion*planes, kernel_size=1, stride=stride, bias=True),
                    # layers.Position_Encoding2d((32,32)),
                ),
                nn.Sequential(
                    # nn.BatchNorm2d(in_planes),
                    # nn.ReLU(),
                    nn.Conv2d(in_planes, self.expansion*planes, kernel_size=stride, stride=stride, bias=False),
                    # layers.Position_Encoding2d((32,32)),
                ),
            )

    def forward(self, x):
        shortcut = self.shortcut(x) if hasattr(self, 'shortcut') else x

        out = self.conv1(x)
        pooled, indices = self.pool2_1(out)
        out = self.conv2(out) + self.pool2_2(self.attn2(pooled, pooled, pooled)[0], indices)
        out = self.conv3(out)
        # out = self.sample_drop(out)
        out = out + shortcut
        return out


class PreActResNet(nn.Module):
    def __init__(self, block, num_blocks, num_classes=100, in_planes=64):
        super().__init__()
        self.in_planes = in_planes

        self.conv1 = nn.Conv2d(in_planes, 64, kernel_size=3, stride=1, padding=1, bias=True)
        self.in_planes = 64
        self.pos2d = layers.Position_Encoding2d((32,32))
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=(1,1), attn_pooling=(1,2))
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=(1,2), attn_pooling=(1,2))
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=(2,2), attn_pooling=(1,1))
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=(2,2), attn_pooling=(1,1))
        self.pool = layers.Global_Average_Pool()

    def _make_layer(self, block, planes, num_blocks, stride, attn_pooling=1):
        strides = [stride] + [1]*(num_blocks-1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride, attn_pooling))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.conv1(x)
        out = self.pos2d(out)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.pool(out)
        return out


def PreActResNet18():
    return PreActResNet(PreActBottleneck, [2,2,2,2])

# def PreActResNet34_SoLUX():
#     return PreActResNet(PreActBlock, [3,4,6,3])

def PreActResNet50(in_planes=64):
    return PreActResNet(PreActBottleneck, [3,4,6,3], in_planes=in_planes)

def PreActResNet101():
    return PreActResNet(PreActBottleneck, [3,4,23,3])

def PreActResNet152():
    return PreActResNet(PreActBottleneck, [3,8,36,3])


# def test():
#     net = PreActResNet18_SoLUX()
#     y = net((torch.randn(1,3,32,32)))
#     print(y.size())

# test()
