import torch
import torch.nn as nn
from timm.models.layers import trunc_normal_

class RepDW(nn.Module):
    def __init__(self, ed):
        super().__init__()
        self.conv = nn.Conv2d(ed, ed, 3, 1, 1, groups=ed)
        self.conv1 = nn.Conv2d(ed, ed, 1, 1, 0, groups=ed)
        self.bn = nn.BatchNorm2d(ed)
        self.apply(self._init_weights)
    def forward(self, x):
        return self.bn(self.conv(x) + self.conv1(x) + x)
    def _init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
