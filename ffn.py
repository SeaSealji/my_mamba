import torch
import torch.nn as nn
from timm.models.layers import trunc_normal_

class FFN(nn.Module):
    """
    简化版MLP层，适用于空间特征。
    输入: [B, C, H, W] 输出: [B, C, H, W]
    """
    def __init__(self, in_dim, mid_dim=None, out_dim=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_dim = out_dim or in_dim
        mid_dim = mid_dim or in_dim
        self.fc1 = nn.Conv2d(in_dim, mid_dim, 1)
        self.fc2 = nn.Conv2d(mid_dim, out_dim, 1)
        self.act = act_layer()
        self.drop = nn.Dropout(drop)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x
