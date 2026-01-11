import torch
import torch.nn as nn
from my_mamba.repdw import RepDW
from my_mamba.ffn import FFN

class SS2D(nn.Module):
    """
    极简2D序列建模模块（低频Mamba思想），可根据需要扩展。
    """
    def __init__(self, d_model, d_state=16, ssm_ratio=2.0, act_layer=nn.GELU):
        super().__init__()
        d_expand = int(ssm_ratio * d_model)
        self.in_proj = nn.Conv2d(d_model, d_expand, 1)
        self.local_conv = RepDW(d_expand)
        self.norm = nn.BatchNorm2d(d_expand)
        self.out_proj = nn.Conv2d(d_expand, d_model, 1)
        self.act = act_layer()
    def forward(self, x):
        x = self.in_proj(x)
        x = self.act(self.local_conv(x))
        x = self.norm(x)
        x = self.out_proj(x)
        return x
