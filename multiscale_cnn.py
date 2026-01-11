import torch
import torch.nn as nn

class MultiScaleConvBlock(nn.Module):
    """
    多尺度卷积块，适合高频特征提取。
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        assert out_channels % 4 == 0
        c = out_channels // 4
        self.path1 = nn.Conv2d(in_channels, c, 1, 1, 0)
        self.path2 = nn.Conv2d(in_channels, c, 3, 1, 1)
        self.path3 = nn.Conv2d(in_channels, c, 5, 1, 2)
        self.path4 = nn.Conv2d(in_channels, c, 7, 1, 3)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)
    def forward(self, x):
        outs = [self.path1(x), self.path2(x), self.path3(x), self.path4(x)]
        out = torch.cat(outs, dim=1)
        return self.act(self.bn(out))
