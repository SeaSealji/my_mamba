import torch
import torch.nn as nn
from my_mamba.multiscale_cnn import MultiScaleConvBlock
from my_mamba.ss2d import SS2D

class MyNet(nn.Module):
    """
    多模态遥感：高频CNN+低频Mamba骨干
    """
    def __init__(self, input_channels, input_channels2, num_classes, cnn_channels=64, ssm_channels=64):
        super().__init__()
        # 高频CNN分支
        self.cnn1 = MultiScaleConvBlock(input_channels, cnn_channels)
        self.cnn2 = MultiScaleConvBlock(input_channels2, cnn_channels)
        # 低频Mamba分支
        self.ssm1 = SS2D(input_channels)
        self.ssm2 = SS2D(input_channels2)
        # 融合
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = None  # 延迟初始化
        self.num_classes = num_classes

    def forward(self, hsi_pca, x2):
        # 只对 hsi_pca squeeze 掉多余的通道维
        hsi_pca = hsi_pca.squeeze(1)
        # x2 保持 [batch, C, H, W]
        # 高频特征
        f1_cnn = self.cnn1(hsi_pca)
        f2_cnn = self.cnn2(x2)
        # 低频特征
        f1_ssm = self.ssm1(hsi_pca)
        f2_ssm = self.ssm2(x2)
        # 全局池化
        f = torch.cat([
            self.global_pool(f1_cnn).flatten(1),
            self.global_pool(f2_cnn).flatten(1),
            self.global_pool(f1_ssm).flatten(1),
            self.global_pool(f2_ssm).flatten(1)
        ], dim=1)
        # 动态初始化 classifier，确保特征数匹配
        if self.classifier is None:
            self.classifier = nn.Linear(f.shape[1], self.num_classes).to(f.device)
        logits = self.classifier(f)
        return logits
