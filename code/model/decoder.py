"""单分辨率 SpiralNet++ 解码器。四层共享公共模板的固定螺旋点序。"""
import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from . import config as cfg
else:
    import config as cfg


class SpiralConv(nn.Module):
    """按固定方向收集每个模板点的邻域，保留顺序拼接后做线性映射。"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.linear = nn.Linear(cfg.SPIRAL_LENGTH * in_channels, out_channels)

    def forward(self, x, indices):
        ordered = x.index_select(0, indices.reshape(-1))
        return self.linear(ordered.reshape(len(indices), -1))


class FaceDecoder(nn.Module):
    """[M,128] → [M,3]，输出公共坐标系下有正负的位移，单位为网络尺度。"""

    def __init__(self, spiral_indices):
        super().__init__()
        if spiral_indices.ndim != 2 or spiral_indices.shape[1] != cfg.SPIRAL_LENGTH:
            raise ValueError("螺旋序列形状与配置不一致")
        # 数据集已核对拓扑，作为固定缓冲区随网络迁移设备，不写进训练权重。
        self.register_buffer("spiral_indices", spiral_indices.long().contiguous(), persistent=False)
        width = cfg.HIDDEN_DIM
        self.conv1 = SpiralConv(width, width)
        self.conv2 = SpiralConv(width, width)
        self.conv3 = SpiralConv(width, width // 2)
        self.conv4 = SpiralConv(width // 2, 3)
        # 初始形状接近模板，同时让首轮反传能到达上游。
        nn.init.normal_(self.conv4.linear.weight, std=1e-3)
        nn.init.zeros_(self.conv4.linear.bias)

    def forward(self, features):
        seq = self.spiral_indices
        if features.shape != (len(seq), cfg.HIDDEN_DIM):
            raise ValueError("解码器输入通道或顶点数量不匹配")
        x = F.gelu(self.conv1(features, seq))
        x = F.gelu(self.conv2(x, seq) + features)
        x = F.gelu(self.conv3(x, seq))
        return self.conv4(x, seq)
