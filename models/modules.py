import torch
import torch.nn as nn
import torch.nn.functional as F


class CIDModule(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.dconv7 = nn.Conv2d(in_channels, in_channels, kernel_size=7, padding=3, groups=in_channels)
        self.mlp = nn.Sequential(nn.Conv2d(in_channels, out_channels, 1), nn.GELU(),
                                 nn.Conv2d(out_channels, out_channels, 1))
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        return self.bn(self.mlp(self.dconv7(x)))


class PPAModule(nn.Module):
    def __init__(self, channels):
        super().__init__()
        # padding为 2 和 4，使其与 dilation 保持一致
        self.local_conv = nn.Conv2d(channels, channels, 3, padding=2, dilation=2)
        self.global_conv = nn.Conv2d(channels, channels, 3, padding=4, dilation=4)
        self.fusion = nn.Conv2d(channels * 2, channels, 1)
        self.channel_att = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, channels // 2, 1), nn.ReLU(),
                                         nn.Conv2d(channels // 2, channels, 1), nn.Sigmoid())

    def forward(self, x):
        fused = self.fusion(torch.cat([self.local_conv(x), self.global_conv(x)], dim=1))
        return fused * self.channel_att(fused)


class DEFM(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.half_dim = dim // 2
        # 【核心修复】：拼接后的维度是 dim(256) + half_dim(128) = 384
        # 所以 Linear 的输入必须是 dim + self.half_dim
        self.mlp = nn.Sequential(
            nn.Linear(dim + self.half_dim, dim),
            nn.GELU(),
            nn.Linear(dim, 2)
        )

    def forward(self, z_vit, f_cnn_ppa, density_mask):
        B, N, C = z_vit.shape
        z_glob = z_vit[:, :, self.half_dim:]
        g_weighted = torch.sum(z_glob * density_mask, dim=1, keepdim=True) / (
                    torch.sum(density_mask, dim=1, keepdim=True) + 1e-6)
        z_fused = torch.cat([f_cnn_ppa, g_weighted.repeat(1, N, 1)], dim=-1)
        z_masked = z_fused * density_mask[:, :, 0:1]
        focus_prob = F.softmax(self.mlp(z_masked), dim=-1)

        # 【史诗级核心修复：残差连接】
        # 即使门控 focus_prob 趋近于 0，z_vit 的原特征依然能保留 (1倍)，梯度绝对不会死亡！
        return z_vit + z_vit * focus_prob[:, :, 1:2]


class ContextGate(nn.Module):
    """
    SAR 空间上下文门控 — 区分孤立散射体(舰船) vs 集群噪声

    真船周围是暗海面，噪声周围是其他噪声。
    用膨胀卷积(rate=1,3,5)捕获多尺度上下文，学习门控权重。
    插入位置: P2 FPN 层 (128×128)，抑制噪声边缘的假阳性。
    """
    def __init__(self, channels=128):
        super().__init__()
        self.dil1 = nn.Conv2d(channels, channels//4, 3, padding=1, dilation=1)
        self.dil3 = nn.Conv2d(channels, channels//4, 3, padding=3, dilation=3)
        self.dil5 = nn.Conv2d(channels, channels//4, 3, padding=5, dilation=5)
        self.fuse = nn.Sequential(
            nn.Conv2d(channels//4 * 3, channels, 1),
            nn.GroupNorm(min(channels//8, 32), channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        c1 = F.gelu(self.dil1(x))
        c3 = F.gelu(self.dil3(x))
        c5 = F.gelu(self.dil5(x))
        multi = torch.cat([c1, c3, c5], dim=1)
        gate = self.fuse(multi)
        return x * gate + x  # 残差: 不让门控完全杀死特征


# 【更新后的预测头】
class PredictionHead(nn.Module):
    def __init__(self, embed_dim, num_classes=1):
        super().__init__()
        self.cls_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Linear(embed_dim // 2, num_classes)
        )
        self.reg_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            # 【核心修改】：在这里去掉了 nn.Sigmoid()！
            # 现在的网络可以自由输出负数，完美预测相对偏移量和尺寸的对数
            nn.Linear(embed_dim // 2, 5)
        )

    def forward(self, x):
        return self.cls_head(x), self.reg_head(x)