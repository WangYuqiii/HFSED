"""
SSAM: SAR Scattering Attention Module

插入位置：UNet bottleneck (mid_block → SSAM → up_blocks)
核心思想：在潜空间区分"真实散射结构"和"随机噪声梯度"

论文公式：
  S(F) = sqrt((∂x F)² + (∂y F)²)     -- 散射响应
  M(F) = μ / (σ² + ε)                   -- 局部稳定性
  C = S ⊙ M                             -- 散射置信度
  A = σ(Conv([F; C]))                   -- 注意力图
  F' = F + F ⊙ A                        -- 残差增强
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SSAM(nn.Module):
    """SAR Scattering Attention Module — 只增强散射结构，不增强随机噪声。"""

    def __init__(self, channels=1280):
        super().__init__()

        sx = torch.tensor([[-1., 0, 1], [-2, 0, 2], [-1, 0, 1]])
        sy = torch.tensor([[-1., -2, -1], [0, 0, 0], [1, 2, 1]])
        self.register_buffer('sobel_x', sx.view(1, 1, 3, 3))
        self.register_buffer('sobel_y', sy.view(1, 1, 3, 3))

        mid = max(channels // 16, 32)
        self.attn_gen = nn.Sequential(
            nn.Conv2d(channels + 1, mid, 3, padding=1),
            nn.GroupNorm(min(mid // 4, 8), mid) if mid >= 8 else nn.Identity(),
            nn.SiLU(),
            nn.Conv2d(mid, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        B, C, H, W = x.shape
        x32 = x.float()

        x_gray = x32.mean(dim=1, keepdim=True)
        gx = F.conv2d(x_gray, self.sobel_x, padding=1)
        gy = F.conv2d(x_gray, self.sobel_y, padding=1)
        scatter = torch.sqrt(gx ** 2 + gy ** 2 + 1e-6)

        local_mu = F.avg_pool2d(x_gray, 7, stride=1, padding=3)
        local_sq = F.avg_pool2d(x_gray ** 2, 7, stride=1, padding=3)
        local_var = (local_sq - local_mu ** 2).clamp(min=1e-6)
        stability = local_mu / local_var.sqrt()

        confidence = scatter * stability

        attn_input = torch.cat([x32, confidence], dim=1)
        attention = self.attn_gen(attn_input)

        enhanced = x32 + x32 * attention
        return enhanced.to(x.dtype)
