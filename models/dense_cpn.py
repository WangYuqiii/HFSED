import torch.nn as nn
import torch
import math
import torch.nn.functional as F
import torchvision.models as models
from models.modules import CIDModule, PPAModule, DEFM, PredictionHead, ContextGate

class DenSeCPN(nn.Module):
    def __init__(self, img_size=512, in_chans=3, embed_dim=256, pretrained_backbone=True):
        super().__init__()
        # 🚫 彻底删除了引发负提升的 LSSM 模块，保持模型纯净
        self.cid = CIDModule(in_chans, 64)

        # ==========================================
        # 🚀 终极引擎：ImageNet 预训练 ResNet34
        # ==========================================
        backbone_weights = (
            models.ResNet34_Weights.IMAGENET1K_V1 if pretrained_backbone else None
        )
        resnet = models.resnet34(weights=backbone_weights)

        self.stem_p2 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool, resnet.layer1)
        self.stem_p3 = resnet.layer2  # [B, 128, 64, 64]
        self.stem_p4 = resnet.layer3  # [B, 256, 32, 32]
        self.stem_p5 = resnet.layer4  # [B, 512, 16, 16]

        self.c5_compress = nn.Sequential(nn.Conv2d(512, 256, 1), nn.BatchNorm2d(256), nn.GELU())

        # ==========================================
        # 2. Transformer 分支
        # ==========================================
        self.patch_embed = nn.Conv2d(64, embed_dim, kernel_size=32, stride=32)
        self.pos_embed = nn.Parameter(torch.randn(1, 256, embed_dim) * 0.02)
        self.vit_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=8, batch_first=True)

        self.mask_predictor = nn.Sequential(
            nn.Conv2d(256, 64, 3, padding=1), nn.GELU(),
            nn.Conv2d(64, 1, 1), nn.Sigmoid()
        )
        self.defm = DEFM(embed_dim)

        # ==========================================
        # 3. 特征金字塔 (FPN)
        # ==========================================
        self.fpn_dim = 128

        # ★ P2 层: 128×128, 来自 ResNet c2 (64ch), 检测小目标 (≥4px)
        self.lat_p2 = nn.Conv2d(64, self.fpn_dim, 1)
        self.smooth_p2 = nn.Conv2d(self.fpn_dim, self.fpn_dim, 3, padding=1)
        self.context_gate = ContextGate(self.fpn_dim)  # 抑制噪声孤立假阳性

        self.lat_p5 = nn.Conv2d(embed_dim, self.fpn_dim, 1)
        self.lat_p4 = nn.Conv2d(256, self.fpn_dim, 1)
        self.lat_p3 = nn.Conv2d(128, self.fpn_dim, 1)

        self.smooth_p4 = nn.Conv2d(self.fpn_dim, self.fpn_dim, 3, padding=1)
        self.smooth_p3 = nn.Conv2d(self.fpn_dim, self.fpn_dim, 3, padding=1)

        self.head = PredictionHead(self.fpn_dim)

        # Initialize only project-added modules.  The previous global
        # ``self.apply`` also reinitialized every ResNet convolution and thus
        # silently discarded the requested ImageNet weights.
        project_modules = [
            self.cid,
            self.c5_compress,
            self.patch_embed,
            self.vit_layer,
            self.mask_predictor,
            self.defm,
            self.lat_p2,
            self.smooth_p2,
            self.context_gate,
            self.lat_p5,
            self.lat_p4,
            self.lat_p3,
            self.smooth_p4,
            self.smooth_p3,
            self.head,
        ]
        for module in project_modules:
            module.apply(self._init_weights)

        # Focal Loss 偏置初始化
        prior_prob = 0.01
        bias_value = -math.log((1 - prior_prob) / prior_prob)
        self.head.cls_head[-1].weight.data.zero_()
        self.head.cls_head[-1].bias.data.fill_(bias_value)
        # Start the density branch from the same sparse-target prior instead
        # of allowing randomly amplified FPN features to saturate its sigmoid.
        self.mask_predictor[-2].weight.data.zero_()
        self.mask_predictor[-2].bias.data.fill_(bias_value)

    def _init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        elif isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)

    def forward(self, x):
        # 🚀 直接吃图：去掉了 LSSM，原图直接喂给下游
        # 将去噪和重构任务全权交给前面的扩散模型 (TCD-SAR)
        x_cid_features = self.cid(x)

        c2 = self.stem_p2(x)
        c3 = self.stem_p3(c2)
        c4 = self.stem_p4(c3)
        c5_raw = self.stem_p5(c4)
        c5 = self.c5_compress(c5_raw)

        z_vit = self.patch_embed(x_cid_features).flatten(2).transpose(1, 2)
        z_vit = z_vit + self.pos_embed
        z_vit = self.vit_layer(z_vit)

        c5_flat = c5.flatten(2).transpose(1, 2)
        B = x.size(0)

        # Keep the small density head in FP32.  Under long AMP runs its logits
        # can otherwise overflow in FP16; applying probability-domain BCE to
        # the resulting NaNs triggers CUDA's ``input_val in [0, 1]`` assert.
        # ``last_density_logits`` is exposed for numerically stable
        # BCEWithLogits training, while the existing second return value stays
        # a sigmoid probability mask for backward compatibility.
        with torch.autocast(device_type=c5.device.type, enabled=False):
            density_hidden = self.mask_predictor[0](c5.float())
            density_hidden = self.mask_predictor[1](density_hidden)
            density_logits_2d = self.mask_predictor[2](density_hidden)
        self.last_density_logits = density_logits_2d
        pred_mask_2d = torch.sigmoid(density_logits_2d).to(dtype=c5.dtype)
        pred_mask_flat = pred_mask_2d.view(B, 256, 1)
        pred_density_mask = pred_mask_flat.expand(B, 256, 128)

        p5_fused_flat = self.defm(z_vit, c5_flat, pred_density_mask)
        p5_fused = p5_fused_flat.transpose(1, 2).view(B, 256, 16, 16)

        p5_out = self.lat_p5(p5_fused)

        p4_up = F.interpolate(p5_out, size=c4.shape[-2:], mode='nearest')
        p4_out = self.smooth_p4(self.lat_p4(c4) + p4_up)

        p3_up = F.interpolate(p4_out, size=c3.shape[-2:], mode='nearest')
        p3_out = self.smooth_p3(self.lat_p3(c3) + p3_up)

        # ★ P2: 上采样 P3 + ResNet c2 融合 → 128×128
        p2_up = F.interpolate(p3_out, size=c2.shape[-2:], mode='nearest')
        p2_out = self.smooth_p2(self.lat_p2(c2) + p2_up)
        p2_out = self.context_gate(p2_out)  # ★ 上下文门控

        outputs = []
        for feature_map in [p2_out, p3_out, p4_out, p5_out]:
            f_flat = feature_map.flatten(2).transpose(1, 2)
            cls_out, reg_out = self.head(f_flat)
            outputs.append((cls_out, reg_out))

        return outputs, pred_density_mask
