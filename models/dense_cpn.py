import torch.nn as nn
import torch
import math
import torch.nn.functional as F
import torchvision.models as models
from models.detection_modules import CIDModule, PPAModule, DEFM, PredictionHead, ContextGate

class DenSeCPN(nn.Module):
    def __init__(self, img_size=512, in_chans=3, embed_dim=256, pretrained_backbone=True):
        super().__init__()
        self.cid = CIDModule(in_chans, 64)

        backbone_weights = (
            models.ResNet34_Weights.IMAGENET1K_V1 if pretrained_backbone else None
        )
        resnet = models.resnet34(weights=backbone_weights)

        self.stem_p2 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool, resnet.layer1)
        self.stem_p3 = resnet.layer2  # [B, 128, 64, 64]
        self.stem_p4 = resnet.layer3  # [B, 256, 32, 32]
        self.stem_p5 = resnet.layer4  # [B, 512, 16, 16]

        self.c5_compress = nn.Sequential(nn.Conv2d(512, 256, 1), nn.BatchNorm2d(256), nn.GELU())

        self.patch_embed = nn.Conv2d(64, embed_dim, kernel_size=32, stride=32)
        self.pos_embed = nn.Parameter(torch.randn(1, 256, embed_dim) * 0.02)
        self.vit_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=8, batch_first=True)

        self.mask_predictor = nn.Sequential(
            nn.Conv2d(256, 64, 3, padding=1), nn.GELU(),
            nn.Conv2d(64, 1, 1), nn.Sigmoid()
        )
        self.defm = DEFM(embed_dim)

        self.fpn_dim = 128

        self.lat_p2 = nn.Conv2d(64, self.fpn_dim, 1)
        self.smooth_p2 = nn.Conv2d(self.fpn_dim, self.fpn_dim, 3, padding=1)
        self.context_gate = ContextGate(self.fpn_dim)

        self.lat_p5 = nn.Conv2d(embed_dim, self.fpn_dim, 1)
        self.lat_p4 = nn.Conv2d(256, self.fpn_dim, 1)
        self.lat_p3 = nn.Conv2d(128, self.fpn_dim, 1)

        self.smooth_p4 = nn.Conv2d(self.fpn_dim, self.fpn_dim, 3, padding=1)
        self.smooth_p3 = nn.Conv2d(self.fpn_dim, self.fpn_dim, 3, padding=1)

        self.head = PredictionHead(self.fpn_dim)

        # Leave pretrained ResNet layers untouched.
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

        prior_prob = 0.01
        bias_value = -math.log((1 - prior_prob) / prior_prob)
        self.head.cls_head[-1].weight.data.zero_()
        self.head.cls_head[-1].bias.data.fill_(bias_value)
        # Use the same sparse-target prior for the density branch.
        self.mask_predictor[-2].weight.data.zero_()
        self.mask_predictor[-2].bias.data.fill_(bias_value)

    def _init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        elif isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)

    def forward(self, x):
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

        # FP32 logits avoid overflow during mixed-precision training.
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

        p2_up = F.interpolate(p3_out, size=c2.shape[-2:], mode='nearest')
        p2_out = self.smooth_p2(self.lat_p2(c2) + p2_up)
        p2_out = self.context_gate(p2_out)

        outputs = []
        for feature_map in [p2_out, p3_out, p4_out, p5_out]:
            f_flat = feature_map.flatten(2).transpose(1, 2)
            cls_out, reg_out = self.head(f_flat)
            outputs.append((cls_out, reg_out))

        return outputs, pred_density_mask
