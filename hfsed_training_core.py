"""Shared HFSED backbone, detector guidance, and regional loss functions."""
import os

import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL, UNet2DConditionModel, DDPMScheduler
from peft import LoraConfig, get_peft_model

device = "cuda"

T = 300
ALPHA_SHIP = 2.0
BETA_MEAN = 0.1
HALLU_TAU = 0.015
BG_DILATE = 3
LAMBDA_BHI_TAIL = 0.12
LAMBDA_BHI_PEAK = 0.10
LAMBDA_TDI_KEEP = 0.08
LAMBDA_TDI_NEW = 0.04
BHI_TOPK_FRAC = 0.010
BHI_PATCH_TOPK_FRAC = 0.080
BHI_CC_K = 2.5
BHI_PEAK_SOFT = 0.025
BHI_PEAK_MARGIN = 0.004
BHI_PEAK_WIN = 9
BHI_PATCH_WIN = 8
TDI_K = 1.0
TDI_SOFT = 0.035
TDI_MARGIN = 0.010
GRAD_CLIP = 1.0

print("Loading base models...")
model_id = os.environ.get("TCD_SD_MODEL_ID", "stable-diffusion-v1-5/stable-diffusion-v1-5")
vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae", local_files_only=True).to(device)
unet = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet", local_files_only=True).to(device)
scheduler = DDPMScheduler.from_pretrained(model_id, subfolder="scheduler", local_files_only=True)
vae.requires_grad_(False)
unet.requires_grad_(False)

print("Injecting LoRA...")
LORA_RANK = int(os.environ.get("TCD_LORA_RANK", "8"))
LORA_ALPHA = int(os.environ.get("TCD_LORA_ALPHA", "16"))
LORA_MODULES = [
    x.strip()
    for x in os.environ.get("TCD_LORA_MODULES", "to_q,to_k,to_v,to_out.0").split(",")
    if x.strip()
]
lora_config = LoraConfig(r=LORA_RANK, lora_alpha=LORA_ALPHA, target_modules=LORA_MODULES)
unet = get_peft_model(unet, lora_config)
unet.enable_gradient_checkpointing()

from models.ssam import SSAM
ssam_channels = int(getattr(unet.config, "block_out_channels", [1280])[-1])
ssam = SSAM(channels=ssam_channels).to(device)
unet.mid_block.register_forward_hook(lambda m, i, o: ssam(o))
print("✅ SSAM hooked")

from models.dense_cpn import DenSeCPN
detector = DenSeCPN().to(device)
detector_path = os.path.join("weights", "dense_cpn_best.pth")
if os.path.exists(detector_path):
    detector.load_state_dict(torch.load(detector_path, map_location=device, weights_only=True), strict=False)
    print("✅ Detector pretrained weights loaded")

def torch_load(path, map_location):
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)


def load_start_checkpoint(path):
    if not path or not os.path.exists(path):
        print(f"⚠ start checkpoint not found, train from base: {path}")
        return
    ckpt = torch_load(path, device)
    unet.load_state_dict(ckpt["unet_lora"], strict=not ckpt.get("unet_lora_compact", False))
    if "ssam" in ckpt:
        ssam.load_state_dict(ckpt["ssam"])
    if "detector" in ckpt:
        detector.load_state_dict(ckpt["detector"], strict=False)
    print(f"✅ Continue from {path} (source_epoch={ckpt.get('epoch', 'unknown')})")


def hallu_weight(epoch_idx):
    """epoch_idx is the zero-based epoch index in the original timeline."""
    if epoch_idx < 14:
        return 0.04
    if epoch_idx < 20:
        return 0.03
    return 0.02


def direct_weight(epoch_idx):
    """Direct BHI/TDI guard schedule."""
    if epoch_idx < 14:
        return 1.0
    if epoch_idx < 20:
        return 0.8
    return 0.6


def peak_weight(epoch_idx):
    """Local BHI seed suppression schedule."""
    if epoch_idx < 14:
        return 1.0
    if epoch_idx < 20:
        return 0.8
    return 0.6


def build_ship_conf_map(detector, img):
    """Upsample and fuse multiscale detector responses."""
    outputs, _ = detector(img)
    cls_maps = []
    target_sizes = [(128, 128), (64, 64), (32, 32), (16, 16)]
    for i, (cls_out, _) in enumerate(outputs):
        B = cls_out.size(0)
        H, W = target_sizes[i]
        c = cls_out.view(B, H, W, 1).permute(0, 3, 1, 2)
        c = torch.sigmoid(c)
        c_up = F.interpolate(c, size=(512, 512), mode='bilinear', align_corners=False)
        cls_maps.append(c_up)
    ship_conf = torch.stack(cls_maps, dim=0).max(dim=0)[0]
    return ship_conf


def to_gray01(x):
    return ((x.mean(dim=1, keepdim=True) + 1.0) * 0.5).clamp(0.0, 1.0)


def gradient_mag(x):
    dx = x[:, :, :, 1:] - x[:, :, :, :-1]
    dy = x[:, :, 1:, :] - x[:, :, :-1, :]
    dx = F.pad(dx, (0, 1, 0, 0))
    dy = F.pad(dy, (0, 0, 0, 1))
    return torch.sqrt(dx * dx + dy * dy + 1e-6)


def dilate_mask(mask, iterations=BG_DILATE):
    out = mask.float().clamp(0.0, 1.0)
    for _ in range(iterations):
        out = F.max_pool2d(out, 3, stride=1, padding=1)
    return out.clamp(0.0, 1.0)


def hallucination_loss(restored, dirty_sar, ship_mask):
    out_i = to_gray01(restored)
    in_i = to_gray01(dirty_sar).detach()
    bg = 1.0 - dilate_mask(ship_mask)

    pos_residual = F.relu(out_i - in_i - HALLU_TAU)
    new_gradient = F.relu(gradient_mag(out_i) - gradient_mag(in_i))
    loss_map = pos_residual * new_gradient * bg
    loss = loss_map.sum() / (bg.sum() + 1e-6)
    return loss


def topk_mean(x, mask, frac=BHI_TOPK_FRAC):
    vals = x[mask > 0.1]
    if vals.numel() == 0:
        return x.new_tensor(0.0)
    k = max(1, int(vals.numel() * frac))
    return torch.topk(vals.flatten(), k, largest=True).values.mean()


def topk_mean_values(vals, frac):
    vals = vals.flatten()
    if vals.numel() == 0:
        return vals.new_tensor(0.0)
    k = max(1, int(vals.numel() * frac))
    return torch.topk(vals, k, largest=True).values.mean()


def bhi_tail_loss(restored, dirty_sar, ship_mask):
    out_i = to_gray01(restored)
    in_i = to_gray01(dirty_sar).detach()
    bg = 1.0 - dilate_mask(ship_mask)
    pos_residual = F.relu(out_i - in_i - HALLU_TAU)
    return topk_mean(pos_residual, bg)


def bhi_peak_loss(restored, dirty_sar, ship_mask):
    out_i = to_gray01(restored)
    in_i = to_gray01(dirty_sar).detach()
    bg = 1.0 - dilate_mask(ship_mask)
    residual = F.relu(out_i - in_i)
    losses = []
    thr_vals = []

    for b in range(residual.size(0)):
        r = residual[b:b + 1]
        m = bg[b:b + 1]
        vals = r[m > 0.5]
        if vals.numel() < 10:
            thr = (r.mean() + BHI_CC_K * r.std()).detach()
        else:
            thr = (vals.mean() + BHI_CC_K * vals.std()).detach()
        thr_vals.append(thr.item())

        exceed = F.relu(r - thr) * m
        local_mean = F.avg_pool2d(r, BHI_PEAK_WIN, stride=1, padding=BHI_PEAK_WIN // 2)
        peak_gate = torch.sigmoid((r - thr) / BHI_PEAK_SOFT)
        peak_seed = F.relu(r - local_mean - BHI_PEAK_MARGIN) * peak_gate * m

        patch_max = F.max_pool2d(exceed, BHI_PATCH_WIN, stride=BHI_PATCH_WIN)
        losses.append(
            topk_mean_values(peak_seed[m > 0.5], BHI_TOPK_FRAC)
            + topk_mean_values(patch_max, BHI_PATCH_TOPK_FRAC)
        )

    if not losses:
        return residual.new_tensor(0.0), 0.0
    return torch.stack(losses).mean(), sum(thr_vals) / max(1, len(thr_vals))


def strong_scatter_support(in_i, ship_mask):
    target = ship_mask.float().clamp(0.0, 1.0).detach()
    if target.sum() < 1.0:
        return target, in_i.new_tensor(1.0)
    vals = in_i.detach()
    denom = target.sum() + 1e-6
    mu = (vals * target).sum() / denom
    std = torch.sqrt((((vals - mu) ** 2) * target).sum() / denom + 1e-6)
    thr = mu + TDI_K * std
    support = target * torch.sigmoid((vals - thr) / TDI_SOFT)
    return support.detach(), thr.detach()


def tdi_proxy_loss(restored, dirty_sar, ship_mask):
    out_i = to_gray01(restored)
    in_i = to_gray01(dirty_sar).detach()
    target = ship_mask.float().clamp(0.0, 1.0)
    support, thr = strong_scatter_support(in_i, target)
    non_support = (target * (1.0 - support)).detach()

    keep = (F.relu(in_i - out_i - TDI_MARGIN) * support).sum() / (support.sum() + 1e-6)
    new = (F.relu(out_i - thr - TDI_MARGIN) * non_support).sum() / (non_support.sum() + 1e-6)
    return keep, new, support.mean().item()


def forward_denoise(dirty_sar, prompt_embeds, fixed_noise=None, deterministic_vae=False):
    latent_dist = vae.encode(dirty_sar).latent_dist
    latents = (latent_dist.mode() if deterministic_vae else latent_dist.sample()) * vae.config.scaling_factor
    t = torch.tensor([T], device=device).long()
    noise = fixed_noise if fixed_noise is not None else torch.randn_like(latents)
    noisy = scheduler.add_noise(latents, noise, t)
    npred = unet(noisy, t, encoder_hidden_states=prompt_embeds).sample
    a = scheduler.alphas_cumprod[t].view(-1, 1, 1, 1)
    b = 1 - a
    pred_latents = (noisy - b**0.5 * npred) / a**0.5
    return vae.decode(pred_latents / vae.config.scaling_factor).sample


_current_epoch = 0
