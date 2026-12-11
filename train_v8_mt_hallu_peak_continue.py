"""
v8-MT-Hallu-Peak-Continue: continue from direct E05 and suppress BHI seeds

  起点:
    checkpoints/老模型/v8.4_e5.pt

  目的:
    direct E05 已经把 HS 压到 0.5698, 但第 7 个 epoch 降权后 BHI 反弹。
    这版冻结 E05 检测器, 只继续训 LoRA/SSAM, 并把 BHI 从像素高分位
    推进到局部亮斑/连通域种子的近似约束。

  目标不是继续提升常规 ENL/SI，而是直接压 HS 的两个主导项:

    HS = 0.30 * BHI_count/10 + 0.30 * DHI_pos + 0.25 * TDI + 0.15 * CD

  1) BHI 高分位项:
       R_B = ReLU(Y - X - tau)
       L_bhi_tail = TopKMean_B(R_B)

  2) BHI 局部峰值/连通域种子近似项:
       theta_B = mean_B(R) + k * std_B(R)
       E_B = ReLU(R - theta_B)
       P_B = ReLU(R - AvgPool_w(R) - margin) * sigmoid((R-theta_B)/s)
       L_bhi_peak = TopKMean_B(P_B) + TopKMean(MaxPool_grid(E_B))

  3) TDI 近似项:
     eval 的 TDI 来自目标 mask 内 strong support 的 IoU。
     所以训练时直接保护输入强散射支撑, 并抑制非强支撑变成新强点:
       S_in = M * sigmoid((X - mean_M(X) - k*std_M(X)) / s)
       L_tdi_keep = mean_S ReLU(X - Y - m)
       L_tdi_new  = mean_{M*(1-S)} ReLU(Y - thr_X - m)

  训练策略:
    检测器冻结, 每个 epoch 都训 UNet/SSAM。
    E06-E14: 维持强 direct + peak guard。
    E15-E20: 轻微降权, 但不关闭。
    E21+:    保留弱约束, 防止回到扩散幻觉。
"""
import os, torch
import torch.nn.functional as F
from diffusers import AutoencoderKL, UNet2DConditionModel, DDPMScheduler
from peft import LoraConfig, get_peft_model
from torchvision.transforms import ToPILImage
from torch.utils.data import DataLoader
from data.datasets import SAR_Dataset

device = "cuda"

BATCH_SIZE = 2
EPOCHS = 18
LR = 3e-4
DATA_ROOT = "./data/SIVED"
START_CKPT = "checkpoints/老模型/v8.4_e5.pt"
START_EPOCH = 5
FREEZE_DETECTOR = True
T = 300
ALPHA_SHIP = 2.0
BETA_MEAN = 0.1
LAMBDA_HALLU = 0.04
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

opt_unet = torch.optim.AdamW(unet.parameters(), lr=LR)
opt_det  = torch.optim.AdamW(detector.parameters(), lr=LR)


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
    """
    从检测器三层 FPN cls 输出构建舰船置信度图 [B,1,512,512]
    三层: p3(64×64) + p4(32×32) + p5(16×16) → 上采样融合
    """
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


def detection_loss(detector, img, ship_mask):
    """
    检测损失: 三层 FPN cls → Focal Loss (γ=2) 与 GT ship_mask 对齐
    Focal Loss 压制简单负样本, 逼检测器专注区分真船 vs 像船的噪声。
    """
    outputs, _ = detector(img)
    total_loss = 0
    target_sizes = [(128, 128), (64, 64), (32, 32), (16, 16)]
    for i, (cls_out, _) in enumerate(outputs):
        B = cls_out.size(0)
        H, W = target_sizes[i]
        logits = cls_out.view(B, H, W).unsqueeze(1)
        gt = F.adaptive_avg_pool2d(ship_mask, (H, W))

        p = torch.sigmoid(logits)
        pt = p * gt + (1 - p) * (1 - gt)
        alpha = gt * 0.75 + (1 - gt) * 0.25
        focal_weight = alpha * (1 - pt) ** 2
        bce = F.binary_cross_entropy_with_logits(logits, gt, reduction='none')
        total_loss += (focal_weight * bce).mean()

    return total_loss / len(outputs)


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


def train_detector_step(dirty_sar, ship_mask, prompt_embeds):
    """训检测器: BCE 三层 CLS → GT ship_mask"""
    unet.eval()
    detector.train()
    opt_det.zero_grad()

    with torch.no_grad():
        restored = forward_denoise(dirty_sar, prompt_embeds)

    loss = detection_loss(detector, restored, ship_mask)
    if not torch.isfinite(loss):
        return float("nan")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(detector.parameters(), GRAD_CLIP)
    opt_det.step()
    return loss.item()


def train_unet_step(dirty_sar, ship_mask, prompt_embeds, lambda_hallu):
    """训去噪器: L1 × (1 + α × ship_conf_map) — 检测器冻结，GT 不参与"""
    unet.train()
    detector.eval()
    opt_unet.zero_grad()

    restored = forward_denoise(dirty_sar, prompt_embeds)

    with torch.no_grad():
        ship_conf = build_ship_conf_map(detector, restored)

    base_l1 = (restored - dirty_sar).abs()
    weighted = base_l1 * (1.0 + ALPHA_SHIP * ship_conf)
    loss_l1 = weighted.mean()

    ship_w = ship_mask.float()
    bg_w = 1.0 - ship_w
    mean_ship_out = (restored * ship_w).sum() / (ship_w.sum() + 1e-6)
    mean_ship_in  = (dirty_sar * ship_w).sum() / (ship_w.sum() + 1e-6)
    mean_bg_out   = (restored * bg_w).sum() / (bg_w.sum() + 1e-6)
    mean_bg_in    = (dirty_sar * bg_w).sum() / (bg_w.sum() + 1e-6)
    loss_mean = (mean_ship_out - mean_ship_in).abs() + (mean_bg_out - mean_bg_in).abs()

    loss_hallu = hallucination_loss(restored, dirty_sar, ship_mask)
    loss_bhi_tail = bhi_tail_loss(restored, dirty_sar, ship_mask)
    loss_bhi_peak, bhi_thr = bhi_peak_loss(restored, dirty_sar, ship_mask)
    loss_tdi_keep, loss_tdi_new, support_mean = tdi_proxy_loss(restored, dirty_sar, ship_mask)
    lambda_direct = direct_weight(_current_epoch)
    lambda_peak = peak_weight(_current_epoch)

    loss = (
        loss_l1
        + BETA_MEAN * loss_mean
        + lambda_hallu * loss_hallu
        + lambda_direct * (
            LAMBDA_BHI_TAIL * loss_bhi_tail
            + LAMBDA_TDI_KEEP * loss_tdi_keep
            + LAMBDA_TDI_NEW * loss_tdi_new
        )
        + lambda_peak * LAMBDA_BHI_PEAK * loss_bhi_peak
    )
    if not torch.isfinite(loss):
        return {
            "total": float("nan"),
            "l1w": loss_l1.item(),
            "mean": loss_mean.item(),
            "hallu": loss_hallu.item(),
            "bhi_tail": loss_bhi_tail.item(),
            "bhi_peak": loss_bhi_peak.item(),
            "bhi_thr": bhi_thr,
            "tdi_keep": loss_tdi_keep.item(),
            "tdi_new": loss_tdi_new.item(),
            "support": support_mean,
            "lambda_hallu": lambda_hallu,
            "lambda_direct": lambda_direct,
            "lambda_peak": lambda_peak,
        }
    loss.backward()
    torch.nn.utils.clip_grad_norm_(unet.parameters(), GRAD_CLIP)
    opt_unet.step()
    return {
        "total": loss.item(),
        "l1w": loss_l1.item(),
        "mean": loss_mean.item(),
        "hallu": loss_hallu.item(),
        "bhi_tail": loss_bhi_tail.item(),
        "bhi_peak": loss_bhi_peak.item(),
        "bhi_thr": bhi_thr,
        "tdi_keep": loss_tdi_keep.item(),
        "tdi_new": loss_tdi_new.item(),
        "support": support_mean,
        "lambda_hallu": lambda_hallu,
        "lambda_direct": lambda_direct,
        "lambda_peak": lambda_peak,
    }


_anchor_noise = None
_current_epoch = 0

@torch.no_grad()
def generate_anchor(anchor_img, prompt_embeds, epoch_tag):
    global _anchor_noise
    unet.eval()
    detector.eval()

    latents_test = vae.encode(anchor_img).latent_dist.mode() * vae.config.scaling_factor
    if _anchor_noise is None or _anchor_noise.shape != latents_test.shape:
        g = torch.Generator(device=device).manual_seed(42)
        _anchor_noise = torch.randn(latents_test.shape, device=device, generator=g)

    restored = forward_denoise(anchor_img, prompt_embeds, fixed_noise=_anchor_noise, deterministic_vae=True)

    os.makedirs("output", exist_ok=True)
    save_img = (restored[0, 0:1] / 2 + 0.5).clamp(0, 1)
    ToPILImage()(save_img.cpu()).save(f"output/ANCHOR_v8mt_hallu_peak_continue_{epoch_tag}.png")

    loss_l1 = F.l1_loss(restored, anchor_img)
    ship_conf = build_ship_conf_map(detector, restored)
    ship_conf_mean = ship_conf.mean().item()
    unet.train()
    return loss_l1.item(), ship_conf_mean


if __name__ == "__main__":
    load_start_checkpoint(START_CKPT)
    dataset = SAR_Dataset(root=DATA_ROOT, mode='train')
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    cross_attention_dim = int(getattr(unet.config, "cross_attention_dim", 768))
    prompt_embeds = torch.zeros(BATCH_SIZE, 77, cross_attention_dim).to(device)

    anchor_img_raw, _ = dataset[1]
    anchor_img = anchor_img_raw.unsqueeze(0).to(device) * 2.0 - 1.0

    print(f"🚀 v8-MT-Hallu-Peak-Continue: continue E05 + local BHI peak suppression")
    print(
        f"start={START_CKPT}, freeze_detector={FREEZE_DETECTOR}, "
        f"beta_mean={BETA_MEAN}, bhi_tail={LAMBDA_BHI_TAIL}, "
        f"bhi_peak={LAMBDA_BHI_PEAK}, tdi_keep={LAMBDA_TDI_KEEP}, tdi_new={LAMBDA_TDI_NEW}"
    )
    print("📸 Baseline...")
    generate_anchor(anchor_img, prompt_embeds[0:1], "0_Baseline")

    for step_idx in range(EPOCHS):
        epoch = START_EPOCH + step_idx
        _current_epoch = epoch
        train_det = (epoch % 2 == 1) and not FREEZE_DETECTOR
        lambda_hallu = hallu_weight(epoch)
        lambda_direct = direct_weight(epoch)
        lambda_peak = peak_weight(epoch)
        phase = "Detector" if train_det else "UNet(去噪)"
        print(
            f"\n━━━ Continue Epoch {epoch+1} [{phase}] "
            f"step={step_idx+1}/{EPOCHS} lambda_hallu={lambda_hallu:.3f} "
            f"lambda_direct={lambda_direct:.2f} lambda_peak={lambda_peak:.2f} ━━━"
        )

        for i, (dirty_img, ship_mask) in enumerate(dataloader):
            dirty_img = dirty_img.to(device) * 2.0 - 1.0
            ship_mask = ship_mask.to(device)
            cur_prompt = prompt_embeds[:dirty_img.size(0)]

            if train_det:
                loss = train_detector_step(dirty_img, ship_mask, cur_prompt)
                if i % 50 == 0:
                    print(f"  S{i:4d} | det_loss:{loss:.4f}")
                if loss != loss:
                    print("  ⚠ non-finite detector loss, skipped")
            else:
                logs = train_unet_step(dirty_img, ship_mask, cur_prompt, lambda_hallu)
                if i % 50 == 0:
                    print(
                        f"  S{i:4d} | tot:{logs['total']:.4f} l1w:{logs['l1w']:.4f} "
                        f"mean:{logs['mean']:.4f} hallu:{logs['hallu']:.6f} "
                        f"bhi:{logs['bhi_tail']:.5f} peak:{logs['bhi_peak']:.5f} "
                        f"thr:{logs['bhi_thr']:.4f} keep:{logs['tdi_keep']:.5f} "
                        f"new:{logs['tdi_new']:.5f} sup:{logs['support']:.5f} "
                        f"ld:{logs['lambda_direct']:.2f} lp:{logs['lambda_peak']:.2f}"
                    )
                if logs["total"] != logs["total"]:
                    print("  ⚠ non-finite UNet loss, skipped")

        l1_val, conf_val = generate_anchor(anchor_img, prompt_embeds[0:1], f"E{epoch+1:02d}")
        print(f"   📸 L1:{l1_val:.4f}  ship_conf_mean:{conf_val:.4f}")

        os.makedirs("checkpoints", exist_ok=True)
        torch.save({
            'epoch': epoch + 1,
            'unet_lora': unet.state_dict(),
            'ssam': ssam.state_dict(),
            'detector': detector.state_dict(),
            'loss_weights': {
                'beta_mean': BETA_MEAN,
                'hallu': LAMBDA_HALLU,
                'start_ckpt': START_CKPT,
                'freeze_detector': FREEZE_DETECTOR,
                'hallu_schedule': '0.04 until E14, 0.03 until E20, 0.02 afterwards',
                'direct_schedule': '1.0 until E14, 0.8 until E20, 0.6 afterwards',
                'hallu_tau': HALLU_TAU,
                'bg_dilate': BG_DILATE,
                'bhi_tail': LAMBDA_BHI_TAIL,
                'bhi_peak': LAMBDA_BHI_PEAK,
                'bhi_topk_frac': BHI_TOPK_FRAC,
                'bhi_patch_topk_frac': BHI_PATCH_TOPK_FRAC,
                'bhi_cc_k': BHI_CC_K,
                'bhi_peak_soft': BHI_PEAK_SOFT,
                'bhi_peak_margin': BHI_PEAK_MARGIN,
                'bhi_peak_win': BHI_PEAK_WIN,
                'bhi_patch_win': BHI_PATCH_WIN,
                'tdi_keep': LAMBDA_TDI_KEEP,
                'tdi_new': LAMBDA_TDI_NEW,
                'tdi_k': TDI_K,
                'tdi_soft': TDI_SOFT,
                'tdi_margin': TDI_MARGIN,
                'grad_clip': GRAD_CLIP,
            },
        }, f"checkpoints/v8mt_hallu_peak_continue_epoch_{epoch+1:02d}.pt")
        print(f"✅ saved")

    print("✅ Done!")
