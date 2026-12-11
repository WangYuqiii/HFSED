"""Evaluate a sequence of checkpoints on the fixed SIVED test split.

This script is intended for epoch-by-epoch analysis. It loads the SD backbone
once, then swaps LoRA/SSAM checkpoint weights and computes both regular
enhancement metrics and hallucination metrics in one pass.
"""
import argparse
import glob
import os
import zlib
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import Compose, Resize, ToTensor

from evaluate_artifacts import hallucination_row, load_detector
from evaluate_quality import load_mask, metric_row, torch_load
from models.correction_head import CorrectionHead


def fixed_noise_like(latents, key, device):
    seed = zlib.crc32(key.encode("utf-8")) & 0xffffffff
    generator = torch.Generator(device=device).manual_seed(seed)
    return torch.randn(latents.shape, device=latents.device, dtype=latents.dtype, generator=generator)


def parse_lora_modules(raw):
    if isinstance(raw, (list, tuple)):
        return [str(x).strip() for x in raw if str(x).strip()]
    return [x.strip() for x in str(raw).split(",") if x.strip()]


def load_backbone(
    device_name,
    model_id="stable-diffusion-v1-5/stable-diffusion-v1-5",
    lora_rank=8,
    lora_alpha=16,
    lora_modules="to_q,to_k,to_v,to_out.0",
):
    from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
    from peft import LoraConfig, get_peft_model
    from models.ssam import SSAM

    torch.manual_seed(1234)
    device = torch.device(device_name)
    vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae", local_files_only=True).to(device)
    unet = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet", local_files_only=True).to(device)
    scheduler = DDPMScheduler.from_pretrained(model_id, subfolder="scheduler", local_files_only=True)
    vae.eval()
    unet.eval()

    unet = get_peft_model(
        unet,
        LoraConfig(
            r=int(lora_rank),
            lora_alpha=int(lora_alpha),
            target_modules=parse_lora_modules(lora_modules),
        ),
    )
    ssam_channels = int(getattr(unet.config, "block_out_channels", [1280])[-1])
    ssam = SSAM(channels=ssam_channels).to(device)
    ssam.eval()
    base_ssam = {k: v.detach().cpu().clone() for k, v in ssam.state_dict().items()}
    unet.mid_block.register_forward_hook(lambda m, i, o: ssam(o))
    cross_attention_dim = int(getattr(unet.config, "cross_attention_dim", 768))
    prompt = torch.zeros(1, 77, cross_attention_dim, device=device)
    transform = Compose([Resize((512, 512)), ToTensor()])
    return device, vae, unet, ssam, base_ssam, scheduler, prompt, transform


@torch.no_grad()
def enhance(path, device, vae, unet, scheduler, prompt, transform, t_step):
    img = Image.open(path).convert("RGB")
    img_t = transform(img).unsqueeze(0).to(device)
    inp = img_t[0, 0].cpu().numpy()
    x = img_t * 2.0 - 1.0
    latents = vae.encode(x).latent_dist.mode() * vae.config.scaling_factor
    timestep = torch.tensor([t_step], device=device).long()
    noise = fixed_noise_like(latents, os.path.basename(path), device)
    noisy = scheduler.add_noise(latents, noise, timestep)
    npred = unet(noisy, timestep, encoder_hidden_states=prompt).sample
    a = scheduler.alphas_cumprod[timestep].view(-1, 1, 1, 1)
    b = 1 - a
    pred = (noisy - b**0.5 * npred) / a**0.5
    out_t = vae.decode(pred / vae.config.scaling_factor).sample
    out = ((out_t + 1.0) * 0.5).clamp(0, 1)[0, 0].cpu().numpy()
    return inp, out


@torch.no_grad()
def enhance_with_correction_head(path, device, vae, unet, scheduler, prompt, transform, t_step, head):
    img = Image.open(path).convert("RGB")
    img_t = transform(img).unsqueeze(0).to(device)
    inp = img_t[0, 0].cpu().numpy()
    x = img_t * 2.0 - 1.0
    latents = vae.encode(x).latent_dist.mode() * vae.config.scaling_factor
    timestep = torch.tensor([t_step], device=device).long()
    noise = fixed_noise_like(latents, os.path.basename(path), device)
    noisy = scheduler.add_noise(latents, noise, timestep)
    npred = unet(noisy, timestep, encoder_hidden_states=prompt).sample
    a = scheduler.alphas_cumprod[timestep].view(-1, 1, 1, 1)
    b = 1 - a
    pred = (noisy - b**0.5 * npred) / a**0.5
    raw = vae.decode(pred / vae.config.scaling_factor).sample
    corrected, _ = head.correct(x, raw)
    out = ((corrected + 1.0) * 0.5).clamp(0, 1)[0, 0].cpu().numpy()
    return inp, out


def mean_std(arr):
    arr = np.array(arr, dtype=np.float64)
    return arr.mean(axis=0), arr.std(axis=0)


def write_rows(path, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    header = [
        "checkpoint", "epoch", "n",
        "ENL", "MR", "CNR", "SNR", "SSI", "SI", "EPI",
        "BHI_count", "BHI_area", "DHI_mean", "DHI_pos", "Det_bg", "TDI", "CD", "HS",
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(header) + "\n")
        for row in rows:
            f.write(",".join(str(x) for x in row) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/SIVED")
    parser.add_argument("--split", default="test")
    parser.add_argument("--pattern", default="checkpoints/hfsed_hybrid_e04_compact.pt")
    parser.add_argument("--include", nargs="*", default=[])
    parser.add_argument("--count", type=int, default=0, help="0 means full test split")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--t", type=int, default=300)
    parser.add_argument("--sd-model-id", default="stable-diffusion-v1-5/stable-diffusion-v1-5")
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-modules", default="to_q,to_k,to_v,to_out.0")
    parser.add_argument("--detector-path", default="checkpoints/dense_cpn_best.pth")
    parser.add_argument("--csv", default="output/checkpoint_curve.csv")
    parser.add_argument("--parity", choices=["all", "odd", "even"], default="all")
    args = parser.parse_args()

    img_dir = os.path.join(args.data_dir, "ImageSets", "images", args.split)
    if not os.path.exists(img_dir):
        raise FileNotFoundError(f"split image dir not found: {img_dir}")
    files = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))
    if args.count > 0:
        files = files[: args.count]

    ckpts = sorted(glob.glob(args.pattern)) + args.include
    ckpts = list(dict.fromkeys(ckpts))
    if not ckpts:
        raise FileNotFoundError(f"no checkpoints matched {args.pattern}")

    device, vae, unet, ssam, base_ssam, scheduler, prompt, transform = load_backbone(
        args.device,
        model_id=args.sd_model_id,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_modules=args.lora_modules,
    )
    det_args = SimpleNamespace(device=args.device)
    detector, detector_source = load_detector(None, None, args.detector_path, "path", args.device)
    hallu_args = SimpleNamespace(
        bg_dilate=3,
        bhi_k=2.5,
        min_cc_area=4,
        tdi_k=1.0,
        device=args.device,
        w_bhi=0.30,
        w_dhi=0.30,
        w_tdi=0.25,
        w_cd=0.15,
    )

    print(f"files={len(files)} detector={detector_source}")
    rows = []
    for ckpt_path in ckpts:
        ckpt = torch_load(ckpt_path, device)
        epoch = ckpt.get("epoch", "")
        if args.parity != "all" and isinstance(epoch, int):
            if args.parity == "odd" and epoch % 2 == 0:
                continue
            if args.parity == "even" and epoch % 2 == 1:
                continue
        unet.load_state_dict(ckpt["unet_lora"], strict=not ckpt.get("unet_lora_compact", False))
        if "ssam" in ckpt:
            ssam.load_state_dict(ckpt["ssam"])
        else:
            ssam.load_state_dict(base_ssam)
        head = None
        if "correction_head" in ckpt:
            cfg = ckpt.get("correction_head_config", {})
            head = CorrectionHead(
                channels=int(cfg.get("channels", 24)),
                strength=float(cfg.get("strength", 0.75)),
            ).to(device)
            head.load_state_dict(ckpt["correction_head"])
            head.eval()
        unet.eval()
        ssam.eval()

        q_rows = []
        h_rows = []
        for idx, f in enumerate(files):
            if head is None:
                inp, out = enhance(f, device, vae, unet, scheduler, prompt, transform, args.t)
            else:
                inp, out = enhance_with_correction_head(
                    f, device, vae, unet, scheduler, prompt, transform, args.t, head
                )
            mask = load_mask(args.data_dir, os.path.basename(f))
            q_rows.append(metric_row(inp, out, mask))
            h_rows.append(hallucination_row(inp, out, mask, detector, hallu_args))
            if (idx + 1) % 25 == 0 or idx + 1 == len(files):
                print(f"{os.path.basename(ckpt_path)} [{idx + 1}/{len(files)}]", flush=True)

        q_mean, _ = mean_std(q_rows)
        h_mean, _ = mean_std(h_rows)
        row = [ckpt_path, epoch, len(files)] + [f"{x:.8f}" for x in q_mean] + [f"{x:.8f}" for x in h_mean]
        rows.append(row)
        write_rows(args.csv, rows)
        print(
            f"DONE {os.path.basename(ckpt_path)} "
            f"ENL={q_mean[0]:.4f} MR={q_mean[1]:.4f} CNR={q_mean[2]:.4f} "
            f"SI={q_mean[5]:.4f} HS={h_mean[-1]:.4f}",
            flush=True,
        )

    print(f"csv: {args.csv}")


if __name__ == "__main__":
    main()
