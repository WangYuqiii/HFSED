"""Quantitative evaluation for SAR enhancement.

Modes:
  1) checkpoint inference: load an HFSED checkpoint and enhance test images.
  2) output-dir evaluation: read pre-generated enhanced images or 2x2 demo crops.

Metrics:
  ENL, MR, CNR, SNR, SSI, SI, EPI.
"""
import argparse
import glob
import os
import zlib
import xml.etree.ElementTree as ET

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torchvision.transforms import Compose, Resize, ToTensor


def torch_load(path, map_location):
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)


def load_mask(data_dir, name):
    base = os.path.splitext(name)[0]
    ann_path = os.path.join(data_dir, "Annotations", f"{base}.xml")
    mask = np.zeros((512, 512), dtype=np.float32)
    if not os.path.exists(ann_path):
        return mask

    root = ET.parse(ann_path).getroot()
    size_el = root.find("size")
    if size_el is not None:
        src_w = float(size_el.findtext("width", "512"))
        src_h = float(size_el.findtext("height", "512"))
    else:
        src_w, src_h = 512.0, 512.0
    sx = 512.0 / max(src_w, 1.0)
    sy = 512.0 / max(src_h, 1.0)

    for obj in root.findall("object"):
        name_el = obj.find("name")
        valid_names = ("Vehicle", "ship", "boat", "car", "airplane", "tank")
        aircraft_names = ("A220", "A320/321", "A330", "ARJ21", "Boeing737", "Boeing787", "other")
        if name_el is not None and name_el.text not in valid_names + aircraft_names:
            continue
        rb = obj.find("rbndbox")
        if rb is not None:
            cx = float(rb.find("cx").text) * sx
            cy = float(rb.find("cy").text) * sy
            w = float(rb.find("w").text) * sx
            h = float(rb.find("h").text) * sy
            angle = float(rb.find("angle").text)
            try:
                import cv2

                cv2.fillPoly(mask, [np.int32(cv2.boxPoints(((cx, cy), (w, h), angle)))], 1.0)
            except Exception:
                theta = np.deg2rad(angle)
                corners = np.array(
                    [[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]],
                    dtype=np.float32,
                )
                rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]], dtype=np.float32)
                pts = corners @ rot.T + np.array([cx, cy], dtype=np.float32)
                pil_mask = Image.fromarray((mask * 255).astype(np.uint8), mode="L")
                ImageDraw.Draw(pil_mask).polygon([tuple(p) for p in pts], fill=255)
                mask = np.array(pil_mask).astype(np.float32) / 255.0
            continue

        bb = obj.find("bndbox")
        if bb is not None:
            x1 = int(np.floor(float(bb.findtext("xmin", "0")) * sx))
            y1 = int(np.floor(float(bb.findtext("ymin", "0")) * sy))
            x2 = int(np.ceil(float(bb.findtext("xmax", "0")) * sx))
            y2 = int(np.ceil(float(bb.findtext("ymax", "0")) * sy))
            x1 = max(0, min(511, x1))
            y1 = max(0, min(511, y1))
            x2 = max(0, min(512, x2))
            y2 = max(0, min(512, y2))
            if x2 > x1 and y2 > y1:
                mask[y1:y2, x1:x2] = 1.0
    return mask


def edge_region(mask, width=2):
    try:
        import cv2

        kernel = np.ones((3, 3), np.uint8)
        d = cv2.dilate(mask, kernel, iterations=width)
        e = cv2.erode(mask, kernel, iterations=width)
        return d.astype(np.float32) - e.astype(np.float32)
    except Exception:
        try:
            from scipy import ndimage

            binary = mask > 0.5
            d = ndimage.binary_dilation(binary, iterations=width)
            e = ndimage.binary_erosion(binary, iterations=width)
            return d.astype(np.float32) - e.astype(np.float32)
        except Exception:
            x = torch.from_numpy(mask).view(1, 1, *mask.shape).float()
            k = 2 * width + 1
            d = F.max_pool2d(x, k, stride=1, padding=width)
            e = -F.max_pool2d(-x, k, stride=1, padding=width)
            return (d - e).squeeze().numpy().astype(np.float32)


def enl(img, mask):
    vals = img[mask > 0.5]
    if len(vals) < 10:
        return 0.0
    return vals.mean() ** 2 / (vals.var() + 1e-8)


def mr(out, inp):
    return out.mean() / (inp.mean() + 1e-8)


def cnr(img, target, bg):
    tv = img[target > 0.5]
    bv = img[bg > 0.5]
    if len(tv) < 5 or len(bv) < 5:
        return 0.0
    return abs(tv.mean() - bv.mean()) / (bv.std() + 1e-8)


def snr(img, bg):
    vals = img[bg > 0.5]
    if len(vals) < 10:
        return 0.0
    return vals.mean() / (vals.std() + 1e-8)


def ssi(out, inp, bg):
    vo = out[bg > 0.5]
    vi = inp[bg > 0.5]
    if len(vo) < 10:
        return 1.0
    return vo.var() / (vi.var() + 1e-8)


def si(img, bg):
    vals = img[bg > 0.5]
    if len(vals) < 10:
        return 1.0
    return vals.std() / (vals.mean() + 1e-8)


def epi(inp, out, edge):
    ci = inp[:-1, :-1]
    co = out[:-1, :-1]
    dxi = np.abs(np.diff(ci, axis=1))[:-1, :]
    dyi = np.abs(np.diff(ci, axis=0))[:, :-1]
    dxo = np.abs(np.diff(co, axis=1))[:-1, :]
    dyo = np.abs(np.diff(co, axis=0))[:, :-1]
    em = edge[1:-1, 1:-1]
    return np.sum((dxo + dyo) * em) / (np.sum((dxi + dyi) * em) + 1e-8)


def metric_row(inp, out, mask):
    bg = 1.0 - mask
    edge = edge_region(mask)
    return [
        enl(out, bg),
        mr(out, inp),
        cnr(out, mask, bg),
        snr(out, bg),
        ssi(out, inp, bg),
        si(out, bg),
        epi(inp, out, edge),
    ]


def read_gray(path):
    return np.array(Image.open(path).convert("L").resize((512, 512))).astype(np.float32) / 255.0


def read_output_image(out_dir, base, suffix, demo_crop):
    if demo_crop:
        path = os.path.join(out_dir, f"{base}_demo.png")
        if not os.path.exists(path):
            return None
        img = Image.open(path).convert("RGB")
        return np.array(img.crop((512, 0, 1024, 512)).convert("L")).astype(np.float32) / 255.0

    candidates = [
        os.path.join(out_dir, f"{base}{suffix}"),
        os.path.join(out_dir, f"{base}_v8.png"),
        os.path.join(out_dir, f"{base}_v8_sar.png"),
        os.path.join(out_dir, f"{base}.png"),
        os.path.join(out_dir, f"{base}.jpg"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return read_gray(path)
    return None


def eval_output_dir(files, data_dir, out_dir, suffix, demo_crop):
    rows = []
    missing = 0
    for f in files:
        base = os.path.splitext(os.path.basename(f))[0]
        out = read_output_image(out_dir, base, suffix, demo_crop)
        if out is None:
            missing += 1
            continue
        inp = read_gray(f)
        rows.append(metric_row(inp, out, load_mask(data_dir, os.path.basename(f))))
    return np.array(rows, dtype=np.float64), missing


def fixed_noise_like(latents, key, device):
    seed = zlib.crc32(key.encode("utf-8")) & 0xffffffff
    generator = torch.Generator(device=device).manual_seed(seed)
    return torch.randn(latents.shape, device=latents.device, dtype=latents.dtype, generator=generator)


def eval_checkpoint(files, data_dir, ckpt_path, device_name, t_step):
    from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
    from peft import LoraConfig, get_peft_model
    from models.ssam import SSAM

    device = torch.device(device_name)
    model_id = "stable-diffusion-v1-5/stable-diffusion-v1-5"
    vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae", local_files_only=True).to(device)
    unet = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet", local_files_only=True).to(device)
    scheduler = DDPMScheduler.from_pretrained(model_id, subfolder="scheduler", local_files_only=True)
    vae.eval()
    unet.eval()

    unet = get_peft_model(unet, LoraConfig(r=8, lora_alpha=16, target_modules=["to_q", "to_k", "to_v", "to_out.0"]))
    ssam = SSAM(channels=1280).to(device)
    ssam.eval()
    unet.mid_block.register_forward_hook(lambda m, i, o: ssam(o))

    ckpt = torch_load(ckpt_path, device)
    unet.load_state_dict(ckpt["unet_lora"], strict=not ckpt.get("unet_lora_compact", False))
    if "ssam" in ckpt:
        ssam.load_state_dict(ckpt["ssam"])
    prompt = torch.zeros(1, 77, 768, device=device)
    transform = Compose([Resize((512, 512)), ToTensor()])

    rows = []
    for idx, f in enumerate(files):
        img = Image.open(f).convert("RGB")
        img_t = transform(img).unsqueeze(0).to(device)
        inp = img_t[0, 0].cpu().numpy()
        x = img_t * 2.0 - 1.0
        with torch.no_grad():
            latents = vae.encode(x).latent_dist.mode() * vae.config.scaling_factor
            timestep = torch.tensor([t_step], device=device).long()
            noise = fixed_noise_like(latents, os.path.basename(f), device)
            noisy = scheduler.add_noise(latents, noise, timestep)
            npred = unet(noisy, timestep, encoder_hidden_states=prompt).sample
            a = scheduler.alphas_cumprod[timestep].view(-1, 1, 1, 1)
            b = 1 - a
            pred = (noisy - b**0.5 * npred) / a**0.5
            out_t = vae.decode(pred / vae.config.scaling_factor).sample
            out = ((out_t + 1.0) * 0.5).clamp(0, 1)[0, 0].cpu().numpy()
        rows.append(metric_row(inp, out, load_mask(data_dir, os.path.basename(f))))
        print(f"[{idx + 1}/{len(files)}] {os.path.basename(f)}", flush=True)
    return np.array(rows, dtype=np.float64), 0


def print_table(name, arr, missing):
    labels = ["ENL↑", "MR→1", "CNR↑", "SNR↑", "SSI↓", "SI↓", "EPI→1"]
    print(f"\n{name}")
    if missing:
        print(f"missing outputs: {missing}")
    print("  Method          " + "  ".join(f"{x:>8s}" for x in labels))
    if arr.size == 0:
        print("  no valid samples")
        return
    mean = arr.mean(axis=0)
    std = arr.std(axis=0)
    print("  HFSED          " + "  ".join(f"{x:8.4f}" for x in mean))
    print("  std            " + "  ".join(f"{x:8.4f}" for x in std))
    print(f"  n={len(arr)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/SIVED")
    parser.add_argument("--split", choices=["test", "test_inshore", "test_offshore", "all"], default="test")
    parser.add_argument("--ckpt", default="checkpoints/hfsed_hybrid_e04_compact.pt")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--suffix", default="_hfsed.png")
    parser.add_argument("--demo-crop", action="store_true")
    parser.add_argument("--count", type=int, default=0, help="0 means full selected split")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--t", type=int, default=300)
    args = parser.parse_args()

    if args.split != "all":
        img_dir = os.path.join(args.data_dir, "ImageSets", "images", args.split)
        if not os.path.exists(img_dir) or len(os.listdir(img_dir)) < 10:
            raise FileNotFoundError(f"test split not found or too small: {img_dir}")
    else:
        img_dir = os.path.join(args.data_dir, "JPEGImages")

    files = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))
    if args.count > 0:
        files = files[: args.count]

    if args.out_dir:
        arr, missing = eval_output_dir(files, args.data_dir, args.out_dir, args.suffix, args.demo_crop)
        print_table(f"output-dir={args.out_dir}", arr, missing)
        return

    arr, missing = eval_checkpoint(files, args.data_dir, args.ckpt, args.device, args.t)
    print_table(f"ckpt={args.ckpt} device={args.device}", arr, missing)


if __name__ == "__main__":
    main()
