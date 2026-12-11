"""
Hallucination evaluation for SAR enhancement models.

The goal is to measure structures that are not supported by the input SAR or
the target annotations. Lower is better for every reported metric.

Metrics:
  BHI: Background Hallucination Index.
       New bright connected components in background residuals.
  DHI: Detector Hallucination Index.
       Increase of frozen detector confidence in background regions.
  TDI: Target Drift Index.
       Drift of strong target scattering support inside GT target masks.
  HS:  Weighted summary score.

Use the fixed SIVED test split by default:
  data/SIVED/ImageSets/images/test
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


OBJECT_NAMES = (
    "Vehicle", "ship", "boat", "car", "airplane", "tank",
    "A220", "A320/321", "A330", "ARJ21", "Boeing737", "Boeing787", "other",
)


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
        if name_el is not None and name_el.text not in OBJECT_NAMES:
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


def dilate(mask, iterations=3):
    try:
        import cv2

        kernel = np.ones((3, 3), np.uint8)
        return cv2.dilate(mask.astype(np.float32), kernel, iterations=iterations).clip(0, 1)
    except Exception:
        x = torch.from_numpy(mask).view(1, 1, *mask.shape).float()
        for _ in range(iterations):
            x = F.max_pool2d(x, 3, stride=1, padding=1)
        return x.squeeze().numpy().astype(np.float32).clip(0, 1)


def connected_components(binary):
    binary = binary.astype(np.uint8)
    try:
        import cv2

        n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        areas = stats[1:, cv2.CC_STAT_AREA] if n > 1 else np.array([], dtype=np.int32)
        return areas
    except Exception:
        from scipy import ndimage

        labels, n = ndimage.label(binary)
        if n == 0:
            return np.array([], dtype=np.int32)
        return np.array([(labels == i).sum() for i in range(1, n + 1)], dtype=np.int32)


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


def fixed_noise_like(latents, key, device):
    seed = zlib.crc32(key.encode("utf-8")) & 0xffffffff
    generator = torch.Generator(device=device).manual_seed(seed)
    return torch.randn(latents.shape, device=latents.device, dtype=latents.dtype, generator=generator)


def load_enhancer(ckpt_path, device_name, t_step):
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
    unet.load_state_dict(ckpt["unet_lora"])
    if "ssam" in ckpt:
        ssam.load_state_dict(ckpt["ssam"])
    prompt = torch.zeros(1, 77, 768, device=device)
    transform = Compose([Resize((512, 512)), ToTensor()])

    @torch.no_grad()
    def enhance(path):
        img = Image.open(path).convert("RGB")
        img_t = transform(img).unsqueeze(0).to(device)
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
        return ((out_t + 1.0) * 0.5).clamp(0, 1)[0, 0].cpu().numpy()

    return enhance, ckpt


def build_conf_map(detector, img01):
    outputs, _ = detector(img01)
    target_sizes = [(128, 128), (64, 64), (32, 32), (16, 16)]
    cls_maps = []
    for i, (cls_out, _) in enumerate(outputs):
        b = cls_out.size(0)
        h, w = target_sizes[i]
        c = cls_out.view(b, h, w, 1).permute(0, 3, 1, 2)
        c = torch.sigmoid(c)
        c = F.interpolate(c, size=(512, 512), mode="bilinear", align_corners=False)
        cls_maps.append(c)
    return torch.stack(cls_maps, dim=0).max(dim=0)[0]


def load_detector(ckpt, ckpt_path, detector_path, detector_source_arg, device_name):
    from models.dense_cpn import DenSeCPN

    device = torch.device(device_name)
    detector = DenSeCPN().to(device)
    source = None
    if detector_source_arg == "none":
        return None, None
    if detector_source_arg == "ckpt" and ckpt is not None and "detector" in ckpt:
        detector.load_state_dict(ckpt["detector"], strict=False)
        source = ckpt_path
    elif detector_source_arg == "path" and detector_path and os.path.exists(detector_path):
        state = torch_load(detector_path, device)
        strict = False
        if isinstance(state, dict) and "model" in state:
            state = state["model"]
            strict = True
        elif isinstance(state, dict) and "detector" in state:
            state = state["detector"]
            strict = True
        detector.load_state_dict(state, strict=strict)
        source = detector_path
    elif detector_source_arg == "auto" and ckpt is not None and "detector" in ckpt:
        detector.load_state_dict(ckpt["detector"], strict=False)
        source = ckpt_path
    elif detector_source_arg == "auto" and detector_path and os.path.exists(detector_path):
        state = torch_load(detector_path, device)
        strict = False
        if isinstance(state, dict) and "model" in state:
            state = state["model"]
            strict = True
        elif isinstance(state, dict) and "detector" in state:
            state = state["detector"]
            strict = True
        detector.load_state_dict(state, strict=strict)
        source = detector_path
    else:
        return None, None
    detector.eval()
    return detector, source


@torch.no_grad()
def detector_background_delta(detector, inp, out, bg, device_name):
    if detector is None:
        return np.nan, np.nan, np.nan
    device = torch.device(device_name)
    inp_t = torch.from_numpy(inp).view(1, 1, 512, 512).repeat(1, 3, 1, 1).to(device)
    out_t = torch.from_numpy(out).view(1, 1, 512, 512).repeat(1, 3, 1, 1).to(device)
    bg_t = torch.from_numpy(bg).view(1, 1, 512, 512).to(device)
    conf_in = build_conf_map(detector, inp_t)
    conf_out = build_conf_map(detector, out_t)
    bg_area = bg_t.sum() + 1e-6
    mean_delta = ((conf_out - conf_in) * bg_t).sum() / bg_area
    positive_delta = (F.relu(conf_out - conf_in) * bg_t).sum() / bg_area
    out_bg_mean = (conf_out * bg_t).sum() / bg_area
    return mean_delta.item(), positive_delta.item(), out_bg_mean.item()


def strong_support(img, mask, k):
    vals = img[mask > 0.5]
    if len(vals) < 5:
        return np.zeros_like(mask, dtype=bool)
    thr = vals.mean() + k * vals.std()
    return (img > thr) & (mask > 0.5)


def centroid(binary):
    ys, xs = np.nonzero(binary)
    if len(xs) == 0:
        return None
    return np.array([xs.mean(), ys.mean()], dtype=np.float32)


def hallucination_row(inp, out, mask, detector, args):
    bg = 1.0 - dilate(mask, iterations=args.bg_dilate)
    bg_area = bg.sum() + 1e-6

    residual = np.maximum(out - inp, 0.0)
    bg_vals = residual[bg > 0.5]
    if len(bg_vals) < 10:
        thr = residual.mean() + args.bhi_k * residual.std()
    else:
        thr = bg_vals.mean() + args.bhi_k * bg_vals.std()
    binary = (residual > thr) & (bg > 0.5)
    areas = connected_components(binary)
    areas = areas[areas >= args.min_cc_area]
    bhi_count = len(areas) / (bg_area / 10000.0)
    bhi_area = areas.sum() / bg_area if len(areas) else 0.0

    dhi_mean, dhi_pos, det_bg = detector_background_delta(detector, inp, out, bg, args.device)

    s_in = strong_support(inp, mask, args.tdi_k)
    s_out = strong_support(out, mask, args.tdi_k)
    inter = np.logical_and(s_in, s_out).sum()
    union = np.logical_or(s_in, s_out).sum()
    tdi = 1.0 - (inter / (union + 1e-6)) if union > 0 else 0.0
    c_in = centroid(s_in)
    c_out = centroid(s_out)
    if c_in is None or c_out is None:
        cd = 0.0
    else:
        cd = float(np.linalg.norm(c_out - c_in) / 512.0)

    # Weighted score, all terms are lower-is-better. BHI count is normalized to
    # a manageable scale by dividing by 10.
    hs = (
        args.w_bhi * min(bhi_count / 10.0, 10.0)
        + args.w_dhi * max(dhi_pos, 0.0)
        + args.w_tdi * tdi
        + args.w_cd * cd
    )
    return [bhi_count, bhi_area, dhi_mean, dhi_pos, det_bg, tdi, cd, hs]


def print_table(name, arr, missing, detector_source):
    labels = ["BHIcnt↓", "BHIarea↓", "DHImean↓", "DHIpos↓", "DetBG↓", "TDI↓", "CD↓", "HS↓"]
    print(f"\n{name}")
    print(f"detector: {detector_source or 'disabled'}")
    if missing:
        print(f"missing outputs: {missing}")
    print("  Method          " + "  ".join(f"{x:>9s}" for x in labels))
    if arr.size == 0:
        print("  no valid samples")
        return
    mean = arr.mean(axis=0)
    std = arr.std(axis=0)
    print("  model          " + "  ".join(f"{x:9.5f}" for x in mean))
    print("  std            " + "  ".join(f"{x:9.5f}" for x in std))
    print(f"  n={len(arr)}")


def save_csv(path, names, arr):
    labels = ["BHI_count", "BHI_area", "DHI_mean", "DHI_pos", "Det_bg", "TDI", "CD", "HS"]
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("image," + ",".join(labels) + "\n")
        for name, row in zip(names, arr):
            f.write(name + "," + ",".join(f"{x:.8f}" for x in row) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/SIVED")
    parser.add_argument("--split", choices=["test", "test_inshore", "test_offshore", "all"], default="test")
    parser.add_argument("--ckpt", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--suffix", default="_v8.png")
    parser.add_argument("--demo-crop", action="store_true")
    parser.add_argument("--count", type=int, default=0, help="0 means full selected split")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--t", type=int, default=300)
    parser.add_argument("--detector-path", default="weights/dense_cpn_best.pth")
    parser.add_argument("--detector-source", choices=["auto", "ckpt", "path", "none"], default="auto")
    parser.add_argument("--bg-dilate", type=int, default=3)
    parser.add_argument("--bhi-k", type=float, default=2.5)
    parser.add_argument("--tdi-k", type=float, default=1.0)
    parser.add_argument("--min-cc-area", type=int, default=4)
    parser.add_argument("--w-bhi", type=float, default=0.30)
    parser.add_argument("--w-dhi", type=float, default=0.30)
    parser.add_argument("--w-tdi", type=float, default=0.25)
    parser.add_argument("--w-cd", type=float, default=0.15)
    parser.add_argument("--csv", default=None, help="Optional per-image metric CSV path")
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

    ckpt = None
    enhancer = None
    if args.ckpt:
        enhancer, ckpt = load_enhancer(args.ckpt, args.device, args.t)
    elif not args.out_dir:
        raise ValueError("Provide either --ckpt or --out-dir")

    detector = None
    detector_source = None
    detector, detector_source = load_detector(
        ckpt, args.ckpt, args.detector_path, args.detector_source, args.device
    )

    rows = []
    names = []
    missing = 0
    for idx, f in enumerate(files):
        base = os.path.splitext(os.path.basename(f))[0]
        inp = read_gray(f)
        if enhancer is not None:
            out = enhancer(f)
        else:
            out = read_output_image(args.out_dir, base, args.suffix, args.demo_crop)
            if out is None:
                missing += 1
                continue
        mask = load_mask(args.data_dir, os.path.basename(f))
        rows.append(hallucination_row(inp, out, mask, detector, args))
        names.append(os.path.basename(f))
        print(f"[{idx + 1}/{len(files)}] {os.path.basename(f)}", flush=True)

    arr = np.array(rows, dtype=np.float64)
    name = f"ckpt={args.ckpt}" if args.ckpt else f"out-dir={args.out_dir}"
    print_table(name, arr, missing, detector_source)
    if args.csv:
        save_csv(args.csv, names, arr)
        print(f"csv: {args.csv}")


if __name__ == "__main__":
    main()
