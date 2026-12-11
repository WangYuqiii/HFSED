"""Enhance one or more SAR images with the published compact HFSED weights."""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from eval_checkpoint_curve import enhance, load_backbone


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/hfsed_hybrid_e04_compact.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--sd-model-id", default="stable-diffusion-v1-5/stable-diffusion-v1-5")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--timestep", type=int, default=300)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    settings = checkpoint.get("loss_weights", {})
    device, vae, unet, ssam, _, scheduler, prompt, transform = load_backbone(
        args.device,
        model_id=args.sd_model_id,
        lora_rank=int(settings.get("lora_rank", 8)),
        lora_alpha=int(settings.get("lora_alpha", 16)),
        lora_modules=",".join(settings.get("lora_modules", ["to_q", "to_k", "to_v", "to_out.0"])),
    )
    incompatible = unet.load_state_dict(checkpoint["unet_lora"], strict=False)
    if incompatible.unexpected_keys:
        raise ValueError(f"Unexpected adapter keys: {incompatible.unexpected_keys[:5]}")
    ssam.load_state_dict(checkpoint["ssam"])
    unet.eval()
    ssam.eval()

    for path in args.inputs:
        _, enhanced = enhance(path, device, vae, unet, scheduler, prompt, transform, args.timestep)
        output = args.output_dir / f"{path.stem}_hfsed.png"
        Image.fromarray(np.round(enhanced * 255).clip(0, 255).astype(np.uint8)).save(output)
        print(output)


if __name__ == "__main__":
    main()
