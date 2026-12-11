"""SAR-aware CASR continuation on the unified MT-SAR-Enhance dataset.

This is the multi-source counterpart of ``train_casr_sived_saraware.py``.
It trains on MT-SAR-Enhance train split only, keeps val/test strictly held out,
and uses the same SAR-aware CASR statistic:

    R_std = sigma(Y) / sigma(X)
    R_cv  = [sigma(Y)/(mu(Y)+eps)] / [sigma(X)/(mu(X)+eps)]
    R     = (1-eta) R_std + eta R_cv
"""

import argparse
import hashlib
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data.datasets import MTSAREnhanceDataset


base = None
START_CKPT = "checkpoints/老模型/V8.8_e14.pt"
START_EPOCH = 14
BATCH_SIZE = 2
GAMMA_MEAN_CONF = 0.25
LAMBDA_CASR = 0.08
CASR_WINDOW = 7
CASR_EDGE_K = 5.0
ETA_CV = 0.25
CV_EPS = 1e-3
CV_MAX = 20.0
DEFAULT_LORA_MODULES = "to_q,to_k,to_v,to_out.0"
HYPIR_STYLE_LORA_MODULES = (
    "to_k,to_q,to_v,to_out.0,"
    "conv,conv1,conv2,conv_shortcut,conv_out,"
    "proj_in,proj_out,ff.net.2,ff.net.0.proj"
)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def local_mean(x):
    return F.avg_pool2d(x, CASR_WINDOW, 1, CASR_WINDOW // 2)


def local_std(x):
    mean = local_mean(x)
    mean_sq = F.avg_pool2d(x * x, CASR_WINDOW, 1, CASR_WINDOW // 2)
    return (mean_sq - mean * mean).clamp_min(1e-6).sqrt()


def saraware_casr_loss(
    dirty,
    restored,
    mask,
    eta_cv=ETA_CV,
    use_confidence=True,
    use_edge=True,
    confidence_floor=0.0,
    use_relative_normalization=True,
    use_detector_guidance=True,
):
    x = base.to_gray01(dirty).detach()
    y = base.to_gray01(restored)
    with torch.no_grad():
        bg = 1.0 - base.dilate_mask(mask)
        # The detector-free ablation must not merely set a loss coefficient to
        # zero: it removes both C(X) and C(Y) from the training graph.  A zero
        # map is used only for logging and gives a uniform CASR confidence
        # factor below.
        if use_detector_guidance:
            cx = base.build_ship_conf_map(base.detector, dirty)
        else:
            cx = torch.zeros_like(bg)
        edge_safe = torch.exp(-CASR_EDGE_K * base.gradient_mag(x))
        sx = local_std(x)
        mx = local_mean(x)
        confidence_factor = (
            confidence_floor + (1.0 - confidence_floor) * (1.0 - cx)
            if use_confidence and use_detector_guidance
            else torch.ones_like(cx)
        )
        edge_factor = edge_safe if use_edge else torch.ones_like(edge_safe)
        weight = bg * confidence_factor * edge_factor

    sy = local_std(y)
    my = local_mean(y)
    cv_x = sx / (mx.abs() + CV_EPS)
    cv_y = sy / (my.abs() + CV_EPS)
    if use_relative_normalization:
        ratio_std = sy / (sx + 1e-4)
        ratio_cv = cv_y / (cv_x + CV_EPS)
    else:
        # Absolute output-speckle counterpart used only for the normalization
        # ablation. It removes all division by the input statistics.
        ratio_std = sy
        ratio_cv = cv_y
    ratio_cv = torch.nan_to_num(ratio_cv, nan=1.0, posinf=CV_MAX, neginf=0.0).clamp(0.0, CV_MAX)
    ratio = (1.0 - eta_cv) * ratio_std + eta_cv * ratio_cv
    loss = (weight * ratio).sum() / (weight.sum() + 1e-6)
    return loss, weight.mean().item(), cx.mean().item(), ratio_std.mean().item(), ratio_cv.mean().item()


def train_step(
    dirty,
    mask,
    prompt,
    hallu_weight,
    eta_cv,
    lambda_casr,
    casr_confidence,
    casr_edge,
    casr_confidence_floor,
    casr_relative_normalization,
    fidelity_confidence,
    background_guard,
    target_support,
    detector_guidance=True,
    regional_mean_guidance=True,
    deterministic_vae=False,
):
    base.unet.train()
    base.detector.eval()
    base.opt_unet.zero_grad(set_to_none=True)
    restored = base.forward_denoise(dirty, prompt, deterministic_vae=deterministic_vae)

    if detector_guidance and fidelity_confidence:
        with torch.no_grad():
            conf_y = base.build_ship_conf_map(base.detector, restored)
            conf_y = torch.nan_to_num(conf_y).clamp(0, 1)
    else:
        # This is the fidelity-confidence ablation, not removal of the basic
        # reconstruction objective.  A uniform map retains ordinary L1 and
        # target/background mean consistency while removing detector weighting.
        conf_y = torch.zeros_like(mask, dtype=restored.dtype)

    loss_l1 = ((restored - dirty).abs() * (1 + base.ALPHA_SHIP * conf_y)).mean()
    target = mask.float()
    bg = 1.0 - target
    if regional_mean_guidance:
        mean_weight = 1 + GAMMA_MEAN_CONF * base.ALPHA_SHIP * conf_y
        target_weight = target * mean_weight
        loss_mean = (
            (restored * target_weight).sum() / (target_weight.sum() + 1e-6)
            - (dirty * target_weight).sum() / (target_weight.sum() + 1e-6)
        ).abs()
        loss_mean = loss_mean + (
            (restored * bg).sum() / (bg.sum() + 1e-6)
            - (dirty * bg).sum() / (bg.sum() + 1e-6)
        ).abs()
    else:
        # The complete detection-guidance ablation must not retain an
        # annotation-defined target/background mean constraint.  Preserve the
        # same radiometric objective family with one ordinary whole-image mean
        # consistency term instead.
        spatial_dims = tuple(range(1, restored.ndim))
        loss_mean = (
            restored.mean(dim=spatial_dims) - dirty.mean(dim=spatial_dims)
        ).abs().mean()

    loss_hallu = base.hallucination_loss(restored, dirty, mask)
    loss_tail = base.bhi_tail_loss(restored, dirty, mask)
    loss_peak, _ = base.bhi_peak_loss(restored, dirty, mask)
    loss_keep, loss_new, _ = base.tdi_proxy_loss(restored, dirty, mask)
    loss_casr, q_mean, cx_mean, rstd_mean, rcv_mean = saraware_casr_loss(
        dirty,
        restored,
        mask,
        eta_cv,
        use_confidence=casr_confidence,
        use_edge=casr_edge,
        confidence_floor=casr_confidence_floor,
        use_relative_normalization=casr_relative_normalization,
        use_detector_guidance=detector_guidance,
    )

    direct = base.direct_weight(base._current_epoch)
    peak_weight = base.peak_weight(base._current_epoch)
    loss = (
        loss_l1
        + base.BETA_MEAN * loss_mean
        + float(background_guard) * hallu_weight * loss_hallu
        + direct * (
            float(background_guard) * base.LAMBDA_BHI_TAIL * loss_tail
            + float(target_support) * base.LAMBDA_TDI_KEEP * loss_keep
            + float(target_support) * base.LAMBDA_TDI_NEW * loss_new
        )
        + float(background_guard) * peak_weight * base.LAMBDA_BHI_PEAK * loss_peak
        + lambda_casr * loss_casr
    )
    if not torch.isfinite(loss):
        raise RuntimeError("non-finite MT-SAR SAR-aware CASR loss")
    loss.backward()
    optimized_parameters = list(base.unet.parameters())
    if any(parameter.requires_grad for parameter in base.ssam.parameters()):
        optimized_parameters += list(base.ssam.parameters())
    torch.nn.utils.clip_grad_norm_(optimized_parameters, base.GRAD_CLIP)
    base.opt_unet.step()
    return {
        "total": loss.item(),
        "l1": loss_l1.item(),
        "mean": loss_mean.item(),
        "hallu": loss_hallu.item(),
        "tail": loss_tail.item(),
        "peak": loss_peak.item(),
        "keep": loss_keep.item(),
        "new": loss_new.item(),
        "casr": loss_casr.item(),
        "q": q_mean,
        "cx": cx_mean,
        "rstd": rstd_mean,
        "rcv": rcv_mean,
    }


def parse_sources(raw):
    if not raw:
        return None
    return [x.strip() for x in raw.split(",") if x.strip()]


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def scheduled_confidence_floor(args, epoch_index):
    """CASR confidence floor for a zero-based epoch on the current timeline."""
    if args.casr_floor_ramp_epochs <= 0:
        return float(args.casr_confidence_floor)
    relative_epoch = max(0, epoch_index - args.start_epoch)
    progress = min(relative_epoch / float(args.casr_floor_ramp_epochs), 1.0)
    return float(
        args.casr_confidence_floor_start
        + progress
        * (args.casr_confidence_floor - args.casr_confidence_floor_start)
    )


def checkpoint_lineage(start_ckpt):
    """Trace every trained branch back to one byte-identical initialization."""
    if not start_ckpt or not os.path.isfile(start_ckpt):
        return {
            "parent_checkpoint": start_ckpt or "",
            "parent_sha256": "",
            "canonical_init_checkpoint": "",
            "canonical_init_sha256": "",
        }

    parent_sha256 = file_sha256(start_ckpt)
    parent = base.torch_load(start_ckpt, "cpu")
    parent_lineage = parent.get("lineage", {})
    if parent.get("checkpoint_role") == "canonical_initialization":
        canonical_path = start_ckpt
        canonical_sha256 = parent_sha256
    else:
        canonical_path = parent_lineage.get("canonical_init_checkpoint", "")
        canonical_sha256 = parent_lineage.get("canonical_init_sha256", "")
    return {
        "parent_checkpoint": start_ckpt,
        "parent_sha256": parent_sha256,
        "canonical_init_checkpoint": canonical_path,
        "canonical_init_sha256": canonical_sha256,
    }


def unet_checkpoint_state(compact):
    if not compact:
        return base.unet.state_dict()
    full_state = base.unet.state_dict()
    trainable_names = {
        name for name, parameter in base.unet.named_parameters() if parameter.requires_grad
    }
    return {
        name: full_state[name].detach().cpu()
        for name in sorted(trainable_names)
        if name in full_state
    }


def build_checkpoint(
    args,
    epoch,
    lora_modules,
    cross_attention_dim,
    role,
    lineage,
    effective_lr=None,
    effective_confidence_floor=None,
):
    protocol_version = (
        "star-diff-unified-ablation-v1"
        if role == "canonical_initialization" or lineage.get("canonical_init_sha256")
        else "legacy-compatible-v1"
    )
    return {
        "epoch": epoch,
        "checkpoint_role": role,
        "protocol_version": protocol_version,
        "lineage": lineage,
        "unet_lora": unet_checkpoint_state(args.compact_checkpoint),
        "unet_lora_compact": args.compact_checkpoint,
        "ssam": {
            name: tensor.detach().cpu()
            for name, tensor in base.ssam.state_dict().items()
        },
        "loss_weights": {
            "source": "train_casr_mtsar_saraware.py",
            "dataset": "MT-SAR-Enhance",
            "split": "train",
            "data_root": args.data_root,
            "detector_path": args.detector_path,
            "detector_sha256": (
                file_sha256(args.detector_path)
                if args.detector_path and os.path.exists(args.detector_path)
                else None
            ),
            "sources": parse_sources(args.sources),
            "start_ckpt": args.start_ckpt,
            "start_epoch": args.start_epoch,
            "epochs_this_run": args.epochs,
            "seed": args.seed,
            "batch_size": args.batch_size,
            "num_workers": args.num_workers,
            "run_name": args.run_name,
            "lambda_casr": args.lambda_casr,
            "eta_cv": args.eta_cv,
            "casr_confidence": args.casr_confidence,
            "casr_confidence_floor": args.casr_confidence_floor,
            "casr_confidence_floor_start": args.casr_confidence_floor_start,
            "casr_floor_ramp_epochs": args.casr_floor_ramp_epochs,
            "casr_confidence_floor_effective": (
                args.casr_confidence_floor
                if effective_confidence_floor is None
                else effective_confidence_floor
            ),
            "casr_edge": args.casr_edge,
            "casr_relative_normalization": args.casr_relative_normalization,
            "fidelity_confidence": args.fidelity_confidence,
            "background_guard": args.background_guard,
            "target_support": args.target_support,
            "detector_guidance": args.detector_guidance,
            "regional_mean_guidance": args.regional_mean_guidance,
            "detection_guided_constraints": not args.no_detection_guided_constraints,
            "sd_t": args.sd_t,
            "lr": args.lr,
            "lr_schedule": args.lr_schedule,
            "min_lr": args.min_lr,
            "lr_effective": args.lr if effective_lr is None else effective_lr,
            "deterministic_vae": args.deterministic_vae,
            "sd_model_id": args.sd_model_id,
            "lora_rank": args.lora_rank,
            "lora_alpha": args.lora_alpha,
            "lora_modules": lora_modules.split(","),
            "hypir_style_lora": args.hypir_style_lora,
            "train_ssam": args.train_ssam,
            "cross_attention_dim": cross_attention_dim,
            "casr_window": CASR_WINDOW,
            "casr_edge_k": CASR_EDGE_K,
            "cv_eps": CV_EPS,
            "cv_max": CV_MAX,
            "max_steps": args.max_steps,
            "compact_checkpoint": args.compact_checkpoint,
        },
    }


def atomic_torch_save(payload, path):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    temporary_path = f"{path}.tmp"
    torch.save(payload, temporary_path)
    os.replace(temporary_path, path)


def main():
    global base
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data/MT-SAR-Enhance")
    parser.add_argument(
        "--detector-path",
        default="weights/dense_cpn_best.pth",
        help=(
            "Frozen DenSeCPN checkpoint. A standalone state_dict or a "
            "train_densecpn_multisource.py checkpoint with a 'model' key is accepted."
        ),
    )
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--start-ckpt", default=START_CKPT)
    parser.add_argument("--start-epoch", type=int, default=START_EPOCH)
    parser.add_argument("--lambda-casr", type=float, default=LAMBDA_CASR)
    parser.add_argument("--eta-cv", type=float, default=ETA_CV)
    parser.add_argument(
        "--casr-confidence-floor",
        type=float,
        default=0.0,
        help="Minimum CASR restoration allowance under confidence gating (rho in [0,1]).",
    )
    parser.add_argument(
        "--casr-confidence-floor-start",
        type=float,
        default=None,
        help=(
            "Optional starting rho for a within-run linear ramp. Defaults to "
            "the final --casr-confidence-floor, preserving legacy behavior."
        ),
    )
    parser.add_argument(
        "--casr-floor-ramp-epochs",
        type=int,
        default=0,
        help=(
            "Number of epochs over which rho increases linearly from the start "
            "value to --casr-confidence-floor. Zero disables the ramp."
        ),
    )
    parser.add_argument(
        "--casr-confidence",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use (1-C_X) in the CASR restoration allowance (disable with --no-casr-confidence).",
    )
    parser.add_argument(
        "--casr-edge",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use exp(-k|grad X|) edge protection (disable with --no-casr-edge).",
    )
    parser.add_argument(
        "--casr-relative-normalization",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Normalize output STD/CV by the corresponding input statistics.",
    )
    parser.add_argument(
        "--fidelity-confidence",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Use frozen-detector confidence in reconstruction and regional-mean "
            "weights. --no-fidelity-confidence retains the unweighted losses."
        ),
    )
    parser.add_argument(
        "--background-guard",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable the hallucination, residual-tail, and isolated-peak guard terms.",
    )
    parser.add_argument(
        "--target-support",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable observed-scatterer retention and unsupported target-response terms.",
    )
    parser.add_argument(
        "--detector-guidance",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Use frozen DenSeCPN confidence maps C(X) and C(Y). "
            "--no-detector-guidance removes both maps while retaining the "
            "same reconstruction, background-guard, target-support, CASR-edge, "
            "data, initialization, and optimization protocol."
        ),
    )
    parser.add_argument(
        "--regional-mean-guidance",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Use annotation-defined target/background regional mean consistency. "
            "--no-regional-mean-guidance replaces it with ordinary whole-image "
            "mean consistency."
        ),
    )
    parser.add_argument(
        "--no-detection-guided-constraints",
        action="store_true",
        help=(
            "Remove the complete positive target-guidance package: C(X), C(Y), "
            "target-support losses, and annotation-partitioned regional-mean "
            "guidance. Background Guard and detector-free CASR remain enabled "
            "or disabled by their own flags."
        ),
    )
    parser.add_argument("--sd-t", type=int, default=300, help="Diffusion timestep used by the SD denoising step.")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate for LoRA/SSAM continuation.")
    parser.add_argument(
        "--lr-schedule",
        choices=("constant", "cosine"),
        default="constant",
        help="Within-run learning-rate schedule; constant preserves legacy runs.",
    )
    parser.add_argument(
        "--min-lr",
        type=float,
        default=1e-5,
        help="Final learning rate used by --lr-schedule cosine.",
    )
    parser.add_argument("--deterministic-vae", action="store_true", help="Use VAE mode instead of sampling latent during training.")
    parser.add_argument("--sd-model-id", default="stable-diffusion-v1-5/stable-diffusion-v1-5")
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-modules", default=DEFAULT_LORA_MODULES)
    parser.add_argument("--hypir-style-lora", action="store_true", help="Use HYPIR-style broad LoRA target modules.")
    parser.add_argument(
        "--train-ssam",
        action="store_true",
        help="Optimize SSAM jointly with LoRA. Legacy runs omitted SSAM from the optimizer.",
    )
    parser.add_argument("--save-final-only", action="store_true", help="Only save the last epoch checkpoint.")
    parser.add_argument(
        "--compact-checkpoint",
        action="store_true",
        help="Save only trainable U-Net adapter weights plus SSAM (recommended for ablations).",
    )
    parser.add_argument(
        "--save-init-only",
        default="",
        metavar="PATH",
        help=(
            "Save the seeded, untrained LoRA+SSAM state as the canonical ablation "
            "initialization, then exit before reading training data."
        ),
    )
    parser.add_argument("--sources", default="", help="optional comma-separated source_dataset filter")
    parser.add_argument("--max-steps", type=int, default=0, help="debug limit per epoch; 0 means full epoch")
    parser.add_argument("--run-name", default="v8mt_casr_mtsar_saraware_frome14")
    args = parser.parse_args()
    if args.casr_confidence_floor_start is None:
        args.casr_confidence_floor_start = args.casr_confidence_floor
    if args.no_detection_guided_constraints:
        args.detector_guidance = False
        args.fidelity_confidence = False
        args.casr_confidence = False
        args.target_support = False
        args.regional_mean_guidance = False
    if args.epochs < 1:
        raise ValueError("--epochs must be positive")
    if not 0.0 <= args.casr_confidence_floor <= 1.0:
        raise ValueError("--casr-confidence-floor must be in [0, 1]")
    if not 0.0 <= args.casr_confidence_floor_start <= 1.0:
        raise ValueError("--casr-confidence-floor-start must be in [0, 1]")
    if args.casr_floor_ramp_epochs < 0:
        raise ValueError("--casr-floor-ramp-epochs must be non-negative")
    if args.lr <= 0.0 or args.min_lr < 0.0:
        raise ValueError("learning rates must be positive (min-lr may be zero)")
    if args.lr_schedule == "cosine" and args.min_lr > args.lr:
        raise ValueError("--min-lr cannot exceed --lr for cosine scheduling")
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required for this Stable-Diffusion-based training script, "
            "but the current process cannot see a GPU."
        )

    lora_modules = HYPIR_STYLE_LORA_MODULES if args.hypir_style_lora else args.lora_modules
    os.environ["TCD_SD_MODEL_ID"] = args.sd_model_id
    os.environ["TCD_LORA_RANK"] = str(args.lora_rank)
    os.environ["TCD_LORA_ALPHA"] = str(args.lora_alpha)
    os.environ["TCD_LORA_MODULES"] = lora_modules

    # Seed before importing the module: importing it constructs LoRA and SSAM.
    # Seeding afterwards (the legacy behavior) does not guarantee identical
    # initialization across independent ablation runs.
    set_seed(args.seed)
    import train_v8_mt_hallu_peak_continue as base_module

    base = base_module
    base.T = args.sd_t
    base.load_start_checkpoint(args.start_ckpt)
    if args.detector_guidance:
        if not args.detector_path or not os.path.exists(args.detector_path):
            raise FileNotFoundError(f"detector checkpoint not found: {args.detector_path}")
        detector_payload = base.torch_load(args.detector_path, "cpu")
        strict_detector = False
        if isinstance(detector_payload, dict) and "model" in detector_payload:
            detector_state = detector_payload["model"]
            strict_detector = True
        elif isinstance(detector_payload, dict) and "detector" in detector_payload:
            detector_state = detector_payload["detector"]
            strict_detector = True
        else:
            detector_state = detector_payload
        incompatible = base.detector.load_state_dict(
            detector_state, strict=strict_detector
        )
        if not strict_detector and (incompatible.missing_keys or incompatible.unexpected_keys):
            print(
                "legacy detector loaded non-strictly: "
                f"missing={incompatible.missing_keys}, "
                f"unexpected={incompatible.unexpected_keys}",
                flush=True,
            )
        print(
            f"loaded frozen detector: {args.detector_path} "
            f"sha256={file_sha256(args.detector_path)}",
            flush=True,
        )
    else:
        # A strict detection-guidance ablation must neither read detector
        # weights nor record a detector dependency in its checkpoint.
        args.detector_path = ""
        print("detector loading skipped: detector guidance is disabled", flush=True)
    for parameter in base.ssam.parameters():
        parameter.requires_grad_(args.train_ssam)
    optimized_parameters = list(base.unet.parameters())
    if args.train_ssam:
        optimized_parameters += list(base.ssam.parameters())
    base.opt_unet = torch.optim.AdamW(optimized_parameters, lr=args.lr)
    lr_scheduler = None
    if args.lr_schedule == "cosine":
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            base.opt_unet,
            # Scheduler steps after each epoch. Using N-1 intervals makes the
            # last of N trained epochs use eta_min rather than reaching it only
            # after the final optimizer update.
            T_max=max(args.epochs - 1, 1),
            eta_min=args.min_lr,
        )
    base.detector.eval()
    for parameter in base.detector.parameters():
        parameter.requires_grad_(False)

    cross_attention_dim = int(getattr(base.unet.config, "cross_attention_dim", 768))
    lineage = checkpoint_lineage(args.start_ckpt)
    if args.save_init_only:
        if args.start_ckpt:
            raise ValueError("--save-init-only requires --start-ckpt ''")
        if os.path.exists(args.save_init_only):
            raise FileExistsError(
                f"refusing to overwrite canonical initialization: {args.save_init_only}"
            )
        checkpoint = build_checkpoint(
            args,
            epoch=0,
            lora_modules=lora_modules,
            cross_attention_dim=cross_attention_dim,
            role="canonical_initialization",
            lineage=lineage,
        )
        atomic_torch_save(checkpoint, args.save_init_only)
        print(
            f"saved canonical initialization: {args.save_init_only}\n"
            f"sha256: {file_sha256(args.save_init_only)}",
            flush=True,
        )
        return

    dataset = MTSAREnhanceDataset(
        root=args.data_root,
        split="train",
        sources=parse_sources(args.sources),
    )
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    prompt = torch.zeros(args.batch_size, 77, cross_attention_dim, device=base.device)
    print(
        f"MT-SAR SAR-aware CASR: n={len(dataset)}, seed={args.seed}, "
        f"start=E{args.start_epoch}, epochs={args.epochs}, max_steps={args.max_steps}",
        flush=True,
    )
    print(
        f"data_root={args.data_root}, sources={args.sources or 'all'}, "
        f"lambda_casr={args.lambda_casr}, eta_cv={args.eta_cv}, "
        f"casr_confidence={args.casr_confidence}, "
        f"confidence_floor={args.casr_confidence_floor}, casr_edge={args.casr_edge}, "
        f"relative_normalization={args.casr_relative_normalization}, "
        f"fidelity_confidence={args.fidelity_confidence}, "
        f"background_guard={args.background_guard}, target_support={args.target_support}, "
        f"detector_guidance={args.detector_guidance}, "
        f"regional_mean_guidance={args.regional_mean_guidance}, "
        f"detection_guided_constraints={not args.no_detection_guided_constraints}, "
        f"window={CASR_WINDOW}, edge_k={CASR_EDGE_K}, "
        f"sd_t={args.sd_t}, lr={args.lr:.2e}, deterministic_vae={args.deterministic_vae}",
        flush=True,
    )
    print(
        f"sd_model_id={args.sd_model_id}, lora_rank={args.lora_rank}, "
        f"lora_alpha={args.lora_alpha}, lora_modules={lora_modules}, "
        f"cross_attention_dim={cross_attention_dim}, train_ssam={args.train_ssam}",
        flush=True,
    )

    os.makedirs("checkpoints", exist_ok=True)
    for step in range(args.epochs):
        current_epoch = args.start_epoch + step
        output_epoch = current_epoch + 1
        current_lr = float(base.opt_unet.param_groups[0]["lr"])
        current_confidence_floor = scheduled_confidence_floor(args, current_epoch)
        base._current_epoch = current_epoch
        print(
            f"\n--- MT-SAR SAR-aware CASR training E{output_epoch} "
            f"(lr={current_lr:.3e}, rho={current_confidence_floor:.4f}) ---",
            flush=True,
        )
        for index, (dirty, mask) in enumerate(loader):
            if args.max_steps > 0 and index >= args.max_steps:
                break
            dirty = dirty.to(base.device, non_blocking=True) * 2 - 1
            mask = mask.to(base.device, non_blocking=True)
            logs = train_step(
                dirty,
                mask,
                prompt[: dirty.size(0)],
                base.hallu_weight(current_epoch),
                args.eta_cv,
                args.lambda_casr,
                args.casr_confidence,
                args.casr_edge,
                current_confidence_floor,
                args.casr_relative_normalization,
                args.fidelity_confidence,
                args.background_guard,
                args.target_support,
                args.detector_guidance,
                args.regional_mean_guidance,
                args.deterministic_vae,
            )
            if index % 50 == 0:
                print(
                    f"step={index:04d} total={logs['total']:.4f} "
                    f"casr={logs['casr']:.4f} Rstd={logs['rstd']:.4f} "
                    f"Rcv={logs['rcv']:.4f} Q={logs['q']:.4f}",
                    flush=True,
                )

        if lr_scheduler is not None:
            lr_scheduler.step()

        if args.save_final_only and step != args.epochs - 1:
            continue
        debug_suffix = f"_debug{args.max_steps}" if args.max_steps > 0 else ""
        path = f"checkpoints/{args.run_name}_seed{args.seed}_epoch_{output_epoch:02d}{debug_suffix}.pt"
        checkpoint = build_checkpoint(
            args,
            epoch=output_epoch,
            lora_modules=lora_modules,
            cross_attention_dim=cross_attention_dim,
            role="trained_model",
            lineage=lineage,
            effective_lr=current_lr,
            effective_confidence_floor=current_confidence_floor,
        )
        atomic_torch_save(checkpoint, path)
        print(f"saved: {path}", flush=True)


if __name__ == "__main__":
    main()
