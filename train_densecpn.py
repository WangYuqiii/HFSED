#!/usr/bin/env python3
"""Train DenSeCPN target-likelihood guidance on multi-source SAR splits.

The default, publication-safe protocol uses only ``instances_train.json`` for
optimization and ``instances_val.json`` for model selection.  Test annotations
are rejected unless ``--allow-test-optimization`` is supplied explicitly.  The
latter exists solely for a clearly labelled leakage-sensitivity diagnostic and
must not be used to produce a paper model.

The enhancement framework consumes only DenSeCPN's multiscale classification
responses, so this protocol supervises those responses and the density branch
from the union of the COCO target masks.  The unused box-regression output is
kept for architecture compatibility but is not part of this objective.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
from collections import Counter
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from data.datasets import MTSAREnhanceDataset
from models.dense_cpn import DenSeCPN


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_summary(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    sources = Counter(
        image.get("source_dataset", "unknown") for image in payload.get("images", [])
    )
    categories = Counter(
        annotation.get("category_id") for annotation in payload.get("annotations", [])
    )
    return {
        "images": len(payload.get("images", [])),
        "annotations": len(payload.get("annotations", [])),
        "sources": dict(sorted(sources.items())),
        "category_ids": {str(k): v for k, v in sorted(categories.items())},
        "sha256": sha256_file(path),
    }


def parse_splits(raw: str) -> list[str]:
    splits = [item.strip() for item in raw.split(",") if item.strip()]
    aliases = {"valid": "val", "validation": "val"}
    splits = [aliases.get(item, item) for item in splits]
    allowed = {"train", "val", "test"}
    invalid = sorted(set(splits) - allowed)
    if invalid:
        raise ValueError(f"unsupported split(s): {invalid}")
    if not splits:
        raise ValueError("at least one optimization split is required")
    if len(set(splits)) != len(splits):
        raise ValueError(f"duplicate optimization splits: {splits}")
    return splits


class PairedAugmentation(Dataset):
    def __init__(self, dataset: Dataset, enabled: bool) -> None:
        self.dataset = dataset
        self.enabled = enabled

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int):
        image, mask = self.dataset[index]
        if not self.enabled:
            return image, mask
        if torch.rand(()) < 0.5:
            image = torch.flip(image, dims=(2,))
            mask = torch.flip(mask, dims=(2,))
        if torch.rand(()) < 0.5:
            image = torch.flip(image, dims=(1,))
            mask = torch.flip(mask, dims=(1,))
        rotations = int(torch.randint(0, 4, ()).item())
        if rotations:
            image = torch.rot90(image, rotations, dims=(1, 2))
            mask = torch.rot90(mask, rotations, dims=(1, 2))
        return image.contiguous(), mask.contiguous()


def focal_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    probability = torch.sigmoid(logits)
    pt = probability * target + (1.0 - probability) * (1.0 - target)
    alpha = 0.75 * target + 0.25 * (1.0 - target)
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    return (alpha * (1.0 - pt).pow(2.0) * bce).mean()


def dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    probability = torch.sigmoid(logits)
    numerator = 2.0 * (probability * target).sum(dim=(1, 2, 3)) + 1e-6
    denominator = (
        probability.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + 1e-6
    )
    return (1.0 - numerator / denominator).mean()


def gradient_magnitude(image: torch.Tensor) -> torch.Tensor:
    dx = F.pad(image[..., 1:] - image[..., :-1], (0, 1, 0, 0))
    dy = F.pad(image[..., 1:, :] - image[..., :-1, :], (0, 0, 0, 1))
    return dx.abs() + dy.abs()


def densecpn_loss(
    outputs,
    density_logits: torch.Tensor,
    target_mask: torch.Tensor,
    dice_weight: float,
    edge_weight: float,
    density_weight: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    classification = target_mask.new_zeros(())
    dice = target_mask.new_zeros(())
    edge = target_mask.new_zeros(())
    for cls_output, _regression_output in outputs:
        locations = cls_output.shape[1]
        side = int(round(math.sqrt(locations)))
        if side * side != locations:
            raise ValueError(f"non-square classification grid: {locations}")
        logits = cls_output.transpose(1, 2).reshape(-1, 1, side, side)
        # Max pooling keeps small annotated targets visible at coarse levels.
        target = F.adaptive_max_pool2d(target_mask, (side, side))
        classification = classification + focal_loss(logits, target)
        dice = dice + dice_loss(logits, target)
        edge = edge + F.l1_loss(
            gradient_magnitude(torch.sigmoid(logits)), gradient_magnitude(target)
        )

    levels = float(len(outputs))
    classification = classification / levels
    dice = dice / levels
    edge = edge / levels

    density_side = density_logits.shape[-1]
    density_target = F.adaptive_max_pool2d(
        target_mask, (density_side, density_side)
    )
    # Optimize raw logits rather than a post-sigmoid probability.  This is
    # both AMP-safe and stable for large-magnitude predictions.
    with torch.autocast(
        device_type=density_logits.device.type, enabled=False
    ):
        density_loss = F.binary_cross_entropy_with_logits(
            density_logits.float(),
            density_target.float(),
        )
    total = (
        classification
        + dice_weight * dice
        + edge_weight * edge
        + density_weight * density_loss
    )
    return total, {
        "focal": float(classification.detach()),
        "dice": float(dice.detach()),
        "edge": float(edge.detach()),
        "density": float(density_loss.detach()),
    }


def confidence_map(outputs, output_size: tuple[int, int]) -> torch.Tensor:
    maps = []
    for cls_output, _regression_output in outputs:
        locations = cls_output.shape[1]
        side = int(round(math.sqrt(locations)))
        logits = cls_output.transpose(1, 2).reshape(-1, 1, side, side)
        maps.append(
            F.interpolate(
                torch.sigmoid(logits),
                size=output_size,
                mode="bilinear",
                align_corners=False,
            )
        )
    return torch.stack(maps, dim=0).amax(dim=0)


def metric_counts(
    confidence: torch.Tensor,
    target: torch.Tensor,
    thresholds: Iterable[float],
) -> list[tuple[int, int, int]]:
    truth = target > 0.5
    rows = []
    for threshold in thresholds:
        prediction = confidence >= threshold
        rows.append(
            (
                int((prediction & truth).sum().item()),
                int((prediction & ~truth).sum().item()),
                int((~prediction & truth).sum().item()),
            )
        )
    return rows


def summarize_counts(
    counts: list[list[int]], thresholds: list[float]
) -> dict[str, float]:
    best: dict[str, float] | None = None
    for threshold, (tp, fp, fn) in zip(thresholds, counts):
        precision = tp / (tp + fp + 1e-12)
        recall = tp / (tp + fn + 1e-12)
        f1 = 2.0 * precision * recall / (precision + recall + 1e-12)
        row = {
            "threshold": threshold,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "iou": tp / (tp + fp + fn + 1e-12),
        }
        if best is None or row["f1"] > best["f1"]:
            best = row
    assert best is not None
    return best


@torch.no_grad()
def validate(
    model: DenSeCPN,
    loader: DataLoader,
    device: torch.device,
    amp_enabled: bool,
    thresholds: list[float],
    args: argparse.Namespace,
) -> dict[str, float]:
    model.eval()
    loss_sum = 0.0
    batches = 0
    counts = [[0, 0, 0] for _ in thresholds]
    target_sum = 0.0
    background_sum = 0.0
    target_pixels = 0.0
    background_pixels = 0.0
    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
            outputs, _density_probability = model(images)
            density_logits = model.last_density_logits
            loss, _parts = densecpn_loss(
                outputs,
                density_logits,
                masks,
                args.dice_weight,
                args.edge_weight,
                args.density_weight,
            )
        confidence = confidence_map(outputs, masks.shape[-2:])
        batch_counts = metric_counts(confidence, masks, thresholds)
        for index, row in enumerate(batch_counts):
            for column, value in enumerate(row):
                counts[index][column] += value
        target_sum += float((confidence * masks).sum().item())
        background_sum += float((confidence * (1.0 - masks)).sum().item())
        target_pixels += float(masks.sum().item())
        background_pixels += float((1.0 - masks).sum().item())
        loss_sum += float(loss.item())
        batches += 1

    best = summarize_counts(counts, thresholds)
    best.update(
        {
            "loss": loss_sum / max(batches, 1),
            "target_response": target_sum / max(target_pixels, 1.0),
            "background_response": background_sum / max(background_pixels, 1.0),
        }
    )
    return best


def detector_parameter_groups(model: DenSeCPN, backbone_lr: float, head_lr: float):
    backbone_modules = [model.stem_p2, model.stem_p3, model.stem_p4, model.stem_p5]
    backbone_ids = {id(parameter) for module in backbone_modules for parameter in module.parameters()}
    backbone = [parameter for parameter in model.parameters() if id(parameter) in backbone_ids]
    project = [parameter for parameter in model.parameters() if id(parameter) not in backbone_ids]
    return [
        {"params": backbone, "lr": backbone_lr},
        {"params": project, "lr": head_lr},
    ]


def save_checkpoint(
    path: Path,
    model: DenSeCPN,
    optimizer: torch.optim.Optimizer,
    scheduler,
    epoch: int,
    validation: dict[str, float],
    args: argparse.Namespace,
    provenance: dict[str, object],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()},
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "epoch": epoch,
        "validation": validation,
        "provenance": provenance,
        "config": vars(args),
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def metadata_to_builtin(value):
    """Remove NumPy scalar globals so model-only files are weights_only-safe."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): metadata_to_builtin(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [metadata_to_builtin(item) for item in value]
    return value


def save_model_checkpoint(
    path: Path,
    model: DenSeCPN,
    epoch: int,
    validation: dict[str, float],
    args: argparse.Namespace,
    provenance: dict[str, object],
) -> None:
    """Save the inference/training-guidance payload without optimizer state."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": {
            name: tensor.detach().cpu() for name, tensor in model.state_dict().items()
        },
        "epoch": int(epoch),
        "validation": metadata_to_builtin(validation),
        "provenance": metadata_to_builtin(provenance),
        "config": metadata_to_builtin(vars(args)),
        "checkpoint_role": "densecpn_model_only",
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root", default="data/MT-SAR-Ship-HRSID2K-Enhance"
    )
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--head-lr", type=float, default=1e-4)
    parser.add_argument("--backbone-lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dice-weight", type=float, default=0.35)
    parser.add_argument("--edge-weight", type=float, default=0.15)
    parser.add_argument("--density-weight", type=float, default=0.25)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output-dir", default="checkpoints/densecpn_multisource")
    parser.add_argument("--run-name", default="densecpn_four_source_train_only")
    parser.add_argument(
        "--optimization-splits",
        default="train",
        help=(
            "Comma-separated optimization splits. The publication-safe default "
            "is train. Including test requires --allow-test-optimization."
        ),
    )
    parser.add_argument(
        "--selection-split",
        default="val",
        choices=("train", "val", "test"),
        help="Split used for checkpoint selection; the safe default is val.",
    )
    parser.add_argument(
        "--allow-test-optimization",
        action="store_true",
        help=(
            "Explicitly permit test annotations in detector optimization. "
            "This is a leakage diagnostic only, never a publication protocol."
        ),
    )
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-augmentation", action="store_true")
    parser.add_argument("--random-backbone", action="store_true")
    parser.add_argument("--resume", default="")
    parser.add_argument("--max-train-steps", type=int, default=0)
    parser.add_argument("--max-val-steps", type=int, default=0)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for DenSeCPN training")
    set_seed(args.seed)
    device = torch.device("cuda")
    amp_enabled = not args.no_amp
    root = Path(args.data_root)
    optimization_splits = parse_splits(args.optimization_splits)
    if "test" in optimization_splits and not args.allow_test_optimization:
        raise RuntimeError(
            "test optimization was requested without --allow-test-optimization"
        )
    if args.selection_split == "test" and not args.allow_test_optimization:
        raise RuntimeError(
            "test model selection was requested without --allow-test-optimization"
        )
    required_splits = sorted(set(optimization_splits + [args.selection_split]))
    annotation_paths = {
        split: root / "annotations" / f"instances_{split}.json"
        for split in required_splits
    }
    missing_annotations = [
        str(path) for path in annotation_paths.values() if not path.exists()
    ]
    if missing_annotations:
        raise FileNotFoundError(
            "missing COCO annotations: " + ", ".join(missing_annotations)
        )

    optimization_summaries = {
        split: split_summary(annotation_paths[split])
        for split in optimization_splits
    }
    selection_summary = split_summary(annotation_paths[args.selection_split])
    forbidden_sources = {"SAR-AIRcraft-1.0", "RSDD-SAR", "SRSDD-v1.0"}
    used_sources = set(selection_summary["sources"])
    for summary in optimization_summaries.values():
        used_sources.update(summary["sources"])
    overlap = forbidden_sources & used_sources
    if overlap:
        raise RuntimeError(f"external evaluation source leaked into detector data: {overlap}")

    provenance = {
        "protocol": (
            "densecpn-test-exposure-diagnostic-v1"
            if "test" in optimization_splits
            else "densecpn-four-source-train-only-v1"
        ),
        "data_root": str(root),
        "optimization_splits": optimization_splits,
        "model_selection_split": args.selection_split,
        "test_split_used": (
            "test" in optimization_splits or args.selection_split == "test"
        ),
        "test_exposure_is_diagnostic_only": "test" in optimization_splits,
        "external_aircraft_used": False,
        "optimization": optimization_summaries,
        "selection": selection_summary,
        "max_train_steps_per_epoch": args.max_train_steps,
        "seed": args.seed,
        "supervision": "union of COCO segmentation polygons, falling back to bounding boxes",
        "trained_outputs": "multiscale classification responses and density branch",
        "unused_output": "box-regression branch",
    }
    print(json.dumps(provenance, indent=2, ensure_ascii=False), flush=True)

    optimization_datasets = [
        MTSAREnhanceDataset(root=str(root), split=split)
        for split in optimization_splits
    ]
    train_base = (
        optimization_datasets[0]
        if len(optimization_datasets) == 1
        else ConcatDataset(optimization_datasets)
    )
    val_base = MTSAREnhanceDataset(root=str(root), split=args.selection_split)
    train_set = PairedAugmentation(train_base, enabled=not args.no_augmentation)
    val_set = PairedAugmentation(val_base, enabled=False)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )

    model = DenSeCPN(pretrained_backbone=not args.random_backbone).to(device)
    optimizer = torch.optim.AdamW(
        detector_parameter_groups(model, args.backbone_lr, args.head_lr),
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(args.epochs, 1), eta_min=args.backbone_lr * 0.05
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    start_epoch = 0
    best_loss = float("inf")
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = int(checkpoint["epoch"])
        best_loss = float(checkpoint.get("validation", {}).get("loss", best_loss))

    thresholds = [round(value, 2) for value in np.arange(0.05, 0.96, 0.05)]
    output_dir = Path(args.output_dir)
    for epoch in range(start_epoch, args.epochs):
        model.train()
        running = 0.0
        for step, (images, masks) in enumerate(train_loader):
            if args.max_train_steps and step >= args.max_train_steps:
                break
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type="cuda", dtype=torch.float16, enabled=amp_enabled
            ):
                outputs, _density_probability = model(images)
                density_logits = model.last_density_logits
                loss, parts = densecpn_loss(
                    outputs,
                    density_logits,
                    masks,
                    args.dice_weight,
                    args.edge_weight,
                    args.density_weight,
                )
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"non-finite loss at epoch={epoch + 1}, step={step}; "
                    f"parts={parts}; density_logits="
                    f"[{density_logits.detach().amin().item():.4g}, "
                    f"{density_logits.detach().amax().item():.4g}]"
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            running += float(loss.item())
            if step % 50 == 0:
                print(
                    f"epoch={epoch + 1:02d} step={step:04d} loss={loss.item():.5f} "
                    f"focal={parts['focal']:.5f} dice={parts['dice']:.5f}",
                    flush=True,
                )

        if args.max_val_steps:
            limited_batches = []
            for index, batch in enumerate(val_loader):
                if index >= args.max_val_steps:
                    break
                limited_batches.append(batch)
            validation_loader = limited_batches
        else:
            validation_loader = val_loader
        validation = validate(
            model, validation_loader, device, amp_enabled, thresholds, args
        )
        scheduler.step()
        print(
            f"VAL epoch={epoch + 1:02d} loss={validation['loss']:.5f} "
            f"thr={validation['threshold']:.2f} P={validation['precision']:.4f} "
            f"R={validation['recall']:.4f} F1={validation['f1']:.4f} "
            f"IoU={validation['iou']:.4f} "
            f"C_t={validation['target_response']:.4f} "
            f"C_b={validation['background_response']:.4f}",
            flush=True,
        )
        last_path = output_dir / f"{args.run_name}_last.pt"
        save_checkpoint(
            last_path,
            model,
            optimizer,
            scheduler,
            epoch + 1,
            validation,
            args,
            provenance,
        )
        if validation["loss"] < best_loss:
            best_loss = validation["loss"]
            best_path = output_dir / f"{args.run_name}_best.pt"
            save_checkpoint(
                best_path,
                model,
                optimizer,
                scheduler,
                epoch + 1,
                validation,
                args,
                provenance,
            )
            best_model_path = output_dir / f"{args.run_name}_best_model.pt"
            save_model_checkpoint(
                best_model_path,
                model,
                epoch + 1,
                validation,
                args,
                provenance,
            )
            print(f"saved best: {best_path}", flush=True)
            print(f"saved model-only: {best_model_path}", flush=True)


if __name__ == "__main__":
    main()
