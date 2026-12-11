#!/usr/bin/env python3
"""Evaluate MT-SAR-Enhance checkpoints on COCO-style val/test splits.

This script is intentionally separate from ``eval_checkpoint_curve.py`` because
MT-SAR-Enhance stores images and masks through unified COCO annotations rather
than the older per-dataset XML layout.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from eval_checkpoint_curve import (
    CorrectionHead,
    enhance,
    enhance_with_correction_head,
    load_backbone,
    mean_std,
)
from eval_hallucination import hallucination_row, load_detector
from eval_v8mt_quant import metric_row, torch_load
from tools.faithfulness_metrics import (
    FaithfulnessAccumulator,
    measure_image,
    write_faithfulness_csv,
)


Q_LABELS = ["ENL", "MR", "CNR", "SNR", "SSI", "SI", "EPI"]
H_LABELS = ["BHI_count", "BHI_area", "DHI_mean", "DHI_pos", "Det_bg", "TDI", "CD", "HS"]


def coco_mask(img: Dict[str, Any], anns: List[Dict[str, Any]], size: int = 512) -> np.ndarray:
    try:
        import cv2
    except Exception:
        cv2 = None

    src_w = float(img["width"])
    src_h = float(img["height"])
    sx = size / max(src_w, 1.0)
    sy = size / max(src_h, 1.0)
    mask = np.zeros((size, size), dtype=np.float32)
    for ann in anns:
        used_seg = False
        for poly in ann.get("segmentation") or []:
            if not isinstance(poly, list) or len(poly) < 6:
                continue
            pts = np.array(poly, dtype=np.float32).reshape(-1, 2)
            pts[:, 0] = np.clip(pts[:, 0] * sx, 0, size - 1)
            pts[:, 1] = np.clip(pts[:, 1] * sy, 0, size - 1)
            if cv2 is not None:
                cv2.fillPoly(mask, [pts.astype(np.int32)], 1.0)
                used_seg = True
        if used_seg:
            continue

        x, y, w, h = [float(v) for v in ann["bbox"]]
        x1 = int(np.floor(x * sx))
        y1 = int(np.floor(y * sy))
        x2 = int(np.ceil((x + w) * sx))
        y2 = int(np.ceil((y + h) * sy))
        x1 = max(0, min(size - 1, x1))
        y1 = max(0, min(size - 1, y1))
        x2 = max(0, min(size, x2))
        y2 = max(0, min(size, y2))
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = 1.0
    return mask


def load_items(
    data_root: Path,
    split: str,
    count: int,
    count_per_source: int,
    sources: set[str] | None = None,
) -> List[Dict[str, Any]]:
    ann_path = data_root / "annotations" / f"instances_{split}.json"
    if not ann_path.exists():
        raise FileNotFoundError(ann_path)
    coco = json.loads(ann_path.read_text())
    anns_by_image = defaultdict(list)
    for ann in coco.get("annotations", []):
        anns_by_image[ann["image_id"]].append(ann)

    items = []
    for img in sorted(coco.get("images", []), key=lambda x: x["id"]):
        if sources is not None and img.get("source_dataset", "unknown") not in sources:
            continue
        path = data_root / img["file_name"]
        if not path.exists():
            raise FileNotFoundError(path)
        anns = anns_by_image[img["id"]]
        if not anns:
            continue
        items.append({"image": img, "anns": anns, "path": str(path), "mask": coco_mask(img, anns)})

    if count_per_source > 0:
        buckets = defaultdict(list)
        for item in items:
            buckets[item["image"].get("source_dataset", "unknown")].append(item)
        selected = []
        for source in sorted(buckets):
            selected.extend(buckets[source][:count_per_source])
        items = selected
    elif count > 0:
        items = items[:count]
    return items


def write_rows(path: Path, rows: List[List[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = ["checkpoint", "epoch", "split", "group", "n"] + Q_LABELS + H_LABELS
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def write_per_image_rows(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = [
        "checkpoint",
        "method",
        "epoch",
        "split",
        "source_dataset",
        "image_id",
        "file_name",
        "image_path",
        "annotations",
        "evaluable_objects",
        "target_pixel_fraction",
    ]
    input_metrics = [f"Input_{label}" for label in Q_LABELS]
    faithfulness = [
        "BSRG",
        "TSR_strict",
        "TSR",
        "TSR_weighted",
        "URE_mean",
        "URE_tail",
    ]
    fieldnames = metadata + input_metrics + Q_LABELS + H_LABELS + faithfulness
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def aggregate_group(ckpt_path: str, epoch: Any, split: str, group: str, q_rows: List[List[float]], h_rows: List[List[float]]) -> List[Any]:
    q_mean, _ = mean_std(q_rows)
    h_mean, _ = mean_std(h_rows)
    return [ckpt_path, epoch, split, group, len(q_rows)] + [f"{x:.8f}" for x in q_mean] + [f"{x:.8f}" for x in h_mean]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data/MT-SAR-Enhance")
    parser.add_argument("--split", choices=["val", "test", "train"], default="val")
    parser.add_argument("--pattern", default="checkpoints/v8mt_casr_mtsar_saraware_scratch_seed2026_epoch_*.pt")
    parser.add_argument("--include", nargs="*", default=[])
    parser.add_argument("--count", type=int, default=0)
    parser.add_argument("--count-per-source", type=int, default=0)
    parser.add_argument(
        "--sources",
        default="",
        help="Optional comma-separated source_dataset filter, e.g. SIVED.",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--t", type=int, default=300)
    parser.add_argument("--sd-model-id", default="stable-diffusion-v1-5/stable-diffusion-v1-5")
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-modules", default="to_q,to_k,to_v,to_out.0")
    parser.add_argument("--detector-path", default="weights/dense_cpn_best.pth")
    parser.add_argument("--csv", default="output/mtsar_checkpoint_curve_val.csv")
    parser.add_argument(
        "--per-image-csv",
        default="",
        help=(
            "Optional per-image output containing input/output quality, "
            "hallucination, and faithfulness metrics."
        ),
    )
    parser.add_argument(
        "--faithfulness-csv",
        default="",
        help="Optional float-domain BSRG/TSR/BHI/URE output CSV.",
    )
    parser.add_argument("--tsr-k", type=float, default=1.0)
    parser.add_argument("--tsr-match-radius", type=int, default=1)
    parser.add_argument("--ure-tail-fraction", type=float, default=0.01)
    args = parser.parse_args()

    sources = {x.strip() for x in args.sources.split(",") if x.strip()} or None
    items = load_items(Path(args.data_root), args.split, args.count, args.count_per_source, sources)
    if not items:
        raise RuntimeError("no evaluation items selected")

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

    print(f"items={len(items)} split={args.split} detector={detector_source}")
    rows: List[List[Any]] = []
    faithfulness_rows: List[Dict[str, Any]] = []
    per_image_rows: List[Dict[str, Any]] = []
    for ckpt_path in ckpts:
        ckpt = torch_load(ckpt_path, device)
        epoch = ckpt.get("epoch", "")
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
        q_all: List[List[float]] = []
        h_all: List[List[float]] = []
        q_by_source = defaultdict(list)
        h_by_source = defaultdict(list)
        faith_by_source = defaultdict(FaithfulnessAccumulator)
        faith_all = FaithfulnessAccumulator()

        for idx, item in enumerate(items):
            if head is None:
                inp, out = enhance(item["path"], device, vae, unet, scheduler, prompt, transform, args.t)
            else:
                inp, out = enhance_with_correction_head(item["path"], device, vae, unet, scheduler, prompt, transform, args.t, head)
            mask = item["mask"]
            q = metric_row(inp, out, mask)
            h = hallucination_row(inp, out, mask, detector, hallu_args)
            q_all.append(q)
            h_all.append(h)
            source = item["image"].get("source_dataset", "unknown")
            q_by_source[source].append(q)
            h_by_source[source].append(h)
            image_faith = None
            target_faith = []
            annotated = len(item["anns"])
            if args.faithfulness_csv or args.per_image_csv:
                object_masks = [coco_mask(item["image"], [ann]) for ann in item["anns"]]
                image_faith, target_faith, annotated = measure_image(
                    inp,
                    out,
                    mask,
                    object_masks,
                    background_dilate=hallu_args.bg_dilate,
                    threshold_k=args.tsr_k,
                    match_radius=args.tsr_match_radius,
                    bhi_k=hallu_args.bhi_k,
                    min_component_area=hallu_args.min_cc_area,
                    tail_fraction=args.ure_tail_fraction,
                )
            if args.faithfulness_csv:
                assert image_faith is not None
                faith_all.add(image_faith, target_faith, annotated)
                faith_by_source[source].add(image_faith, target_faith, annotated)
            if args.per_image_csv:
                assert image_faith is not None
                input_q = metric_row(inp, inp, mask)

                def target_mean(key: str) -> float:
                    if not target_faith:
                        return float("nan")
                    return float(np.mean([row[key] for row in target_faith]))

                per_image = {
                    "checkpoint": ckpt_path,
                    "method": Path(ckpt_path).stem,
                    "epoch": epoch,
                    "split": args.split,
                    "source_dataset": source,
                    "image_id": item["image"].get("id", ""),
                    "file_name": item["image"].get("file_name", ""),
                    "image_path": item["path"],
                    "annotations": annotated,
                    "evaluable_objects": len(target_faith),
                    "target_pixel_fraction": float(mask.mean()),
                    "BSRG": float(
                        1.0
                        - image_faith["SI_output"]
                        / (image_faith["SI_input"] + 1e-12)
                    ),
                    "TSR_strict": target_mean("TSR_strict"),
                    "TSR": target_mean("TSR"),
                    "TSR_weighted": target_mean("TSR_weighted"),
                    "URE_mean": image_faith["URE_mean"],
                    "URE_tail": image_faith["URE_tail"],
                }
                per_image.update(
                    {f"Input_{label}": float(value) for label, value in zip(Q_LABELS, input_q)}
                )
                per_image.update({label: float(value) for label, value in zip(Q_LABELS, q)})
                per_image.update({label: float(value) for label, value in zip(H_LABELS, h)})
                per_image_rows.append(per_image)
            if (idx + 1) % 25 == 0 or idx + 1 == len(items):
                print(f"{os.path.basename(ckpt_path)} [{idx + 1}/{len(items)}]", flush=True)

        rows.append(aggregate_group(ckpt_path, epoch, args.split, "ALL", q_all, h_all))
        for source in sorted(q_by_source):
            rows.append(aggregate_group(ckpt_path, epoch, args.split, source, q_by_source[source], h_by_source[source]))
        if args.faithfulness_csv:
            method_name = Path(ckpt_path).stem
            faithfulness_rows.append(faith_all.summary(method_name, "ALL"))
            for source in sorted(faith_by_source):
                faithfulness_rows.append(
                    faith_by_source[source].summary(method_name, source)
                )
            write_faithfulness_csv(Path(args.faithfulness_csv), faithfulness_rows)
        write_rows(Path(args.csv), rows)
        if args.per_image_csv:
            write_per_image_rows(Path(args.per_image_csv), per_image_rows)
        q_mean, _ = mean_std(q_all)
        h_mean, _ = mean_std(h_all)
        print(
            f"DONE {os.path.basename(ckpt_path)} "
            f"ENL={q_mean[0]:.4f} CNR={q_mean[2]:.4f} SI={q_mean[5]:.4f} HS={h_mean[-1]:.4f}",
            flush=True,
        )

    print(f"csv: {args.csv}")
    if args.faithfulness_csv:
        print(f"faithfulness csv: {args.faithfulness_csv}")
    if args.per_image_csv:
        print(f"per-image csv: {args.per_image_csv}")


if __name__ == "__main__":
    main()
