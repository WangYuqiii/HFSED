#!/usr/bin/env python3
"""Build the ship-focused SAR enhancement dataset.

This version removes HRSID, SAR-AIRcraft, and SRSDD from the main training set.
It keeps SIVED, SSDD, and a selected large-target subset of SAR-Ship-Dataset.
SRSDD can still be included explicitly for ablations with ``--include-srsdd``.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.build_multisource_dataset import (
    UnifiedAnn,
    UnifiedImage,
    clamp_bbox,
    die,
    ensure_exists,
    load_sived,
    load_ssdd,
    merge_dicts,
    validate,
    write_outputs,
)


def polygon_bbox(points, width: int, height: int):
    xs = points[0::2]
    ys = points[1::2]
    return clamp_bbox(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys), width, height)


def load_srsdd(root: Path) -> Tuple[Dict[str, UnifiedImage], List[UnifiedAnn]]:
    base = root / "data" / "SRSDD-V1.0" / "raw"
    images: Dict[str, UnifiedImage] = {}
    anns: List[UnifiedAnn] = []
    for split in ["train", "test"]:
        img_dir = base / split / "images"
        label_dir = base / split / "labels"
        ensure_exists(img_dir, f"SRSDD {split} images")
        ensure_exists(label_dir, f"SRSDD {split} labels")
        for img_path in sorted(img_dir.glob("*.png")):
            stem = img_path.stem
            label_path = label_dir / f"{stem}.txt"
            ensure_exists(label_path, f"SRSDD label {stem}")
            width, height = Image.open(img_path).size
            key = f"srsdd__{stem}"
            images[key] = UnifiedImage(
                source_dataset="SRSDD-v1.0",
                source_subset="ship_rotated",
                original_split=split,
                unified_split=split,
                original_id=stem,
                src_path=img_path,
                width=width,
                height=height,
                target_type="ship",
                original_annotation=str(label_path),
            )
            for line in label_path.read_text().splitlines():
                parts = line.split()
                if len(parts) < 10 or parts[0].lower().startswith("imagesource") or parts[0].lower().startswith("gsd"):
                    continue
                try:
                    coords = [float(x) for x in parts[:8]]
                except ValueError:
                    continue
                category = parts[8]
                difficult = int(float(parts[9])) if len(parts) > 9 else 0
                bbox = polygon_bbox(coords, width, height)
                if bbox is None:
                    continue
                anns.append(
                    UnifiedAnn(
                        image_key=key,
                        category_name="ship",
                        bbox=bbox,
                        area=bbox[2] * bbox[3],
                        segmentation=[coords],
                        original_category=category,
                        difficult=difficult,
                    )
                )
    return images, anns


def parse_yolo_label(path: Path, width: int, height: int):
    boxes = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            _, cx, cy, w, h = parts[:5]
            cx, cy, w, h = map(float, (cx, cy, w, h))
        except ValueError:
            continue
        bw = w * width
        bh = h * height
        x = cx * width - bw / 2
        y = cy * height - bh / 2
        bbox = clamp_bbox(x, y, bw, bh, width, height)
        if bbox is not None:
            boxes.append(bbox)
    return boxes


def load_sar_ship_large(root: Path, selected_list: Path, seed: int) -> Tuple[Dict[str, UnifiedImage], List[UnifiedAnn]]:
    base = root / "data" / "SAR-Ship-Dataset" / "raw" / "ship_dataset_v0"
    ensure_exists(base, "SAR-Ship-Dataset raw directory")
    ensure_exists(selected_list, "SAR-Ship selected list")
    stems = [line.strip() for line in selected_list.read_text().splitlines() if line.strip()]
    rng = random.Random(seed)
    stems = list(stems)
    rng.shuffle(stems)
    n = len(stems)
    n_train = int(n * 0.8)
    n_val = int(n * 0.1)
    split_by_stem = {}
    for stem in stems[:n_train]:
        split_by_stem[stem] = "train"
    for stem in stems[n_train:n_train + n_val]:
        split_by_stem[stem] = "val"
    for stem in stems[n_train + n_val:]:
        split_by_stem[stem] = "test"

    images: Dict[str, UnifiedImage] = {}
    anns: List[UnifiedAnn] = []
    for stem in sorted(stems):
        img_path = base / f"{stem}.jpg"
        label_path = base / f"{stem}.txt"
        ensure_exists(img_path, f"SAR-Ship image {stem}")
        ensure_exists(label_path, f"SAR-Ship label {stem}")
        width, height = Image.open(img_path).size
        key = f"sar_ship__{stem}"
        split = split_by_stem[stem]
        images[key] = UnifiedImage(
            source_dataset="SAR-Ship-Dataset",
            source_subset="large_target_selected",
            original_split=split,
            unified_split=split,
            original_id=stem,
            src_path=img_path,
            width=width,
            height=height,
            target_type="ship",
            original_annotation=str(label_path),
        )
        for bbox in parse_yolo_label(label_path, width, height):
            anns.append(
                UnifiedAnn(
                    image_key=key,
                    category_name="ship",
                    bbox=bbox,
                    area=bbox[2] * bbox[3],
                    original_category="ship",
                    difficult=0,
                )
            )
    return images, anns


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--out-dir", type=Path, default=Path("data/MT-SAR-Ship-Enhance"))
    parser.add_argument("--sar-ship-selected", type=Path, default=Path("output/sar_ship_selected_large.txt"))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--link-mode", choices=["symlink", "copy"], default="symlink")
    parser.add_argument("--include-srsdd", action="store_true", help="Include SRSDD-v1.0; disabled by default.")
    args = parser.parse_args()

    root = args.root.resolve()
    out_dir = args.out_dir if args.out_dir.is_absolute() else root / args.out_dir
    selected = args.sar_ship_selected if args.sar_ship_selected.is_absolute() else root / args.sar_ship_selected
    parts = [
        load_sived(root),
        load_ssdd(root),
        load_sar_ship_large(root, selected, args.seed),
    ]
    if args.include_srsdd:
        parts.insert(2, load_srsdd(root))
    images, anns = merge_dicts(parts)
    validate(images, anns)
    write_outputs(images, anns, out_dir, args.link_mode, dropped_unannotated=[])
    readme = out_dir / "README.md"
    text = readme.read_text()
    text = text.replace(
        "Unified SAR image dataset view built from SIVED, SSDD, selected SAR-AIRcraft-1.0, and HRSID.",
        "Ship-focused unified SAR enhancement dataset built from SIVED, SSDD, and a selected large-target subset of SAR-Ship-Dataset.",
    )
    text = text.replace(
        "Ship-focused unified SAR enhancement dataset built from SIVED, SSDD, SRSDD-v1.0, and a selected large-target subset of SAR-Ship-Dataset.",
        "Ship-focused unified SAR enhancement dataset built from SIVED, SSDD, and a selected large-target subset of SAR-Ship-Dataset.",
    )
    readme.write_text(text)


if __name__ == "__main__":
    main()
