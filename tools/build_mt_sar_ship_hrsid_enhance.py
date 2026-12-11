#!/usr/bin/env python3
"""Build SIVED + SSDD + SAR-Ship-Dataset + selected HRSID dataset."""

from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.build_mt_sar_enhance import (
    UnifiedAnn,
    UnifiedImage,
    die,
    ensure_exists,
    load_hrsid,
    load_sived,
    load_ssdd,
    merge_dicts,
    validate,
    write_outputs,
)
from tools.build_mt_sar_ship_enhance import load_sar_ship_large


def load_hrsid_selected(
    root: Path,
    selected_list: Path,
    seed: int,
    val_ratio_from_train: float,
) -> Tuple[Dict[str, UnifiedImage], List[UnifiedAnn]]:
    ensure_exists(selected_list, "HRSID selected stem list")
    selected = {line.strip() for line in selected_list.read_text(encoding="utf-8").splitlines() if line.strip()}
    if not selected:
        die(f"Empty HRSID selected list: {selected_list}")

    all_images, all_anns = load_hrsid(root)
    images = {key: img for key, img in all_images.items() if img.original_id in selected}
    missing = selected - {img.original_id for img in images.values()}
    if missing:
        die(f"HRSID selected stems missing in loaded dataset: {sorted(missing)[:10]}")

    # HRSID originally has train/test only. Keep the original test split intact
    # for an honest held-out test; carve a small deterministic val split only
    # from original train.
    train_keys = [key for key, img in images.items() if img.original_split == "train"]
    rng = random.Random(seed)
    rng.shuffle(train_keys)
    n_val = int(round(len(train_keys) * val_ratio_from_train))
    val_keys = set(train_keys[:n_val])
    for key, img in images.items():
        if img.original_split == "test":
            img.unified_split = "test"
        elif key in val_keys:
            img.unified_split = "val"
        else:
            img.unified_split = "train"

    anns = [ann for ann in all_anns if ann.image_key in images]
    return images, anns


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--out-dir", type=Path, default=Path("data/MT-SAR-Ship-HRSID2K-Enhance"))
    parser.add_argument("--sar-ship-selected", type=Path, default=Path("data/selection_lists/sar_ship_selected_large.txt"))
    parser.add_argument("--hrsid-selected", type=Path, default=Path("data/selection_lists/hrsid_selected_speckle_ship_top2000.txt"))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--hrsid-val-ratio-from-train", type=float, default=0.10)
    parser.add_argument("--link-mode", choices=["symlink", "copy"], default="symlink")
    args = parser.parse_args()

    root = args.root.resolve()
    out_dir = args.out_dir if args.out_dir.is_absolute() else root / args.out_dir
    sar_ship_selected = args.sar_ship_selected if args.sar_ship_selected.is_absolute() else root / args.sar_ship_selected
    hrsid_selected = args.hrsid_selected if args.hrsid_selected.is_absolute() else root / args.hrsid_selected

    parts = [
        load_sived(root),
        load_ssdd(root),
        load_sar_ship_large(root, sar_ship_selected, args.seed),
        load_hrsid_selected(root, hrsid_selected, args.seed, args.hrsid_val_ratio_from_train),
    ]
    images, anns = merge_dicts(parts)
    validate(images, anns)
    write_outputs(images, anns, out_dir, args.link_mode, dropped_unannotated=[])

    by_dataset_split = Counter((img.source_dataset, img.unified_split) for img in images.values())
    readme = out_dir / "README.md"
    text = readme.read_text(encoding="utf-8")
    text += "\n## Build note\n\n"
    text += "This version is the paper-facing mixed ship/vehicle SAR enhancement dataset: SIVED + SSDD + selected SAR-Ship-Dataset + selected HRSID2K.\n\n"
    text += "HRSID selection favors usable ship scale and speckled background. The default HRSID2K list is offshore-only to avoid port/building strong-scatterer failure cases.\n\n"
    text += f"- HRSID selected list: `{hrsid_selected}`\n"
    text += f"- SAR-Ship selected list: `{sar_ship_selected}`\n"
    text += f"- HRSID val split ratio from original train: {args.hrsid_val_ratio_from_train}\n"
    text += f"- dataset/split counts: {dict(by_dataset_split)}\n"
    readme.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
