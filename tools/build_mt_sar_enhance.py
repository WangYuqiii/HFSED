#!/usr/bin/env python3
"""Build a unified multi-target SAR enhancement dataset.

The script keeps the original datasets untouched and creates a lightweight
COCO-style view with symlinked images, unified bbox annotations, split files,
and metadata.

Included sources by default:
  - SIVED: all 1044 images, original train/valid/test split
  - SSDD: official BBox_SSDD COCO train/test split
  - SAR-AIRcraft-1.0: selected complex/noisy subset from
    output/sar_aircraft_selected_complex.txt
  - HRSID: all 5604 images, original train/test split, inshore/offshore tags
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


CATEGORIES = [
    {"id": 1, "name": "ship", "supercategory": "target"},
    {"id": 2, "name": "vehicle", "supercategory": "target"},
    {"id": 3, "name": "aircraft", "supercategory": "target"},
]
CATEGORY_BY_NAME = {c["name"]: c["id"] for c in CATEGORIES}


@dataclass
class UnifiedImage:
    source_dataset: str
    source_subset: str
    original_split: str
    unified_split: str
    original_id: str
    src_path: Path
    width: int
    height: int
    target_type: str
    original_annotation: str = ""


@dataclass
class UnifiedAnn:
    image_key: str
    category_name: str
    bbox: Tuple[float, float, float, float]
    area: float
    segmentation: Optional[List[Any]] = None
    original_category: str = ""
    difficult: int = 0


def die(msg: str) -> None:
    print(f"[ERROR] {msg}", file=sys.stderr)
    raise SystemExit(1)


def norm_split(split: str) -> str:
    split = split.lower()
    if split in {"valid", "validation"}:
        return "val"
    if split in {"train", "val", "test"}:
        return split
    return split


def ensure_exists(path: Path, label: str) -> None:
    if not path.exists():
        die(f"Missing {label}: {path}")


def safe_float(node: Optional[ET.Element], default: float = 0.0) -> float:
    if node is None or node.text is None:
        return default
    return float(node.text)


def clamp_bbox(x: float, y: float, w: float, h: float, width: int, height: int) -> Optional[Tuple[float, float, float, float]]:
    x1 = max(0.0, min(float(width), x))
    y1 = max(0.0, min(float(height), y))
    x2 = max(0.0, min(float(width), x + w))
    y2 = max(0.0, min(float(height), y + h))
    ww = x2 - x1
    hh = y2 - y1
    if ww <= 1e-6 or hh <= 1e-6:
        return None
    return (x1, y1, ww, hh)


def rbndbox_to_aabb(cx: float, cy: float, w: float, h: float, angle_deg: float, width: int, height: int) -> Optional[Tuple[float, float, float, float]]:
    theta = math.radians(angle_deg)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    corners = []
    for dx, dy in [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]:
        x = cx + dx * cos_t - dy * sin_t
        y = cy + dx * sin_t + dy * cos_t
        corners.append((x, y))
    xs = [p[0] for p in corners]
    ys = [p[1] for p in corners]
    return clamp_bbox(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys), width, height)


def polygon_bbox(points: List[float], width: int, height: int) -> Optional[Tuple[float, float, float, float]]:
    xs = points[0::2]
    ys = points[1::2]
    return clamp_bbox(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys), width, height)


def parse_voc_size(root: ET.Element) -> Tuple[int, int]:
    size = root.find("size")
    if size is None:
        die("VOC XML has no <size>")
    width = int(float(size.findtext("width", "0")))
    height = int(float(size.findtext("height", "0")))
    if width <= 0 or height <= 0:
        die("VOC XML has invalid image size")
    return width, height


def read_names_from_dir(split_dir: Path) -> List[str]:
    ensure_exists(split_dir, f"split image directory {split_dir}")
    names = []
    for p in sorted(split_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}:
            names.append(p.stem)
    return names


def read_split_txt(path: Path) -> List[str]:
    ensure_exists(path, f"split file {path}")
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def load_sived(root: Path) -> Tuple[Dict[str, UnifiedImage], List[UnifiedAnn]]:
    base = root / "data" / "SIVED"
    ensure_exists(base / "JPEGImages", "SIVED images")
    ensure_exists(base / "Annotations", "SIVED annotations")

    split_dirs = {
        "train": base / "ImageSets" / "images" / "train",
        "val": base / "ImageSets" / "images" / "valid",
        "test": base / "ImageSets" / "images" / "test",
    }
    images: Dict[str, UnifiedImage] = {}
    anns: List[UnifiedAnn] = []
    for split, split_dir in split_dirs.items():
        for stem in read_names_from_dir(split_dir):
            xml_path = base / "Annotations" / f"{stem}.xml"
            img_path = base / "JPEGImages" / f"{stem}.jpg"
            ensure_exists(xml_path, f"SIVED annotation for {stem}")
            ensure_exists(img_path, f"SIVED image for {stem}")
            root_xml = ET.parse(xml_path).getroot()
            width, height = parse_voc_size(root_xml)
            key = f"sived__{stem}"
            images[key] = UnifiedImage(
                source_dataset="SIVED",
                source_subset=root_xml.findtext("source", stem.split("_")[0]),
                original_split=split,
                unified_split=split,
                original_id=stem,
                src_path=img_path,
                width=width,
                height=height,
                target_type="vehicle",
                original_annotation=str(xml_path),
            )
            for obj in root_xml.findall("object"):
                name = obj.findtext("name", "Vehicle")
                diff = int(float(obj.findtext("difficult", "0")))
                rb = obj.find("rbndbox")
                bb = obj.find("bndbox")
                bbox = None
                if rb is not None:
                    bbox = rbndbox_to_aabb(
                        safe_float(rb.find("cx")),
                        safe_float(rb.find("cy")),
                        safe_float(rb.find("w")),
                        safe_float(rb.find("h")),
                        safe_float(rb.find("angle")),
                        width,
                        height,
                    )
                elif bb is not None:
                    xmin = safe_float(bb.find("xmin"))
                    ymin = safe_float(bb.find("ymin"))
                    xmax = safe_float(bb.find("xmax"))
                    ymax = safe_float(bb.find("ymax"))
                    bbox = clamp_bbox(xmin, ymin, xmax - xmin, ymax - ymin, width, height)
                if bbox is None:
                    continue
                anns.append(UnifiedAnn(key, "vehicle", bbox, bbox[2] * bbox[3], original_category=name, difficult=diff))
    return images, anns


def load_ssdd(root: Path) -> Tuple[Dict[str, UnifiedImage], List[UnifiedAnn]]:
    base = root / "data" / "SSDD" / "Official-SSDD-OPEN" / "BBox_SSDD" / "coco_style"
    ensure_exists(base / "annotations" / "train.json", "SSDD train COCO")
    ensure_exists(base / "annotations" / "test.json", "SSDD test COCO")
    images: Dict[str, UnifiedImage] = {}
    anns: List[UnifiedAnn] = []
    for split in ["train", "test"]:
        coco = json.loads((base / "annotations" / f"{split}.json").read_text())
        img_by_id = {}
        for img in coco["images"]:
            stem = Path(img["file_name"]).stem
            img_path = base / "images" / split / img["file_name"]
            ensure_exists(img_path, f"SSDD image {split}/{img['file_name']}")
            key = f"ssdd__{stem}"
            img_by_id[img["id"]] = key
            images[key] = UnifiedImage(
                source_dataset="SSDD",
                source_subset="ship",
                original_split=split,
                unified_split=split,
                original_id=stem,
                src_path=img_path,
                width=int(img["width"]),
                height=int(img["height"]),
                target_type="ship",
                original_annotation=str(base / "annotations" / f"{split}.json"),
            )
        for ann in coco["annotations"]:
            key = img_by_id.get(ann["image_id"])
            if key is None:
                continue
            img = images[key]
            bbox = clamp_bbox(*map(float, ann["bbox"]), img.width, img.height)
            if bbox is None:
                continue
            anns.append(
                UnifiedAnn(
                    key,
                    "ship",
                    bbox,
                    float(ann.get("area", bbox[2] * bbox[3])),
                    segmentation=ann.get("segmentation"),
                    original_category="ship",
                    difficult=int(ann.get("ignore", 0)),
                )
            )
    return images, anns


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
            from PIL import Image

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


def load_sar_aircraft(root: Path, selected_list: Path) -> Tuple[Dict[str, UnifiedImage], List[UnifiedAnn]]:
    base = root / "data" / "SAR-AIRcraft-1.0"
    ensure_exists(base / "JPEGImages", "SAR-AIRcraft images")
    ensure_exists(base / "Annotations", "SAR-AIRcraft annotations")
    ensure_exists(selected_list, "SAR-AIRcraft selected list")
    selected = set(read_split_txt(selected_list))
    split_by_stem: Dict[str, str] = {}
    for split, file_name in [("train", "train.txt"), ("val", "val.txt"), ("test", "test.txt")]:
        for stem in read_split_txt(base / "ImageSets" / "Main" / file_name):
            split_by_stem[stem] = split

    images: Dict[str, UnifiedImage] = {}
    anns: List[UnifiedAnn] = []
    for stem in sorted(selected):
        xml_path = base / "Annotations" / f"{stem}.xml"
        img_path = base / "JPEGImages" / f"{stem}.jpg"
        ensure_exists(xml_path, f"SAR-AIRcraft annotation for {stem}")
        ensure_exists(img_path, f"SAR-AIRcraft image for {stem}")
        root_xml = ET.parse(xml_path).getroot()
        width, height = parse_voc_size(root_xml)
        split = split_by_stem.get(stem, "train")
        key = f"sar_aircraft__{stem}"
        images[key] = UnifiedImage(
            source_dataset="SAR-AIRcraft-1.0",
            source_subset="complex_selected",
            original_split=split,
            unified_split=split,
            original_id=stem,
            src_path=img_path,
            width=width,
            height=height,
            target_type="aircraft",
            original_annotation=str(xml_path),
        )
        for obj in root_xml.findall("object"):
            name = obj.findtext("name", "aircraft")
            diff = int(float(obj.findtext("difficult", "0")))
            bb = obj.find("bndbox")
            if bb is None:
                continue
            xmin = safe_float(bb.find("xmin"))
            ymin = safe_float(bb.find("ymin"))
            xmax = safe_float(bb.find("xmax"))
            ymax = safe_float(bb.find("ymax"))
            bbox = clamp_bbox(xmin, ymin, xmax - xmin, ymax - ymin, width, height)
            if bbox is None:
                continue
            anns.append(UnifiedAnn(key, "aircraft", bbox, bbox[2] * bbox[3], original_category=name, difficult=diff))
    return images, anns


def load_hrsid(root: Path, exclude_stems: Optional[set] = None) -> Tuple[Dict[str, UnifiedImage], List[UnifiedAnn]]:
    base = root / "data" / "HRSID" / "raw" / "HRSID_JPG"
    img_dir = base / "JPEGImages"
    ann_dir = base / "annotations"
    io_dir = base / "inshore_offshore"
    ensure_exists(img_dir, "HRSID images")
    ensure_exists(ann_dir / "train_test2017.json", "HRSID full COCO")
    ensure_exists(ann_dir / "train2017.json", "HRSID train COCO")
    ensure_exists(ann_dir / "test2017.json", "HRSID test COCO")
    ensure_exists(io_dir / "inshore.json", "HRSID inshore COCO")
    ensure_exists(io_dir / "offshore.json", "HRSID offshore COCO")

    subset_by_file: Dict[str, str] = {}
    for subset in ["inshore", "offshore"]:
        coco = json.loads((io_dir / f"{subset}.json").read_text())
        for img in coco["images"]:
            subset_by_file[img["file_name"]] = subset

    split_by_file: Dict[str, str] = {}
    for split, json_name in [("train", "train2017.json"), ("test", "test2017.json")]:
        coco = json.loads((ann_dir / json_name).read_text())
        for img in coco["images"]:
            split_by_file[img["file_name"]] = split

    images: Dict[str, UnifiedImage] = {}
    anns: List[UnifiedAnn] = []
    coco = json.loads((ann_dir / "train_test2017.json").read_text())
    img_by_id = {}
    for img in coco["images"]:
        file_name = img["file_name"]
        stem = Path(file_name).stem
        if exclude_stems and stem in exclude_stems:
            continue
        img_path = img_dir / file_name
        ensure_exists(img_path, f"HRSID image {file_name}")
        split = split_by_file.get(file_name)
        if split is None:
            die(f"HRSID image has no train/test split: {file_name}")
        key = f"hrsid__{stem}"
        img_by_id[img["id"]] = key
        images[key] = UnifiedImage(
            source_dataset="HRSID",
            source_subset=subset_by_file.get(file_name, "unknown"),
            original_split=split,
            unified_split=split,
            original_id=stem,
            src_path=img_path,
            width=int(img["width"]),
            height=int(img["height"]),
            target_type="ship",
            original_annotation=str(ann_dir / "train_test2017.json"),
        )
    for ann in coco["annotations"]:
        key = img_by_id.get(ann["image_id"])
        if key is None:
            continue
        img = images[key]
        bbox = clamp_bbox(*map(float, ann["bbox"]), img.width, img.height)
        if bbox is None:
            continue
        anns.append(
            UnifiedAnn(
                key,
                "ship",
                bbox,
                float(ann.get("area", bbox[2] * bbox[3])),
                segmentation=ann.get("segmentation"),
                original_category="ship",
                difficult=int(ann.get("iscrowd", 0)),
            )
        )
    return images, anns


def merge_dicts(parts: Iterable[Tuple[Dict[str, UnifiedImage], List[UnifiedAnn]]]) -> Tuple[Dict[str, UnifiedImage], List[UnifiedAnn]]:
    images: Dict[str, UnifiedImage] = {}
    anns: List[UnifiedAnn] = []
    for img_part, ann_part in parts:
        overlap = set(images).intersection(img_part)
        if overlap:
            die(f"Duplicate unified image keys: {sorted(overlap)[:5]}")
        images.update(img_part)
        anns.extend(ann_part)
    missing = sorted({a.image_key for a in anns} - set(images))
    if missing:
        die(f"Annotations reference missing images: {missing[:5]}")
    return images, anns


def drop_unannotated(images: Dict[str, UnifiedImage], anns: List[UnifiedAnn]) -> Tuple[Dict[str, UnifiedImage], List[UnifiedAnn], List[str]]:
    ann_count = Counter(a.image_key for a in anns)
    dropped = sorted([key for key in images if ann_count[key] == 0])
    if not dropped:
        return images, anns, []
    kept = {key: img for key, img in images.items() if key not in dropped}
    kept_anns = [ann for ann in anns if ann.image_key in kept]
    return kept, kept_anns, dropped


def reset_output(out_dir: Path) -> None:
    for name in ["images", "annotations", "splits"]:
        p = out_dir / name
        if p.exists():
            shutil.rmtree(p)
    for name in ["metadata.csv", "README.md"]:
        p = out_dir / name
        if p.exists():
            p.unlink()
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "annotations").mkdir(parents=True, exist_ok=True)
    (out_dir / "splits").mkdir(parents=True, exist_ok=True)


def link_image(src: Path, dst: Path, mode: str) -> None:
    if mode == "copy":
        shutil.copy2(src, dst)
    elif mode == "symlink":
        rel_src = os.path.relpath(src.resolve(), dst.parent.resolve())
        os.symlink(rel_src, dst)
    else:
        raise ValueError(mode)


def write_outputs(images: Dict[str, UnifiedImage], anns: List[UnifiedAnn], out_dir: Path, link_mode: str, dropped_unannotated: List[str]) -> None:
    reset_output(out_dir)
    ann_by_image = defaultdict(list)
    for ann in anns:
        ann_by_image[ann.image_key].append(ann)

    sorted_items = sorted(images.items(), key=lambda kv: (kv[1].source_dataset, kv[1].source_subset, kv[1].unified_split, kv[1].original_id))
    image_id_by_key: Dict[str, int] = {}
    coco_images: List[Dict[str, Any]] = []
    metadata_rows: List[Dict[str, Any]] = []
    split_to_keys: Dict[str, List[str]] = defaultdict(list)

    for idx, (key, img) in enumerate(sorted_items, start=1):
        suffix = img.src_path.suffix.lower()
        dst_name = f"{key}{suffix}"
        dst_path = out_dir / "images" / dst_name
        link_image(img.src_path, dst_path, link_mode)
        image_id_by_key[key] = idx
        split_to_keys[img.unified_split].append(key)
        coco_images.append(
            {
                "id": idx,
                "file_name": f"images/{dst_name}",
                "width": img.width,
                "height": img.height,
                "source_dataset": img.source_dataset,
                "source_subset": img.source_subset,
                "original_split": img.original_split,
                "target_type": img.target_type,
                "original_id": img.original_id,
            }
        )
        metadata_rows.append(
            {
                "image_id": key,
                "file_name": f"images/{dst_name}",
                "source_dataset": img.source_dataset,
                "source_subset": img.source_subset,
                "original_split": img.original_split,
                "unified_split": img.unified_split,
                "target_type": img.target_type,
                "width": img.width,
                "height": img.height,
                "num_annotations": len(ann_by_image[key]),
                "original_image_path": str(img.src_path),
                "original_annotation_path": img.original_annotation,
            }
        )

    coco_anns: List[Dict[str, Any]] = []
    for ann_id, ann in enumerate(anns, start=1):
        x, y, w, h = ann.bbox
        item: Dict[str, Any] = {
            "id": ann_id,
            "image_id": image_id_by_key[ann.image_key],
            "category_id": CATEGORY_BY_NAME[ann.category_name],
            "bbox": [x, y, w, h],
            "area": float(ann.area),
            "iscrowd": 0,
            "original_category": ann.original_category,
            "difficult": ann.difficult,
        }
        if ann.segmentation:
            item["segmentation"] = ann.segmentation
        coco_anns.append(item)

    base_coco = {
        "info": {
            "description": "MT-SAR-Enhance unified SAR enhancement/detection dataset",
            "version": "0.1",
        },
        "licenses": [],
        "categories": CATEGORIES,
    }

    def dump_coco(path: Path, split: Optional[str] = None) -> None:
        if split is None:
            split_image_ids = None
            imgs = coco_images
            anns_out = coco_anns
        else:
            split_keys = set(split_to_keys.get(split, []))
            split_image_ids = {image_id_by_key[k] for k in split_keys}
            imgs = [img for img in coco_images if img["id"] in split_image_ids]
            anns_out = [ann for ann in coco_anns if ann["image_id"] in split_image_ids]
        obj = dict(base_coco)
        obj["images"] = imgs
        obj["annotations"] = anns_out
        path.write_text(json.dumps(obj, ensure_ascii=False, indent=2))

    dump_coco(out_dir / "annotations" / "instances_all.json")
    for split in ["train", "val", "test"]:
        dump_coco(out_dir / "annotations" / f"instances_{split}.json", split)
        (out_dir / "splits" / f"{split}.txt").write_text("\n".join(split_to_keys.get(split, [])) + ("\n" if split_to_keys.get(split) else ""))

    with (out_dir / "metadata.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(metadata_rows[0].keys()))
        writer.writeheader()
        writer.writerows(metadata_rows)

    stats = {
        "num_images": len(coco_images),
        "num_annotations": len(coco_anns),
        "by_dataset": Counter(img.source_dataset for img in images.values()),
        "by_subset": Counter(f"{img.source_dataset}/{img.source_subset}" for img in images.values()),
        "by_split": Counter(img.unified_split for img in images.values()),
        "by_target_type": Counter(img.target_type for img in images.values()),
    }
    source_names = ", ".join(sorted(stats["by_dataset"].keys()))
    readme = [
        "# MT-SAR-Enhance",
        "",
        f"Unified SAR image dataset view built from {source_names}.",
        "",
        "This directory contains symlinked images by default; original datasets are not modified.",
        "",
        "## Counts",
        "",
        f"- images: {stats['num_images']}",
        f"- annotations: {stats['num_annotations']}",
        f"- splits: {dict(stats['by_split'])}",
        f"- datasets: {dict(stats['by_dataset'])}",
        f"- subsets: {dict(stats['by_subset'])}",
        f"- target types: {dict(stats['by_target_type'])}",
        f"- dropped unannotated images: {len(dropped_unannotated)}",
        "",
        "## Files",
        "",
        "- `images/`: unified image names, symlinked to source images",
        "- `annotations/instances_all.json`: COCO bbox annotation for all images",
        "- `annotations/instances_train.json`, `instances_val.json`, `instances_test.json`: split COCO files",
        "- `splits/*.txt`: unified image ids by split",
        "- `metadata.csv`: source dataset, subset, split, and original path for every image",
    ]
    (out_dir / "README.md").write_text("\n".join(readme) + "\n")

    print(json.dumps(stats, ensure_ascii=False, indent=2, default=dict))


def validate(images: Dict[str, UnifiedImage], anns: List[UnifiedAnn]) -> None:
    if not images:
        die("No images loaded")
    if not anns:
        die("No annotations loaded")
    ann_count = Counter(a.image_key for a in anns)
    no_ann = [k for k in images if ann_count[k] == 0]
    if no_ann:
        die(f"{len(no_ann)} images have no annotations, first examples: {no_ann[:5]}")
    for key, img in images.items():
        if img.width <= 0 or img.height <= 0:
            die(f"Invalid size for {key}: {img.width}x{img.height}")
        if not img.src_path.exists():
            die(f"Missing source image for {key}: {img.src_path}")
    for ann in anns:
        img = images[ann.image_key]
        x, y, w, h = ann.bbox
        if x < -1e-6 or y < -1e-6 or w <= 0 or h <= 0 or x + w > img.width + 1e-6 or y + h > img.height + 1e-6:
            die(f"Invalid bbox for {ann.image_key}: {ann.bbox}, size={img.width}x{img.height}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--out-dir", type=Path, default=Path("data/MT-SAR-Enhance"))
    parser.add_argument("--aircraft-selected", type=Path, default=Path("output/sar_aircraft_selected_complex.txt"))
    parser.add_argument("--hrsid-exclude-list", type=Path, default=None,
                        help="optional newline-separated HRSID image stems to exclude")
    parser.add_argument("--link-mode", choices=["symlink", "copy"], default="symlink")
    parser.add_argument("--include-srsdd", action="store_true", help="Include complete SRSDD-v1.0 train/test split.")
    args = parser.parse_args()

    root = args.root.resolve()
    out_dir = args.out_dir if args.out_dir.is_absolute() else root / args.out_dir
    selected = args.aircraft_selected if args.aircraft_selected.is_absolute() else root / args.aircraft_selected
    hrsid_exclude = set()
    if args.hrsid_exclude_list:
        exclude_path = args.hrsid_exclude_list if args.hrsid_exclude_list.is_absolute() else root / args.hrsid_exclude_list
        ensure_exists(exclude_path, "HRSID exclude list")
        hrsid_exclude = {line.strip() for line in exclude_path.read_text().splitlines() if line.strip()}
        print(f"[INFO] HRSID exclude stems: {len(hrsid_exclude)}")

    parts = [
        load_sived(root),
        load_ssdd(root),
        *( [load_srsdd(root)] if args.include_srsdd else [] ),
        load_sar_aircraft(root, selected),
        load_hrsid(root, hrsid_exclude),
    ]
    images, anns = merge_dicts(parts)
    images, anns, dropped_unannotated = drop_unannotated(images, anns)
    validate(images, anns)
    write_outputs(images, anns, out_dir, args.link_mode, dropped_unannotated)
    if dropped_unannotated:
        print(f"[INFO] Dropped {len(dropped_unannotated)} unannotated images: {dropped_unannotated[:10]}")


if __name__ == "__main__":
    main()
