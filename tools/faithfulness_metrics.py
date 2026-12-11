#!/usr/bin/env python3
"""Shared float-domain metrics for faithful SAR enhancement evaluation."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np

from evaluate_artifacts import connected_components, dilate
from evaluate_quality import si


FIELDNAMES = [
    "Method",
    "Dataset",
    "Images",
    "Annotated_objects",
    "Evaluable_objects",
    "SI_input",
    "SI_output",
    "BSRG",
    "TSR_strict",
    "TSR",
    "TSR_weighted",
    "BHI_count",
    "URE_mean",
    "URE_tail",
]


def _local_support(
    image: np.ndarray,
    object_mask: np.ndarray,
    ring: np.ndarray,
    threshold_k: float,
) -> tuple[np.ndarray, np.ndarray]:
    ring_values = image[ring]
    mean = float(ring_values.mean())
    std = float(ring_values.std())
    threshold = mean + threshold_k * std
    excess = np.maximum((image - threshold) / (std + 1e-8), 0.0)
    return (image > threshold) & object_mask, excess


def _target_row(
    inp: np.ndarray,
    out: np.ndarray,
    object_mask: np.ndarray,
    all_targets: np.ndarray,
    *,
    inner_radius: int,
    outer_radius: int,
    threshold_k: float,
    match_radius: int,
) -> dict[str, float] | None:
    """Target-local retention with a background-relative scatterer threshold."""
    obj = object_mask > 0.5
    if int(obj.sum()) < 5:
        return None
    inner = dilate(obj.astype(np.float32), iterations=inner_radius) > 0.5
    outer = dilate(obj.astype(np.float32), iterations=outer_radius) > 0.5
    ring = outer & (~inner) & (all_targets <= 0.5)
    if int(ring.sum()) < 20:
        ring = outer & (~obj) & (all_targets <= 0.5)
    if int(ring.sum()) < 20:
        return None

    support_in, weight_in = _local_support(inp, obj, ring, threshold_k)
    support_out, _ = _local_support(out, obj, ring, threshold_k)
    input_count = int(support_in.sum())
    if input_count == 0:
        return None

    strict = support_in & support_out
    if match_radius > 0:
        tolerant_out = dilate(
            support_out.astype(np.float32), iterations=match_radius
        ) > 0.5
        tolerant_out &= obj
    else:
        tolerant_out = support_out
    tolerant = support_in & tolerant_out
    weights = weight_in * support_in
    weight_sum = float(weights.sum())
    return {
        "TSR_strict": float(strict.sum() / input_count),
        "TSR": float(tolerant.sum() / input_count),
        "TSR_weighted": float(
            (weights * tolerant).sum() / (weight_sum + 1e-12)
        ),
    }


def unsupported_response_energy(
    inp: np.ndarray,
    out: np.ndarray,
    background: np.ndarray,
    tail_fraction: float = 0.01,
) -> tuple[float, float]:
    """Amplitude-sensitive positive residual energy in safe background."""
    bg = background > 0.5
    inp_values = inp[bg]
    positive = np.maximum(out[bg] - inp_values, 0.0)
    if positive.size == 0:
        return 0.0, 0.0
    mean_energy = float(positive.mean() / (inp_values.mean() + 1e-8))
    count = max(1, int(np.ceil(tail_fraction * positive.size)))
    tail = np.partition(positive, positive.size - count)[-count:]
    tail_energy = float(tail.mean() / (inp_values.std() + 1e-8))
    return mean_energy, tail_energy


def background_hallucination_count(
    inp: np.ndarray,
    out: np.ndarray,
    background: np.ndarray,
    threshold_k: float = 2.5,
    min_component_area: int = 4,
) -> float:
    """New bright connected components per 10,000 safe-background pixels."""
    bg = background > 0.5
    residual = np.maximum(out - inp, 0.0)
    values = residual[bg]
    threshold = (
        float(values.mean() + threshold_k * values.std())
        if values.size >= 10
        else float(residual.mean() + threshold_k * residual.std())
    )
    areas = connected_components((residual > threshold) & bg)
    areas = areas[areas >= min_component_area]
    return float(len(areas) / ((float(bg.sum()) + 1e-6) / 10000.0))


def measure_image(
    inp: np.ndarray,
    out: np.ndarray,
    all_targets: np.ndarray,
    object_masks: Iterable[np.ndarray],
    *,
    background_dilate: int = 3,
    threshold_k: float = 1.0,
    match_radius: int = 1,
    ring_inner_radius: int = 2,
    ring_outer_radius: int = 8,
    bhi_k: float = 2.5,
    min_component_area: int = 4,
    tail_fraction: float = 0.01,
) -> tuple[dict[str, float], list[dict[str, float]], int]:
    """Measure one image without any quantized intermediate representation."""
    metric_background = 1.0 - all_targets
    safe_background = 1.0 - dilate(all_targets, iterations=background_dilate)
    ure_mean, ure_tail = unsupported_response_energy(
        inp, out, safe_background, tail_fraction=tail_fraction
    )
    image_metrics = {
        "SI_input": float(si(inp, metric_background)),
        "SI_output": float(si(out, metric_background)),
        "BHI_count": background_hallucination_count(
            inp,
            out,
            safe_background,
            threshold_k=bhi_k,
            min_component_area=min_component_area,
        ),
        "URE_mean": ure_mean,
        "URE_tail": ure_tail,
    }
    target_metrics: list[dict[str, float]] = []
    annotated = 0
    for object_mask in object_masks:
        annotated += 1
        row = _target_row(
            inp,
            out,
            object_mask,
            all_targets,
            inner_radius=ring_inner_radius,
            outer_radius=ring_outer_radius,
            threshold_k=threshold_k,
            match_radius=match_radius,
        )
        if row is not None:
            target_metrics.append(row)
    return image_metrics, target_metrics, annotated


@dataclass
class FaithfulnessAccumulator:
    image_rows: list[dict[str, float]] = field(default_factory=list)
    target_rows: list[dict[str, float]] = field(default_factory=list)
    annotated_objects: int = 0

    def add(
        self,
        image_metrics: dict[str, float],
        target_metrics: list[dict[str, float]],
        annotated_objects: int,
    ) -> None:
        self.image_rows.append(image_metrics)
        self.target_rows.extend(target_metrics)
        self.annotated_objects += annotated_objects

    def summary(self, method: str, dataset: str) -> dict[str, object]:
        if not self.image_rows:
            raise RuntimeError(f"No faithfulness rows for {method}/{dataset}")
        si_input = float(np.mean([x["SI_input"] for x in self.image_rows]))
        si_output = float(np.mean([x["SI_output"] for x in self.image_rows]))

        def target_mean(key: str) -> float:
            if not self.target_rows:
                return float("nan")
            return float(np.nanmean([x[key] for x in self.target_rows]))

        return {
            "Method": method,
            "Dataset": dataset,
            "Images": len(self.image_rows),
            "Annotated_objects": self.annotated_objects,
            "Evaluable_objects": len(self.target_rows),
            "SI_input": si_input,
            "SI_output": si_output,
            "BSRG": float(1.0 - si_output / (si_input + 1e-12)),
            "TSR_strict": target_mean("TSR_strict"),
            "TSR": target_mean("TSR"),
            "TSR_weighted": target_mean("TSR_weighted"),
            "BHI_count": float(np.mean([x["BHI_count"] for x in self.image_rows])),
            "URE_mean": float(np.mean([x["URE_mean"] for x in self.image_rows])),
            "URE_tail": float(np.mean([x["URE_tail"] for x in self.image_rows])),
        }


def write_faithfulness_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
