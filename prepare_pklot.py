#!/usr/bin/env python3
"""Create labeled parking-space crops and leakage-resistant date/lot splits."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from tqdm import tqdm

from config import (
    CLASS_NAMES, IMAGE_SIZE, PKLOT_DIR, PROCESSED_DIR, RANDOM_SEED, REPORTS_DIR,
    SAMPLES_FILE, TEST_RATIO, TRAIN_RATIO, VALIDATION_RATIO,
)

LOGGER = logging.getLogger("prepare_pklot")


def _date_string(value: Any) -> str:
    if isinstance(value, dict):
        value = value.get("$date", "unknown")
    return str(value)[:10] if value else "unknown"


def _canonical_label(raw: Any) -> str | None:
    value = str(raw or "").strip().lower().replace("_", " ")
    if value == "occupied":
        return "occupied"
    if value in {"not occupied", "vacant", "unoccupied"}:
        return "vacant"
    return None


def _ordered_quad(points: np.ndarray) -> np.ndarray:
    """Order the four confirmed PKLot polygon vertices as TL, TR, BR, BL."""
    if points.shape != (4, 2) or not np.isfinite(points).all():
        raise ValueError("expected exactly four finite polygon vertices")
    sums = points.sum(axis=1)
    diffs = np.diff(points, axis=1).reshape(-1)  # y - x
    ordered = np.array([
        points[np.argmin(sums)], points[np.argmin(diffs)],
        points[np.argmax(sums)], points[np.argmax(diffs)],
    ], dtype=np.float32)
    if len({tuple(p) for p in ordered}) != 4:
        raise ValueError("polygon vertices cannot be ordered as a quadrilateral")
    return ordered


def crop_polygon(image: np.ndarray, normalized_points: Any) -> np.ndarray:
    """Perspective rectify a normalized four-point FiftyOne Polyline polygon."""
    points = np.asarray(normalized_points, dtype=np.float32)
    if points.ndim == 3 and points.shape[0] == 1:
        points = points[0]
    if points.ndim != 2 or points.shape[1] != 2 or len(points) != 4:
        raise ValueError(f"expected one quadrilateral polygon, got shape {points.shape}")
    h, w = image.shape[:2]
    if (points < 0).any() or (points > 1).any():
        raise ValueError("normalized polygon coordinates fall outside the image")
    points[:, 0] *= max(w - 1, 1)
    points[:, 1] *= max(h - 1, 1)
    quad = _ordered_quad(points)
    top = np.linalg.norm(quad[1] - quad[0])
    bottom = np.linalg.norm(quad[2] - quad[3])
    left = np.linalg.norm(quad[3] - quad[0])
    right = np.linalg.norm(quad[2] - quad[1])
    out_w = max(2, int(round(max(top, bottom))))
    out_h = max(2, int(round(max(left, right))))
    destination = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(quad, destination)
    crop = cv2.warpPerspective(image, matrix, (out_w, out_h), flags=cv2.INTER_LINEAR)
    if crop.size == 0:
        raise ValueError("perspective transform produced an empty crop")
    target_w, target_h = IMAGE_SIZE[1], IMAGE_SIZE[0]
    return cv2.resize(crop, (target_w, target_h), interpolation=cv2.INTER_AREA if out_w > target_w or out_h > target_h else cv2.INTER_LINEAR)


def build_groups(samples: list[dict[str, Any]]) -> dict[str, str]:
    """Assign complete (parking lot, acquisition date) groups to fixed splits."""
    ratios = {"train": TRAIN_RATIO, "validation": VALIDATION_RATIO, "test": TEST_RATIO}
    if abs(sum(ratios.values()) - 1.0) > 1e-8:
        raise ValueError("train/validation/test proportions must sum to 1")
    aggregate: dict[str, Counter[str]] = defaultdict(Counter)
    for sample in samples:
        group = f"{sample.get('source', 'unknown')}|{_date_string(sample.get('date'))}"
        for polygon in (sample.get("parking_spaces") or {}).get("polylines", []):
            label = _canonical_label(polygon.get("occupancy_status") if isinstance(polygon, dict) else None)
            if label:
                aggregate[group][label] += 1
    if len(aggregate) < len(ratios):
        raise RuntimeError(f"Only {len(aggregate)} lot/date groups are available for three splits")

    class_totals = Counter()
    total = 0
    for counts in aggregate.values():
        class_totals.update(counts)
        total += sum(counts.values())
    targets = {name: {label: class_totals[label] * ratio for label in CLASS_NAMES} for name, ratio in ratios.items()}
    target_sizes = {name: total * ratio for name, ratio in ratios.items()}
    assigned: dict[str, str] = {}
    current = {name: Counter() for name in ratios}
    current_size = Counter()
    rng = random.Random(RANDOM_SEED)
    tie_break = {g: rng.random() for g in aggregate}
    groups = sorted(aggregate, key=lambda g: (-sum(aggregate[g].values()), tie_break[g]))

    # Largest-first allocation creates a good initial solution; deterministic
    # simulated annealing then improves global crop and class balance by moving
    # whole lot/date groups. No sample is ever split across partitions.
    for group in groups:
        counts = aggregate[group]
        candidates = []
        for split, ratio in ratios.items():
            after_size = current_size[split] + sum(counts.values())
            size_fill = after_size / max(target_sizes[split], 1)
            class_fill = sum(
                (current[split][label] + counts[label]) / max(targets[split][label], 1)
                for label in CLASS_NAMES
            ) / len(CLASS_NAMES)
            candidates.append((size_fill + class_fill, tie_break[group] + ratio, split))
        split = min(candidates)[2]
        assigned[group] = split
        current[split].update(counts)
        current_size[split] += sum(counts.values())

    def split_cost(split: str, class_counts: Counter[str], size: int) -> float:
        size_error = (size - target_sizes[split]) / max(target_sizes[split], 1)
        class_error = sum(
            ((class_counts[label] - targets[split][label]) / max(targets[split][label], 1)) ** 2
            for label in CLASS_NAMES
        )
        return size_error**2 + class_error

    def total_cost() -> float:
        return sum(split_cost(split, current[split], current_size[split]) for split in ratios)

    best_assignment = assigned.copy()
    best_cost = total_cost()
    current_cost = best_cost
    group_names = list(aggregate)
    iterations = 100_000
    for step in range(iterations):
        group = rng.choice(group_names)
        old_split = assigned[group]
        new_split = rng.choice([name for name in ratios if name != old_split])
        group_counts = aggregate[group]
        group_size = sum(group_counts.values())
        old_after = current[old_split] - group_counts
        new_after = current[new_split] + group_counts
        old_size_after = current_size[old_split] - group_size
        new_size_after = current_size[new_split] + group_size
        if any(old_after[label] <= 0 for label in CLASS_NAMES):
            continue
        delta = (
            split_cost(old_split, old_after, old_size_after)
            + split_cost(new_split, new_after, new_size_after)
            - split_cost(old_split, current[old_split], current_size[old_split])
            - split_cost(new_split, current[new_split], current_size[new_split])
        )
        temperature = max(0.00005, 0.08 * (1.0 - step / iterations))
        if delta < 0 or rng.random() < math.exp(-delta / temperature):
            current[old_split] = old_after
            current[new_split] = new_after
            current_size[old_split] = old_size_after
            current_size[new_split] = new_size_after
            assigned[group] = new_split
            current_cost += delta
            if current_cost < best_cost:
                best_cost = current_cost
                best_assignment = assigned.copy()
    assigned = best_assignment
    current = {name: Counter() for name in ratios}
    current_size = Counter()
    for group, split in assigned.items():
        current[split].update(aggregate[group])
        current_size[split] += sum(aggregate[group].values())

    # If greedy allocation leaves a split without either class, fail loudly; no image-level fallback.
    for split in ratios:
        if any(current[split][label] == 0 for label in CLASS_NAMES):
            raise RuntimeError(
                f"Group-only split could not place both classes in {split}: {dict(current[split])}. "
                "No random image-level fallback was used; inspect the group/date distribution."
            )
    return assigned


def prepare() -> dict[str, Any]:
    if not SAMPLES_FILE.is_file():
        raise FileNotFoundError(f"Missing annotation file: {SAMPLES_FILE}")
    with SAMPLES_FILE.open(encoding="utf-8") as stream:
        document = json.load(stream)
    samples = document.get("samples")
    if not isinstance(samples, list):
        raise ValueError("samples.json must contain a 'samples' list")
    group_to_split = build_groups(samples)
    # Check that generated path and annotation assumptions match the actual records.
    first = samples[0] if samples else None
    if not first or not isinstance((first.get("parking_spaces") or {}).get("polylines"), list):
        raise ValueError("No usable parking_spaces.polylines annotations were found")

    counts: dict[str, Counter[str]] = {s: Counter() for s in ("train", "validation", "test")}
    errors: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    manifest_path = PROCESSED_DIR / "manifest.csv"
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    LOGGER.info("Preparing %d scene images using %d lot/date groups", len(samples), len(group_to_split))
    with manifest_path.open("w", newline="", encoding="utf-8") as manifest_file:
        writer = csv.DictWriter(manifest_file, fieldnames=[
            "crop_id", "split", "label", "image", "space_id", "group", "source", "date", "weather", "crop_path",
        ])
        writer.writeheader()
        for sample in tqdm(samples, desc="Cropping parking spaces"):
            relpath = sample.get("filepath")
            image_path = (PKLOT_DIR / relpath) if isinstance(relpath, str) else None
            source = str(sample.get("source", "unknown"))
            date = _date_string(sample.get("date"))
            group = f"{source}|{date}"
            split = group_to_split[group]
            polygons = (sample.get("parking_spaces") or {}).get("polylines", [])
            if image_path is None or not image_path.is_file():
                errors.append({"image": str(relpath), "annotation": "*", "error": "image file is missing"})
                continue
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                errors.append({"image": str(relpath), "annotation": "*", "error": "OpenCV could not decode image"})
                continue
            if not isinstance(polygons, list):
                errors.append({"image": str(relpath), "annotation": "*", "error": "polylines is not a list"})
                continue
            weather = (sample.get("weather") or {}).get("label", "unknown")
            for position, polygon in enumerate(polygons):
                annotation_id = str(polygon.get("space_id", polygon.get("index", position))) if isinstance(polygon, dict) else str(position)
                identity = (str(relpath), annotation_id)
                if identity in seen:
                    LOGGER.warning("Duplicate crop skipped: %s space %s", relpath, annotation_id)
                    continue
                seen.add(identity)
                label = _canonical_label(polygon.get("occupancy_status") if isinstance(polygon, dict) else None)
                if label is None:
                    errors.append({"image": str(relpath), "annotation": annotation_id, "error": f"unsupported occupancy_status: {polygon.get('occupancy_status') if isinstance(polygon, dict) else 'malformed polygon'}"})
                    continue
                try:
                    crop = crop_polygon(image, polygon.get("points"))
                    digest = hashlib.sha256(f"{relpath}|{annotation_id}".encode()).hexdigest()[:20]
                    output = PROCESSED_DIR / split / label / f"{digest}.jpg"
                    output.parent.mkdir(parents=True, exist_ok=True)
                    if not cv2.imwrite(str(output), crop, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                        raise OSError("cv2.imwrite returned false")
                    writer.writerow({
                        "crop_id": digest, "split": split, "label": label, "image": relpath,
                        "space_id": annotation_id, "group": group, "source": source, "date": date,
                        "weather": weather, "crop_path": str(output.relative_to(PROCESSED_DIR)),
                    })
                    counts[split][label] += 1
                except Exception as exc:  # record annotation-level errors and continue
                    errors.append({"image": str(relpath), "annotation": annotation_id, "error": str(exc)})

    if errors:
        errors_path = REPORTS_DIR / "preparation_errors.csv"
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        with errors_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=["image", "annotation", "error"])
            writer.writeheader()
            writer.writerows(errors)
        LOGGER.warning("Recorded %d skipped/error annotations in %s", len(errors), errors_path)
    missing_classes = {split: dict(counter) for split, counter in counts.items() if any(counter[label] == 0 for label in CLASS_NAMES)}
    if missing_classes:
        raise RuntimeError(f"Prepared split is missing a class: {missing_classes}; inspect group-level split report")
    if set(group_to_split.values()) != {"train", "validation", "test"}:
        raise RuntimeError("Group-only allocation did not populate all three splits")
    summary = {
        "source_images": len(samples), "grouping": "parking lot + acquisition date",
        "group_count": len(group_to_split), "split_group_counts": dict(Counter(group_to_split.values())),
        "split_class_counts": {split: dict(counter) for split, counter in counts.items()},
        "total_crops": sum(sum(c.values()) for c in counts.values()),
        "error_count": len(errors), "manifest": str(manifest_path), "random_seed": RANDOM_SEED,
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "prepared_dataset.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    prepare()
