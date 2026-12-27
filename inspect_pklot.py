#!/usr/bin/env python3
"""Read-only inspection and summary reporting for the local FiftyOne PKLot export."""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from config import PKLOT_DIR, REPORTS_DIR, SAMPLES_FILE


def load_document(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if not path.is_file():
        raise FileNotFoundError(f"FiftyOne sample file is missing: {path}")
    with path.open(encoding="utf-8") as stream:
        document = json.load(stream)
    if not isinstance(document, dict) or not isinstance(document.get("samples"), list):
        raise ValueError("Expected a FiftyOne export object with a 'samples' list")
    return document, document["samples"]


def inspect() -> dict[str, Any]:
    print(f"Reading FiftyOne metadata and samples from {PKLOT_DIR}")
    metadata_path = PKLOT_DIR / "metadata.json"
    fiftyone_path = PKLOT_DIR / "fiftyone.yml"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    document, samples = load_document(SAMPLES_FILE)
    counts: Counter[str] = Counter()
    lots: Counter[str] = Counter()
    weather: Counter[str] = Counter()
    dates: Counter[str] = Counter()
    malformed: list[dict[str, str]] = []
    missing: list[str] = []
    sample_fields: set[str] = set()
    annotation_fields: set[str] = set()
    geometry_types: Counter[str] = Counter()
    annotation_errors: list[dict[str, str]] = []
    total_polygons = 0
    for index, sample in enumerate(samples):
        if not isinstance(sample, dict):
            malformed.append({"index": str(index), "error": "sample is not an object"})
            continue
        sample_fields.update(sample)
        relpath = sample.get("filepath")
        if not isinstance(relpath, str):
            malformed.append({"index": str(index), "error": "filepath is missing or not a string"})
        elif not (PKLOT_DIR / relpath).is_file():
            missing.append(relpath)
        lots[str(sample.get("source", "unknown"))] += 1
        weather_label = (sample.get("weather") or {}).get("label", "unknown")
        weather[str(weather_label)] += 1
        date_value = sample.get("date")
        if isinstance(date_value, dict):
            date_value = date_value.get("$date", "unknown")
        dates[str(date_value)[:10]] += 1
        spaces = (sample.get("parking_spaces") or {}).get("polylines")
        if not isinstance(spaces, list):
            malformed.append({"index": str(index), "error": "parking_spaces.polylines is not a list"})
            continue
        for space in spaces:
            total_polygons += 1
            if not isinstance(space, dict):
                malformed.append({"index": str(index), "error": "polyline is not an object"})
                continue
            annotation_fields.update(space)
            status = str(space.get("occupancy_status", "unknown")).strip().lower()
            if status == "not occupied":
                status = "vacant"
            elif status != "occupied":
                status = "unknown"
            counts[status] += 1
            points = space.get("points")
            if isinstance(points, list) and len(points) == 1 and isinstance(points[0], list) and len(points[0]) == 4:
                geometry_types["quadrilateral"] += 1
                try:
                    coords = [[float(axis) for axis in point] for point in points[0]]
                    if any(len(point) != 2 or not all(0.0 <= value <= 1.0 for value in point) for point in coords):
                        raise ValueError("coordinates are not normalized x/y pairs")
                except (TypeError, ValueError) as exc:
                    annotation_errors.append({"sample": str(index), "space_id": str(space.get("space_id", "unknown")), "error": str(exc)})
            elif isinstance(points, list) and (not points or (len(points) == 1 and points[0] == [])):
                geometry_types["empty"] += 1
                annotation_errors.append({"sample": str(index), "space_id": str(space.get("space_id", "unknown")), "error": "empty polygon points"})
            else:
                geometry_types["unsupported"] += 1
                annotation_errors.append({"sample": str(index), "space_id": str(space.get("space_id", "unknown")), "error": f"unexpected polygon shape: {type(points).__name__}"})

    summary = {
        "dataset_name": metadata.get("name", "PKLot"),
        "dataset_version": metadata.get("version"),
        "metadata_file_present": metadata_path.is_file(),
        "fiftyone_config_present": fiftyone_path.is_file(),
        "samples_file": str(SAMPLES_FILE.relative_to(PKLOT_DIR.parent)),
        "sample_count": len(samples),
        "image_count": sum(1 for _ in (PKLOT_DIR / "data").rglob("*.jpg")),
        "missing_image_count": len(missing),
        "missing_images_examples": missing[:25],
        "parking_space_count": total_polygons,
        "occupancy_counts": dict(counts),
        "parking_lot_sample_counts": dict(lots),
        "weather_sample_counts": dict(weather),
        "date_sample_counts": dict(sorted(dates.items())),
        "sample_fields": sorted(sample_fields),
        "parking_space_fields": sorted(annotation_fields),
        "geometry_types": dict(geometry_types),
        "malformed_count": len(malformed) + len(annotation_errors),
        "malformed_examples": malformed[:100],
        "annotation_error_count": len(annotation_errors),
        "annotation_error_examples": annotation_errors[:100],
        "representative_annotation": samples[0].get("parking_spaces", {}).get("polylines", [])[:2] if samples else [],
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / "dataset_inspection.json"
    report_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Samples: {len(samples):,}; parking-space annotations: {total_polygons:,}")
    print(f"Occupancy labels: {dict(counts)}")
    print(f"Lots: {dict(lots)}; weather: {dict(weather)}; acquisition dates: {len(dates)}")
    print(f"Missing images: {len(missing)}; malformed samples: {len(malformed)}; malformed annotations: {len(annotation_errors)}")
    print(f"Saved report: {report_path}")
    return summary


if __name__ == "__main__":
    inspect()
