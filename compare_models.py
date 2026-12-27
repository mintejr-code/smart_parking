#!/usr/bin/env python3
"""Compare models from actual evaluate.py output; never fabricate metrics."""

from __future__ import annotations

import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import PLOTS_DIR, REPORTS_DIR, RESULTS_DIR, SUPPORTED_MODELS


def main() -> None:
    source = RESULTS_DIR / "evaluation_results.csv"
    if not source.is_file():
        raise FileNotFoundError("Evaluation output is missing. Run python evaluate.py --model all first.")
    with source.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    by_name = {row.get("model"): row for row in rows}
    missing = [name for name in SUPPORTED_MODELS if name not in by_name]
    if missing:
        raise ValueError(f"Evaluation results do not contain all models: {missing}")
    fields = ["model", "accuracy", "precision", "recall", "f1_score", "roc_auc", "training_seconds"]
    table = [{field: by_name[name].get(field, "") for field in fields} for name in SUPPORTED_MODELS]
    output = RESULTS_DIR / "model_comparison.csv"
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(table)
    available = [row for row in table if row.get("f1_score") not in (None, "")]
    best = max(available, key=lambda row: float(row["f1_score"]))
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "best_model.json").write_text(json.dumps({
        "selection_metric": "test F1-score", "model": best["model"],
        "f1_score": float(best["f1_score"]), "accuracy": float(best["accuracy"]),
        "recall": float(best["recall"]),
    }, indent=2), encoding="utf-8")
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    metric_names = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    x = np.arange(len(SUPPORTED_MODELS))
    width = 0.15
    fig, ax = plt.subplots(figsize=(10, 5))
    for idx, metric in enumerate(metric_names):
        values = [float(by_name[name].get(metric, "nan")) for name in SUPPORTED_MODELS]
        ax.bar(x + (idx - 2) * width, values, width, label=metric.replace("_", " "))
    ax.set_xticks(x, SUPPORTED_MODELS)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("PKLot test set model comparison")
    ax.legend(ncols=3)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "model_comparison_metrics.png", dpi=160)
    plt.close(fig)
    print("Model comparison (actual test metrics):")
    for row in table:
        print(" | ".join(str(row[field]) for field in fields))
    print(f"Best by test F1: {best['model']} (F1 {float(best['f1_score']):.4f}, accuracy {float(best['accuracy']):.4f}, recall {float(best['recall']):.4f})")
    print(f"Saved {output} and results/plots/model_comparison_metrics.png")


if __name__ == "__main__":
    main()
