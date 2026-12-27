#!/usr/bin/env python3
"""Evaluate saved classifiers on the independent test split."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score, roc_curve,
)

from config import (
    BATCH_SIZE, CLASS_NAMES, CONFUSION_DIR, IMAGE_SIZE, LOG_DIR, MODELS_DIR, PLOTS_DIR,
    PROCESSED_DIR, REPORTS_DIR, RESULTS_DIR, SUPPORTED_MODELS,
)


class ResNetPreprocess(tf.keras.layers.Layer):
    """Serializable RGB-to-BGR and ImageNet mean preprocessing for ResNet50."""
    def call(self, images: tf.Tensor) -> tf.Tensor:
        return tf.reverse(images, axis=[-1]) - tf.constant([103.939, 116.779, 123.68], dtype=images.dtype)


def load_test() -> tf.data.Dataset:
    dataset = tf.keras.utils.image_dataset_from_directory(
        PROCESSED_DIR / "test", image_size=IMAGE_SIZE, batch_size=BATCH_SIZE,
        label_mode="binary", class_names=list(CLASS_NAMES), shuffle=False,
    )
    return dataset.prefetch(tf.data.AUTOTUNE)


def evaluate_one(name: str, dataset: tf.data.Dataset) -> dict[str, float | str]:
    model_path = MODELS_DIR / f"{name}_best.keras"
    if not model_path.is_file():
        raise FileNotFoundError(f"Best model not found: {model_path}. Train {name} first.")
    model = tf.keras.models.load_model(model_path, custom_objects={"ResNetPreprocess": ResNetPreprocess})
    y_true = np.concatenate([labels.numpy().reshape(-1) for _, labels in dataset]).astype(int)
    probabilities = model.predict(dataset, verbose=1).reshape(-1)
    y_pred = (probabilities >= 0.5).astype(int)
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    specificity = float(tn / (tn + fp)) if tn + fp else 0.0
    metrics: dict[str, float | str] = {
        "model": name,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "sensitivity": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": specificity,
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)) if len(np.unique(y_true)) == 2 else float("nan"),
        "threshold": 0.5,
        "test_samples": int(len(y_true)),
    }
    training_file = LOG_DIR / f"{name}_training.json"
    if training_file.is_file():
        metrics["training_seconds"] = float(json.loads(training_file.read_text(encoding="utf-8"))["training_seconds"])
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    CONFUSION_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / f"{name}_classification_report.txt").write_text(
        classification_report(y_true, y_pred, labels=[0, 1], target_names=list(CLASS_NAMES), zero_division=0),
        encoding="utf-8",
    )
    np.savetxt(CONFUSION_DIR / f"{name}_confusion_matrix.csv", matrix, fmt="%d", delimiter=",")
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(matrix, cmap="Blues")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
           xlabel="Predicted label", ylabel="True label", title=f"{name} confusion matrix")
    for (row, col), value in np.ndenumerate(matrix):
        ax.text(col, row, str(value), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(CONFUSION_DIR / f"{name}_confusion_matrix.png", dpi=160)
    plt.close(fig)
    if len(np.unique(y_true)) == 2:
        fpr, tpr, _ = roc_curve(y_true, probabilities)
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(fpr, tpr, label=f"AUC = {metrics['roc_auc']:.4f}")
        ax.plot([0, 1], [0, 1], "--", color="gray")
        ax.set(xlabel="False positive rate", ylabel="True positive rate", title=f"{name} ROC curve")
        ax.legend(loc="lower right")
        fig.tight_layout()
        fig.savefig(PLOTS_DIR / f"{name}_roc.png", dpi=160)
        plt.close(fig)
    (REPORTS_DIR / f"{name}_evaluation.json").write_text(json.dumps(metrics, indent=2, allow_nan=True), encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=[*SUPPORTED_MODELS, "all"], default="all")
    args = parser.parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    selected = SUPPORTED_MODELS if args.model == "all" else (args.model,)
    dataset = load_test()
    rows = [evaluate_one(name, dataset) for name in selected]
    output = RESULTS_DIR / "evaluation_results.csv"
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved test-set metrics to {output}")
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
