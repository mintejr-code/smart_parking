#!/usr/bin/env python3
"""Train the CNN, MobileNetV2, and ResNet50 occupancy classifiers."""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime, timezone

import tensorflow as tf

from config import (
    BATCH_SIZE, CLASS_NAMES, EPOCHS, FINE_TUNE_LAYERS, FINE_TUNE_LEARNING_RATE,
    HEAD_EPOCHS, IMAGE_SIZE, LEARNING_RATE, LOG_DIR, MODELS_DIR, PROCESSED_DIR,
    RANDOM_SEED, SUPPORTED_MODELS, TEST_RATIO, TRAIN_RATIO, VALIDATION_RATIO,
)


def set_reproducibility() -> None:
    tf.keras.utils.set_random_seed(RANDOM_SEED)
    try:
        tf.config.experimental.enable_op_determinism()
    except (AttributeError, RuntimeError):
        pass


def load_datasets() -> tuple[tf.data.Dataset, tf.data.Dataset]:
    """Load train and validation only; test data is never passed to fit()."""
    kwargs = dict(
        image_size=IMAGE_SIZE, batch_size=BATCH_SIZE, label_mode="binary",
        class_names=list(CLASS_NAMES), seed=RANDOM_SEED,
    )
    train = tf.keras.utils.image_dataset_from_directory(PROCESSED_DIR / "train", shuffle=True, **kwargs)
    validation = tf.keras.utils.image_dataset_from_directory(PROCESSED_DIR / "validation", shuffle=False, **kwargs)
    options = tf.data.Options()
    options.experimental_deterministic = True
    autotune = tf.data.AUTOTUNE
    return (train.with_options(options).prefetch(autotune), validation.with_options(options).prefetch(autotune))


def augmentation() -> tf.keras.Sequential:
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal", seed=RANDOM_SEED),
        tf.keras.layers.RandomRotation(0.035, fill_mode="reflect", seed=RANDOM_SEED + 1),
        tf.keras.layers.RandomZoom(0.08, fill_mode="reflect", seed=RANDOM_SEED + 2),
        tf.keras.layers.RandomContrast(0.12, seed=RANDOM_SEED + 3),
    ], name="training_augmentation")


def build_model(model_name: str) -> tuple[tf.keras.Model, tf.keras.Model | None]:
    inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3), name="parking_space_rgb")
    x = augmentation()(inputs)
    if model_name == "cnn":
        x = tf.keras.layers.Rescaling(1.0 / 255.0, name="scale_0_1")(x)
        for filters in (32, 64, 128):
            x = tf.keras.layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
            x = tf.keras.layers.BatchNormalization()(x)
            x = tf.keras.layers.Activation("relu")(x)
            x = tf.keras.layers.MaxPooling2D()(x)
        x = tf.keras.layers.Conv2D(256, 3, padding="same", use_bias=False)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation("relu")(x)
        x = tf.keras.layers.GlobalAveragePooling2D()(x)
        x = tf.keras.layers.Dense(128, activation="relu")(x)
        x = tf.keras.layers.Dropout(0.35)(x)
        return tf.keras.Model(inputs, tf.keras.layers.Dense(1, activation="sigmoid")(x), name="custom_cnn"), None

    if model_name == "mobilenetv2":
        backbone = tf.keras.applications.MobileNetV2(
            include_top=False, weights="imagenet", input_shape=(*IMAGE_SIZE, 3),
        )
        x = tf.keras.layers.Rescaling(1.0 / 127.5, offset=-1.0, name="mobilenetv2_preprocess")(x)
    elif model_name == "resnet50":
        backbone = tf.keras.applications.ResNet50(
            include_top=False, weights="imagenet", input_shape=(*IMAGE_SIZE, 3),
        )
        # Equivalent to ResNet50 preprocess_input: RGB->BGR, then ImageNet mean subtraction.
        class ResNetPreprocess(tf.keras.layers.Layer):
            def call(self, images: tf.Tensor) -> tf.Tensor:
                bgr = tf.reverse(images, axis=[-1])
                return bgr - tf.constant([103.939, 116.779, 123.68], dtype=images.dtype)
        x = ResNetPreprocess(name="resnet50_preprocess")(x)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    backbone.trainable = False
    x = backbone(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.30)(x)
    output = tf.keras.layers.Dense(1, activation="sigmoid", name="occupied_probability")(x)
    return tf.keras.Model(inputs, output, name=model_name), backbone


def compile_model(model: tf.keras.Model, learning_rate: float) -> None:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate),
        loss="binary_crossentropy",
        metrics=[tf.keras.metrics.BinaryAccuracy(name="accuracy"), tf.keras.metrics.Precision(name="precision"), tf.keras.metrics.Recall(name="recall"), tf.keras.metrics.AUC(name="auc")],
    )


def callbacks_for(name: str, stage: str) -> list[tf.keras.callbacks.Callback]:
    target = MODELS_DIR / f"{name}_{stage}_best.keras"
    return [
        tf.keras.callbacks.ModelCheckpoint(target, monitor="val_loss", save_best_only=True, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.25, patience=2, min_lr=1e-7, verbose=1),
        tf.keras.callbacks.CSVLogger(LOG_DIR / f"{name}_{stage}_epochs.csv"),
    ]


def train_one(name: str, train_ds: tf.data.Dataset, validation_ds: tf.data.Dataset) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    model, backbone = build_model(name)
    started = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    histories: dict[str, dict[str, list[float]]] = {}
    compile_model(model, LEARNING_RATE)
    try:
        head_epochs = EPOCHS if name == "cnn" else min(HEAD_EPOCHS, EPOCHS)
        history = model.fit(train_ds, validation_data=validation_ds, epochs=head_epochs, callbacks=callbacks_for(name, "head"), verbose=1)
        histories["head"] = {key: [float(v) for v in values] for key, values in history.history.items()}
        best_weights = model.get_weights()
        best_validation_loss = min(history.history["val_loss"])
        if backbone is not None and EPOCHS > head_epochs:
            backbone.trainable = True
            cutoff = max(0, len(backbone.layers) - FINE_TUNE_LAYERS)
            for layer in backbone.layers[:cutoff]:
                layer.trainable = False
            for layer in backbone.layers:
                if isinstance(layer, tf.keras.layers.BatchNormalization):
                    layer.trainable = False
            compile_model(model, FINE_TUNE_LEARNING_RATE)
            history = model.fit(
                train_ds, validation_data=validation_ds, initial_epoch=head_epochs, epochs=EPOCHS,
                callbacks=callbacks_for(name, "finetune"), verbose=1,
            )
            histories["fine_tune"] = {key: [float(v) for v in values] for key, values in history.history.items()}
            fine_tune_loss = min(history.history["val_loss"])
            if fine_tune_loss < best_validation_loss:
                best_weights = model.get_weights()
                best_validation_loss = fine_tune_loss
        model.set_weights(best_weights)
        model.save(MODELS_DIR / f"{name}_best.keras")
        elapsed = time.perf_counter() - started
        model.save(MODELS_DIR / f"{name}_final.keras")
        (LOG_DIR / f"{name}_history.json").write_text(json.dumps(histories, indent=2), encoding="utf-8")
        info = {
            "model": name, "started_utc": started_utc,
            "training_seconds": elapsed, "image_size": list(IMAGE_SIZE), "batch_size": BATCH_SIZE,
            "class_names": list(CLASS_NAMES), "random_seed": RANDOM_SEED,
            "split_ratios": {"train": TRAIN_RATIO, "validation": VALIDATION_RATIO, "test": TEST_RATIO},
            "head_learning_rate": LEARNING_RATE, "fine_tune_learning_rate": FINE_TUNE_LEARNING_RATE,
            "preprocessing": {"cnn": "RGB / 255", "mobilenetv2": "RGB / 127.5 - 1", "resnet50": "RGB->BGR then ImageNet mean subtraction"}[name],
            "epochs_configured": EPOCHS,
        }
        (LOG_DIR / f"{name}_training.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        print(f"Finished {name} in {elapsed / 60:.1f} minutes; saved final and best models")
    except tf.errors.ResourceExhaustedError as exc:
        logging.exception("TensorFlow ran out of memory while training %s", name)
        raise RuntimeError("Training ran out of memory. Reduce BATCH_SIZE in config.py and rerun this model.") from exc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=[*SUPPORTED_MODELS, "all"], default="all")
    args = parser.parse_args()
    set_reproducibility()
    train_ds, validation_ds = load_datasets()
    selected = SUPPORTED_MODELS if args.model == "all" else (args.model,)
    for name in selected:
        print(f"\n=== Training {name} ===")
        train_one(name, train_ds, validation_ds)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
