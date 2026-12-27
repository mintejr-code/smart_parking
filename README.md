# PKLot Smart Parking Classification

This project converts annotated PKLot parking-lot scenes into individual parking-space crops, then trains and compares a custom CNN, MobileNetV2, and ResNet50 for binary occupancy classification.

## Research objective

Compare three image classifiers on the same fixed train, validation, and independent test partitions. Occupied is encoded as class `1`; vacant is class `0`. The selected comparison metric is test F1-score, with accuracy and recall also reported.

## Dataset and annotations

The local FiftyOne export contains 12,416 full-scene images. `samples.json` stores image paths relative to `dataset/PKLot`, parking-lot identity (`source`), weather, date, timestamp, and `parking_spaces.polylines`. A parking-space polyline contains normalized polygon points and `occupancy_status` (`occupied`, `not occupied`, or `unknown`). The cropper perspective-rectifies the four-point polygons; unknown or malformed annotations are logged and excluded.

Splits group all scenes by parking-lot identity and acquisition date. This keeps repeated views from the same lot/date together. The split builder balances class and crop counts where possible and errors if any split cannot contain both classes; it never falls back to image-level random splitting. The prepared manifest records the exact split and source group for each crop.

## Project layout

```text
config.py                 Shared paths and experiment settings
inspect_pklot.py          Read-only FiftyOne dataset inspection
prepare_pklot.py          Polygon crop, label, and group split pipeline
train.py                  CNN / MobileNetV2 / ResNet50 training
evaluate.py               Test metrics, reports, confusion matrices, ROC
compare_models.py         Comparison table and charts from evaluation output
dataset/PKLot/            Original local dataset (excluded from Git)
processed_dataset/        Generated crops and manifest (excluded from Git)
models/                   Best and final Keras models (excluded from Git)
results/                  Reports and plots
logs/                     Training histories and epoch logs
```

## Installation (Ubuntu)

Use Python 3.14 for the pinned TensorFlow version in `requirements.txt`:

```bash
cd smart_parking
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

TensorFlow 2.22.0 publishes Linux Python 3.14 wheels. GPU availability depends on the installed NVIDIA driver and CUDA support; CPU execution works without a GPU.

## Inspect and prepare

Run inspection first. It checks metadata, actual sample fields, image paths, occupancy status counts, and malformed records without modifying the source dataset.

```bash
python inspect_pklot.py
```

Then create crops and the date/lot grouped split:

```bash
python prepare_pklot.py
```

Outputs are written beneath `processed_dataset/{train,validation,test}/{vacant,occupied}/`. `processed_dataset/manifest.csv` maps every crop to its source image, parking-space ID, weather, date, and split. Errors are listed in `results/reports/preparation_errors.csv`; split statistics are in `results/reports/prepared_dataset.json`.

## Train

```bash
python train.py --model cnn
python train.py --model mobilenetv2
python train.py --model resnet50
python train.py --model all
```

Each run uses the same crop size, batch size, fixed seed, and augmentation policy. CNN inputs are scaled to `[0, 1]`; MobileNetV2 inputs are scaled to `[-1, 1]`; ResNet50 inputs use RGB-to-BGR conversion and ImageNet mean subtraction exactly once. The pretrained models train a frozen-backbone head, then fine-tune their final layers while keeping batch normalization frozen. Training reads train and validation only. Best and final models are stored under `models/`; histories and elapsed times are stored under `logs/`.

Change paths, image dimensions, batch size, seed, epochs, learning rates, and split proportions in `config.py`.

## Evaluate and compare

```bash
python evaluate.py --model all
python compare_models.py
```

Evaluation uses the held-out test split and probability threshold `0.5`. It reports accuracy, precision, recall/sensitivity, specificity, F1-score, ROC-AUC, and the confusion matrix. It saves classification reports, CSV metrics, confusion matrix images, and ROC plots in `results/`. Comparison reads those real evaluation outputs and writes `results/model_comparison.csv`, a metrics chart, and `results/reports/best_model.json`; no metrics are hardcoded.

## Metrics

- **Accuracy:** fraction of all crops classified correctly.
- **Precision:** among crops predicted occupied, fraction truly occupied.
- **Recall / sensitivity:** among occupied crops, fraction detected as occupied.
- **Specificity:** among vacant crops, fraction detected as vacant.
- **F1-score:** harmonic mean of occupied-class precision and recall.
- **ROC-AUC:** area under the occupied-class receiver operating characteristic curve.

## Troubleshooting

- `samples.json` or images missing: restore the local FiftyOne export and keep paths under `dataset/PKLot`; no dataset is downloaded by these scripts.
- Unknown labels and invalid polygons: inspect `results/reports/preparation_errors.csv`. The script records errors rather than assigning guessed labels.
- A split lacks a class: inspect `results/reports/prepared_dataset.json` and the lot/date distribution. The pipeline stops rather than introducing leakage with a random image split.
- Out of memory during training: lower `BATCH_SIZE` in `config.py` and rerun the selected model.
- TensorFlow import or wheel error: verify the active interpreter with `python --version` and install from the project virtual environment.
- `compare_models.py` reports missing metrics: first complete training and run `python evaluate.py --model all`.

The scripts do not claim model performance until training and test evaluation have actually run.
