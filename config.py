"""Central configuration for the PKLot occupancy experiments."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
DATASET_DIR = ROOT_DIR / "dataset"
PKLOT_DIR = DATASET_DIR / "PKLot"
SAMPLES_FILE = PKLOT_DIR / "samples.json"
PROCESSED_DIR = ROOT_DIR / "processed_dataset"
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"
PLOTS_DIR = RESULTS_DIR / "plots"
CONFUSION_DIR = RESULTS_DIR / "confusion_matrices"
REPORTS_DIR = RESULTS_DIR / "reports"
LOG_DIR = ROOT_DIR / "logs"

IMAGE_SIZE = (160, 160)  # height, width; fixed across all architectures
BATCH_SIZE = 32
RANDOM_SEED = 42
EPOCHS = 20                 # maximum epochs for each training stage
HEAD_EPOCHS = 10
LEARNING_RATE = 1e-3
FINE_TUNE_LEARNING_RATE = 1e-5
FINE_TUNE_LAYERS = 40
NUM_CLASSES = 2
# Keras directory labels use this order: vacant=0, occupied=1.
CLASS_NAMES = ("vacant", "occupied")
TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15
SUPPORTED_MODELS = ("cnn", "mobilenetv2", "resnet50")


def ensure_output_dirs() -> None:
    """Create project output directories without touching source data."""
    for path in (PROCESSED_DIR, MODELS_DIR, PLOTS_DIR, CONFUSION_DIR, REPORTS_DIR, LOG_DIR):
        path.mkdir(parents=True, exist_ok=True)
