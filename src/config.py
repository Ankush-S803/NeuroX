"""Central settings for the whole project. Change values here, not inside other files."""
from pathlib import Path

# Project folders
ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"      # metrics, plots, split CSV
WEIGHTS_DIR = ROOT / "weights"      # saved model files (.pt)

# Dataset (Kaggle: masoudnickparvar/brain-tumor-mri-dataset)
# Folder names exactly as they appear in the dataset.
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
NUM_CLASSES = len(CLASSES)

# Split: 80% train, 20% validation (taken only from the Training folder)
VAL_FRACTION = 0.20
SEED = 42  # fixed seed -> same split every run

# Image sizes
IMG_SIZE_PRETRAINED = 224  # DenseNet-121 expects ~224x224 RGB
IMG_SIZE_SMALL = 128       # small CNN and autoencoder (grayscale, faster)
IMG_SIZE_MLP = 64          # MLP gets a flattened 64x64 image

BATCH_SIZE = 32
NUM_WORKERS = 2

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
