"""
Central configuration for the Solar PV Ramp Detection pipeline.

All hyperparameters, paths and constants used across data preparation,
training and evaluation live here so that `train.py`, `evaluate.py` and
the dataset module stay in sync.
"""

import os

# ------------------------------------------------------------------
# Paths
# ------------------------------------------------------------------
DATA_PATH = os.environ.get(
    "SKIPPD_DATA_PATH",
    "data/raw/My_SKIPPD_Data",  # local mount point for the SKIPPD dataset
)
CHECKPOINT_DIR = "checkpoints"
V1_CHECKPOINT = os.path.join(CHECKPOINT_DIR, "V1_best.pth")
V2_CHECKPOINT = os.path.join(CHECKPOINT_DIR, "V2_best.pth")

# HuggingFace Hub repo hosting the trained weights
HF_CHECKPOINT_REPO = "srinath44/solar-ramp-unseen1"
HF_CHECKPOINT_REVISION = "a25c7d6e1f58ac34be88e7e0ecf031f1d12deff7"
HF_CHECKPOINT_FILENAME = "V2_checkpoint.pt"
HF_CHECKPOINT_SHA256 = "550e23a6e1f8c9bed637fa365840c5881fd4368c7a5b075e503fdcb4d6aee051"
PUBLISHED_V2_CHECKPOINT = os.path.join(CHECKPOINT_DIR, HF_CHECKPOINT_FILENAME)

# ------------------------------------------------------------------
# Data / windowing
# ------------------------------------------------------------------
WINDOW = 10            # exact preceding PV minutes fed to the LSTM
HORIZON_MINUTES = 10    # forecast horizon (t + 10 minutes)
IMAGE_SIZE = (64, 64)   # fisheye sky-image resolution fed to the CNN
DATASET_LIMIT = 180_000  # first N chronological raw rows for the strict benchmark

# Ramp classification thresholds (drop in PV output over the horizon)
RAMP_THRESHOLDS = {
    "no_ramp_max": 0.05,     # drop < 5%   -> class 0 (No-Ramp)
    "moderate_max": 0.15,    # drop < 15%  -> class 1 (Moderate)
    # drop >= 15%                          -> class 2 (Severe)
}
CLASS_NAMES = ["No-Ramp", "Moderate", "Severe"]

# ------------------------------------------------------------------
# Training
# ------------------------------------------------------------------
SEED = 42
BATCH_SIZE = 64
NUM_WORKERS = 2

V1_LR = 1e-4
V1_EPOCHS = 30
V1_PATIENCE = 7

V2_LR = 1e-4
V2_WEIGHT_DECAY = 1e-5
V2_EPOCHS = 30
V2_PATIENCE = 7
V2_MIN_DELTA = 1e-3
V2_LAMBDA_PHYSICS = 0.05   # weight of the physics-boundary penalty
V2_SEVERE_WEIGHT_BUMP = 1.5  # extra up-weighting applied to the Severe class

EARLY_STOP_MIN_DELTA = 1e-3
