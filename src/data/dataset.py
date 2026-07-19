"""
Data preparation for the Solar PV Ramp Detection task.

Pipeline:
  1. Load the SKIPPD dataset (HuggingFace `datasets` format) and merge the
     train/test splits into a single chronologically-sorted table.
  2. Attach the PV output 10 minutes into the future to every row.
  3. Derive the 3-class ramp label (No-Ramp / Moderate / Severe) from the
     percentage drop in PV output over that horizon.
  4. Build fixed-length (image, PV-history) sequences for the CNN+LSTM model.

This mirrors the original research pipeline (see `notebooks/`) but is
reorganised into reusable, testable functions.
"""

import io

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from src import config

IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize(config.IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize([0.5] * 3, [0.5] * 3),
])


def load_skippd(data_path: str = config.DATA_PATH) -> pd.DataFrame:
    """Load the SKIPPD dataset and return a single chronologically sorted DataFrame."""
    from datasets import load_from_disk

    dataset = load_from_disk(data_path)
    train_df = dataset["train"].to_pandas()
    test_df = dataset["test"].to_pandas()

    df = pd.concat([train_df, test_df], axis=0).reset_index(drop=True)
    df = df.sort_values("time").reset_index(drop=True)
    return df


def ramp_3class(drop: float) -> int:
    """Map a fractional PV drop to a 3-class ramp label.

    0 = No-Ramp   (drop < 5%)
    1 = Moderate  (5% <= drop < 15%)
    2 = Severe    (drop >= 15%)
    """
    if drop < config.RAMP_THRESHOLDS["no_ramp_max"]:
        return 0
    elif drop < config.RAMP_THRESHOLDS["moderate_max"]:
        return 1
    return 2


def build_ramp_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Attach `pv_future`, `drop_pct` and `ramp_3class` columns to a sorted SKIPPD frame."""
    df = df.sort_values("time").reset_index(drop=True)

    horizon = pd.Timedelta(minutes=config.HORIZON_MINUTES)
    df["time_plus_10"] = df["time"] + horizon

    future_df = df[["time", "pv"]].copy()
    future_df.columns = ["time_plus_10", "pv_future"]

    df = df.merge(future_df, on="time_plus_10", how="left")
    df = df.dropna(subset=["pv_future"]).reset_index(drop=True)

    df["drop_pct"] = (df["pv"] - df["pv_future"]) / (df["pv"] + 1e-6)
    df["ramp_3class"] = df["drop_pct"].apply(ramp_3class)

    return df.iloc[: config.DATASET_LIMIT].reset_index(drop=True)


def chronological_split(df: pd.DataFrame, ratios=(0.8, 0.1, 0.1)):
    """80/10/10 chronological train/val/test split (no shuffling — this is a time series)."""
    n = len(df)
    n_train = int(n * ratios[0])
    n_val = int(n * ratios[1])

    train_df = df.iloc[:n_train].reset_index(drop=True)
    val_df = df.iloc[n_train : n_train + n_val].reset_index(drop=True)
    test_df = df.iloc[n_train + n_val :].reset_index(drop=True)
    return train_df, val_df, test_df


def create_sequences(df: pd.DataFrame, window: int = config.WINDOW):
    """Slide a `window`-step lookback over `df` to build (image, pv_history, target, label) tuples."""
    images, pv_hist, targets, labels = [], [], [], []
    for i in range(window, len(df)):
        images.append(df.iloc[i]["image"])
        pv_hist.append(df.iloc[i - window : i]["pv_norm"].values)
        targets.append(df.iloc[i]["pv_future_norm"])
        labels.append(df.iloc[i]["ramp_3class"])
    return images, pv_hist, targets, labels


class SolarDataset(Dataset):
    """PyTorch Dataset pairing a fisheye sky image with its recent PV history.

    Returns:
        image   (3, H, W) normalized tensor
        pv_hist (window,) normalized PV history tensor
        target  scalar normalized future PV value (regression target)
        label   scalar long tensor, ramp class in {0, 1, 2}
    """

    def __init__(self, images, pv_hist, targets, labels, transform=IMAGE_TRANSFORM):
        self.images = images
        self.pv_hist = pv_hist
        self.targets = targets
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_data = self.images[idx]

        if isinstance(img_data, dict):
            img = Image.open(io.BytesIO(img_data["bytes"])).convert("RGB")
        else:
            img = img_data

        img = self.transform(img)

        pv_hist = torch.tensor(self.pv_hist[idx], dtype=torch.float32)
        target = torch.tensor(self.targets[idx], dtype=torch.float32)
        label = torch.tensor(self.labels[idx], dtype=torch.long)

        return img, pv_hist, target, label
