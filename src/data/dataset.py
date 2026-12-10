"""Build Solar PV benchmark examples from exact observation times."""

import io

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from src import config
from src.checkpoint import scale_frame


BENCHMARK_PROTOCOL = "strict_minute_windows_v1"

IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize(config.IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize([0.5] * 3, [0.5] * 3),
])


def load_skippd(data_path: str = config.DATA_PATH) -> pd.DataFrame:
    """Combine the source dataset partitions before making our own time split."""
    from datasets import load_from_disk

    dataset = load_from_disk(data_path)
    train_df = dataset["train"].to_pandas()
    test_df = dataset["test"].to_pandas()

    return pd.concat([train_df, test_df], ignore_index=True)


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


def _examples_from_split(raw):
    """Look up history and target in the same raw split as each forecast."""
    power = pd.to_numeric(raw["pv"], errors="coerce").astype(float)
    times = raw.index
    minute = pd.Timedelta(minutes=1)
    target_times = times + config.HORIZON_MINUTES * minute
    current = power.to_numpy()
    future = power.reindex(target_times).to_numpy()
    history = np.column_stack([
        power.reindex(times - offset * minute).to_numpy()
        for offset in range(config.WINDOW, 0, -1)
    ])

    valid_current = np.isfinite(current) & raw["image"].notna().to_numpy()
    valid_history = np.isfinite(history).all(axis=1)
    valid_future = np.isfinite(future)
    keep = valid_current & valid_history & valid_future
    examples = raw.loc[keep, ["image"]].assign(
        pv=current[keep],
        target_at=target_times[keep],
        pv_future=future[keep],
        pv_history=list(history[keep]),
    )
    drop = (examples["pv"] - examples["pv_future"]) / (examples["pv"] + 1e-6)
    examples["ramp_3class"] = drop.map(ramp_3class).astype(int)

    # Reasons overlap: one candidate can be missing several observations.
    audit = {
        "first_raw_at": times[0].isoformat() if len(times) else None,
        "last_raw_at": times[-1].isoformat() if len(times) else None,
        "raw_rows": len(raw),
        "accepted": len(examples),
        "rejected": int((~keep).sum()),
        "invalid_current_pv_or_missing_image": int((~valid_current).sum()),
        "invalid_or_missing_history": int((~valid_history).sum()),
        "invalid_or_missing_target": int((~valid_future).sum()),
    }
    return examples, audit


def benchmark_splits(frame):
    """Split raw observations 80/10/10 before using any future value."""
    raw = frame.assign(time=pd.to_datetime(frame["time"], utc=True)).set_index("time")
    if raw.index.hasnans:
        raise ValueError("Missing observation timestamp in the benchmark data.")
    if not raw.index.is_unique:
        raise ValueError("Duplicate observation timestamps in the benchmark data.")
    raw = raw.sort_index().iloc[:config.DATASET_LIMIT]
    n_train, n_val = int(len(raw) * 0.8), int(len(raw) * 0.1)
    splits, audit = {}, {}
    for name, part in (
        ("train", raw.iloc[:n_train]),
        ("val", raw.iloc[n_train:n_train + n_val]),
        ("test", raw.iloc[n_train + n_val:]),
    ):
        splits[name], audit[name] = _examples_from_split(part)
    return splits, audit


def benchmark_dataset(examples, scaling):
    """Apply training-time scaling to the eligible examples."""
    frame = scale_frame(examples, scaling)
    history = np.stack(frame["pv_history"].to_numpy())
    history = (history - scaling["mean_pv"]) / scaling["std_pv"]
    return SolarDataset(
        frame["image"].tolist(), history,
        frame["pv_future_norm"].to_numpy(), frame["ramp_3class"].to_numpy(),
    )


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
