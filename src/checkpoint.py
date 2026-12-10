"""Read model weights and the PV scaling from known checkpoints."""

from contextlib import nullcontext
from hashlib import file_digest
from math import isfinite

import numpy as np
import torch

from src import config


SCALING_KEYS = ("mean_pv", "std_pv", "mean_future", "std_future")


def sha256_file(path):
    with open(path, "rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_checkpoint(path):
    """Load tensors without enabling unrestricted pickle deserialization."""
    digest = sha256_file(path)
    scope = nullcontext()
    if digest == config.HF_CHECKPOINT_SHA256:
        # The original public checkpoint stores a few NumPy numeric scalars.
        # Allow their constructors for this exact, pinned artifact only.
        core = np._core if hasattr(np, "_core") else np.core
        scope = torch.serialization.safe_globals([
            (core.multiarray.scalar, "numpy._core.multiarray.scalar"),
            np.dtype,
            type(np.dtype("float32")),
            type(np.dtype("float64")),
        ])
    with scope:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("Expected a weights dictionary or a checkpoint with model_state_dict.")
    if "model_state_dict" in payload:
        return payload["model_state_dict"], payload, digest
    return payload, {}, digest


def pv_scaling(metadata, train_frame=None):
    present = [key for key in SCALING_KEYS if key in metadata]
    if len(present) == len(SCALING_KEYS):
        scaling = {key: float(metadata[key]) for key in SCALING_KEYS}
    elif present:
        raise ValueError("Checkpoint has incomplete PV scaling metadata.")
    elif train_frame is not None:
        scaling = {
            "mean_pv": float(train_frame["pv"].mean()),
            "std_pv": float(train_frame["pv"].std()),
            "mean_future": float(train_frame["pv_future"].mean()),
            "std_future": float(train_frame["pv_future"].std()),
        }
    else:
        raise ValueError("Evaluation requires a checkpoint with saved PV scaling.")
    if not all(isfinite(value) for value in scaling.values()):
        raise ValueError("PV scaling must be finite.")
    if scaling["std_pv"] <= 0 or scaling["std_future"] <= 0:
        raise ValueError("PV scaling standard deviations must be positive.")
    return scaling


def scale_frame(frame, scaling):
    return frame.assign(
        pv_norm=(frame["pv"] - scaling["mean_pv"]) / scaling["std_pv"],
        pv_future_norm=(
            (frame["pv_future"] - scaling["mean_future"]) / scaling["std_future"]
        ),
    )
