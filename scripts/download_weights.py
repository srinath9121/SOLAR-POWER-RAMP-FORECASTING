"""
Download the pretrained V2 weights from the HuggingFace Hub and load them
into a V2Model, ready for inference.

Usage:
    python scripts/download_weights.py
    python scripts/download_weights.py --dest checkpoints/V2_best.pth
"""

import argparse
import os
import sys

# allow running as `python scripts/download_weights.py` from repo root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from huggingface_hub import hf_hub_download

from src import config
from src.models.architectures import V2Model


def download(dest: str = config.V2_CHECKPOINT, filename: str = "best_v2_model.pth") -> str:
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    path = hf_hub_download(repo_id=config.HF_MODEL_REPO, filename=filename)
    if os.path.abspath(path) != os.path.abspath(dest):
        import shutil

        shutil.copy(path, dest)
    print(f"Weights saved to: {dest}")
    return dest


def load_model(weights_path: str, device: str = "cpu") -> V2Model:
    model = V2Model().to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", default=config.V2_CHECKPOINT)
    parser.add_argument("--filename", default="best_v2_model.pth",
                         help="Filename of the weights file in the HF repo")
    args = parser.parse_args()

    weights_path = download(args.dest, args.filename)
    model = load_model(weights_path)
    print(f"Loaded {model.__class__.__name__} with {sum(p.numel() for p in model.parameters()):,} parameters.")
    print("Model ready for inference.")
