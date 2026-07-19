"""
Evaluate a trained V1 or V2 checkpoint on the held-out chronological test split.

Usage:
    python -m src.evaluate --version v2 --checkpoint checkpoints/V2_best.pth
"""

import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader

from src import config
from src.data.dataset import (
    SolarDataset,
    build_ramp_labels,
    chronological_split,
    create_sequences,
    load_skippd,
)
from src.metrics import format_confusion_matrix, full_report, compute_confusion_matrix, severe_recall
from src.models.architectures import V1Model, V2Model


@torch.no_grad()
def run_inference(model, loader, device):
    y_true, y_pred = [], []
    for images, pv_hist, _, labels in loader:
        images, pv_hist = images.to(device), pv_hist.to(device)
        _, cls_out = model(images, pv_hist)
        preds = torch.argmax(cls_out, dim=1).cpu().numpy()
        y_true.extend(labels.numpy())
        y_pred.extend(preds)
    return np.array(y_true), np.array(y_pred)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=["v1", "v2"], default="v2")
    parser.add_argument("--checkpoint", default=None, help="Path to .pth checkpoint")
    parser.add_argument("--data-path", default=config.DATA_PATH)
    args = parser.parse_args()

    checkpoint = args.checkpoint or (
        config.V1_CHECKPOINT if args.version == "v1" else config.V2_CHECKPOINT
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = (V1Model() if args.version == "v1" else V2Model()).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.eval()

    df = build_ramp_labels(load_skippd(args.data_path))
    _, _, test_df = chronological_split(df)
    imgs, pv_hist, targets, labels = create_sequences(test_df)
    test_loader = DataLoader(SolarDataset(imgs, pv_hist, targets, labels), batch_size=config.BATCH_SIZE)

    y_true, y_pred = run_inference(model, test_loader, device)

    cm = compute_confusion_matrix(y_true, y_pred)
    print(format_confusion_matrix(cm, f"TEST CONFUSION MATRIX ({args.version.upper()})"))
    print("\n" + full_report(y_true, y_pred))
    print(f"\nSevere Recall: {severe_recall(cm):.4f}")


if __name__ == "__main__":
    main()
