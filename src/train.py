"""
Train the V1 (baseline) or V2 (safety-first) Solar PV ramp detection model.

Usage:
    python -m src.train --version v2 --epochs 30
    python -m src.train --version v1 --epochs 30 --data-path /path/to/My_SKIPPD_Data

This reproduces the training procedure used for the results reported in
README.md / docs/RESULTS.md: chronological 80/10/10 split, AMP mixed
precision, early stopping on validation loss, and (for V2) class-balanced,
physics-constrained multi-task loss.
"""

import argparse
import os
import random

import numpy as np
import torch
from sklearn.utils.class_weight import compute_class_weight
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

from src import config
from src.data.dataset import (
    SolarDataset,
    build_ramp_labels,
    chronological_split,
    create_sequences,
    load_skippd,
)
from src.checkpoint import pv_scaling, scale_frame
from src.models.architectures import V1Model, V2Model, V2Loss


def set_seed(seed: int = config.SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def prepare_loaders(data_path: str):
    df = load_skippd(data_path)
    df = build_ramp_labels(df)

    train_df, val_df, test_df = chronological_split(df)
    scaling = pv_scaling({}, train_df)
    train_df, val_df, test_df = (
        scale_frame(frame, scaling) for frame in (train_df, val_df, test_df)
    )

    loaders = {}
    for name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        imgs, pv_hist, targets, labels = create_sequences(split_df)
        dataset = SolarDataset(imgs, pv_hist, targets, labels)
        loaders[name] = DataLoader(
            dataset,
            batch_size=config.BATCH_SIZE,
            shuffle=(name == "train"),
            num_workers=config.NUM_WORKERS if name == "train" else 0,
            pin_memory=(name == "train"),
        )
    return loaders


def train_v1(loaders, device, epochs: int):
    model = V1Model().to(device)
    mse_loss, ce_loss = torch.nn.MSELoss(), torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.V1_LR)
    scaler = GradScaler("cuda" if device.type == "cuda" else "cpu")

    best_val_loss, epochs_no_improve = float("inf"), 0
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for images, pv_hist, targets, labels in tqdm(loaders["train"], desc=f"[V1] Epoch {epoch + 1}/{epochs}"):
            images, pv_hist = images.to(device), pv_hist.to(device)
            targets, labels = targets.to(device), labels.to(device)

            optimizer.zero_grad()
            with autocast(device.type):
                reg_out, cls_out = model(images, pv_hist)
                loss = mse_loss(reg_out, targets) + ce_loss(cls_out, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item()
        train_loss /= len(loaders["train"])

        val_loss = evaluate_loss_v1(model, loaders["val"], device, mse_loss, ce_loss)
        print(f"Epoch {epoch + 1} | Train: {train_loss:.4f} | Val: {val_loss:.4f}")

        if val_loss < best_val_loss - config.EARLY_STOP_MIN_DELTA:
            best_val_loss, epochs_no_improve = val_loss, 0
            torch.save(model.state_dict(), config.V1_CHECKPOINT)
            print(f"  checkpoint saved -> {config.V1_CHECKPOINT}")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= config.V1_PATIENCE:
                print("Early stopping.")
                break
    return model


@torch.no_grad()
def evaluate_loss_v1(model, loader, device, mse_loss, ce_loss):
    model.eval()
    total = 0.0
    for images, pv_hist, targets, labels in loader:
        images, pv_hist = images.to(device), pv_hist.to(device)
        targets, labels = targets.to(device), labels.to(device)
        reg_out, cls_out = model(images, pv_hist)
        total += (mse_loss(reg_out, targets) + ce_loss(cls_out, labels)).item()
    return total / len(loader)


def train_v2(loaders, device, epochs: int):
    train_labels = np.concatenate(
        [labels.numpy() for _, _, _, labels in loaders["train"]]
    )
    class_weights = torch.tensor(
        compute_class_weight("balanced", classes=np.unique(train_labels), y=train_labels),
        dtype=torch.float32,
    )
    class_weights[2] *= config.V2_SEVERE_WEIGHT_BUMP  # extra boost on Severe

    model = V2Model().to(device)
    criterion = V2Loss(class_weights, lambda_physics=config.V2_LAMBDA_PHYSICS, device=device.type)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.V2_LR, weight_decay=config.V2_WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)
    scaler = GradScaler("cuda" if device.type == "cuda" else "cpu")

    best_val_loss, epochs_no_improve = float("inf"), 0
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for images, pv_hist, targets, labels in tqdm(loaders["train"], desc=f"[V2] Epoch {epoch + 1}/{epochs}"):
            images, pv_hist = images.to(device), pv_hist.to(device)
            targets, labels = targets.to(device), labels.to(device)

            optimizer.zero_grad()
            with autocast(device.type):
                reg_out, cls_out = model(images, pv_hist)
                loss = criterion(reg_out, targets, cls_out, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item()
        train_loss /= len(loaders["train"])

        val_loss = evaluate_loss_v2(model, loaders["val"], device, criterion)
        scheduler.step(val_loss)
        print(f"Epoch {epoch + 1} | Train: {train_loss:.4f} | Val: {val_loss:.4f}")

        if val_loss < best_val_loss - config.V2_MIN_DELTA:
            best_val_loss, epochs_no_improve = val_loss, 0
            torch.save(model.state_dict(), config.V2_CHECKPOINT)
            print(f"  checkpoint saved -> {config.V2_CHECKPOINT}")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= config.V2_PATIENCE:
                print("Early stopping.")
                break
    return model


@torch.no_grad()
def evaluate_loss_v2(model, loader, device, criterion):
    model.eval()
    total = 0.0
    for images, pv_hist, targets, labels in loader:
        images, pv_hist = images.to(device), pv_hist.to(device)
        targets, labels = targets.to(device), labels.to(device)
        reg_out, cls_out = model(images, pv_hist)
        total += criterion(reg_out, targets, cls_out, labels).item()
    return total / len(loader)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=["v1", "v2"], default="v2")
    parser.add_argument("--epochs", type=int, default=config.V2_EPOCHS)
    parser.add_argument("--data-path", default=config.DATA_PATH)
    args = parser.parse_args()

    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    loaders = prepare_loaders(args.data_path)

    if args.version == "v1":
        train_v1(loaders, device, args.epochs)
    else:
        train_v2(loaders, device, args.epochs)


if __name__ == "__main__":
    main()
