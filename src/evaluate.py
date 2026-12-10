"""Evaluate a checkpoint on SKIPPD or replay one recorded case on a CPU."""

import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader

from src import config
from src.checkpoint import pv_scaling, read_checkpoint, scale_frame
from src.data.dataset import (
    IMAGE_TRANSFORM,
    SolarDataset,
    build_ramp_labels,
    chronological_split,
    create_sequences,
    load_skippd,
    ramp_3class,
)
from src.metrics import compute_confusion_matrix, format_confusion_matrix, full_report
from src.models.architectures import V1Model, V2Model


def classify(probs, severe_threshold=None):
    labels = probs.argmax(dim=-1)
    if severe_threshold is not None:
        labels = torch.where(probs[..., 2] > severe_threshold, 2, labels)
    return labels


def resolve_threshold(args, metadata):
    if args.argmax:
        return None
    threshold = args.severe_threshold
    if threshold is None:
        threshold = metadata.get("confidence_threshold")
    if threshold is not None:
        threshold = float(threshold)
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("Severe threshold must be between 0 and 1.")
    return threshold


@torch.inference_mode()
def run_inference(model, loader, device, severe_threshold=None):
    y_true, y_pred = [], []
    for images, pv_hist, _, labels in loader:
        _, logits = model(images.to(device), pv_hist.to(device))
        y_pred.extend(classify(logits.softmax(dim=-1), severe_threshold).cpu().tolist())
        y_true.extend(labels.tolist())
    return y_true, y_pred


def severe_counts(cm):
    hits = int(cm[2, 2])
    actual = int(cm[2].sum())
    warnings = int(cm[:, 2].sum())
    return {
        "severe_caught": hits,
        "severe_missed": actual - hits,
        "false_severe_warnings": warnings - hits,
        "severe_recall": hits / actual if actual else None,
        "severe_precision": hits / warnings if warnings else None,
    }


@torch.inference_mode()
def replay_case(model, case_path, scaling, threshold, device):
    case = json.loads(case_path.read_text(encoding="utf-8"))
    forecast_at = datetime.fromisoformat(case["forecast_at"])
    observed_at = datetime.fromisoformat(case["observed_at"])
    if forecast_at.utcoffset() is None or observed_at.utcoffset() is None:
        raise ValueError("Replay timestamps must include a time zone.")
    if observed_at - forecast_at != timedelta(minutes=config.HORIZON_MINUTES):
        raise ValueError("The observed reading must be exactly 10 minutes after forecast time.")
    history = case["history"]
    expected = [forecast_at - timedelta(minutes=offset) for offset in range(config.WINDOW, 0, -1)]
    if [datetime.fromisoformat(row["at"]) for row in history] != expected:
        raise ValueError("Replay requires the ten actual minute readings before forecast time.")

    # Never feed the case's future measurement into the model.
    with Image.open(case_path.parent / case["image"]) as image:
        img = IMAGE_TRANSFORM(image.convert("RGB")).unsqueeze(0).to(device)
    pv_history = torch.tensor([[float(row["kw"]) for row in history]], device=device)
    pv_history = (pv_history - scaling["mean_pv"]) / scaling["std_pv"]
    reg, logits = model(img, pv_history)
    probs = logits.softmax(dim=-1)
    predicted = int(classify(probs, threshold).item())
    forecast_kw = float(reg.item() * scaling["std_future"] + scaling["mean_future"])
    actual_now = float(case["current_kw"])
    actual_future = float(case["observed_kw"])
    drop = (actual_now - actual_future) / (actual_now + 1e-6)
    actual = ramp_3class(drop)

    outcomes = {
        (True, True): "Severe drop caught",
        (False, True): "Severe drop missed",
        (True, False): "False severe warning",
        (False, False): "No severe drop or warning",
    }
    return {
        "case_id": case["id"],
        "source": case["source"],
        "forecast_at": case["forecast_at"],
        "observed_at": case["observed_at"],
        "current_kw": actual_now,
        "forecast_kw": round(forecast_kw, 6),
        "observed_kw": actual_future,
        "observed_drop_percent": round(100 * drop, 6),
        "predicted_class": config.CLASS_NAMES[predicted],
        "observed_class": config.CLASS_NAMES[actual],
        "severe_score": round(float(probs[0, 2]), 6),
        "outcome": outcomes[(predicted == 2, actual == 2)],
    }


def boundary_crossings(train, val, test):
    """Count labels using a reading at or after the next split starts."""
    counts = {}
    for label, earlier, later in (("train_to_val", train, val), ("val_to_test", val, test)):
        if len(later):
            counts[label] = int((earlier["time_plus_10"] >= later["time"].iloc[0]).sum())
        else:
            counts[label] = None
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=["v1", "v2"], default="v2")
    parser.add_argument("--checkpoint", type=Path, default=None)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--data-path", default=config.DATA_PATH, help="Local SKIPPD saved-to-disk dataset")
    source.add_argument("--case", type=Path, help="Run one bundled case instead of the full dataset")
    decisions = parser.add_mutually_exclusive_group()
    decisions.add_argument("--severe-threshold", type=float, help="Override saved severe threshold")
    decisions.add_argument("--argmax", action="store_true", help="Ignore saved threshold and pick top class")
    parser.add_argument("--device", choices=["auto", "cpu"], default="auto")
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args()

    checkpoint = args.checkpoint or Path(
        config.V1_CHECKPOINT if args.version == "v1" else config.V2_CHECKPOINT
    )
    if not checkpoint.is_file():
        parser.error(f"Missing checkpoint: {checkpoint}. See the README's download command.")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu")
    state, metadata, digest = read_checkpoint(checkpoint)
    if "window_size" in metadata and metadata["window_size"] != config.WINDOW:
        parser.error("Checkpoint expects a different number of PV history readings.")
    threshold = resolve_threshold(args, metadata)
    model = (V1Model() if args.version == "v1" else V2Model(pretrained=False)).to(device)
    model.load_state_dict(state, strict=True)
    model.eval()

    report = {
        "version": args.version,
        "checkpoint_sha256": digest,
        "decision": "argmax" if threshold is None else "severe_score_override",
        "severe_threshold": threshold,
    }
    if args.case:
        report["pv_scaling_source"] = "checkpoint"
        report.update(replay_case(model, args.case, pv_scaling(metadata), threshold, device))
        print(json.dumps(report, indent=2))
    else:
        frame = build_ramp_labels(load_skippd(args.data_path))
        train_df, val_df, test_df = chronological_split(frame)
        crossings = boundary_crossings(train_df, val_df, test_df)
        scaling = pv_scaling(metadata, train_df)
        imgs, pv_hist, targets, labels = create_sequences(scale_frame(test_df, scaling))
        if not labels:
            parser.error("Too few chronological test rows to make even one history window.")
        loader = DataLoader(SolarDataset(imgs, pv_hist, targets, labels), batch_size=config.BATCH_SIZE)
        y_true, y_pred = run_inference(model, loader, device, threshold)
        cm = compute_confusion_matrix(y_true, y_pred)
        report.update({
            "mode": "historical_chronological_split",
            "boundary_crossing_labels": crossings,
            "pv_scaling_source": "checkpoint" if "mean_pv" in metadata else "training_split",
            "cases": len(y_true),
            "confusion_matrix": cm.tolist(),
            **severe_counts(cm),
        })
        print(format_confusion_matrix(cm, f"TEST CONFUSION MATRIX ({args.version.upper()})"))
        print(full_report(y_true, y_pred))
        print(json.dumps(report, indent=2))
    if args.output_json:
        args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
