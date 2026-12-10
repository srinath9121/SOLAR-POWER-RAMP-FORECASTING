"""Paired CPU pilot on the first 180,000 raw SKIPP'D ground/train rows.

Run python -m scripts.compare_camera from the repository root. Pass
--data-root pointing to the directory with the three pinned ground/train
parquet shards. See docs/CAMERA_COMPARISON.md for download instructions.
This compares severe-drop warnings, not the published deep model or kW forecasts.
"""
import argparse
from hashlib import file_digest
from io import BytesIO
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
from PIL import Image
import PIL
import pyarrow
import pyarrow.parquet as pq
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from src.data.dataset import _examples_from_split

SOURCE = "https://huggingface.co/datasets/solarbench/SKIPPD/tree/0bace3791604e6dbdd46e9f8e3f110e0d41b5aed"
REPO = "https://github.com/srinath9121/SOLAR-POWER-RAMP-FORECASTING/tree/1234dd31704d9950b61e828e990c9f9113683986"
SHARDS = {
    "ground/train-00000-of-00005.parquet": "707ad9ea5db2dad9f83ead6cd99700fca9421b3635204dbc45acb8b062fe089e",
    "ground/train-00001-of-00005.parquet": "361a3b1bc33f0b41e8f390bbf525a608184e257fd4282f6ce0e4b315fa62d5d3",
    "ground/train-00002-of-00005.parquet": "9f580d117f701bd3d4c51215ccb0b4fe947d9318151eaf87fd3363493c18dd1c",
}
RAW_LIMIT = 180_000
TIMEZONE = "America/Los_Angeles"
FALSE_ALARM_BUDGET = 0.05
BOOTSTRAPS = 5000
SEED = 42
PARAMETERS = dict(
    learning_rate=0.1, max_iter=120, max_leaf_nodes=15, min_samples_leaf=60,
    l2_regularization=2, early_stopping=False, class_weight="balanced", random_state=SEED,
)
MODEL_NAMES = ("power_only", "power_plus_sky")


def data_files(data_root):
    files = []
    for path, expected in SHARDS.items():
        filename = data_root / path
        with filename.open("rb") as handle:
            actual = file_digest(handle, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch on {filename}")
        files.append(pq.ParquetFile(filename))
    return files


def cut_dates(files):
    # Only timestamps determine the date boundaries; inspect no outcomes here.
    times = pd.DatetimeIndex(pd.concat([
        file.read(columns=["time"]).to_pandas()["time"] for file in files
    ], ignore_index=True)).tz_convert("UTC")
    if not times.is_unique or not times.is_monotonic_increasing or len(times) <= RAW_LIMIT:
        raise ValueError("Expected enough sorted, unique timestamps.")
    day = times.tz_convert(TIMEZONE).normalize()
    cuts = [0] + [int(day.searchsorted(day[i])) for i in (144_000, 162_000, RAW_LIMIT)]
    if cuts != sorted(set(cuts)):
        raise ValueError("Chronological date cuts overlap.")
    return times, list(zip(cuts, cuts[1:]))


def decode_features(cell):
    if not cell or not cell["bytes"]:
        return None
    with Image.open(BytesIO(cell["bytes"])) as image:
        thumbnail = image.convert("RGB").resize((4, 4), Image.Resampling.BOX)
        return np.asarray(thumbnail, dtype=np.float32).reshape(-1) / 255.0


def partition(files, times, start, stop):
    chunks, offset = [], 0
    for file in files:
        for group_id in range(file.num_row_groups):
            count = file.metadata.row_group(group_id).num_rows
            end = offset + count
            ls, rs = max(start - offset, 0), min(stop - offset, count)
            if ls < rs:
                batch = file.read_row_group(group_id, columns=["time", "pv", "image"]).slice(ls, rs - ls)
                stamped = pd.DatetimeIndex(batch["time"].to_pandas()).tz_convert("UTC")
                if not stamped.equals(times[offset + ls:offset + rs]):
                    raise ValueError("Image row timestamps do not match the planned partition.")
                chunks.append(pd.DataFrame({
                    "image": [decode_features(cell) for cell in batch["image"].to_pylist()],
                    "pv": batch["pv"].to_numpy(),
                }, index=stamped))
            offset = end
            if offset >= stop:
                break
        if offset >= stop:
            break
    raw = pd.concat(chunks)
    if len(raw) != stop - start:
        raise ValueError("Partition row count changed.")
    examples, audit = _examples_from_split(raw)
    if examples.empty or not examples["target_at"].isin(raw.index).all():
        raise ValueError("Missing usable cases or a target is outside its raw partition.")
    histories = np.stack(examples["pv_history"]).astype(np.float32)
    camera = np.stack(examples["image"])
    y = examples["ramp_3class"].to_numpy() == 2
    if np.unique(y).size != 2:
        raise ValueError("Need both severe and non-severe cases in each partition.")
    day = examples.index.tz_convert(TIMEZONE).strftime("%Y-%m-%d").to_numpy()
    audit.update(
        first_local_day=str(day[0]), last_local_day=str(day[-1]),
        observed_days=int(np.unique(day).size), severe=int(y.sum()), non_severe=int((~y).sum()),
        first_row=int(start), stop_row_exclusive=int(stop),
    )
    return (histories, np.column_stack((histories, camera))), y, day, audit


def threshold_at_cap(scores, truth):
    neg = np.sort(scores[~truth])[::-1]
    # With strict >, at most this many validation negatives can raise alarms.
    allowed = int(np.floor(FALSE_ALARM_BUDGET * neg.size))
    return float(neg[allowed])


def metrics(truth, score, threshold):
    warning = score > threshold
    hits = int((warning & truth).sum())
    false = int((warning & ~truth).sum())
    severe = int(truth.sum())
    nonsevere = int((~truth).sum())
    return dict(caught=hits, missed=severe - hits, false_warnings=false,
                true_negatives=nonsevere - false, recall=hits / severe,
                precision=hits / (hits + false) if hits + false else None,
                false_warning_rate=false / nonsevere,
                average_precision=float(average_precision_score(truth, score)),
                roc_auc=float(roc_auc_score(truth, score)), threshold=threshold)


def paired_day_summary(days, y, left, right):
    daily = []
    for day in np.unique(days):
        w = days == day
        p, a, b = y[w], left[w], right[w]
        daily.append(dict(
            day=day, cases=int(w.sum()), severe=int(p.sum()),
            power_caught=int((p & a).sum()), plus_sky_caught=int((p & b).sum()),
            power_false=int((~p & a).sum()), plus_sky_false=int((~p & b).sum()),
        ))
    # Bootstrap shared dates, not individual minutes that overlap in time.
    rng = np.random.default_rng(SEED)
    rows = rng.integers(0, len(daily), size=(BOOTSTRAPS, len(daily)))
    sums = {}
    for key in daily[0]:
        if key != "day":
            sums[key] = np.array([d[key] for d in daily])[rows].sum(axis=1)
    severe = sums["severe"]
    neg = sums["cases"] - severe
    return dict(
        paired_recall_delta_ci95=np.percentile(
            ((sums["plus_sky_caught"] - sums["power_caught"])[severe > 0] / severe[severe > 0]),
            [2.5, 97.5]).tolist(),
        paired_false_rate_delta_ci95=np.percentile(
            ((sums["plus_sky_false"] - sums["power_false"])[neg > 0] / neg[neg > 0]),
            [2.5, 97.5]).tolist(),
        power_only_caught=int((y & left & ~right).sum()),
        sky_only_caught=int((y & right & ~left).sum()),
        both_caught=int((y & left & right).sum()),
        neither_caught=int((y & ~left & ~right).sum()),
        per_day=daily,
    )


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    files = data_files(args.data_root)
    times, cuts = cut_dates(files)
    print("Locked partitions from timestamps only:", cuts, flush=True)

    train_x, train_y, _, train = partition(files, times, *cuts[0])
    print("Prepared train:", train, flush=True)
    models = [HistGradientBoostingClassifier(**PARAMETERS).fit(x, train_y) for x in train_x]
    vx, vy, _, validation = partition(files, times, *cuts[1])
    results, thresholds = {}, []
    for name, model, x in zip(MODEL_NAMES, models, vx):
        scores = model.predict_proba(x)[:, 1]
        threshold = threshold_at_cap(scores, vy)
        thresholds.append(threshold)
        result = metrics(vy, scores, threshold)
        assert result["false_warning_rate"] <= FALSE_ALARM_BUDGET
        results[name] = {"validation": result}
    calibration = dict(
        source=SOURCE, source_files=SHARDS, repo=REPO, raw_row_limit=RAW_LIMIT,
        cohort="chronological pilot within the source ground/train partition",
        day_timezone=TIMEZONE, split_bounds_raw_rows=cuts, seed=SEED,
        validation_false_alarm_budget=FALSE_ALARM_BUDGET,
        severe_cutoff_fraction=0.15, horizon_minutes=10,
        history_minutes=10, sky_features="4x4 average RGB, no augmentation or learned feature extractor",
        model="HistGradientBoostingClassifier", model_parameters=PARAMETERS,
        bootstrap_resamples=BOOTSTRAPS, package_versions=dict(
            python=platform.python_version(), sklearn=sklearn.__version__,
            numpy=np.__version__, pandas=pd.__version__, pyarrow=pyarrow.__version__, pillow=PIL.__version__,
        ),
        train=train, validation=validation,
        validation_metrics={k: v["validation"] for k, v in results.items()},
    )
    save(args.output_dir / "solar_camera_calibration.json", calibration)
    print("Locked thresholds before preparing and scoring test cases:", thresholds, flush=True)

    tx, ty, days, test = partition(files, times, *cuts[2])
    warnings = []
    for name, model, x, threshold in zip(MODEL_NAMES, models, tx, thresholds):
        score = model.predict_proba(x)[:, 1]
        results[name]["test"] = metrics(ty, score, threshold)
        warnings.append(score > threshold)
    paired = paired_day_summary(days, ty, *warnings)
    save(args.output_dir / "solar_camera_results.json",
         dict(protocol=calibration, test=test, models=results, paired=paired))
    print(json.dumps({"test": test, "models": results,
                      "paired": {k: v for k, v in paired.items() if k != "per_day"}}, indent=2))


if __name__ == "__main__":
    main()
