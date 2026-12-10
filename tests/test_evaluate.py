import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from unittest.mock import Mock

from datasets import Dataset, DatasetDict
import pandas as pd
from PIL import Image
import torch

from src.checkpoint import pv_scaling, scale_frame
from src.data.dataset import BENCHMARK_PROTOCOL, benchmark_splits
from src.evaluate import classify, replay_case, severe_counts
from src.train import prepare_loaders, save_checkpoint
from src.metrics import compute_confusion_matrix, full_report
from src.models.architectures import V1Model


ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / "cases" / "skippd-181010.json"
SCALING = {"mean_pv": 5.0, "std_pv": 2.0, "mean_future": 6.0, "std_future": 3.0}


class EvaluationTests(unittest.TestCase):
    def test_threshold_override_is_strict_and_not_argmax(self):
        probs = torch.tensor([[0.50, 0.19, 0.31], [0.50, 0.20, 0.30]])
        self.assertEqual(classify(probs).tolist(), [0, 0])
        self.assertEqual(classify(probs, 0.30).tolist(), [2, 0])

    def test_checkpoint_scaling_takes_precedence(self):
        train = pd.DataFrame({"pv": [100, 200], "pv_future": [120, 240]})
        self.assertEqual(pv_scaling(SCALING, train), SCALING)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            pv_scaling({"mean_pv": 5}, train)
        with self.assertRaisesRegex(ValueError, "requires a checkpoint"):
            pv_scaling({})

    def test_fallback_scaling_uses_only_training_data(self):
        training = pd.DataFrame({"pv": [1.0, 3.0], "pv_future": [2.0, 6.0]})
        testing = pd.DataFrame({"pv": [100.0], "pv_future": [300.0]})
        scaling = pv_scaling({}, training)
        self.assertEqual(scaling["mean_pv"], 2.0)
        self.assertEqual(scaling["mean_future"], 4.0)
        self.assertGreater(scale_frame(testing, scaling)["pv_norm"].iloc[0], 60.0)

    def test_report_counts_misses_and_false_alarms_separately(self):
        actual, predicted = [2, 2, 2, 0, 0], [2, 2, 0, 2, 0]
        scores = severe_counts(compute_confusion_matrix(actual, predicted))
        self.assertEqual(scores["severe_caught"], 2)
        self.assertEqual(scores["severe_missed"], 1)
        self.assertEqual(scores["false_severe_warnings"], 1)
        self.assertAlmostEqual(scores["severe_recall"], 2 / 3)
        self.assertAlmostEqual(scores["severe_precision"], 2 / 3)
        self.assertIsNone(severe_counts(compute_confusion_matrix([0], [0]))["severe_precision"])
        self.assertIn("Severe", full_report([0], [0]))

    def test_case_uses_measured_history_and_does_not_feed_future_value(self):
        model = Mock(return_value=(torch.tensor([0.5]), torch.tensor([[0.0, 0.0, 2.0]])))
        result = replay_case(model, CASE, SCALING, 0.30, torch.device("cpu"))
        img, pv_history = model.call_args.args
        self.assertEqual(tuple(img.shape), (1, 3, 64, 64))
        self.assertEqual(tuple(pv_history.shape), (1, 10))
        case = json.loads(CASE.read_text())
        self.assertAlmostEqual(float(pv_history[0, 0]), (case["history"][0]["kw"] - 5.0) / 2.0)
        self.assertAlmostEqual(float(pv_history[0, -1]), (case["history"][-1]["kw"] - 5.0) / 2.0)
        self.assertEqual(result["forecast_kw"], 7.5)
        self.assertEqual(result["outcome"], "Severe drop caught")

    def test_case_rejects_an_observation_at_the_wrong_horizon(self):
        case = json.loads(CASE.read_text())
        case["observed_at"] = case["forecast_at"]
        model = Mock()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.json"
            path.write_text(json.dumps(case))
            with self.assertRaisesRegex(ValueError, "exactly 10 minutes"):
                replay_case(model, path, SCALING, 0.30, torch.device("cpu"))
        model.assert_not_called()

    def test_cpu_cli_uses_strict_windows_and_saved_scaling(self):
        # This checks the full CLI data-prep path, not model quality.
        image_bytes = io.BytesIO()
        Image.new("RGB", (64, 64)).save(image_bytes, format="JPEG")
        img = {"bytes": image_bytes.getvalue(), "path": None}
        readings = sample_readings().assign(image=[img] * 300)
        frame = Dataset.from_dict(readings.to_dict(orient="list"))
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            DatasetDict({
                "train": frame.select(range(250)),
                "test": frame.select(range(250, 300)),
            }).save_to_disk(tmp / "data")
            with patch("src.train.load_skippd", return_value=readings):
                loaders, scaling = prepare_loaders("unused")
            expected_train = readings.iloc[10:230]
            self.assertAlmostEqual(scaling["mean_pv"], expected_train["pv"].mean())
            self.assertAlmostEqual(scaling["mean_future"], readings.iloc[20:240]["pv"].mean())
            self.assertEqual(len(loaders["test"].dataset), 10)
            save_checkpoint(V1Model(), scaling, tmp / "v1.pth")
            run = subprocess.run([
                sys.executable, "-m", "src.evaluate", "--version", "v1", "--device", "cpu",
                "--data-path", str(tmp / "data"), "--checkpoint", str(tmp / "v1.pth"),
                "--output-json", str(tmp / "result.json"),
            ], cwd=ROOT, capture_output=True, text=True, timeout=90,
                env={**os.environ, "OMP_NUM_THREADS": "2"})
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            report = json.loads((tmp / "result.json").read_text())
            self.assertEqual(report["cases"], 10)
            self.assertEqual(report["mode"], BENCHMARK_PROTOCOL)
            self.assertEqual(report["checkpoint_data_protocol"], BENCHMARK_PROTOCOL)
            self.assertEqual(report["pv_scaling_source"], "checkpoint")
            self.assertEqual(report["decision"], "argmax")
            self.assertEqual(report["split_audit"]["test"]["rejected"], 20)


def sample_readings():
    return pd.DataFrame({
        "time": pd.date_range("2018-01-01 00:00:10", periods=300, freq="min", tz="UTC"),
        "pv": [float(i + 1) for i in range(300)],
        "image": ["image"] * 300,
    })


class BenchmarkTimingTests(unittest.TestCase):
    def test_every_window_stays_inside_its_raw_split(self):
        frame = sample_readings()
        # Input order does not change the split or the eligible timestamps.
        splits, audit = benchmark_splits(frame.iloc[::-1])
        for name, first, stop in (("train", 0, 240), ("val", 240, 270), ("test", 270, 300)):
            cases = splits[name]
            self.assertEqual(audit[name]["raw_rows"], stop - first)
            self.assertEqual(audit[name]["rejected"], 20)
            self.assertEqual(cases.index.tolist(), frame["time"].iloc[first + 10:stop - 10].tolist())
            self.assertTrue((cases["target_at"] - cases.index == pd.Timedelta(minutes=10)).all())
            self.assertLess(cases["target_at"].max(), frame["time"].iloc[stop - 1] + pd.Timedelta(minutes=1))
            self.assertEqual(cases.iloc[0]["pv_history"].tolist(), frame["pv"].iloc[first:first + 10].tolist())
        # The training answer at the first validation timestamp must be excluded.
        self.assertNotIn(frame.loc[230, "time"], splits["train"].index)

    def test_missing_raw_history_minute_is_not_replaced(self):
        frame = sample_readings()
        forecast = frame.loc[60, "time"]
        splits, _ = benchmark_splits(frame.drop(index=55))
        self.assertNotIn(forecast, splits["train"].index)

    def test_missing_target_is_not_replaced_with_next_row(self):
        frame = sample_readings()
        forecast = frame.loc[60, "time"]
        splits, _ = benchmark_splits(frame.drop(index=70))
        self.assertNotIn(forecast, splits["train"].index)

    def test_history_can_use_real_reading_without_its_own_future_label(self):
        frame = sample_readings()
        forecast = frame.loc[60, "time"]
        # Minute 56 is observed, but it cannot itself be a forecast: minute 66 is absent.
        splits, _ = benchmark_splits(frame.drop(index=66))
        train = splits["train"]
        self.assertNotIn(frame.loc[56, "time"], train.index)
        self.assertEqual(train.loc[forecast, "pv_history"].tolist(), frame["pv"].iloc[50:60].tolist())
        self.assertEqual(train.loc[forecast, "pv_future"], frame.loc[70, "pv"])

    def test_ambiguous_duplicate_timestamps_are_refused(self):
        frame = sample_readings()
        with self.assertRaisesRegex(ValueError, "Duplicate observation timestamps"):
            benchmark_splits(pd.concat([frame, frame.iloc[:1]]))

    def test_raw_limit_is_applied_before_creating_examples(self):
        with patch("src.data.dataset.config.DATASET_LIMIT", 220):
            _, audit = benchmark_splits(sample_readings())
        self.assertEqual([audit[name]["raw_rows"] for name in ("train", "val", "test")], [176, 22, 22])


if __name__ == "__main__":
    unittest.main()
