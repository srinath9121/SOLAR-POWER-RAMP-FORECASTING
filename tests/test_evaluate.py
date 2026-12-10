import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock

from datasets import Dataset, DatasetDict
import pandas as pd
from PIL import Image
import torch

from src.checkpoint import pv_scaling, scale_frame
from src.evaluate import boundary_crossings, classify, replay_case, severe_counts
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

    def test_boundary_audit_counts_the_target_time_not_the_input_time(self):
        def block(*times):
            ts = pd.to_datetime(times, utc=True)
            return pd.DataFrame({"time": ts, "time_plus_10": ts + pd.Timedelta(minutes=10)})

        train = block("2018-01-01 10:00", "2018-01-01 10:19")
        val = block("2018-01-01 10:20", "2018-01-01 10:39")
        test = block("2018-01-01 10:40")
        self.assertEqual(boundary_crossings(train, val, test), {"train_to_val": 1, "val_to_test": 1})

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

    def test_cpu_cli_evaluates_a_small_synthetic_dataset_without_metadata(self):
        # This checks the full CLI data-prep path, not historical model quality.
        image_bytes = io.BytesIO()
        Image.new("RGB", (64, 64)).save(image_bytes, format="JPEG")
        img = {"bytes": image_bytes.getvalue(), "path": None}
        rows = 220
        frame = Dataset.from_dict({
            "time": pd.date_range("2018-01-01", periods=rows, freq="min", tz="UTC"),
            "pv": [float(i / 50 + 1) for i in range(rows)],
            "image": [img] * rows,
        })
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            DatasetDict({"train": frame.select(range(150)), "test": frame.select(range(150, rows))}).save_to_disk(tmp / "data")
            torch.save(V1Model().state_dict(), tmp / "v1.pth")
            run = subprocess.run([
                sys.executable, "-m", "src.evaluate", "--version", "v1", "--device", "cpu",
                "--data-path", str(tmp / "data"), "--checkpoint", str(tmp / "v1.pth"),
                "--output-json", str(tmp / "result.json"),
            ], cwd=ROOT, capture_output=True, text=True, timeout=90,
                env={**os.environ, "OMP_NUM_THREADS": "2"})
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            report = json.loads((tmp / "result.json").read_text())
            self.assertGreater(report["cases"], 0)
            self.assertEqual(report["pv_scaling_source"], "training_split")
            self.assertEqual(report["decision"], "argmax")
            self.assertEqual(report["boundary_crossing_labels"], {"train_to_val": 10, "val_to_test": 10})


if __name__ == "__main__":
    unittest.main()
