"""Run from the project folder with python -m unittest -v test_project."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from predict import load_pipeline, predict_row, validate_features

ROOT = Path(__file__).resolve().parent


def cli(*args):
    return subprocess.run([sys.executable, str(ROOT / "predict.py"), *args],
                          capture_output=True, text=True, check=False)


class PredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.example = json.loads((ROOT / "example_input.json").read_text())["features"]
        cls.model = load_pipeline()

    def assert_invalid(self, raw, message):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.json"
            path.write_text(raw, encoding="utf-8")
            result = cli("--input", str(path))
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout, "")
        self.assertIn("Error: " + message, result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_valid_file_in_fresh_process(self):
        result = cli("--input", str(ROOT / "example_input.json"))
        self.assertEqual(result.returncode, 0, result.stderr)
        direct = predict_row(self.model, validate_features({"features": self.example}))
        self.assertIn(f"Prediction: {direct['prediction']} ({direct['label']})", result.stdout)
        for name, probability in direct["probabilities"].items():
            self.assertIn(f"{name}={probability:.12g}", result.stdout)
        self.assertAlmostEqual(sum(direct["probabilities"].values()), 1.0, places=12)

    def test_wrong_counts(self):
        for size in (29, 31):
            with self.subTest(size=size):
                self.assert_invalid(json.dumps({"features": [1] * size}), f"Expected 30 features, got {size}.")

    def test_missing_and_non_finite_values(self):
        for value in (None, float("nan"), float("inf"), -float("inf"), 10**400):
            missing = value is None or (isinstance(value, float) and np.isnan(value))
            message = "Missing value found at position 30." if missing else "Non-finite value at position 30."
            with self.subTest(value=str(value)[:16]):
                self.assert_invalid(json.dumps({"features": [1] * 29 + [value]}),
                                    message)

    def test_non_numeric_values(self):
        for value in ("abc", True, [], {}):
            with self.subTest(value=value):
                self.assert_invalid(json.dumps({"features": [value] + [1] * 29}), "Non-numeric value at position 1:")

    def test_empty_missing_and_malformed_input(self):
        for raw in ("", "   ", "[]", '{"features": []}'):
            self.assert_invalid(raw, "No input provided.")
        self.assert_invalid("{", "Invalid JSON.")
        self.assert_invalid('{"features": 3}', "Expected a JSON object")
        with tempfile.TemporaryDirectory() as directory:
            result = cli("--input", str(Path(directory) / "absent.json"))
        self.assertEqual(result.returncode, 1)
        self.assertIn("Input file not found:", result.stderr)
        self.assertEqual(cli().returncode, 1)

    def test_model_schema_and_fitted_training_partition(self):
        data = load_breast_cancer(as_frame=True)
        train, holdout = train_test_split(data.data, test_size=0.2, stratify=data.target, random_state=42)
        self.assertEqual(train.shape, (455, 30))
        self.assertEqual(holdout.shape, (114, 30))
        self.assertFalse(set(train.index) & set(holdout.index))
        self.assertFalse(set(map(tuple, train.to_numpy())) & set(map(tuple, holdout.to_numpy())))
        np.testing.assert_array_equal(self.model.feature_names_in_, data.feature_names)
        np.testing.assert_array_equal(self.model.classes_, [0, 1])
        scaler = self.model.named_steps["scaler"]
        if scaler != "passthrough":
            self.assertEqual(scaler.n_samples_seen_, len(train))
            np.testing.assert_allclose(scaler.mean_, train.mean().to_numpy(), rtol=1e-12)

    def test_metrics_from_confusion_matrix(self):
        metrics = json.loads((ROOT / "metrics" / "final_metrics.json").read_text())
        (tp, fn), (fp, tn) = metrics["confusion_matrix_actual_by_predicted"]
        self.assertEqual(tp + fp + fn + tn, metrics["test_rows"])
        self.assertEqual(fn, metrics["malignant_predicted_benign"])
        self.assertEqual(fp, metrics["benign_predicted_malignant"])
        self.assertAlmostEqual(tp / (tp + fn), metrics["malignant_recall"])
        report = metrics["classification_report"]
        self.assertAlmostEqual((tp + tn) / metrics["test_rows"], report["accuracy"])
        for label, correct, wrong_flag, missed in [("malignant", tp, fp, fn), ("benign", tn, fn, fp)]:
            self.assertAlmostEqual(report[label]["precision"], correct / (correct + wrong_flag))
            self.assertAlmostEqual(report[label]["recall"], correct / (correct + missed))
            self.assertAlmostEqual(report[label]["f1-score"], 2 * correct / (2 * correct + wrong_flag + missed))


if __name__ == "__main__":
    unittest.main()
