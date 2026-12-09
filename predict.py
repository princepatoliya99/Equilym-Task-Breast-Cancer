"""Classify one ordered row of 30 public-dataset measurements."""

import argparse
import json
import math
from pathlib import Path
import sys

MODEL_FILE = Path(__file__).with_name("model.joblib")
N_FEATURES = 30
LABELS = {0: "malignant", 1: "benign"}
EMPTY = "No input provided. Provide 30 numeric features."


class InputError(ValueError):
    """A user-facing validation error shared by the CLI and the API."""


def read_input(path):
    if path is None:
        raise InputError(EMPTY)
    try:
        raw = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        raise InputError(f"Input file not found: {path}.") from None
    except (OSError, UnicodeError):
        raise InputError(f"Cannot read input file as UTF-8: {path}.") from None
    if not raw.strip():
        raise InputError(EMPTY)
    try:
        return json.loads(raw)
    except (ValueError, RecursionError):
        raise InputError("Invalid JSON. Provide an object with a features array.") from None


def validate_features(payload):
    if payload is None or payload == []:
        raise InputError(EMPTY)
    if not isinstance(payload, dict) or not isinstance(payload.get("features"), list):
        raise InputError("Expected a JSON object containing a features array.")
    values = payload["features"]
    if not values:
        raise InputError(EMPTY)
    if len(values) != N_FEATURES:
        raise InputError(f"Expected 30 features, got {len(values)}.")
    numbers = []
    for position, value in enumerate(values, start=1):
        if value is None or (isinstance(value, float) and math.isnan(value)):
            raise InputError(f"Missing value found at position {position}. All 30 features must have a number.")
        if isinstance(value, bool) or not isinstance(value, (float, int)):
            raise InputError(f"Non-numeric value at position {position}: '{value}'. All features must be numbers.")
        try:
            number = float(value)
        except OverflowError:
            number = math.inf
        if not math.isfinite(number):
            raise InputError(f"Non-finite value at position {position}. All features must be finite.")
        numbers.append(number)
    return numbers


def load_pipeline():
    import joblib

    if not MODEL_FILE.is_file():
        raise RuntimeError("Saved model is missing. Run python train.py first.")
    return joblib.load(MODEL_FILE)


def predict_row(pipeline, numbers):
    import numpy as np
    import pandas as pd

    row = pd.DataFrame([numbers], columns=pipeline.feature_names_in_)
    try:
        with np.errstate(over="raise", invalid="raise"):
            predicted = int(pipeline.predict(row)[0])
            probabilities = pipeline.predict_proba(row)[0]
    except FloatingPointError:
        raise InputError("A measurement exceeds the numeric range of the fitted pipeline.") from None
    return {
        "prediction": predicted,
        "label": LABELS[predicted],
        "probabilities": {LABELS[int(key)]: float(p) for key, p in zip(pipeline.classes_, probabilities)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, metavar="FILE", help="JSON file with a features array in sklearn order")
    args = parser.parse_args()
    try:
        numbers = validate_features(read_input(args.input))
        result = predict_row(load_pipeline(), numbers)
    except (InputError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    print(f"Prediction: {result['prediction']} ({result['label']})")
    probabilities = result["probabilities"]
    print(f"Probabilities: malignant={probabilities['malignant']:.12g}, benign={probabilities['benign']:.12g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
