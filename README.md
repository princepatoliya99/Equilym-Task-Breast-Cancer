# Breast Cancer Classification — Set A

Educational binary classifier for 30 Wisconsin breast tissue measurements.
Equilym Technologies — AI/ML Engineer (Fresher) Campus Assessment, Set A.
180 minutes, 70 marks (+5 bonus).

**Educational use only. Not a clinically validated diagnosis tool. Do not use for medical decisions.**

## Result

Selected model: **Logistic Regression** (StandardScaler + Logistic Regression in one Pipeline).

| Metric | Value |
|---|---|
| Test accuracy | **98.25% — 112 / 114** |
| Malignant recall (label 0) | **97.62% — 41 / 42** |
| Malignant predicted benign (FN) | **1** |
| Benign predicted malignant (FP) | **1** |
| Macro F1 | **98.12%** |
| Malignant precision / recall / F1 | 97.62% / 97.62% / 97.62% |
| Benign precision / recall / F1 | 98.61% / 98.61% / 98.61% |

Confusion matrix (rows = actual, columns = predicted):

| Actual | Predicted malignant | Predicted benign |
|---|---|---:|
| Malignant | 41 | 1 |
| Benign | 1 | 71 |

One missed malignant case changes recall by 1/42, about 2.38 points. Accuracy alone hides that miss, which is why this project chooses by malignant recall, not accuracy alone.

## Dataset

- Source: `sklearn.datasets.load_breast_cancer()`
- https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html
- 569 samples, 30 numerical features, 2 classes
- 0 = malignant (212, 37.3%), 1 = benign (357, 62.7%)
- No missing values, no duplicate rows in the supplied data. Both are checked in `train.py`.
- Features are in 3 groups of 10: mean, standard error, worst — for radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension.

## Model comparison (5-fold CV on training data only)

80/20 stratified split, `random_state=42`: 455 train (170 malignant, 285 benign), 114 test (42 malignant, 72 benign).
5-fold StratifiedKFold, `shuffle=True, random_state=42`. Preprocessing is fitted inside each fold, in the Pipeline.

| Model | CV accuracy, mean ± SD | CV macro F1, mean ± SD | Pooled malignant recall | Missed malignant | Benign false alarms |
|---|---:|---:|---:|---:|---:|
| Stratified dummy | 0.5033 ± 0.0408 | 0.4553 ± 0.0447 | 0.2765 | 123 | 103 |
| Logistic Regression | 0.9780 ± 0.0098 | 0.9764 ± 0.0106 | 0.9647 | 6 | 4 |
| Random Forest (200 trees) | 0.9626 ± 0.0179 | 0.9602 ± 0.0188 | 0.9529 | 8 | 9 |

Selection rule: fewest pooled malignant misses among the two learned models, tie-break by higher mean macro F1. Logistic Regression won — 2 fewer misses and 5 fewer false alarms than Random Forest. Full table: `metrics/model_comparison.csv`. Final metrics: `metrics/final_metrics.json`.

Top 5 features by absolute correlation with the target (training data only): worst concave points (−0.798), worst perimeter (−0.783), mean concave points (−0.780), worst radius (−0.776), mean perimeter (−0.745). Negative means larger values are associated with malignant (label 0).

Two observations from training data: median worst radius was 20.405 for malignant vs 13.340 for benign; median mean area was 928.25 for malignant vs 453.10 for benign.

One error to explain: dataset row 73, malignant, predicted benign with malignant probability 0.0913. Its mean area (584.1) was closer to the benign median (453.10) than the malignant median (928.25).

## Run the project

Python 3.10 or later. CPU is enough. No GPU needed.

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python predict.py --input example_input.json
```

On Windows PowerShell, use `.\.venv\Scripts\python.exe` instead of `./.venv/bin/python`.

Expected output for the included example (dataset row 256):

```
Prediction: 0 (malignant)
Probabilities: malignant=0.999999941118, benign=5.88824186071e-08
```

To retrain (regenerates figures, metrics, example, and model):

```bash
./.venv/bin/python train.py
```

## Predict

`predict.py` takes a JSON file with exactly 30 finite numbers, in sklearn feature order:

```json
{
  "features": [17.99, 10.38, 122.8, 1001.0, 0.1184, 0.2776, 0.3001, 0.1471, 0.2419, 0.07871, 1.095, 0.9053, 8.589, 153.4, 0.006399, 0.04904, 0.05373, 0.01587, 0.03003, 0.006193, 25.38, 17.33, 184.6, 2019.0, 0.1622, 0.6656, 0.7119, 0.2654, 0.4601, 0.1189]
}
```

Feature order, positions 1–10 mean, 11–20 standard error, 21–30 worst: radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension, repeated for each group.

Invalid input exits with code 1 and a clear error, no prediction:

- `Error: Expected 30 features, got 29.`
- `Error: Missing value found at position 5. All 30 features must have a number.`
- `Error: Non-numeric value at position 5: 'abc'. All features must be numbers.`
- `Error: Input file not found: <path>.`
- `Error: No input provided. Provide 30 numeric features.`

See `predict.py --help`.

## Optional FastAPI endpoint

```bash
./.venv/bin/python -m uvicorn app:app --host 127.0.0.1 --port 8765
```

Docs: http://127.0.0.1:8765/docs

```bash
curl -H "Content-Type: application/json" --data-binary "@example_input.json" http://127.0.0.1:8765/predict
```

Success (HTTP 200):

```json
{"prediction": 0, "label": "malignant", "probabilities": {"malignant": 0.92, "benign": 0.08}}
```

Invalid input returns HTTP 400 with `{"error": "..."}`.

## Tests

```bash
./.venv/bin/python -m unittest -v test_project
```

Tests check valid and invalid input, model reload, label and feature order, disjoint splits, scaler means, and reconstruction of final metrics from the confusion matrix.

## Files

| File | Purpose |
|---|---|
| `train.py` | EDA, split, CV, refit, evaluate, save model, figures, metrics |
| `predict.py`, `example_input.json` | Validate 30 ordered numbers and predict one row |
| `model.joblib` | Fitted scaler + Logistic Regression Pipeline |
| `app.py` | Optional FastAPI `/predict` endpoint |
| `test_project.py` | Automated checks |
| `figures/` | `class_distribution.png`, `correlation_heatmap.png`, `confusion_matrix.png` |
| `metrics/` | `model_comparison.csv`, `final_metrics.json` |
| `requirements.txt` | Pinned dependencies (scikit-learn 1.7.2, pandas, numpy, matplotlib, joblib, FastAPI) |
| `PLAN.md` | 180-minute build plan |
| `PRD.md`, `SRS.md` | Product Requirements Document and Software Requirements Specification |
| `PRD.pdf`, `SRS.pdf` | Same specifications as PDF |

## Limitations

- Small public dataset (569 rows). Results may not generalise to other hospitals or populations.
- No demographic or site information, so fairness across groups cannot be checked.
- Default decision threshold is 0.5. Lowering it to catch more malignant cases will increase benign false alarms. Monitor malignant recall, precision, FN and FP together, not accuracy alone.
- Probabilities are not clinically calibrated.

## Sources and AI assistance

Dataset and estimators: scikit-learn. Set A assignment, PRD and SRS define the six tasks and the optional API.

AI assistance is disclosed as required by the assessment: OpenAI Codex produced the implementation plan, Python code and initial report and ran the checks; Muse assisted with the PRD, SRS and this README. The candidate must be able to explain the solution in the interview.
