# Software Requirements Specification (SRS) — Breast Cancer Classification

**Project:** Breast Cancer Classification — Set A
**Type:** Binary classification, numerical features
**Context:** AI/ML Engineer (Fresher) Campus Assessment, Equilym Technologies, Ahmedabad
**Time limit:** 180 minutes | **Total marks:** 70 (+5 bonus)
**Status:** Educational exercise only. NOT a clinically validated diagnosis tool.
**Dataset source:** https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html
**Related document:** `PRD.md` (goals, scope, success metrics, timeline, risks)

---

## 1. Introduction and Purpose

### 1.1 Purpose

This SRS defines what the Breast Cancer Classification system must do, how it must be built, and how it will be tested — in enough detail that a developer can implement it without guessing, and an evaluator can check it without asking for missing information.

### 1.2 Scope

The system loads the sklearn Breast Cancer Wisconsin dataset (569 rows, 30 features), explores it, splits it 80/20 stratified, trains 3 models with 5-fold CV, evaluates the best model on the held-out test set, saves the full Pipeline, and provides a command-line prediction script. An optional FastAPI endpoint is a bonus.

This SRS covers Tasks 1–6 and the bonus. It does not cover clinical use, deployment to a hospital, or any other dataset.

### 1.3 Definitions

| Term | Meaning |
|---|---|
| Malignant | Label 0. Cancerous. Missing this case is a false negative (FN) — the most costly error here. |
| Benign | Label 1. Not cancerous. Flagging it as malignant is a false positive (FP) — a false alarm. |
| Leakage | Using test data (or information from it) to fit preprocessing or to choose a model. Forbidden. |
| Pipeline | An sklearn `Pipeline` that holds the scaler and the classifier together, so the scaler is fitted inside each CV fold. |
| CV | Cross-validation. Here: 5-fold StratifiedKFold, shuffle=True, random_state=42, on training data only. |
| Held-out test set | 20% of the data (114 rows), used only once for final evaluation. |

### 1.4 References

- sklearn `load_breast_cancer` documentation (dataset source above).
- Set A Candidate Assignment PDF (23 Nov 2026).
- PRD.md for goals, success metrics, and marks mapping.

---

## 2. Overall Description

### 2.1 Product perspective

A single, small, standalone Python project. No database, no user login, no external API at runtime. The dataset is loaded from sklearn. The only saved artifact is `model.joblib`. The only runtime interface is `predict.py` (CLI) and, optionally, FastAPI.

### 2.2 Product functions (summary)

1. Load data into a Pandas DataFrame.
2. Explore data and save 2–3 figures.
3. Split data 80/20 stratified.
4. Train Dummy, Logistic Regression, Random Forest with 5-fold CV.
5. Evaluate on test data and explain errors.
6. Save the Pipeline and predict on 30 new values.

### 2.3 User characteristics

- **Candidate:** BTech student, fresher. Must be able to explain every step. Code must be simple, with plain comments.
- **Evaluator:** Runs the code, checks the numbers, tests `predict.py` with valid and invalid inputs, asks about a misclassification.

### 2.4 Constraints

- Python 3.10 or later.
- Open-source libraries only: scikit-learn, pandas, numpy, matplotlib, seaborn (optional), joblib, FastAPI + uvicorn only for the bonus.
- No GPU.
- `random_state=42` everywhere a random choice is made.
- Test set used only for final evaluation.

### 2.5 Assumptions

Same as PRD Section 11 (A-01 to A-07). In short: the two ML classifiers are Logistic Regression and Random Forest; Dummy uses `stratified`; default threshold is 0.5; Logistic Regression uses `max_iter=1000`; Random Forest uses 200 trees.

---

## 3. System Architecture and Data Flow

```
load_breast_cancer()
        |
        v
[1] EDA  -> DataFrame, stats, missing/duplicates,
             class plot, correlation heatmap
        |
        v
[2] Split -> train (455) / test (114), stratified,
              random_state=42
        |
        v
[3] Pipeline -> StandardScaler + Classifier
              (fitted inside CV and inside final fit)
        |
        v
[4] 5-fold CV on TRAIN only
     Dummy | Logistic Regression | Random Forest
     -> mean accuracy, mean F1, std
        |
        v
[5] Final fit on full TRAIN set (selected model)
        |
        v
[6] Final evaluation on TEST only
     accuracy, precision, recall, F1,
     confusion matrix, malignant recall, FN count
        |
        v
[7] Save -> model.joblib (full Pipeline)
        |
        v
[8] Inference -> predict.py (30 numbers)
              -> class (0/1) + probabilities
              -> validation errors for bad input
              -> optional FastAPI /predict
```

**Key rule:** No arrow goes from test data back to training, scaling, or model selection. EDA must not use test-only information to change preprocessing. The scaler is never fitted on the full dataset before splitting.

---

## 4. Functional Requirements

### 4.1 Task 1 — Data Exploration

| ID | Requirement | Acceptance criteria |
|---|---|---|
| FR-01 | Load data with `load_breast_cancer()` into a Pandas DataFrame with feature names as columns and a `target` column. | DataFrame shape is (569, 31) including target. `df.head(10)` is shown. |
| FR-02 | Display dimensions, summary statistics (`describe()`), target labels and counts. | Shape, `describe()` output, and counts (malignant 212, benign 357) are in the notebook / output. Target names are shown as malignant / benign. |
| FR-03 | Report missing values (per column and total) and duplicate rows, and state how duplicates were handled. | Missing total is printed (expected 0). Duplicate count is printed. Handling is stated: if duplicates exist, keep first occurrence before splitting and record the number removed; if 0, state "no duplicates found, no rows removed". |
| FR-04 | Visualise class distribution and a feature-correlation heatmap, and save both as figures. | `figures/class_distribution.png` and `figures/correlation_heatmap.png` exist and are readable. Heatmap shows correlation among the 30 features. |
| FR-04a | Identify 5 informative features and write 2 observations supported by the data. | 5 features are named with a reason (for example, high correlation with target, or large mean difference between classes). 2 observations quote numbers from the data (for example, mean area is higher for malignant cases). |

### 4.2 Task 2 — Preprocessing and Split

| ID | Requirement | Acceptance criteria |
|---|---|---|
| FR-05 | Create an 80/20 stratified split with `random_state=42`. | Train = 455 rows, test = 114 rows. Class proportions in train and test match the full data within ±1%. Test set is not used until final evaluation. |
| FR-06 | Scale numerical features with StandardScaler for algorithms that need it, fitted on training data only, preferably inside a Pipeline. | Code uses `Pipeline([("scaler", StandardScaler()), ("model", ...)])` for Logistic Regression. No `fit` or `fit_transform` is called on the full dataset or on test data before splitting. |

### 4.3 Task 3 — Model Development and Cross-Validation

| ID | Requirement | Acceptance criteria |
|---|---|---|
| FR-07 | Train a DummyClassifier baseline. | `DummyClassifier(strategy="stratified", random_state=42)`. Its CV mean accuracy is reported and is below the ML models. |
| FR-08 | Train Logistic Regression. | `LogisticRegression(max_iter=1000, random_state=42)` inside a Pipeline with StandardScaler. CV scores are reported. |
| FR-09 | Train Random Forest. | `RandomForestClassifier(n_estimators=200, random_state=42)`. CV scores are reported. |
| FR-10 | Use 5-fold StratifiedKFold (`shuffle=True, random_state=42`) on training data only, with preprocessing inside CV. | `cross_val_score` or `cross_validate` is called on the Pipeline, not on pre-scaled data. Mean and std for accuracy (and F1) are reported for all 3 models in a comparison table. Selection logic is written in words: chosen model is the one with the best CV F1 / malignant recall balance, not test accuracy. |

### 4.4 Task 4 — Evaluation and Error Analysis

| ID | Requirement | Acceptance criteria |
|---|---|---|
| FR-11 | Report held-out test accuracy, precision, recall, and F1 (per class and macro). | All 4 metrics are printed for the selected model, with at least 3 decimal places. |
| FR-12 | Explicitly calculate recall for the malignant class (label 0) and the number of malignant cases predicted as benign. | A line in the output / README states: "Malignant recall = X.XX" and "Malignant predicted benign (FN) = N". N is read from the confusion matrix. |
| FR-13 | Include a labelled confusion matrix (rows = actual, columns = predicted, labels = malignant / benign). | `figures/confusion_matrix.png` exists. The matrix is 2×2 and labelled. The FN cell is identified in the text. |
| FR-13a | Explain why high overall accuracy can still be unsafe for clinical screening. | README / notebook contains a short paragraph: accuracy hides FN cases; a model can be 95% accurate and still miss malignant cases; in screening, FN cost is higher than FP cost. |
| FR-13b | Choose the final model by error cost, not accuracy alone. | The choice is justified with malignant recall, FN count, and F1 — not only with the highest accuracy number. |

### 4.5 Task 5 — Serialization and Inference

| ID | Requirement | Acceptance criteria |
|---|---|---|
| FR-14 | Save the complete preprocessing + classifier Pipeline with joblib. | `model.joblib` exists, loads with `joblib.load()`, and predicts without re-fitting a scaler. |
| FR-15 | Implement `predict.py` to accept exactly 30 ordered numerical values and return the class and probabilities. | Running `predict.py` with `example_input.json` returns a class (0 or 1), a label (malignant / benign), and probabilities for both classes. Feature order matches `load_breast_cancer().feature_names`. |
| FR-16 | Validate incorrect feature count, missing values, and non-numeric inputs. | See Section 6 for exact rules and error messages. All invalid cases exit with a clear error, not a crash traceback as the only output and not a silent prediction. |
| FR-18 | Provide at least one valid example input. | `example_input.json` contains exactly 30 numbers, in order, taken from a real test row (or the dataset mean). It is used in README and in testing. |

### 4.6 Task 6 — README and Reproducibility

| ID | Requirement | Acceptance criteria |
|---|---|---|
| FR-17 | Provide README.md with system requirements, install instructions, exact train and predict commands, dataset source, CV results, final metrics, decisions, and known limitations. | README contains all items listed. Commands in README work when copied as-is. |
| FR-17a | Provide `requirements.txt` with pinned or minimum versions. | File lists: scikit-learn, pandas, numpy, matplotlib, joblib, and seaborn if used. Versions are stated (for example, `scikit-learn>=1.3`). |

### 4.7 Bonus

| ID | Requirement | Acceptance criteria |
|---|---|---|
| FR-19 | Optional FastAPI `/predict` endpoint. | `POST /predict` accepts JSON (see Section 8.2), returns class + probabilities, and returns HTTP 400 with a clear message for invalid input. Only attempted after FR-01 to FR-18 are done. |

---

## 5. Data Requirements

| Item | Requirement |
|---|---|
| Dataset | sklearn Breast Cancer Wisconsin, `load_breast_cancer()`. No download, no external file. |
| Rows / columns | 569 rows, 30 feature columns + 1 target column. |
| Feature types | All 30 features are numerical (float). No categorical encoding is needed. |
| Target | Integer 0 or 1. 0 = malignant, 1 = benign. `target_names = ["malignant", "benign"]`. |
| Missing values | Check with `df.isna().sum()`. Expected 0. If any appear, report them and do not silently fill them without documenting the method. |
| Duplicates | Check with `df.duplicated().sum()`. If any, remove duplicates before splitting and record the count. |
| Feature order | Fixed order from `feature_names`. This order must be used in `example_input.json` and in `predict.py`. Never reorder features without updating all three places. |
| Data use | No personal, banking, or medical records beyond this public sklearn dataset. No new patient data. |

---

## 6. Input Validation Rules for `predict.py`

`predict.py` must accept input in one of these two simple ways (choose one and document it in README):

- **Option A (recommended):** `python predict.py --input example_input.json`
- **Option B:** `python predict.py 17.99 10.38 ...` (30 numbers on the command line)

The JSON format for Option A:

```json
{
  "features": [17.99, 10.38, 122.8, 1001.0, 0.1184, 0.2776, 0.3001, 0.1471, 0.2419, 0.07871, 1.095, 0.9053, 8.589, 153.4, 0.006399, 0.04904, 0.05373, 0.01587, 0.03003, 0.006193, 25.38, 17.33, 184.6, 2019.0, 0.1622, 0.6656, 0.7119, 0.2654, 0.4601, 0.1189]
}
```

### 6.1 Validation table

| Case | Rule | Error message (exact text to print) | Exit |
|---|---|---|---|
| Wrong count | `len(features) != 30` | `Error: Expected 30 features, got N.` | Exit 1, no prediction |
| Missing value | Any value is `null` / `None` / `NaN` | `Error: Missing value found at position i. All 30 features must have a number.` | Exit 1, no prediction |
| Non-numeric | Any value is text, boolean, list, or object | `Error: Non-numeric value at position i: 'X'. All features must be numbers.` | Exit 1, no prediction |
| Empty input | File missing, empty file, or empty list | `Error: No input provided. Provide 30 numeric features.` | Exit 1, no prediction |
| File not found | Input JSON file does not exist | `Error: Input file not found: <path>.` | Exit 1, no prediction |
| Valid input | 30 finite numbers | No error. Print class, label, and probabilities. | Exit 0 |

### 6.2 Success output

On valid input, print:

```
Prediction: 0 (malignant)
Probabilities: malignant=0.92, benign=0.08
```

Or the equivalent for class 1. Probabilities must come from `predict_proba()` and must sum to 1.0 (within rounding).

### 6.3 Rules

- Validation happens **before** calling `model.predict()`.
- No silent filling of missing values with 0 or mean at prediction time.
- No prediction is returned for invalid input.
- Feature order is never guessed — it is the sklearn order, listed in README.

---

## 7. Non-Functional Requirements

| ID | Requirement | Acceptance criteria |
|---|---|---|
| NFR-01 | **Reproducibility.** Same code + same seed = same split, same CV, same metrics. | `random_state=42` is used for split, CV, Dummy, Logistic Regression, and Random Forest. A second run of `train.py` gives the same test metrics (to 3 decimal places). |
| NFR-02 | **Zero leakage.** No test information in training, scaling, or selection. | Scaler is inside Pipeline. CV is on train only. Test is evaluated once. A leakage check (Section 10.1) passes. |
| NFR-03 | **Performance.** Fast on a normal laptop, no GPU. | Training all 3 models with CV finishes in under 2 minutes. One prediction finishes in under 1 second. |
| NFR-04 | **Portability.** Runs on Python 3.10+ on Windows / macOS / Linux. | No OS-specific paths, no absolute paths in code, no GPU code. `requirements.txt` installs on a clean environment. |
| NFR-05 | **Maintainability.** Simple code a fresher can explain. | Short functions, plain variable names, comments only where needed, no fancy formatting, no unused imports, no extra folders. One training file (`train.py` or one notebook). |
| NFR-06 | **Usability.** Clear commands and clear errors. | README has copy-paste commands. `predict.py --help` shows usage. Errors are in plain English (Section 6). |
| NFR-07 | **Reliability.** Saved model loads and predicts without retraining. | `model.joblib` loads on a fresh Python run and predicts on `example_input.json` correctly. |

---

## 8. Interface Requirements

### 8.1 CLI

```bash
# 1. Install
pip install -r requirements.txt

# 2. Train (creates model.joblib, figures, metrics)
python train.py

# 3. Predict from example file
python predict.py --input example_input.json

# 4. Predict from command-line numbers (if Option B is used)
python predict.py 17.99 10.38 122.8 1001.0 0.1184 0.2776 0.3001 0.1471 0.2419 0.07871 1.095 0.9053 8.589 153.4 0.006399 0.04904 0.05373 0.01587 0.03003 0.006193 25.38 17.33 184.6 2019.0 0.1622 0.6656 0.7119 0.2654 0.4601 0.1189
```

If a notebook is used instead of `train.py`, the equivalent is: open `training.ipynb` and run all cells top to bottom.

### 8.2 FastAPI (optional bonus)

Run:

```bash
uvicorn app:app --reload
```

**Request — `POST /predict`**

```json
{
  "features": [17.99, 10.38, 122.8, 1001.0, 0.1184, 0.2776, 0.3001, 0.1471, 0.2419, 0.07871, 1.095, 0.9053, 8.589, 153.4, 0.006399, 0.04904, 0.05373, 0.01587, 0.03003, 0.006193, 25.38, 17.33, 184.6, 2019.0, 0.1622, 0.6656, 0.7119, 0.2654, 0.4601, 0.1189]
}
```

**Success response — HTTP 200**

```json
{
  "prediction": 0,
  "label": "malignant",
  "probabilities": {
    "malignant": 0.92,
    "benign": 0.08
  }
}
```

**Error response — HTTP 400**

```json
{
  "error": "Expected 30 features, got 29."
}
```

Same validation rules as Section 6 apply.

---

## 9. Repository Structure

Minimal structure, as instructed by the candidate. One repo, no extra folders.

```
Equilym Task/
  PRD.md
  SRS.md
  README.md
  requirements.txt
  train.py                 # OR training.ipynb (one only)
  predict.py
  app.py                   # optional, FastAPI bonus only
  model.joblib
  example_input.json
  figures/
    class_distribution.png
    correlation_heatmap.png
    confusion_matrix.png
  metrics/
    model_comparison.csv
    final_metrics.json
```

If one notebook is enough, `train.py` is replaced by `training.ipynb` and no other training file is added. Do not create extra folders for helpers, utils, or src.

---

## 10. Testing and Verification Plan

### 10.1 Leakage checks

| Check | How to test | Pass if |
|---|---|---|
| Scaler fitted on train only | Search code for `fit` on full data before split; check that scaler is inside Pipeline | No scaler fit outside Pipeline / train data |
| CV inside Pipeline | Check `cross_val_score(pipeline, X_train, y_train)` | Preprocessing is refitted in each fold |
| Test used once | Check that test data appears only in final evaluation code | No model selection, scaling, or tuning uses `X_test` |
| Duplicate handling | If duplicates were removed, they were removed before splitting | No identical row appears in both train and test (check after split) |

### 10.2 Reproducibility check

1. Run `python train.py` twice.
2. Compare test accuracy, malignant recall, and FN count.
3. Pass if the numbers match to 3 decimal places.

### 10.3 Input-validation test cases for `predict.py`

| Test | Input | Expected |
|---|---|---|
| T-01 Valid | `example_input.json` (30 numbers) | Class + probabilities, exit 0 |
| T-02 Wrong count | 29 numbers | `Error: Expected 30 features, got 29.` |
| T-03 Wrong count | 31 numbers | `Error: Expected 30 features, got 31.` |
| T-04 Missing value | One value is `null` | `Error: Missing value found at position i...` |
| T-05 Non-numeric | One value is `"abc"` | `Error: Non-numeric value at position i: 'abc'...` |
| T-06 Empty input | Empty list / missing file | `Error: No input provided...` or `Error: Input file not found...` |
| T-07 Saved model loads | Fresh Python run, `joblib.load("model.joblib")` | Loads and predicts without error |

### 10.4 Metrics verification

- Recompute accuracy, precision, recall, F1 from the confusion matrix by hand for one model and check they match sklearn output.
- Check that malignant recall = TP_malignant / (TP_malignant + FN), where TP_malignant is malignant correctly predicted and FN is malignant predicted benign.
- Check that probabilities from `predict_proba()` sum to 1.0.

### 10.5 Final checklist before submission

- [ ] All 6 tasks are present in code / notebook and README.
- [ ] CV table, test metrics, confusion matrix, malignant recall, FN count are all stated.
- [ ] `model.joblib`, `predict.py`, `example_input.json`, `requirements.txt`, `README.md` are present.
- [ ] `predict.py` passes T-01 to T-07.
- [ ] README commands work when copied.
- [ ] No test data was used for training or selection.
- [ ] AI assistance is disclosed in README.
- [ ] Repo is named `Equilym Task` and contains no personal files.

---

## 11. Limitations and Ethical Notes

1. **Not for clinical use.** This is an educational exercise. The model was trained on 569 rows from a public dataset. It is not validated on real patients, not approved for diagnosis, and must never be used to make a medical decision.
2. **Small dataset.** 569 rows is small for medical data. Results may not generalise to other hospitals, machines, or populations.
3. **No fairness check.** The dataset has no age, ethnicity, or hospital information. Fairness across groups cannot be checked from this data.
4. **Accuracy is not safety.** High accuracy can hide missed malignant cases. Always report malignant recall and FN count alongside accuracy.
5. **Threshold is fixed.** The default 0.5 threshold was used. Changing it changes the FN/FP trade-off and must be documented and justified, not done silently.
6. **No explainability beyond feature importance.** Random Forest feature importance and Logistic Regression coefficients can show which features matter, but they do not explain a single prediction in clinical terms.
7. **AI assistance disclosure.** Substantive AI assistance used to draft code, PRD, and SRS must be disclosed in README, per the assessment brief. The candidate must be able to explain the solution in the interview.

---

## 12. Traceability — Requirement IDs

**Functional:** FR-01 Load, FR-02 EDA stats, FR-03 Missing/duplicates, FR-04 Plots + 5 features, FR-05 Split, FR-06 Scaling/Pipeline, FR-07 Dummy, FR-08 Logistic Regression, FR-09 Random Forest, FR-10 CV, FR-11 Test metrics, FR-12 Malignant recall/FN, FR-13 Confusion matrix, FR-14 Save model, FR-15 predict.py, FR-16 Validation, FR-17 README/requirements, FR-18 Example input, FR-19 FastAPI.

**Non-functional:** NFR-01 Reproducibility, NFR-02 Zero leakage, NFR-03 Performance, NFR-04 Portability, NFR-05 Maintainability, NFR-06 Usability, NFR-07 Reliability.
