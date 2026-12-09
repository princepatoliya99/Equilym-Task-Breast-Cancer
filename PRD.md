# Product Requirements Document (PRD) — Breast Cancer Classification

**Project:** Breast Cancer Classification — Set A
**Type:** Binary classification, numerical features
**Context:** AI/ML Engineer (Fresher) Campus Assessment, Equilym Technologies, Ahmedabad
**Time limit:** 180 minutes | **Total marks:** 70 (+5 bonus)
**Status:** Educational exercise only. NOT a clinically validated diagnosis tool.
**Dataset source:** https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html

---

## 1. Overview and Problem Statement

### 1.1 Problem

Breast tissue measurements (30 numerical features from digitised cell-nucleus images) need to be classified as malignant (label 0) or benign (label 1).

The product is a small, reproducible machine learning system that:

1. Explores the data honestly,
2. Trains models without data leakage,
3. Evaluates them on a held-out test set,
4. Explains its errors, especially missed malignant cases,
5. Saves a complete pipeline that can predict on 30 new values.

### 1.2 Why this matters for assessment

The evaluator does not only want high accuracy. The brief says:

> "Working, understandable and defensible ML engineering is more valuable than obtaining an unusually high accuracy score."

A missed malignant case (false negative) is far more costly than a benign false alarm. The system must therefore choose a model by error cost, not by accuracy alone.

### 1.3 Dataset at a glance

| Item | Value |
|---|---|
| Source | `sklearn.datasets.load_breast_cancer()` |
| Samples | 569 |
| Features | 30 numerical features |
| Classes | 2 — 0 = malignant (212, 37.3%), 1 = benign (357, 62.7%) |
| Missing values | 0 expected — must be verified in code |
| Duplicates | To be checked and reported in code |
| Feature groups | 10 mean features, 10 error (standard error) features, 10 worst features |
| Example features | mean radius, mean texture, mean perimeter, mean area, mean smoothness, mean compactness, mean concavity, mean concave points, mean symmetry, mean fractal dimension, and the same 10 as error and worst |

---

## 2. Goals and Non-Goals

### 2.1 Goals

| ID | Goal |
|---|---|
| G-01 | Deliver a complete, runnable solution in 180 minutes that covers all 6 required tasks. |
| G-02 | Prove there is no data leakage: all preprocessing is fitted on training data only, inside a Pipeline. |
| G-03 | Compare a Dummy baseline, Logistic Regression, and Random Forest with 5-fold stratified CV. |
| G-04 | Report test accuracy, precision, recall, F1, confusion matrix, malignant recall, and malignant cases predicted as benign. |
| G-05 | Ship a working `predict.py` that accepts exactly 30 ordered numbers and returns class + probabilities, with clear validation errors. |
| G-06 | Make the work reproducible by any evaluator with 3 commands: install, train, predict. |
| G-07 | Explain the recall vs. false-alarm trade-off in plain language and how to monitor it. |

### 2.2 Non-Goals

| Item | Why out of scope |
|---|---|
| Clinical diagnosis or medical advice | This is an educational dataset. No clinical validation, no patient data, no deployment in a hospital. |
| Deep learning / GPU models | Not required, not needed for 569 rows and 30 features. |
| Hyperparameter tuning as the main goal | Simple, defensible defaults first. Tuning only if time remains after all core tasks are done. |
| New data collection | Only the sklearn dataset is used. No external patient records. |
| Production monitoring, auth, database | Out of scope for a 180-minute assessment, except for the optional FastAPI bonus. |
| Optimising accuracy to 100% | A 100% score would be suspicious. A realistic 95–98% with honest error analysis is the target. |

---

## 3. Target Users

| User | What they need | How this PRD serves them |
|---|---|---|
| **Evaluator / Interviewer** | Run the code quickly, check metrics, test `predict.py` with a wrong input, ask "why did you choose this model?" and "explain this misclassification". | Clear README, exact commands, saved `model.joblib`, example input, CV and test tables, error analysis section. |
| **Candidate (PP)** | A simple solution he can explain line by line in the interview, without memorising complex code. | Simple code, one notebook / one `train.py`, short functions, plain comments, decisions written in README. |
| **Future reader** | Understand what was done, what was not done, and what the limits are, without running the code. | PRD + SRS + README with the same numbers and the same decisions. |

---

## 4. User Stories

| ID | User story | Acceptance |
|---|---|---|
| US-01 | As an evaluator, I want to run `pip install -r requirements.txt`, then `python train.py`, and get the same metrics, so I can trust the result. | NFR-01, FR-17 |
| US-02 | As an evaluator, I want to see EDA (10 rows, shape, stats, class plot, heatmap) so I know the candidate looked at the data. | FR-02, FR-03, FR-04 |
| US-03 | As an evaluator, I want to see 5-fold CV scores for 3 models, so I can see the selection was not based on the test set. | FR-10 |
| US-04 | As an evaluator, I want the malignant recall and the number of malignant cases predicted benign, stated in numbers, not only accuracy. | FR-12 |
| US-05 | As an evaluator, I want to run `python predict.py` with 30 numbers and get a class and probabilities, and get a clear error for 29 numbers or text input. | FR-15, FR-16 |
| US-06 | As a candidate, I want to explain in 2 minutes why I chose the final model, using error cost, not accuracy. | FR-12, Section 9 |
| US-07 | As a candidate, I want one folder, one notebook / train script, and no extra folders, so I do not get confused in the interview. | Section 8 |

---

## 5. Scope

### 5.1 In scope

- EDA, split, scaling, CV, evaluation, error analysis, serialization, inference, README.
- DummyClassifier (strategy=`stratified`), Logistic Regression, Random Forest.
- StandardScaler inside Pipeline for Logistic Regression. Random Forest does not need scaling, but it is kept in the same Pipeline pattern for consistency, or a Pipeline without a scaler — documented in code.
- Figures: class distribution, correlation heatmap.
- Metrics: accuracy, precision, recall, F1 (per class and macro), confusion matrix, CV mean ± std.
- `model.joblib`, `predict.py`, `requirements.txt`, `README.md`, `example_input.json`.
- Special reasoning question answered in README / notebook.
- Optional FastAPI `/predict` endpoint (+5 marks) only after core work is complete.

### 5.2 Out of scope

- Any model other than the 3 listed above as the main models.
- SMOTE, resampling, or threshold tuning as a hidden step — if used, it must be inside the Pipeline and documented. Default: no resampling.
- Clinical claims, sensitivity/specificity as medical terms without the educational disclaimer.
- Web UI, dashboard, or mobile app.

---

## 6. Success Metrics

Success is not "highest accuracy". Success is "all marks earned, no leakage, explainable choice".

| Metric | Target | Why |
|---|---|---|
| Test accuracy | ≥ 0.95 | Realistic for this dataset with Logistic Regression / Random Forest. |
| Test F1 (macro) | ≥ 0.95 | Shows both classes are handled well. |
| **Malignant recall (label 0)** | **≥ 0.93, aim ≥ 0.95** | Main safety metric. On 114 test rows, about 43 are malignant. Recall 0.95 means at most 2 missed malignant cases. |
| Malignant predicted benign (FN) | ≤ 3 on test set, stated as a number | Directly required by Task 4. Must be printed, not hidden. |
| Benign precision / recall | Reported, not optimised at the cost of malignant recall | Trade-off must be visible. |
| CV mean accuracy (train, 5-fold) | ≥ 0.95 for the selected model, with std reported | Proves the result is stable, not a lucky split. |
| Dummy baseline accuracy | Reported, must be below ML models (about 0.62) | Proves the ML models add value. |
| Leakage check | **Zero leakage: 0 violations** | Scaler / Pipeline fitted on train only. No test data used in EDA decisions, scaling, or model selection. Test used once, at the end. |
| Reproducibility | Same metrics on a second run with `random_state=42` | Same split, same CV, same seed everywhere. |
| `predict.py` validation | 100% of invalid test cases return a clear error, no crash, no silent wrong prediction | Wrong count, missing value, non-numeric input. See SRS Section 6. |
| Documentation | README answers: how to install, train, predict, what the metrics are, what the limits are | 5 marks for Task 6 depend on this. |
| Bonus | FastAPI `/predict` works if attempted | +5 marks only, never at the cost of core tasks. |

**Failure condition:** If malignant recall is high but the code leaks test data into training, the submission fails on defensibility even if accuracy is 99%.

---

## 7. Deliverables

| Deliverable | File / folder | Required? |
|---|---|---|
| Training code | `train.py` OR `training.ipynb` — one only, simple | Yes |
| Inference script | `predict.py` | Yes |
| Saved model | `model.joblib` (full Pipeline: scaler + classifier) | Yes |
| Figures | `figures/class_distribution.png`, `figures/correlation_heatmap.png`, `figures/confusion_matrix.png` | Yes |
| Metrics | `metrics/model_comparison.csv` and `metrics/final_metrics.json` (or a table in README) | Yes |
| Example input | `example_input.json` — exactly 30 numbers, in feature order | Yes |
| Dependencies | `requirements.txt` | Yes |
| Documentation | `README.md` | Yes |
| Specs (this submission) | `PRD.md`, `SRS.md` | Yes, for this PRD/SRS task |
| Optional bonus | `app.py` (FastAPI) | Optional, +5 |
| Delivery | One ZIP or one GitHub repo link: `Equilym Task` | Yes |

Repository rule (candidate instruction): minimal folder, one repo named `Equilym Task`, simple code, no extra folders unless needed. If one notebook is enough, do not create extra folders.

---

## 8. Milestones — 180-Minute Timeline

| Time | Milestone | Output |
|---|---|---|
| 0–30 min | EDA | DataFrame, 10 rows, shape, stats, missing/duplicates, class plot, heatmap, 5 informative features, 2 observations |
| 30–50 min | Split + Pipeline | 80/20 stratified split (455 train / 114 test), StandardScaler in Pipeline, fit on train only |
| 50–90 min | Models + CV | Dummy, Logistic Regression, Random Forest; 5-fold StratifiedKFold CV; comparison table; selection logic written down |
| 90–120 min | Final evaluation | Test metrics, confusion matrix, malignant recall, FN count, error explanation, model choice by error cost |
| 120–150 min | Save + predict | `model.joblib`, `predict.py` with validation, test with `example_input.json` + 3 invalid inputs |
| 150–170 min | README + checks | README, requirements, re-run train once to check reproducibility, check all 6 tasks against the checklist |
| 170–180 min | Final check / bonus | Zip / push to GitHub, verify files open, FastAPI only if everything above is done |

If time runs short, cut the FastAPI bonus first, then extra plots — never cut validation, malignant recall, or README.

---

## 9. Special Reasoning Question — Answer to Include

**Question:** Does optimising for malignant recall increase benign false alarms, and how would you monitor that trade-off?

**Answer to write in the report (short version):**

Yes, usually. To catch more malignant cases you lower the threshold for calling a case malignant, so more benign cases are also flagged as malignant. That means more false positives (benign predicted malignant), more follow-up tests, more worry, and more cost.

You monitor it with:

1. The confusion matrix on every new evaluation — track FN (malignant missed) and FP (benign flagged) separately, not only accuracy.
2. Precision for the malignant class and recall for the malignant class together.
3. A precision-recall curve and the F1 score at the chosen threshold.
4. In a real system, a log of predictions vs. outcomes over time, reviewed regularly, with an alert if FN rises or FP rises sharply.

For this assessment, the chosen model must state its threshold (default 0.5) and its FN/FP counts. No threshold change is made silently.

---

## 10. Risks and Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Data leakage (scaler fitted on full data) | Loss of marks, untrustworthy metrics | Use Pipeline, fit only on train, CV inside Pipeline, test used once at the end. Add a leakage check in testing. |
| Choosing by accuracy only | Wrong model, unsafe for screening | Choose by malignant recall + FN count first, then F1 / accuracy. Write the logic down. |
| Overfitting to test set by trying many models | Inflated test score | Model selection uses CV on train only. Test is final evaluation only. |
| `predict.py` crashes on bad input in the interview | Loss of Task 5 marks | Validate count, missing, non-numeric; return clear errors; test 3 invalid cases before submission. |
| Small test set noise | 1 error = ~0.9% change | Report CV mean ± std as well as test metrics; do not claim 100% certainty. |
| Confusing label order (0=malignant) | Wrong recall reported | State label mapping in every table: 0 = malignant, 1 = benign. Use `target_names` from sklearn. |
| Time overrun on plots / FastAPI | Core tasks incomplete | Follow the 180-minute plan. Bonus last. |

---

## 11. Assumptions

| ID | Assumption | Notes |
|---|---|---|
| A-01 | The two required ML classifiers are Logistic Regression and Random Forest. | The Set A PDF says "both required ML classifiers" without naming them in the extracted text. The candidate brief for this task names Logistic Regression and Random Forest. If the evaluator expected a different pair, the same Pipeline, CV, and evaluation method still apply — only the model names change. |
| A-02 | Dummy baseline uses `DummyClassifier(strategy="stratified", random_state=42)`. | Gives a realistic baseline (~62% accuracy, matching the benign share) instead of a trivial majority-class baseline. |
| A-03 | Default decision threshold is 0.5. | No threshold tuning unless documented and justified by error cost. |
| A-04 | No missing values and no duplicate rows in the sklearn dataset. | Must still be checked in code and reported. If any are found, they are reported and handled before splitting. |
| A-05 | Logistic Regression uses `max_iter=1000`. | Default 100 can fail to converge on scaled 30-feature data. This is a standard, defensible setting. |
| A-06 | Random Forest uses 200 trees, `random_state=42`. | Good balance of stability and speed on CPU. |
| A-07 | AI assistance is disclosed. | Per the brief: "disclose substantive AI assistance" and reference external work. A short disclosure line goes in README. |

---

## 12. Marks-to-Feature Mapping

| Task | Marks | Feature / deliverable | Requirement IDs |
|---|---|---|---|
| 1. EDA | 15 | DataFrame, stats, missing/duplicates, class plot, heatmap, 5 features, 2 observations | FR-01, FR-02, FR-03, FR-04 |
| 2. Preprocessing and split | 10 | 80/20 stratified split, StandardScaler, Pipeline, fit on train only | FR-05, FR-06 |
| 3. Model development and CV | 15 | Dummy + Logistic Regression + Random Forest, 5-fold CV, comparison, selection logic | FR-07, FR-08, FR-09, FR-10 |
| 4. Evaluation and error analysis | 15 | Test metrics, confusion matrix, malignant recall, FN count, safety explanation, model choice | FR-11, FR-12, FR-13 |
| 5. Serialization and inference | 10 | `model.joblib`, `predict.py` (30 values), validation | FR-14, FR-15, FR-16 |
| 6. README and reproducibility | 5 | Requirements, install, train/predict commands, source, CV + final metrics, decisions, limits | FR-17, FR-18 |
| Bonus | +5 | FastAPI `/predict` endpoint | FR-19 |
| **Total** | **70 (+5)** | | |

---

## 13. Requirement IDs — Summary

**Functional:** FR-01 Load data, FR-02 EDA table, FR-03 Missing/duplicates, FR-04 Plots, FR-05 Split, FR-06 Scaling/Pipeline, FR-07 Dummy, FR-08 Logistic Regression, FR-09 Random Forest, FR-10 CV, FR-11 Test metrics, FR-12 Malignant recall/FN, FR-13 Confusion matrix, FR-14 Save model, FR-15 predict.py, FR-16 Validation, FR-17 README, FR-18 Example input, FR-19 FastAPI bonus.

**Non-functional:** NFR-01 Reproducibility, NFR-02 Zero leakage, NFR-03 Performance, NFR-04 Portability, NFR-05 Maintainability, NFR-06 Usability.

Full definitions and acceptance criteria are in the SRS.
