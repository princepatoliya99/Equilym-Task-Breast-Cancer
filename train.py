"""Train, compare and evaluate the Set A classifiers using the bundled sklearn data."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
SEED = 42
LABELS = ["malignant", "benign"]  # sklearn labels 0 and 1 in this order


def inspect_data():
    data = load_breast_cancer(as_frame=True)
    frame = data.frame
    missing = frame.isna().sum()
    duplicates = int(frame.duplicated().sum())
    print("First 10 rows\n", frame.head(10).to_string(index=False))
    print("\nShape including target:", frame.shape)
    print("\nSummary statistics\n", frame.describe().T.to_string())
    print("\nTarget labels and counts\n", frame.target.map(dict(enumerate(LABELS))).value_counts())
    print("\nMissing counts by column\n", missing.to_string())
    print("Total missing:", missing.sum())
    print("Duplicate rows:", duplicates)
    if missing.sum():
        raise ValueError("Missing values found. Review and document handling before training.")
    if duplicates:
        print(f"Kept the first occurrence of each duplicate. Removed {duplicates} rows.")
    else:
        print("No duplicates found, no rows removed.")
    return frame.drop_duplicates(), list(data.feature_names), duplicates


def plot_eda(frame, names, directory):
    counts = frame.target.value_counts().reindex([0, 1])
    fig, ax = plt.subplots(figsize=(6, 3.6), layout="constrained")
    bars = ax.barh(["Malignant (0)", "Benign (1)"], counts, color=["#a94b52", "#24776e"])
    ax.bar_label(bars, labels=[f"{n}  ({n / len(frame):.1%})" for n in counts], padding=6)
    ax.set(xlabel="Samples", xlim=(0, counts.max() * 1.34), title="Class distribution")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(directory / "class_distribution.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10.7, 9.6), layout="constrained")
    image = ax.imshow(frame[names].corr(), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(names)), labels=names, rotation=90, fontsize=7.5)
    ax.set_yticks(range(len(names)), labels=names, fontsize=7.5)
    for boundary in [9.5, 19.5]:
        ax.axhline(boundary, color="white", linewidth=1)
        ax.axvline(boundary, color="white", linewidth=1)
    ax.set_title("Correlation among the 30 measurements", pad=12)
    fig.colorbar(image, ax=ax, shrink=0.72, label="Pearson correlation")
    fig.savefig(directory / "correlation_heatmap.png", dpi=165)
    plt.close(fig)


def candidate_pipelines():
    classifiers = {
        "Stratified dummy": DummyClassifier(strategy="stratified", random_state=SEED),
        "Logistic regression": LogisticRegression(max_iter=1000, random_state=SEED),
        "Random forest": RandomForestClassifier(n_estimators=200, random_state=SEED),
    }
    pipelines = {}
    for name, model in classifiers.items():
        scaler = StandardScaler() if name == "Logistic regression" else "passthrough"
        pipelines[name] = Pipeline([("scaler", scaler), ("model", model)])
    return pipelines


def score_fold(pipeline, features, truth):
    predicted = pipeline.predict(features)
    matrix = confusion_matrix(truth, predicted, labels=[0, 1])
    return {
        "accuracy": np.mean(predicted == truth),
        "macro_f1": f1_score(truth, predicted, average="macro"),
        "misses": matrix[0, 1],
        "false_alarms": matrix[1, 0],
    }


def compare_models(pipelines, features, truth):
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []
    for name, pipeline in pipelines.items():
        scores = cross_validate(pipeline, features, truth, cv=folds, scoring=score_fold,
                                error_score="raise")
        misses = int(scores["test_misses"].sum())
        rows.append({
            "model": name,
            "mean_accuracy": scores["test_accuracy"].mean(),
            "std_accuracy": scores["test_accuracy"].std(),
            "mean_macro_f1": scores["test_macro_f1"].mean(),
            "std_macro_f1": scores["test_macro_f1"].std(),
            "pooled_malignant_recall": 1 - misses / int((truth == 0).sum()),
            "pooled_malignant_misses": misses,
            "pooled_benign_false_alarms": int(scores["test_false_alarms"].sum()),
        })
    comparison = pd.DataFrame(rows)
    learned_models = rows[1:]  # The dummy is the assessment baseline.
    best = min(learned_models, key=lambda row: (row["pooled_malignant_misses"], -row["mean_macro_f1"]))
    return comparison, best["model"]


def training_observations(features, truth):
    correlations = features.corrwith(truth)
    strongest = correlations.abs().nlargest(5).index
    medians = features[["worst radius", "mean area"]].groupby(truth).median()
    medians.index = LABELS
    return {
        "feature_correlations_with_label_1": correlations.loc[strongest].to_dict(),
        "training_class_medians": medians.to_dict(orient="index"),
    }


def plot_confusion(matrix, path):
    fig, ax = plt.subplots(figsize=(5.4, 4.4), layout="constrained")
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=matrix.max())
    outcomes = [["Detected", "Missed malignant"], ["Benign false alarm", "Correct benign"]]
    for actual, predicted in np.ndindex(2, 2):
        count = matrix[actual, predicted]
        color = "white" if count > matrix.max() / 2 else "#102b40"
        ax.text(predicted, actual, f"{count}\n{outcomes[actual][predicted]}",
                ha="center", va="center", color=color, fontsize=11)
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=LABELS, yticklabels=LABELS,
           xlabel="Predicted class", ylabel="Actual class", title="Held-out test predictions")
    fig.savefig(path, dpi=175)
    plt.close(fig)


def evaluate(pipeline, features, truth):
    predicted = pipeline.predict(features)
    matrix = confusion_matrix(truth, predicted, labels=[0, 1])
    report = classification_report(truth, predicted, labels=[0, 1], target_names=LABELS,
                                   output_dict=True, zero_division=0)
    malignant_column = list(pipeline.classes_).index(0)
    malignant_probabilities = pipeline.predict_proba(features)[:, malignant_column]
    errors = []
    for pos in np.flatnonzero(predicted != truth):
        row = features.iloc[[pos]]
        errors.append({
            "dataset_row": int(row.index[0]),
            "actual": LABELS[int(truth.iloc[pos])],
            "predicted": LABELS[int(predicted[pos])],
            "probability_malignant": float(malignant_probabilities[pos]),
            "worst_radius": float(row["worst radius"].iloc[0]),
            "mean_area": float(row["mean area"].iloc[0]),
        })
    return {
        "classification_report": report,
        "confusion_matrix_actual_by_predicted": matrix.tolist(),
        "malignant_recall": float(matrix[0, 0] / matrix[0].sum()),
        "malignant_predicted_benign": int(matrix[0, 1]),
        "benign_predicted_malignant": int(matrix[1, 0]),
        "misclassified_public_rows": errors,
    }


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def train(output):
    figures = output / "figures"
    metrics = output / "metrics"
    figures.mkdir()
    metrics.mkdir()
    frame, names, duplicates = inspect_data()
    plot_eda(frame, names, figures)
    X_train, X_test, y_train, y_test = train_test_split(
        frame[names], frame.target, test_size=0.2, stratify=frame.target, random_state=SEED
    )
    observations = training_observations(X_train, y_train)
    print("\nTraining-only EDA\n", json.dumps(observations, indent=2))
    pipelines = candidate_pipelines()
    comparison, winner = compare_models(pipelines, X_train, y_train)
    comparison.to_csv(metrics / "model_comparison.csv", index=False, float_format="%.9f")
    print("\nFive-fold training CV\n", comparison.to_string(index=False))
    print("\nSelected by training CV:", winner)
    pipeline = pipelines[winner].fit(X_train, y_train)

    # Model choice and decision rule are fixed before this evaluation.
    results = evaluate(pipeline, X_test, y_test)
    results.update({
        "selected_model": winner, "random_state": SEED, "default_probability_cutoff": 0.5,
        "class_order": LABELS, "train_rows": len(X_train), "test_rows": len(X_test),
        "train_counts": {LABELS[i]: int((y_train == i).sum()) for i in (0, 1)},
        "test_counts": {LABELS[i]: int((y_test == i).sum()) for i in (0, 1)},
        "duplicate_rows_removed": duplicates, "training_observations": observations,
        "example_dataset_row": int(X_test.index[0]),
    })
    plot_confusion(np.array(results["confusion_matrix_actual_by_predicted"]),
                   figures / "confusion_matrix.png")
    save_json(metrics / "final_metrics.json", results)
    save_json(output / "example_input.json", {"features": X_test.iloc[0].tolist()})
    joblib.dump(pipeline, output / "model.joblib", compress=3)
    print("\nFinal test metrics\n", json.dumps(results["classification_report"], indent=2))
    print(f"Malignant recall = {results['malignant_recall']:.6f}")
    print("Malignant predicted benign (FN) =", results["malignant_predicted_benign"])
    print("Benign predicted malignant (FP) =", results["benign_predicted_malignant"])


def main():
    # Stage a complete run before replacing any previously usable output.
    with TemporaryDirectory(dir=ROOT) as temporary:
        staged = Path(temporary)
        train(staged)
        for source in sorted(staged.rglob("*")):
            if source.is_file():
                destination = ROOT / source.relative_to(staged)
                destination.parent.mkdir(exist_ok=True)
                source.replace(destination)


if __name__ == "__main__":
    main()
