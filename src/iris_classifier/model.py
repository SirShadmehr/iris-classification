"""Data loading, model training, and evaluation for Iris classification."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

FEATURE_COLUMNS = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
]
TARGET_COLUMN = "species"
ALL_COLUMNS = [*FEATURE_COLUMNS, TARGET_COLUMN]
RANDOM_STATE = 42


def load_dataset(data_path: str | Path) -> tuple[pd.DataFrame, pd.Series]:
    """Load and validate the comma-separated Iris dataset."""
    data_path = Path(data_path)
    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    frame = pd.read_csv(data_path, header=None, names=ALL_COLUMNS)
    if frame.empty:
        raise ValueError("The dataset is empty.")
    if frame.isnull().any().any():
        raise ValueError("The dataset contains missing values.")

    for column in FEATURE_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="raise")

    if not frame[TARGET_COLUMN].isin(
        {"Iris-setosa", "Iris-versicolor", "Iris-virginica"}
    ).all():
        raise ValueError("The dataset contains an unknown Iris species label.")

    return frame[FEATURE_COLUMNS], frame[TARGET_COLUMN]


def build_model() -> Pipeline:
    """Create a leakage-safe preprocessing and classification pipeline."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("classifier", SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE)),
        ]
    )


def train_and_evaluate(
    data_path: str | Path,
    model_path: str | Path = "models/iris_svm_pipeline.joblib",
    metrics_path: str | Path = "reports/metrics.json",
) -> dict:
    """Train on a stratified split, cross-validate on training data, and save artifacts."""
    features, target = load_dataset(data_path)
    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=target,
    )

    model = build_model()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    metrics = {
        "test_accuracy": float(accuracy_score(y_test, predictions)),
        "test_macro_f1": float(f1_score(y_test, predictions, average="macro")),
        "cv_accuracy_mean": float(cv_scores.mean()),
        "cv_accuracy_std": float(cv_scores.std()),
        "classification_report": classification_report(
            y_test, predictions, output_dict=True, zero_division=0
        ),
        "test_samples": int(len(y_test)),
        "random_state": RANDOM_STATE,
    }

    model_path = Path(model_path)
    metrics_path = Path(metrics_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Iris species classifier.")
    parser.add_argument("--data", type=Path, default=Path("data/iris.data"))
    parser.add_argument(
        "--model-output", type=Path, default=Path("models/iris_svm_pipeline.joblib")
    )
    parser.add_argument("--metrics-output", type=Path, default=Path("reports/metrics.json"))
    args = parser.parse_args()

    metrics = train_and_evaluate(args.data, args.model_output, args.metrics_output)
    print(f"Test accuracy: {metrics['test_accuracy']:.3f}")
    print(f"Test macro F1: {metrics['test_macro_f1']:.3f}")
    print(f"5-fold CV accuracy: {metrics['cv_accuracy_mean']:.3f} "
          f"+/- {metrics['cv_accuracy_std']:.3f}")
    print(f"Saved model to: {args.model_output}")
    print(f"Saved metrics to: {args.metrics_output}")


if __name__ == "__main__":
    main()
