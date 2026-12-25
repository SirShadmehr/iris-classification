from pathlib import Path

import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from iris_classifier.model import FEATURE_COLUMNS, build_model, load_dataset

DATA_PATH = Path(__file__).parents[1] / "data" / "iris.data"


def test_load_dataset_returns_expected_shape_and_columns():
    features, target = load_dataset(DATA_PATH)

    assert features.shape == (150, 4)
    assert list(features.columns) == FEATURE_COLUMNS
    assert target.nunique() == 3


def test_load_dataset_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "missing.data")


def test_model_fits_and_predicts_three_species():
    features, target = load_dataset(DATA_PATH)
    X_train, X_test, y_train, _ = train_test_split(
        features, target, test_size=0.2, random_state=42, stratify=target
    )
    model = build_model().fit(X_train, y_train)
    predictions = model.predict(X_test)

    assert len(predictions) == len(X_test)
    assert set(predictions).issubset(set(target.unique()))
    assert model.predict_proba(X_test.iloc[:1]).shape == (1, 3)


def test_load_dataset_rejects_missing_values(tmp_path):
    bad_data = tmp_path / "bad.data"
    bad_data.write_text("5.1,3.5,,0.2,Iris-setosa\n", encoding="utf-8")

    with pytest.raises(ValueError, match="missing values"):
        load_dataset(bad_data)
