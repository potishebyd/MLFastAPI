from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from inference import predict_churn
from model_storage import ChurnModelBundle, load_churn_model, save_churn_model
from preprocessing import FEATURE_COLUMNS, build_feature_frame, extract_features, prepare_data, split_dataset
from schemas import FeatureVectorChurn, TrainingConfigChurn
from training import train_and_evaluate, train_churn_model


def test_features_exclude_target_and_have_canonical_order(churn_rows):
    shuffled = [dict(reversed(list(row.items()))) for row in churn_rows]
    X, y = extract_features(shuffled)
    assert list(X.columns) == FEATURE_COLUMNS
    assert "churn" not in X.columns
    assert y.tolist() == [row["churn"] for row in churn_rows]


def test_split_is_reproducible_disjoint_and_stratified(churn_rows):
    first = split_dataset(churn_rows)
    second = split_dataset(churn_rows)
    for left, right in zip(first, second):
        if isinstance(left, pd.DataFrame):
            pd.testing.assert_frame_equal(left, right)
        else:
            pd.testing.assert_series_equal(left, right)
    X_train, X_test, y_train, y_test = first
    assert len(X_train) == 48 and len(X_test) == 12
    assert set(X_train.index).isdisjoint(X_test.index)
    assert set(X_train.index) | set(X_test.index) == set(range(60))
    assert y_train.mean() == y_test.mean() == 0.5


def test_imputation_and_scaling_learn_only_from_train(churn_rows):
    X_train, X_test, _, _ = split_dataset(churn_rows)
    train_missing = X_train.index[0]
    churn_rows[train_missing]["monthly_fee"] = None
    churn_rows[train_missing]["region"] = None
    for index in X_test.index:
        churn_rows[index]["monthly_fee"] = 1_000_000.0
    for row in churn_rows:
        row["usage_hours"] = None
    prepared = prepare_data(churn_rows)
    assert not prepared.X_train.isna().any().any()
    assert not prepared.X_test.isna().any().any()
    model, _ = train_and_evaluate(churn_rows)
    numeric = model.named_steps["preprocessor"].named_transformers_["numeric"]
    train_fees = pd.Series([churn_rows[i]["monthly_fee"] for i in X_train.index])
    median = train_fees.median()
    assert numeric.named_steps["imputer"].statistics_[0] == median
    assert numeric.named_steps["scaler"].mean_[0] == pytest.approx(train_fees.fillna(median).mean())
    transformed = model.named_steps["preprocessor"].transform(build_feature_frame(churn_rows))
    assert np.isfinite(transformed.toarray() if hasattr(transformed, "toarray") else transformed).all()


@pytest.mark.parametrize("model_type,parameters", [
    ("logreg", {"C": 0.5}),
    ("random_forest", {"n_estimators": 10, "max_depth": 4}),
])
def test_training_metrics_reproducibility_and_persistence(churn_rows, client_payload, tmp_path, model_type, parameters):
    config = TrainingConfigChurn(model_type=model_type, hyperparameters=parameters)
    model, metrics = train_and_evaluate(churn_rows, config)
    again, repeated_metrics = train_and_evaluate(churn_rows, config)
    _, X_test, _, y_test = split_dataset(churn_rows)
    predicted = model.predict(X_test)
    probabilities = model.predict_proba(X_test)
    assert metrics["accuracy"] == accuracy_score(y_test, predicted)
    assert metrics["f1"] == f1_score(y_test, predicted)
    assert metrics["roc_auc"] == roc_auc_score(y_test, probabilities[:, list(model.classes_).index(1)])
    assert metrics == repeated_metrics
    np.testing.assert_allclose(probabilities, again.predict_proba(X_test))
    path = tmp_path / "saved" / "model.joblib"
    bundle = ChurnModelBundle(model, datetime.now(timezone.utc), metrics, model_type, parameters)
    save_churn_model(bundle, path)
    restored = load_churn_model(path)
    assert restored.model_type == model_type
    for key, value in parameters.items():
        assert restored.hyperparameters[key] == value
    np.testing.assert_allclose(probabilities, restored.model.predict_proba(X_test), rtol=0, atol=0)
    unseen = FeatureVectorChurn(**{**client_payload, "region": "new_region"})
    response = predict_churn(restored.model, [unseen])[0]
    assert sum(response.probabilities.values()) == pytest.approx(1)


@pytest.mark.parametrize("rows", [[], [{"churn": 0}]])
def test_invalid_training_data_is_rejected(rows):
    with pytest.raises(ValueError):
        train_churn_model(rows)


def test_training_rejects_single_class(churn_rows):
    for row in churn_rows:
        row["churn"] = 0
    with pytest.raises(ValueError, match="оба класса"):
        train_churn_model(churn_rows)
