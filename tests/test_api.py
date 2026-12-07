import pytest
from fastapi.testclient import TestClient

import main


def assert_error(response, status, code):
    assert response.status_code == status, response.text
    body = response.json()
    assert set(body) == {"code", "message", "details"}
    assert body["code"] == code
    assert body["message"]
    assert "Traceback" not in response.text
    return body


@pytest.mark.parametrize("config", [
    {"model_type": "logreg", "hyperparameters": {"C": 0.5}},
    {"model_type": "random_forest", "hyperparameters": {"n_estimators": 10, "max_depth": 4}},
])
def test_csv_train_status_predict_and_history(client, isolated_service, client_payload, config):
    assert client.get("/model/status").json()["is_trained"] is False
    assert client.get("/model/metrics").json() == {"latest": None, "history": [], "total": 0}
    assert client.get("/dataset/info").json()["row_count"] == 60
    preview = client.get("/dataset/preview?n=2")
    assert preview.status_code == 200 and len(preview.json()) == 2
    trained = client.post("/model/train", json=config)
    assert trained.status_code == 200, trained.text
    metrics = trained.json()
    assert set(metrics) == {"accuracy", "f1", "roc_auc"}
    assert all(0 <= value <= 1 for value in metrics.values())
    status = client.get("/model/status").json()
    assert status["is_trained"] and status["model_type"] == config["model_type"]
    assert status["metrics"] == metrics
    for key, value in config["hyperparameters"].items():
        assert status["hyperparameters"][key] == value
    single = client.post("/predict", json=client_payload)
    assert single.status_code == 200
    prediction = single.json()
    assert prediction["churn"] in (0, 1)
    assert set(prediction["probabilities"]) == {"0", "1"}
    assert sum(prediction["probabilities"].values()) == pytest.approx(1)
    batch = client.post("/predict", json=[dict(reversed(list(client_payload.items()))), client_payload])
    assert batch.status_code == 200 and len(batch.json()) == 2
    for result in batch.json():
        assert result["churn"] == prediction["churn"]
        assert result["probabilities"] == pytest.approx(prediction["probabilities"])
    history = client.get("/model/metrics").json()
    assert history["total"] == 1
    assert history["latest"]["metrics"] == metrics
    assert history["latest"]["timestamp"] == status["trained_at"]
    assert isolated_service["model"].is_file() and isolated_service["history"].is_file()


def test_model_and_history_reload_on_restart(isolated_service, client_payload):
    with TestClient(main.app) as first:
        assert first.post("/model/train", json={}).status_code == 200
        status = first.get("/model/status").json()
        prediction = first.post("/predict", json=client_payload).json()
    main.app.state.model_bundle = None
    with TestClient(main.app) as restarted:
        assert restarted.get("/model/status").json() == status
        assert restarted.post("/predict", json=client_payload).json() == prediction
        assert restarted.get("/model/metrics").json()["latest"]["metrics"] == status["metrics"]


def test_history_filter_limit_and_order(client):
    for config in ({}, {"model_type": "random_forest", "hyperparameters": {"n_estimators": 5}}, {}):
        assert client.post("/model/train", json=config).status_code == 200
    history = client.get("/model/metrics?limit=2").json()
    assert history["total"] == 3 and len(history["history"]) == 2
    assert history["history"][0]["timestamp"] >= history["history"][1]["timestamp"]
    filtered = client.get("/model/metrics?model_type=random_forest").json()
    assert filtered["total"] == 1 and filtered["latest"]["model_type"] == "random_forest"


def test_prediction_without_model(client, client_payload):
    assert_error(client.post("/predict", json=client_payload), 503, "MODEL_NOT_READY")


@pytest.mark.parametrize("payload,code", [
    ({}, "VALIDATION_ERROR"),
    ([], "EMPTY_CLIENT_LIST"),
    ({"monthly_fee": "wrong"}, "VALIDATION_ERROR"),
])
def test_invalid_prediction_payload(client, payload, code):
    assert_error(client.post("/predict", json=payload), 422, code)


def test_extra_features_and_invalid_json(client, client_payload):
    assert_error(client.post("/predict", json={**client_payload, "extra": 1}), 422, "VALIDATION_ERROR")
    assert_error(client.post("/predict", content='{broken', headers={"Content-Type": "application/json"}), 422, "VALIDATION_ERROR")


@pytest.mark.parametrize("config", [
    {"model_type": "unknown"},
    {"hyperparameters": {"C": -1}},
    {"hyperparameters": {"unknown_parameter": 1}},
    {"model_type": "random_forest", "hyperparameters": {"n_estimators": 0}},
])
def test_failed_training_does_not_create_artifacts(client, isolated_service, config):
    response = client.post("/model/train", json=config)
    assert response.status_code == 422
    assert response.json()["code"] in ("VALIDATION_ERROR", "TRAINING_ERROR")
    assert client.get("/model/status").json()["is_trained"] is False
    assert not isolated_service["model"].exists()
    assert not isolated_service["history"].exists()


def test_empty_and_missing_dataset(client, isolated_service):
    path = isolated_service["csv"]
    path.write_text(path.read_text().splitlines()[0] + "\n")
    assert_error(client.post("/model/train"), 422, "EMPTY_DATASET")
    path.unlink()
    assert_error(client.post("/model/train"), 404, "DATASET_NOT_FOUND")


def test_failed_save_preserves_current_model_and_history(client, isolated_service, monkeypatch):
    assert client.post("/model/train").status_code == 200
    previous = client.get("/model/status").json()
    model_bytes = isolated_service["model"].read_bytes()
    history_bytes = isolated_service["history"].read_bytes()
    def fail_save(bundle):
        raise OSError("internal filesystem error")
    monkeypatch.setattr(main, "save_churn_model", fail_save)
    assert_error(client.post("/model/train"), 500, "MODEL_SAVE_ERROR")
    assert client.get("/model/status").json() == previous
    assert isolated_service["model"].read_bytes() == model_bytes
    assert isolated_service["history"].read_bytes() == history_bytes


def test_unexpected_prediction_error_does_not_leak_traceback(client, client_payload, monkeypatch):
    assert client.post("/model/train").status_code == 200
    def fail_prediction(*args):
        raise RuntimeError("secret_internal_details")
    monkeypatch.setattr(main, "predict_churn", fail_prediction)
    response = client.post("/predict", json=client_payload)
    assert_error(response, 500, "INTERNAL_ERROR")
    assert "secret_internal_details" not in response.text


def test_schema_and_documentation(client):
    schema = client.get("/model/schema")
    assert schema.status_code == 200 and len(schema.json()["features"]) == 9
    assert client.get("/docs").status_code == 200
    spec = client.get("/openapi.json").json()
    assert "ErrorResponse" in spec["components"]["schemas"]
    assert "/model/metrics" in spec["paths"]


def test_health_before_and_after_training(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "degraded", "model_available": False,
        "dataset_loaded": True, "dataset_row_count": 60,
    }
    assert client.post("/model/train").status_code == 200
    assert client.get("/health").json() == {
        "status": "ok", "model_available": True,
        "dataset_loaded": True, "dataset_row_count": 60,
    }


@pytest.mark.parametrize("file_state", ["missing", "invalid", "empty"])
def test_health_reports_unavailable_dataset(client, isolated_service, file_state):
    path = isolated_service["csv"]
    if file_state == "missing":
        path.unlink()
    elif file_state == "invalid":
        path.write_text("wrong\n1\n")
    else:
        path.write_text(path.read_text().splitlines()[0] + "\n")
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "degraded"
    assert response.json()["dataset_loaded"] is False
    assert response.json()["dataset_row_count"] == 0


def test_logs_key_events_without_client_features(client, client_payload, caplog):
    import logging

    caplog.set_level(logging.INFO)
    assert client.post("/model/train").status_code == 200
    assert client.post("/predict", json=client_payload).status_code == 200
    assert client.post("/predict", json={}).status_code == 422
    assert "dataset_loaded" in caplog.text
    assert "training_started" in caplog.text and "training_completed" in caplog.text
    assert "predict_requested" in caplog.text and "predict_completed" in caplog.text
    assert "request_validation_failed" in caplog.text
    assert "monthly_fee" not in caplog.text
