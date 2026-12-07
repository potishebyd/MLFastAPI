import csv

import pytest
from fastapi.testclient import TestClient

from dataset import load_dataset
from model_storage import load_churn_model, save_churn_model


@pytest.fixture
def churn_rows():
    """Fixed, balanced data; no random generator or external dataset needed."""
    return [
        {
            "monthly_fee": float(10 + i),
            "usage_hours": float(5 + i % 5 if i % 2 else 50 + i % 10),
            "support_requests": 4 if i % 2 else 0,
            "account_age_months": 1 + i % 24,
            "failed_payments": i % 2,
            "region": ["europe", "asia", "america"][i % 3],
            "device_type": ["mobile", "desktop", "tablet"][i % 3],
            "payment_method": ["card", "paypal", "crypto"][i % 3],
            "autopay_enabled": 1 - i % 2,
            "churn": i % 2,
        }
        for i in range(60)
    ]


@pytest.fixture
def csv_path(tmp_path, churn_rows):
    path = tmp_path / "data" / "churn_dataset.csv"
    path.parent.mkdir()
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(churn_rows[0]))
        writer.writeheader()
        writer.writerows(churn_rows)
    return path


@pytest.fixture
def client_payload(churn_rows):
    return {name: value for name, value in churn_rows[0].items() if name != "churn"}


@pytest.fixture
def isolated_service(tmp_path, csv_path, monkeypatch):
    import main
    import training_history

    paths = {
        "csv": csv_path,
        "model": tmp_path / "models" / "churn_model.joblib",
        "history": tmp_path / "models" / "training_history.json",
    }
    # Patch the actual filesystem boundaries, not training or inference themselves.
    monkeypatch.setattr(main, "load_dataset", lambda: load_dataset(paths["csv"]))
    monkeypatch.setattr(main, "save_churn_model", lambda bundle: save_churn_model(bundle, paths["model"]))
    monkeypatch.setattr(main, "load_churn_model", lambda: load_churn_model(paths["model"]))
    monkeypatch.setattr(training_history, "HISTORY_PATH", paths["history"])
    previous_state = main.app.state._state.copy()
    previous_overrides = main.app.dependency_overrides.copy()
    main.app.dependency_overrides.clear()
    try:
        yield paths
    finally:
        main.app.state._state.clear()
        main.app.state._state.update(previous_state)
        main.app.dependency_overrides.clear()
        main.app.dependency_overrides.update(previous_overrides)


@pytest.fixture
def client(isolated_service):
    from main import app

    # Context manager executes startup/shutdown, including saved-model loading.
    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client
