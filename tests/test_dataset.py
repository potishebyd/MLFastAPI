import pytest

from dataset import DATASET_PATH, load_dataset
from schemas import DatasetRowChurn


def test_project_csv_matches_schema():
    rows = load_dataset(DATASET_PATH)
    assert rows
    assert set(rows[0]) == set(DatasetRowChurn.model_fields)
    assert {row["churn"] for row in rows} == {0, 1}


def test_read_csv_converts_strings_to_feature_types(csv_path, churn_rows):
    rows = load_dataset(csv_path)
    assert rows == churn_rows
    assert isinstance(rows[0]["monthly_fee"], float)
    assert isinstance(rows[0]["support_requests"], int)


def test_blank_feature_is_allowed_but_blank_target_is_not(csv_path):
    header = csv_path.read_text().splitlines()[0]
    csv_path.write_text(header + "\n" + ",".join([""] * 9 + ["1"]) + "\n")
    row = load_dataset(csv_path)[0]
    assert row["monthly_fee"] is None and row["region"] is None
    assert row["churn"] == 1
    csv_path.write_text(header + "\n" + ",".join([""] * 10) + "\n")
    with pytest.raises(ValueError, match="строке CSV"):
        load_dataset(csv_path)


def test_invalid_csv_header(csv_path):
    csv_path.write_text("wrong,column\n1,2\n")
    with pytest.raises(ValueError, match="столбцов"):
        load_dataset(csv_path)
