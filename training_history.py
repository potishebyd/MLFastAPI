import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import RLock

from pydantic import TypeAdapter

from schemas import TrainingRecordChurn

HISTORY_PATH = Path(__file__).resolve().parent / "models" / "training_history.json"
_lock = RLock()
_records_adapter = TypeAdapter(list[TrainingRecordChurn])


def load_training_history(path: Path | None = None) -> list[TrainingRecordChurn]:
    path = path if path is not None else HISTORY_PATH
    with _lock:
        try:
            content = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return []
        return _records_adapter.validate_json(content)


def append_training_record(record: TrainingRecordChurn, path: Path | None = None) -> None:
    """Append without losing other writes in the same service process."""
    path = path if path is not None else HISTORY_PATH
    with _lock:
        records = load_training_history(path)
        records.append(record)
        content = json.dumps(
            [entry.model_dump(mode="json") for entry in records],
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
            temporary_path = Path(file.name)
            try:
                file.write(content)
            except BaseException:
                temporary_path.unlink(missing_ok=True)
                raise
        try:
            os.replace(temporary_path, path)
        finally:
            temporary_path.unlink(missing_ok=True)
