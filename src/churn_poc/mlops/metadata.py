"""Arquivos de rastreabilidade gravados ao lado de cada modelo e de cada predição."""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

METADATA_FILE = "metadata.json"
STATUS_FILE = "status.json"
INPUT_COLUMNS_FILE = "input_columns.json"
RELEASE_FILE = "release.json"
PREDICTION_RECORD_FILE = "prediction_record.json"

RUNNING, SUCCEEDED, FAILED = "running", "succeeded", "failed"


def write_json(path: Path, payload: dict[str, Any] | list[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_status(folder: Path, state: str, detail: str | None = None) -> None:
    write_json(
        folder / STATUS_FILE,
        {"state": state, "detail": detail, "updated_at": datetime.now(UTC).isoformat()},
    )


def missing_columns(expected: list[str], received: list[str]) -> list[str]:
    """Colunas que o modelo espera e que não vieram na entrada (comparação sem maiúsculas)."""
    received_norm = {c.strip().lower() for c in received}
    return [c for c in expected if c.strip().lower() not in received_norm]
