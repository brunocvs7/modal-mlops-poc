"""App de inferência de UMA versão liberada. Cada release vira um app com nome próprio.

Implantado pelo .github/workflows/release.yml, a partir da tag da versão:
    RELEASE_LABEL=v1 RELEASE_VERSION=20261201-abc1234 \
        uv run modal deploy -m churn_poc.modal_apps.infer --tag churn/v1

Chamado pelo client/predict.py (ou qualquer processo com token do Modal):
    modal.Cls.from_name("churn-infer-v1", "Predictor")().predict.remote("in.csv", "out/")
"""

import hashlib
import os
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import modal
import pandas as pd

from churn_poc.mlops import metadata, storage
from churn_poc.modal_apps.common import (
    SETTINGS,
    as_path,
    build_image,
    mounts,
    run_pipeline,
    volume,
)

# Lidas na hora do deploy e gravadas na imagem, para o container saber qual versão serve.
RELEASE_LABEL = os.getenv("RELEASE_LABEL", "dev")
RELEASE_VERSION = os.getenv("RELEASE_VERSION", "")
APP_NAME = f"{SETTINGS.model}-infer-{RELEASE_LABEL}"

app = modal.App(
    APP_NAME,
    image=build_image({"RELEASE_LABEL": RELEASE_LABEL, "RELEASE_VERSION": RELEASE_VERSION}),
)


class InputSchemaError(ValueError):
    """A entrada não tem as colunas que esta versão do modelo exige."""


@app.cls(
    volumes=mounts(artifacts=True, io=False), **SETTINGS.resources["inference"].modal_options()
)
class Predictor:
    @modal.enter()
    def load(self) -> None:
        if not RELEASE_VERSION:
            raise RuntimeError("RELEASE_VERSION não definida no deploy")
        self.version_dir = as_path(
            "artifacts", storage.version_dir(SETTINGS.model, RELEASE_VERSION)
        )
        self.metadata = metadata.read_json(self.version_dir / metadata.METADATA_FILE)
        self.input_columns = metadata.read_json(self.version_dir / metadata.INPUT_COLUMNS_FILE)

    @modal.method()
    def info(self) -> dict:
        """Qual versão este app serve e de qual commit ela veio."""
        return {
            "app": APP_NAME,
            "release": f"{SETTINGS.model}/{RELEASE_LABEL}",
            "version": RELEASE_VERSION,
            "git_sha": self.metadata["git_sha"],
            "metrics": self.metadata.get("metrics"),
            "input_columns": self.input_columns,
        }

    @modal.method()
    def predict(self, input_path: str, output_dir: str) -> dict:
        """Lê um CSV do volume de IO, prediz e grava `predictions.csv` e o registro da predição."""
        io = volume("io")
        io.reload()
        in_file = as_path("io", storage.io_path(input_path))
        out_dir = as_path("io", storage.io_path(output_dir))
        if not in_file.is_file():
            raise FileNotFoundError(f"entrada não encontrada no volume de IO: {input_path}")

        received = list(pd.read_csv(in_file, nrows=0).columns)
        missing = metadata.missing_columns(self.input_columns, received)
        if missing:
            raise InputSchemaError(
                f"{SETTINGS.model}/{RELEASE_LABEL} exige as colunas {self.input_columns}; "
                f"faltam {missing}"
            )

        with tempfile.TemporaryDirectory() as tmp:
            run_pipeline(
                "predict",
                {"MODELS_DIR": str(self.version_dir), "DATA_DIR": tmp},
                str(in_file),
            )
            out_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy(Path(tmp) / "predictions" / "predictions.csv", out_dir / "predictions.csv")

        record = {
            "release": f"{SETTINGS.model}/{RELEASE_LABEL}",
            "app": APP_NAME,
            "version": RELEASE_VERSION,
            "git_sha": self.metadata["git_sha"],
            "dataset_id": self.metadata["dataset_id"],
            "input_path": input_path,
            "input_sha256": hashlib.sha256(in_file.read_bytes()).hexdigest(),
            "rows": int(sum(1 for _ in in_file.open()) - 1),
            "output_path": f"{output_dir.rstrip('/')}/predictions.csv",
            "created_at": datetime.now(UTC).isoformat(),
            "modal_function_call_id": modal.current_function_call_id(),
        }
        metadata.write_json(out_dir / metadata.PREDICTION_RECORD_FILE, record)
        io.commit()
        return record
