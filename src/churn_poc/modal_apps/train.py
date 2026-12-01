"""App de treino no Modal.

Experimento, do laptop ou de qualquer branch (espera o resultado):
    uv run modal run -m churn_poc.modal_apps.train

Rodada oficial, só pelo CI na main (ver .github/workflows/train.yml):
    uv run modal deploy -m churn_poc.modal_apps.train
    uv run python -m churn_poc.modal_apps.dispatch
"""

import json
import logging
import platform
import shutil
import subprocess
from dataclasses import asdict
from pathlib import Path

import joblib
import modal
import pandas as pd

from churn_poc.config import CONFIG
from churn_poc.mlops import metadata, storage
from churn_poc.mlops.context import EXPERIMENT, OFFICIAL, RunContext, build_context
from churn_poc.mlops.schema import required_columns
from churn_poc.modal_apps.common import IMAGE, SETTINGS, as_path, mounts, run_pipeline, volume

APP_NAME = f"{SETTINGS.model}-train"
SAMPLE_FILE = Path("/tmp/sample.csv")

log = logging.getLogger(__name__)
app = modal.App(APP_NAME, image=IMAGE)


def _visible_gpus() -> list[str]:
    """GPUs que o container enxerga (`nvidia-smi -L`); vazio quando roda só em CPU."""
    if shutil.which("nvidia-smi") is None:
        return []
    result = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=False)
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def _sample(raw_file: Path, frac: float) -> Path:
    """Amostra reprodutível do dataset (modo experimento)."""
    df = pd.read_csv(raw_file)
    df.sample(frac=frac, random_state=CONFIG.seed).to_csv(SAMPLE_FILE, index=False)
    return SAMPLE_FILE


VOLUMES = mounts(datasets=True, runs=False, artifacts=False)


# Uma função por modo, com a máquina do mlops.yaml no DECORADOR: é o que o dashboard do Modal
# mostra (CPU, T4 GPU...). Máquina trocada só com `with_options` é usada de verdade, mas o
# painel continua exibindo a do decorador.
@app.function(volumes=VOLUMES, **SETTINGS.resources[EXPERIMENT].modal_options())
def train_experiment(ctx_data: dict) -> dict:
    """Rodada de experimento: amostra e máquina de `resources.experiment`, grava em runs."""
    return _train(ctx_data, EXPERIMENT)


@app.function(volumes=VOLUMES, **SETTINGS.resources[OFFICIAL].modal_options())
def train_official(ctx_data: dict) -> dict:
    """Rodada oficial: dataset completo e máquina de `resources.official`, grava em artifacts."""
    return _train(ctx_data, OFFICIAL)


def _train(ctx_data: dict, expected_mode: str) -> dict:
    """Treina com o pipeline do template e grava modelo, métricas e metadados no volume."""
    ctx = RunContext.from_dict(ctx_data)
    if ctx.mode != expected_mode:
        raise ValueError(f"rodada {ctx.mode} chamada pela função de {expected_mode}")
    resources = asdict(SETTINGS.resources[expected_mode])
    role, relative = storage.output_location(ctx)
    out_dir = as_path(role, relative)
    out_volume = volume(role)

    if ctx.mode == OFFICIAL and out_dir.exists():
        raise FileExistsError(
            f"a versão {relative} já existe; versões oficiais são escritas uma vez"
        )
    out_dir.mkdir(parents=True, exist_ok=ctx.mode != OFFICIAL)

    record = {
        **ctx.to_dict(),
        "volume": SETTINGS.volumes[role],
        "path": str(relative),
        "resources": resources,
        "modal_function_call_id": modal.current_function_call_id(),
        "python": platform.python_version(),
        "visible_gpus": _visible_gpus(),
    }
    metadata.write_json(out_dir / metadata.METADATA_FILE, record)
    metadata.write_status(out_dir, metadata.RUNNING)
    out_volume.commit()

    try:
        raw_file = as_path("datasets", storage.dataset_dir(ctx.dataset_id)) / storage.DATASET_FILE
        if not raw_file.is_file():
            raise FileNotFoundError(f"dataset não encontrado no volume: {raw_file}")
        frac = resources.get("sample_frac")
        train_file = _sample(raw_file, frac) if ctx.mode != OFFICIAL and frac else raw_file

        run_pipeline(
            "train",
            {
                "RAW_FILE": str(train_file),
                "MODELS_DIR": str(out_dir),
                "REPORTS_DIR": str(out_dir),
                "DATA_DIR": "/tmp/data",
            },
        )

        model = joblib.load(out_dir / "model.joblib")
        columns = required_columns(model, pd.read_csv(train_file, nrows=500), CONFIG.target)
        metadata.write_json(out_dir / metadata.INPUT_COLUMNS_FILE, columns)

        metrics = json.loads((out_dir / "metrics.json").read_text())
        record |= {
            "metrics": metrics,
            "input_columns": columns,
            "rows_used": int(sum(1 for _ in train_file.open()) - 1),
            "sampled": train_file != raw_file,
        }
        metadata.write_json(out_dir / metadata.METADATA_FILE, record)
        metadata.write_status(out_dir, metadata.SUCCEEDED)
    except Exception as exc:
        # Registra a falha no volume e relança: a chamada continua falhando no Modal.
        metadata.write_status(out_dir, metadata.FAILED, f"{type(exc).__name__}: {exc}")
        raise
    finally:
        out_volume.commit()

    return {"path": str(relative), "volume": SETTINGS.volumes[role], "metrics": metrics}


@app.local_entrypoint()
def main() -> None:
    """Rodada de experimento a partir da máquina local; espera o fim e mostra as métricas."""
    ctx = build_context(SETTINGS)
    if ctx.mode == OFFICIAL:
        raise SystemExit("rodadas oficiais só pelo CI: use churn_poc.modal_apps.dispatch")
    if ctx.dirty:
        print("aviso: há alterações sem commit; a rodada fica marcada com dirty=true")
    print(f"experimento {ctx.run_id} (commit {ctx.short_sha}) → {SETTINGS.volumes['runs']}")
    print(json.dumps(train_experiment.remote(ctx.to_dict()), indent=2))
