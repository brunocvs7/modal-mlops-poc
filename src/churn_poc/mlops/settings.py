"""Leitura e validação do `mlops.yaml`."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from churn_poc import paths

STAGES = ("experiment", "official", "inference")
VOLUME_ROLES = ("datasets", "runs", "artifacts", "io")


class SettingsError(ValueError):
    """O `mlops.yaml` está ausente ou inválido."""


@dataclass(frozen=True)
class Resources:
    """Máquina de uma etapa. `gpu=None` significa só CPU."""

    cpu: float
    gpu: str | None
    timeout_min: int
    sample_frac: float | None = None

    def modal_options(self) -> dict[str, Any]:
        """Converte para os argumentos de `Function.with_options` / `@app.function`."""
        return {"cpu": self.cpu, "gpu": self.gpu, "timeout": self.timeout_min * 60}


@dataclass(frozen=True)
class Settings:
    model: str
    dataset_id: str
    volumes: dict[str, str]
    resources: dict[str, Resources]


def config_path() -> Path:
    """Caminho do `mlops.yaml`: `MLOPS_CONFIG` se definida (dentro do container), senão a raiz."""
    return Path(os.getenv("MLOPS_CONFIG", paths.ROOT / "mlops.yaml"))


def _require(mapping: dict[str, Any], key: str, where: str) -> Any:
    if key not in mapping or mapping[key] in (None, ""):
        raise SettingsError(f"mlops.yaml: falta `{key}` em {where}")
    return mapping[key]


def _parse_resources(stage: str, raw: dict[str, Any]) -> Resources:
    where = f"resources.{stage}"
    cpu = float(_require(raw, "cpu", where))
    timeout_min = int(_require(raw, "timeout_min", where))
    gpu = raw.get("gpu")
    sample_frac = raw.get("sample_frac")
    if cpu <= 0 or timeout_min <= 0:
        raise SettingsError(f"mlops.yaml: `cpu` e `timeout_min` precisam ser positivos em {where}")
    if timeout_min > 24 * 60:
        raise SettingsError(f"mlops.yaml: o Modal aceita no máximo 24 h por tentativa ({where})")
    if gpu is not None and not isinstance(gpu, str):
        raise SettingsError(
            f'mlops.yaml: `gpu` deve ser texto (ex.: T4, "H100:4") ou null em {where}'
        )
    if sample_frac is not None and not 0 < float(sample_frac) <= 1:
        raise SettingsError(f"mlops.yaml: `sample_frac` deve estar em (0, 1] em {where}")
    return Resources(
        cpu=cpu,
        gpu=gpu,
        timeout_min=timeout_min,
        sample_frac=None if sample_frac is None else float(sample_frac),
    )


def parse_settings(raw: dict[str, Any]) -> Settings:
    """Valida o conteúdo já lido do YAML e devolve um `Settings`."""
    if not isinstance(raw, dict):
        raise SettingsError("mlops.yaml: o arquivo precisa ser um mapeamento chave: valor")
    volumes = _require(raw, "volumes", "a raiz")
    resources = _require(raw, "resources", "a raiz")
    for role in VOLUME_ROLES:
        _require(volumes, role, "volumes")
    return Settings(
        model=str(_require(raw, "model", "a raiz")),
        dataset_id=str(_require(raw, "dataset_id", "a raiz")),
        volumes={role: str(volumes[role]) for role in VOLUME_ROLES},
        resources={
            stage: _parse_resources(stage, _require(resources, stage, "resources"))
            for stage in STAGES
        },
    )


def load_settings(path: Path | None = None) -> Settings:
    """Lê e valida o `mlops.yaml`."""
    path = path or config_path()
    if not path.is_file():
        raise SettingsError(f"mlops.yaml não encontrado em {path}")
    return parse_settings(yaml.safe_load(path.read_text(encoding="utf-8")))
