"""Imagem e volumes compartilhados pelos apps do Modal.

Este módulo é importado de novo dentro do container. Lá não existe o repositório: o `mlops.yaml`
chega pela imagem (em CONTAINER_CONFIG) e as chamadas `add_local_*` não fazem nada.
"""

import os
import subprocess
import sys
from pathlib import Path

import modal

from churn_poc import paths
from churn_poc.mlops import storage
from churn_poc.mlops.settings import Settings, load_settings

CONTAINER_CONFIG = "/root/mlops.yaml"
PACKAGE = "churn_poc"


def python_version() -> str:
    """Versão do `.python-version` (mesma do ambiente local e do CI)."""
    version_file = paths.ROOT / ".python-version"
    if version_file.is_file():
        return version_file.read_text().strip()
    return f"{sys.version_info.major}.{sys.version_info.minor}"


SETTINGS: Settings = load_settings()

# Dependências vêm do uv.lock (só o grupo principal, sem dev); o código do projeto entra por último,
# para que mudar código não invalide a camada de dependências.
IMAGE = (
    modal.Image.debian_slim(python_version=python_version())
    .uv_sync(uv_project_dir=str(paths.ROOT), extra_options="--no-dev")
    .env({"MLOPS_CONFIG": CONTAINER_CONFIG, "PYTHONUNBUFFERED": "1"})
    .add_local_file(paths.ROOT / "mlops.yaml", CONTAINER_CONFIG)
    .add_local_python_source(PACKAGE)
)


def volume(role: str, read_only: bool = False) -> modal.Volume:
    vol = modal.Volume.from_name(SETTINGS.volumes[role])
    return vol.with_mount_options(read_only=True) if read_only else vol


def mounts(**roles: bool) -> dict[str, modal.Volume]:
    """`mounts(datasets=True, runs=False)` → {ponto de montagem: volume}; True = somente leitura."""
    return {str(storage.MOUNTS[role]): volume(role, ro) for role, ro in roles.items()}


def run_pipeline(module: str, env: dict[str, str], *args: str) -> None:
    """Roda um pipeline do template (`python -m <PACKAGE>.pipelines.<module>`) num subprocesso.

    Cada chamada é um processo novo, então `paths` relê as variáveis de ambiente, exatamente
    como no `ds_check` do CI. Assim o código do modelo não sabe que está no Modal.
    """
    cmd = [sys.executable, "-m", f"{PACKAGE}.pipelines.{module}", *args]
    subprocess.run(cmd, env={**os.environ, **env}, check=True)


def as_path(role: str, relative) -> Path:
    return Path(storage.mounted(role, relative))
