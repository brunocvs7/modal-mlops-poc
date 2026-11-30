"""Caminhos dentro dos volumes do Modal. Único lugar do projeto que monta esses caminhos.

Todos os caminhos são relativos à RAIZ do volume, para servirem tanto dentro do container
(somados ao ponto de montagem) quanto na CLI (`modal volume get <volume> <caminho>`).
"""

from pathlib import PurePosixPath

from churn_poc.mlops.context import OFFICIAL, RunContext

# Pontos de montagem dentro do container.
MOUNTS = {
    "datasets": PurePosixPath("/vol/datasets"),
    "runs": PurePosixPath("/vol/runs"),
    "artifacts": PurePosixPath("/vol/artifacts"),
    "io": PurePosixPath("/vol/io"),
}

DATASET_FILE = "dataset.csv"


def dataset_dir(dataset_id: str) -> PurePosixPath:
    return PurePosixPath("datasets") / dataset_id


def version_dir(model: str, version: str) -> PurePosixPath:
    return PurePosixPath("models") / model / version


def experiment_dir(model: str, user: str, run_id: str) -> PurePosixPath:
    return PurePosixPath("runs") / user / model / run_id


def output_location(ctx: RunContext) -> tuple[str, PurePosixPath]:
    """Volume (papel) e pasta onde a rodada grava: artefatos se oficial, runs se experimento."""
    if ctx.mode == OFFICIAL:
        return "artifacts", version_dir(ctx.model, ctx.run_id)
    return "runs", experiment_dir(ctx.model, ctx.user, ctx.run_id)


def io_path(relative: str) -> PurePosixPath:
    """Caminho no volume de entrada e saída; recusa caminhos absolutos ou que saem do volume."""
    path = PurePosixPath(relative)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"caminho inválido no volume de IO: {relative!r}")
    return path


def mounted(role: str, relative: PurePosixPath) -> PurePosixPath:
    """Caminho absoluto dentro do container."""
    return MOUNTS[role] / relative
