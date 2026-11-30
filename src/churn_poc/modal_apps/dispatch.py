"""Dispara uma rodada OFICIAL no app de treino já implantado e sai sem esperar.

Chamado pelo .github/workflows/train.yml depois do `modal deploy`:
    uv run python -m churn_poc.modal_apps.dispatch
"""

import os
import sys
from dataclasses import asdict
from pathlib import Path

import modal

from churn_poc.mlops import storage
from churn_poc.mlops.context import OFFICIAL, build_context
from churn_poc.mlops.settings import load_settings


def main() -> None:
    settings = load_settings()
    ctx = build_context(settings)
    if ctx.mode != OFFICIAL:
        sys.exit(
            "rodada oficial recusada: exige GitHub Actions, branch main e código sem alterações "
            f"(ref={ctx.git_ref}, dirty={ctx.dirty}). Para experimentos, use `modal run`."
        )

    resources = settings.resources[OFFICIAL]
    function = modal.Function.from_name(f"{settings.model}-train", "train")
    call = function.with_options(**resources.modal_options()).spawn(
        ctx.to_dict(), asdict(resources)
    )

    _, relative = storage.output_location(ctx)
    lines = [
        "### Treino oficial disparado",
        f"- commit: `{ctx.git_sha}`",
        f"- versão: `{ctx.run_id}`",
        f"- pasta: `{settings.volumes['artifacts']}:/{relative}`",
        f"- máquina: cpu={resources.cpu}, gpu={resources.gpu}, timeout={resources.timeout_min} min",
        f"- chamada no Modal: `{call.object_id}`",
        "",
        f"Acompanhe: `modal volume get {settings.volumes['artifacts']} {relative}/status.json -`",
    ]
    print("\n".join(lines))
    summary = os.getenv("GITHUB_STEP_SUMMARY")
    if summary:
        with Path(summary).open("a", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
