"""Gera o dataset sintético de churn da POC e o seu manifesto.

Mesmas colunas de tests/fixtures/sample_raw.csv, mais `support_tickets` (usada só a partir da v2).

    uv run python scripts/make_dataset.py [--rows 20000] [--force]

Depois, suba para o Modal:
    uv run modal volume put poc-datasets data/raw/<dataset_id> /datasets/<dataset_id>
"""

import argparse
import hashlib
import json
import logging
import subprocess
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from churn_poc import paths
from churn_poc.config import CONFIG
from churn_poc.mlops import storage
from churn_poc.mlops.settings import load_settings

log = logging.getLogger(__name__)


def generate(rows: int, seed: int) -> pd.DataFrame:
    """Gera clientes sintéticos; o churn depende de plano, tempo de casa, renda e chamados."""
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 80, rows)
    income = np.round(rng.lognormal(mean=8.4, sigma=0.4, size=rows), 2)
    tenure = rng.integers(0, 72, rows)
    plan = rng.choice(["basic", "standard", "premium"], rows, p=[0.5, 0.3, 0.2])
    tickets = rng.poisson(lam=np.where(tenure < 6, 3.0, 1.0))

    logit = (
        -1.0
        + 1.2 * (tenure < 6)
        + 0.6 * (plan == "basic")
        - 0.0002 * (income - income.mean())
        + 0.45 * tickets
        - 0.01 * (age - 40)
    )
    target = (rng.random(rows) < 1 / (1 + np.exp(-logit))).astype(int)

    return pd.DataFrame(
        {
            "customer_id": np.arange(1, rows + 1),
            "age": age,
            "income": income,
            "tenure_months": tenure,
            "plan": plan,
            "support_tickets": tickets,
            CONFIG.target: target,
        }
    )


def git_sha() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=paths.ROOT, capture_output=True, text=True, check=True
    )
    return result.stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", type=int, default=20_000)
    parser.add_argument("--force", action="store_true", help="sobrescreve um dataset existente")
    args = parser.parse_args()

    settings = load_settings()
    out_dir = paths.RAW_DIR / settings.dataset_id
    out_file = out_dir / storage.DATASET_FILE
    if out_file.exists() and not args.force:
        raise SystemExit(f"{out_file} já existe; use --force para sobrescrever")

    df = generate(args.rows, CONFIG.seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_file, index=False)

    manifest = {
        "dataset_id": settings.dataset_id,
        "file": storage.DATASET_FILE,
        "sha256": hashlib.sha256(out_file.read_bytes()).hexdigest(),
        "rows": len(df),
        "columns": list(df.columns),
        "target_rate": round(float(df[CONFIG.target].mean()), 4),
        "seed": CONFIG.seed,
        "generator": "scripts/make_dataset.py",
        "git_sha": git_sha(),
        "created_at": datetime.now(UTC).isoformat(),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    log.info(
        "dataset em %s (%d linhas, churn %.1f%%)", out_dir, len(df), 100 * manifest["target_rate"]
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
