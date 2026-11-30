"""Cliente de inferência: sobe um CSV, chama uma versão liberada no Modal e baixa as predições.

Não depende do código do projeto, só do pacote `modal`. O token vem de MODAL_TOKEN_ID e
MODAL_TOKEN_SECRET (ou do ~/.modal.toml, fora do container).

    python predict.py --release v1 --input clientes.csv --output-dir saida/
"""

import argparse
import json
import logging
import uuid
from datetime import UTC, datetime
from pathlib import Path

import modal

log = logging.getLogger("client")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predição com uma versão liberada no Modal")
    parser.add_argument("--release", required=True, help="rótulo da versão: v1, v2, ...")
    parser.add_argument("--input", required=True, type=Path, help="CSV local com os casos")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--model", default="churn")
    parser.add_argument("--io-volume", default="poc-io")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input.is_file():
        raise SystemExit(f"arquivo não encontrado: {args.input}")

    request_id = f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:8]}"
    remote_in = f"requests/{request_id}/{args.input.name}"
    remote_out = f"outputs/{args.release}/{request_id}"

    vol = modal.Volume.from_name(args.io_volume)
    with vol.batch_upload() as batch:
        batch.put_file(args.input, remote_in)
    log.info("entrada enviada: %s:%s", args.io_volume, remote_in)

    app_name = f"{args.model}-infer-{args.release}"
    predictor = modal.Cls.from_name(app_name, "Predictor")()
    log.info("chamando %s (%s)", app_name, json.dumps(predictor.info.remote()))
    record = predictor.predict.remote(remote_in, remote_out)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for entry in vol.listdir(remote_out):
        target = args.output_dir / Path(entry.path).name
        with target.open("wb") as fh:
            for chunk in vol.read_file(entry.path):
                fh.write(chunk)
        log.info("baixado: %s", target)
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
