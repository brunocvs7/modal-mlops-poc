"""Comandos do workflow de release (.github/workflows/release.yml).

uv run python -m churn_poc.modal_apps.release show --version 20261201-abc1234
    → imprime `git_sha=...` e `model=...` (formato do $GITHUB_OUTPUT)
uv run python -m churn_poc.modal_apps.release record --version ... --label v1
    → grava release.json na pasta da versão
"""

import argparse
import io
import json
import re
import sys
from datetime import UTC, datetime

import modal

from churn_poc.mlops import metadata, storage
from churn_poc.mlops.settings import load_settings

VERSION_RE = re.compile(r"^\d{8}-[0-9a-f]{7}$")
LABEL_RE = re.compile(r"^v\d+$")


def _read_json(vol: modal.Volume, path: str) -> dict:
    try:
        return json.loads(b"".join(vol.read_file(path)))
    except FileNotFoundError as exc:
        raise SystemExit(f"não encontrado no volume: {path}") from exc


def show(version: str) -> None:
    settings = load_settings()
    vol = modal.Volume.from_name(settings.volumes["artifacts"])
    folder = storage.version_dir(settings.model, version)
    meta = _read_json(vol, f"{folder}/{metadata.METADATA_FILE}")
    status = _read_json(vol, f"{folder}/{metadata.STATUS_FILE}")
    if status.get("state") != metadata.SUCCEEDED:
        raise SystemExit(f"a versão {version} não terminou com sucesso: {status}")
    if meta.get("mode") != "official" or meta.get("dirty"):
        raise SystemExit(f"a versão {version} não é uma rodada oficial limpa")
    print(f"git_sha={meta['git_sha']}")
    print(f"model={settings.model}")


def record(version: str, label: str) -> None:
    settings = load_settings()
    vol = modal.Volume.from_name(settings.volumes["artifacts"])
    folder = storage.version_dir(settings.model, version)
    payload = {
        "release": f"{settings.model}/{label}",
        "app": f"{settings.model}-infer-{label}",
        "version": version,
        "released_at": datetime.now(UTC).isoformat(),
    }
    data = (json.dumps(payload, indent=2) + "\n").encode()
    with vol.batch_upload(force=True) as batch:
        batch.put_file(io.BytesIO(data), f"{folder}/{label}.{metadata.RELEASE_FILE}")
    print(json.dumps(payload, indent=2))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Comandos do workflow de release")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("show", "record"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--version", required=True)
        if name == "record":
            cmd.add_argument("--label", required=True)
    args = parser.parse_args(argv)

    if not VERSION_RE.match(args.version):
        sys.exit(f"versão inválida: {args.version!r} (esperado AAAAMMDD-sha7)")
    if args.command == "show":
        show(args.version)
    else:
        if not LABEL_RE.match(args.label):
            sys.exit(f"rótulo inválido: {args.label!r} (esperado v1, v2, ...)")
        record(args.version, args.label)


if __name__ == "__main__":
    main()
