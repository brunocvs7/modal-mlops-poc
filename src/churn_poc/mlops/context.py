"""Contexto de uma rodada: commit, modo, usuário e identificadores.

Roda na máquina que DISPARA a rodada (laptop ou GitHub Actions), porque o container do Modal não
tem o `.git`. O resultado é serializado com `to_dict()` e enviado como argumento à função remota.
"""

import getpass
import hashlib
import os
import re
import subprocess
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from churn_poc import paths
from churn_poc.mlops.settings import Settings

EXPERIMENT = "experiment"
OFFICIAL = "official"


@dataclass(frozen=True)
class RunContext:
    model: str
    dataset_id: str
    mode: str
    git_sha: str
    git_ref: str
    dirty: bool
    uv_lock_sha256: str
    user: str
    started_at: str  # ISO 8601 em UTC

    @property
    def short_sha(self) -> str:
        return self.git_sha[:7]

    @property
    def run_id(self) -> str:
        """Identificador da rodada: `<AAAAMMDD>-<sha7>` (oficial) ou `<AAAAMMDDTHHMMSSZ>-<sha7>`."""
        started = datetime.fromisoformat(self.started_at)
        stamp = (
            started.strftime("%Y%m%d")
            if self.mode == OFFICIAL
            else started.strftime("%Y%m%dT%H%M%SZ")
        )
        return f"{stamp}-{self.short_sha}"

    def to_dict(self) -> dict[str, object]:
        return {**asdict(self), "run_id": self.run_id}

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "RunContext":
        fields = cls.__dataclass_fields__
        return cls(**{k: v for k, v in data.items() if k in fields})


def decide_mode(env: Mapping[str, str], dirty: bool) -> str:
    """`official` só quando: GitHub Actions + branch `main` + código sem alterações."""
    in_actions = env.get("GITHUB_ACTIONS") == "true"
    on_main = env.get("GITHUB_REF") == "refs/heads/main"
    return OFFICIAL if in_actions and on_main and not dirty else EXPERIMENT


def sanitize_user(name: str) -> str:
    """Nome de usuário seguro para usar como pasta: minúsculas, dígitos e hífen."""
    cleaned = re.sub(r"[^a-z0-9-]+", "-", name.lower()).strip("-")
    return cleaned or "unknown"


def _git(root: Path, *args: str) -> str:
    result = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True)
    return result.stdout.strip()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_context(
    settings: Settings,
    env: Mapping[str, str] | None = None,
    root: Path = paths.ROOT,
    now: datetime | None = None,
) -> RunContext:
    """Monta o contexto da rodada a partir do repositório git em `root`."""
    env = os.environ if env is None else env
    dirty = bool(_git(root, "status", "--porcelain", "--untracked-files=normal"))
    user = env.get("GITHUB_ACTOR") or getpass.getuser()
    return RunContext(
        model=settings.model,
        dataset_id=settings.dataset_id,
        mode=decide_mode(env, dirty),
        git_sha=_git(root, "rev-parse", "HEAD"),
        git_ref=env.get("GITHUB_REF") or _git(root, "rev-parse", "--abbrev-ref", "HEAD"),
        dirty=dirty,
        uv_lock_sha256=file_sha256(root / "uv.lock"),
        user=sanitize_user(user),
        started_at=(now or datetime.now(UTC)).isoformat(),
    )
