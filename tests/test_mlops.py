import subprocess
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

import pytest
import yaml

from churn_poc import paths
from churn_poc.data import clean
from churn_poc.features import build_features
from churn_poc.mlops import storage
from churn_poc.mlops.context import (
    EXPERIMENT,
    OFFICIAL,
    RunContext,
    build_context,
    decide_mode,
    sanitize_user,
)
from churn_poc.mlops.metadata import missing_columns
from churn_poc.mlops.schema import required_columns
from churn_poc.mlops.settings import SettingsError, load_settings, parse_settings
from churn_poc.model import build_model

ON_MAIN = {"GITHUB_ACTIONS": "true", "GITHUB_REF": "refs/heads/main"}


def _ctx(mode: str, started: str = "2026-12-01T13:45:07+00:00") -> RunContext:
    return RunContext(
        model="churn",
        dataset_id="ds-1",
        mode=mode,
        git_sha="abcdef0123456789",
        git_ref="refs/heads/main",
        dirty=False,
        uv_lock_sha256="0" * 64,
        user="ana",
        started_at=started,
    )


def _valid_raw() -> dict:
    return yaml.safe_load((paths.ROOT / "mlops.yaml").read_text())


# --- modo -----------------------------------------------------------------------------------


def test_official_only_in_actions_on_clean_main():
    assert decide_mode(ON_MAIN, dirty=False) == OFFICIAL


@pytest.mark.parametrize(
    ("env", "dirty"),
    [
        (ON_MAIN, True),  # código alterado
        ({"GITHUB_ACTIONS": "true", "GITHUB_REF": "refs/heads/feature/x"}, False),  # outra branch
        ({"GITHUB_REF": "refs/heads/main"}, False),  # laptop com a main em checkout
        ({}, False),
    ],
)
def test_everything_else_is_experiment(env, dirty):
    assert decide_mode(env, dirty=dirty) == EXPERIMENT


# --- identificadores e caminhos -------------------------------------------------------------


def test_official_version_is_date_and_short_sha():
    assert _ctx(OFFICIAL).run_id == "20261201-abcdef0"


def test_experiment_run_id_has_time_to_avoid_collisions():
    assert _ctx(EXPERIMENT).run_id == "20261201T134507Z-abcdef0"


def test_context_round_trips_through_dict():
    ctx = _ctx(EXPERIMENT)
    assert RunContext.from_dict(ctx.to_dict()) == ctx


def test_official_writes_to_artifacts_and_experiment_to_runs():
    assert storage.output_location(_ctx(OFFICIAL)) == (
        "artifacts",
        PurePosixPath("models/churn/20261201-abcdef0"),
    )
    assert storage.output_location(_ctx(EXPERIMENT)) == (
        "runs",
        PurePosixPath("runs/ana/churn/20261201T134507Z-abcdef0"),
    )


@pytest.mark.parametrize("bad", ["/etc/passwd", "../outro", "a/../../b", ""])
def test_io_path_rejects_paths_outside_the_volume(bad):
    with pytest.raises(ValueError):
        storage.io_path(bad)


def test_io_path_accepts_relative_path():
    assert storage.io_path("requests/1/input.csv") == PurePosixPath("requests/1/input.csv")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("Bruno Vieira", "bruno-vieira"), ("dependabot[bot]", "dependabot-bot"), ("!!", "unknown")],
)
def test_sanitize_user(raw, expected):
    assert sanitize_user(raw) == expected


# --- mlops.yaml -----------------------------------------------------------------------------


def test_repository_mlops_yaml_is_valid():
    settings = load_settings()
    assert settings.model == "churn"
    assert settings.resources["experiment"].sample_frac is not None


def test_modal_options_convert_minutes_to_seconds():
    opts = parse_settings(_valid_raw()).resources["official"].modal_options()
    assert opts["timeout"] == _valid_raw()["resources"]["official"]["timeout_min"] * 60
    assert set(opts) == {"cpu", "gpu", "timeout"}


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: r.pop("dataset_id"),
        lambda r: r["volumes"].pop("artifacts"),
        lambda r: r["resources"].pop("inference"),
        lambda r: r["resources"]["official"].update(timeout_min=25 * 60),
        lambda r: r["resources"]["experiment"].update(sample_frac=1.5),
        lambda r: r["resources"]["official"].update(gpu=4),
    ],
)
def test_invalid_settings_fail_early(mutate):
    raw = _valid_raw()
    mutate(raw)
    with pytest.raises(SettingsError):
        parse_settings(raw)


def test_missing_settings_file(tmp_path):
    with pytest.raises(SettingsError):
        load_settings(tmp_path / "mlops.yaml")


# --- contexto a partir do git ---------------------------------------------------------------


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path) -> Path:
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "t@example.com")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "uv.lock").write_text("lock\n")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-qm", "init")
    return tmp_path


def test_build_context_clean_repo_in_actions_is_official(repo):
    ctx = build_context(
        load_settings(),
        env={**ON_MAIN, "GITHUB_ACTOR": "ci"},
        root=repo,
        now=datetime(2026, 12, 1, tzinfo=UTC),
    )
    assert (ctx.mode, ctx.dirty, ctx.user, len(ctx.git_sha)) == (OFFICIAL, False, "ci", 40)


def test_build_context_uncommitted_change_is_dirty_experiment(repo):
    (repo / "novo.py").write_text("x = 1\n")
    ctx = build_context(load_settings(), env=ON_MAIN, root=repo)
    assert (ctx.mode, ctx.dirty) == (EXPERIMENT, True)


# --- colunas exigidas -----------------------------------------------------------------------


def test_required_columns_are_the_raw_columns_the_model_uses(raw_df):
    df = clean(raw_df)
    model = build_model(seed=0).fit(build_features(df.drop(columns=["target"])), df["target"])
    raw_with_extra = raw_df.assign(unused_column=1)
    assert sorted(required_columns(model, raw_with_extra, "target")) == sorted(
        ["age", "income", "tenure_months", "plan", "support_tickets"]
    )


def test_missing_columns_ignores_case_and_spaces():
    assert missing_columns(["age", "plan"], [" Age ", "income"]) == ["plan"]
