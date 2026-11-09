"""The guard in sepsis_mpc.paths must refuse full data inside an AI coding session."""

import pytest

from sepsis_mpc import paths


def test_demo_always_allowed(monkeypatch):
    monkeypatch.setenv("CLAUDECODE", "1")
    assert paths.data_dir("demo") == paths.DATA_ROOT / "demo"


def test_full_refused_in_ai_session(monkeypatch):
    monkeypatch.setenv("CLAUDECODE", "1")
    with pytest.raises(paths.FullDataForbiddenError):
        paths.data_dir("full")
    with pytest.raises(paths.FullDataForbiddenError):
        paths.outputs_dir("full", "baselines")


def test_full_allowed_outside_ai_session(monkeypatch):
    for v in paths._AI_SESSION_ENV_VARS:
        monkeypatch.delenv(v, raising=False)
    monkeypatch.delenv("MIMIC_FULL_DIR", raising=False)
    assert paths.data_dir("full") == paths.DATA_ROOT / "full"


def test_mimic_full_dir_override(monkeypatch, tmp_path):
    for v in paths._AI_SESSION_ENV_VARS:
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("MIMIC_FULL_DIR", str(tmp_path))
    assert paths.raw_dir("full") == tmp_path / "raw"


def test_bad_mode():
    with pytest.raises(ValueError):
        paths.data_dir("prod")  # type: ignore[arg-type]
