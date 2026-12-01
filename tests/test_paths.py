"""sepsis.paths: the demo/full switch, and hidden error details on full data in an AI session."""

import sys

import pytest

from sepsis import paths


def test_demo_always_allowed(monkeypatch):
    monkeypatch.setenv("CLAUDECODE", "1")
    assert paths.data_dir("demo") == paths.DATA_ROOT / "demo"


def test_full_in_ai_session_hides_error_details(monkeypatch, capsys):
    monkeypatch.setenv("CLAUDECODE", "1")
    monkeypatch.setattr("sys.excepthook", sys.__excepthook__)
    paths.data_dir("full")
    assert sys.excepthook is paths._excepthook_without_details
    try:
        raise ValueError("secret value 123")
    except ValueError as e:
        sys.excepthook(type(e), e, e.__traceback__)
    err = capsys.readouterr().err
    assert "ValueError" in err and "secret" not in err and "123" not in err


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
