"""Single source of truth for data locations and the demo/full switch.

Two data modes:

* ``demo``: the open MIMIC-IV Clinical Database Demo (100 patients). Lives in
  ``data/demo/``. The only data an LLM coding session may ever touch.
* ``full``: credentialed MIMIC-IV 2.2 (+ ED, Note). Lives in ``data/full/`` or at
  ``$MIMIC_FULL_DIR`` on the Mila cluster. Lives on the cluster only. Anyone may run
  the pipeline on it; an AI session never reads it (CLAUDE.md).

Every script resolves paths through this module so the guard below applies
everywhere. Never build a path under ``data/`` by hand.

Since 2026-11-09 (team decision, ``docs/decisions.md``) an AI session may run the
pipeline on full data and see its statistics, but never reads the data (``CLAUDE.md``).
On full data inside an AI session, uncaught errors print their type and code location,
not their message, which could hold a patient value.
"""

from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path
from typing import Literal

Mode = Literal["demo", "full"]

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data"
OUTPUTS_ROOT = REPO_ROOT / "outputs"

# Environment variables that AI coding tools set in the processes they spawn.
# If any is present we are inside an AI session (see assert_mode_allowed).
_AI_SESSION_ENV_VARS = (
    "CLAUDECODE",  # Claude Code
    "CLAUDE_CODE",
    "CURSOR_TRACE_ID",  # Cursor
    "CODEX_SANDBOX",  # OpenAI Codex CLI
    "AI_CODING_SESSION",  # set this manually in any other tool's launcher
)


def in_ai_session() -> bool:
    return any(os.environ.get(v) for v in _AI_SESSION_ENV_VARS)


def assert_mode_allowed(mode: Mode) -> None:
    """Check ``mode``; on full data inside an AI session, hide error messages. Called by
    every path helper."""
    if mode not in ("demo", "full"):
        raise ValueError(f"mode must be 'demo' or 'full', got {mode!r}")
    if mode == "full" and in_ai_session():
        sys.excepthook = _excepthook_without_details


def _excepthook_without_details(exc_type, exc, tb) -> None:
    """Print an uncaught error's type and where it was raised, not its message: a message
    or a value in it could be patient data."""
    where = "\n".join(
        f"  {f.filename}:{f.lineno} in {f.name}" for f in traceback.extract_tb(tb)
    )
    sys.stderr.write(
        "Traceback (details hidden: full data in an AI session):\n"
        f"{where}\n{exc_type.__name__}\n"
    )


def data_dir(mode: Mode) -> Path:
    """Root of the data tree for ``mode``: ``data/demo`` or ``data/full``.

    In ``full`` mode, ``$MIMIC_FULL_DIR`` overrides the in-repo location so the
    cluster copy can live outside the checkout.
    """
    assert_mode_allowed(mode)
    if mode == "full" and os.environ.get("MIMIC_FULL_DIR"):
        return Path(os.environ["MIMIC_FULL_DIR"])
    return DATA_ROOT / mode


def raw_dir(mode: Mode) -> Path:
    """Unmodified PhysioNet download (``hosp/``, ``icu/`` subfolders)."""
    return data_dir(mode) / "raw"


def processed_dir(mode: Mode) -> Path:
    """Shared pipeline outputs: database, cohort table, facts (readings, intervals), manifest."""
    return data_dir(mode) / "processed"


def variant_dir(mode: Mode, variant: str) -> Path:
    """``processed/variants/<variant>``: one variant's tuple file and fitted artefacts."""
    return processed_dir(mode) / "variants" / variant


def outputs_dir(mode: Mode, *parts: str) -> Path:
    """``outputs/<mode>/<parts...>`` for checkpoints, runs and figures."""
    assert_mode_allowed(mode)
    return OUTPUTS_ROOT.joinpath(mode, *parts)
