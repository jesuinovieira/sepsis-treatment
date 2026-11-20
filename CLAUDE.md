# CLAUDE.md

Rules for any coding assistant (Claude Code, Copilot, Cursor, ...). Humans: read `README.md` first.

## Project

- IFT6162 course project, Fall 2026. Question and layout: `README.md`.
- Since 2026-11-17 the simulator (`sepsis/sim/`) is the data source.
- MIMIC-IV only grounds the simulator (`scripts/mimic/05_practice_stats.py`); its pipeline is on hold.
- Docs: `docs/simulator.md`, `docs/mimic.md`, `docs/decisions.md`.
- Do not restructure another person's package without asking.

## Data access rules (non-negotiable)

MIMIC-IV is distributed under the PhysioNet Credentialed Health Data License. The license
forbids sharing the data with third parties, and an LLM API is a third party.

1. **An LLM session may only ever read `data/demo/`.** That is the open MIMIC-IV Clinical
   Database Demo (100 patients, same schema as the full data). Nothing else. It may run the
   pipeline on the full data (rule 3) but NEVER reads it.
2. **NEVER read, list, grep, open, print, head, or sample anything under `data/full/`**, under a
   path named by `MIMIC_FULL_DIR`, or from a credentialed PhysioNet URL. This includes processed
   outputs derived from full data (Parquet tuple files, cohort tables, per-patient CSVs, summary
   JSONs). Derived rows are still patient data.
3. **An LLM may run scripts with `--data full`** and check the statistics they print. Scripts
   print aggregates only, never patient rows. Team decision 2026-11-09, `docs/decisions.md`.
4. **Never paste patient-level data into a prompt**, a commit message, an issue, a notebook
   output that gets committed, or a test fixture. Aggregate statistics (cohort size, mean age,
   mortality rate) are fine; a single patient's row is not.
5. **Do not disable, edit, or work around the guard** in `.claude/settings.json` and
   `.claude/hooks/guard_data.sh` unless the team decides it and logs it in `docs/decisions.md`.
   If it blocks something legitimate, stop and tell the human.
6. **No hosted LLM APIs and no third-party GPU hosts** touch any data. The cluster is the
   only place full data lives.

Enforcement is layered: a PreToolUse hook denies any tool call referencing the patterns above,
permission rules deny file reads under `data/full/`, and the Python code refuses full-data mode
inside an AI session. None of these is perfect. The real guarantee is that full data is only
ever present on the cluster and the demo is the only data on laptops.

## Conventions

- One package `sepsis/`, subpackages by role. Thin entry points in `scripts/sim/` and `scripts/mimic/`, numbered.
- Configs in `configs/` as YAML. Nothing hardcoded in scripts.
- Paths: always `sepsis.paths` (`data_dir(mode)` and helpers), never by hand.
- MIMIC scripts must run end to end on the demo.
- Outputs under `outputs/` (gitignored).
- Third-party code as git submodules under `third_party/`, never copied in.
- Tests in `tests/`, `pytest`, demo or synthetic data only.
- `uv` only: `uv add <pkg>`, commit `uv.lock`, run with `uv run`. Never `pip install`.
- Before every commit: `uv run ruff format . && uv run ruff check --fix .`. Never commit with ruff failing.
- Now and then: `uv run ty check`. Advisory: fix real bugs, ignore pandas false positives.
- Commits: Conventional Commits, `type(scope): subject`, imperative, lowercase, no period. Small, one topic.
- Log in `docs/decisions.md`, with a date: gate outcomes and changes to the simulator, harness, schema, cohort, actions or reward.
- Markdown only in `docs/`, plus `README.md` and this file. Short, atomic bullets.

## Working here as an LLM

- Small, verifiable steps.
- When unsure whether a file is patient data, treat it as patient data.
- Do not invent statistics or results. If a number is not in a file you may read, say so.
- Keep dependencies minimal, pinned to major versions.
- Explain for learning: simple, brief, why a choice matters and what it trades off.
