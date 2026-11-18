# CLAUDE.md

Guidelines for any LLM coding assistant (Claude Code, Copilot, Cursor, ...) working in this repo.
Humans: read `README.md` first, then this file.

## What this project is

IFT6162 (Fall 2026) course project. We test whether a pretrained EHR model (EHR2Path) is a
good enough simulator of ICU sepsis patients to plan vasopressor and fluid dosing against,
compared with the AI Clinician approach of learning a policy from logs alone.
Full proposal: `docs/proposal.md`. Decisions and gate outcomes: `docs/decisions.md`.

One package, `sepsis/`, grouped by role in the problem. Three workstreams, one owner each.
Do not restructure another workstream's package.

| Package | What | Workstream, owner |
|---|---|---|
| `sepsis/data/` | MIMIC-IV cleaned into facts: cohort, readings, intervals | 1, Raphael |
| `sepsis/mdp/` | state, action, reward: variants turn the facts into tuple files; `schema.py` is the contract | 1, Raphael |
| `sepsis/dynamics/` | patient models: EHR2Path extraction and port, later others | 3, colleague |
| `sepsis/policies/` | AI Clinician baseline (FQI + CQL, behavior policy), later MPC | 2, colleague |
| `sepsis/evaluation/` | off-policy estimates, comparisons, figures | shared, not started |
| `sepsis/sim/` | Pierre-Luc's simulator: patient model (ground truth), scripted clinician, charting, binning | JV |

## Data access rules (non-negotiable)

MIMIC-IV is distributed under the PhysioNet Credentialed Health Data License. The license
forbids sharing the data with third parties, and an LLM API is a third party.

1. **An LLM session may only ever touch `data/demo/`.** That is the open MIMIC-IV Clinical
   Database Demo (100 patients, same schema as the full data). Nothing else.
2. **Never read, list, grep, open, print, head, or sample anything under `data/full/`**,
   under a path named by `MIMIC_FULL_DIR`, or from a credentialed PhysioNet URL.
   This includes processed outputs derived from full data (Parquet tuple files, cohort tables,
   per-patient CSVs). Derived rows are still patient data.
3. **Never run a pipeline script with `--data full`.** Only humans run that, on the Mila
   cluster, outside any AI tool. The scripts themselves refuse to run on full data when they
   detect an AI coding session (see `sepsis/paths.py`).
4. **Never paste patient-level data into a prompt**, a commit message, an issue, a notebook
   output that gets committed, or a test fixture. Aggregate statistics (cohort size, mean age,
   mortality rate) are fine; a single patient's row is not.
5. **Do not disable, edit, or work around the guard** in `.claude/settings.json` and
   `.claude/hooks/guard_data.sh`. If it blocks something legitimate, stop and tell the human.
6. **No hosted LLM APIs and no third-party GPU hosts** touch any data. The cluster is the
   only place full data lives.

Enforcement is layered: a PreToolUse hook denies any tool call referencing the patterns above,
permission rules deny file reads under `data/full/`, and the Python code refuses full-data mode
inside an AI session. None of these is perfect. The real guarantee is that full data is only
ever present on the cluster and the demo is the only data on laptops.

## Repo conventions

- **Layout.** One installable package `sepsis/`, subpackages by role (table above). Thin CLI entry points in `scripts/mimic/`
  and `scripts/sim/`, numbered in pipeline order. Configs in `configs/` as YAML. Nothing hardcoded in scripts.
- **Demo first.** Every MIMIC-IV script takes `--data demo|full` and must run end to end on the demo.
  Develop and test on demo. The demo is small, so a "no crash on demo" test is cheap; write it.
- **Shared schema.** Column names and dtypes for the tuple file live in
  `sepsis/mdp/schema.py`. Workstreams 2 and 3 consume that file; change it only with the
  other owners' agreement and record the change in `docs/decisions.md`.
- **Paths.** Never build a data path by hand. Use `sepsis.paths.data_dir(mode)` and the
  helpers around it, so the demo/full switch and the guard live in one place.
- **Outputs.** Everything generated goes under `outputs/` (gitignored). Figures that end up on
  the poster get copied to `poster/figures/` when that directory exists.
- **Third-party code** (EHR2Path, SepsisAgent, mimic-code) is pinned as git submodules under
  `third_party/`, never copied in. Patches go in our own package.
- **Tests** live in `tests/` and run with `pytest`. They use the demo data or synthetic data only.
- **Tooling.** `uv` for envs and deps: `uv add <pkg>` (or `uv add --dev`), commit `uv.lock`,
  never `pip install`. Run everything through `uv run`.
- **Lint and format are the agent's job, not the human's.** Before every commit, run
  `uv run ruff format . && uv run ruff check --fix .` and fix what remains; never commit with
  ruff failing. Every so often (and after larger changes) run `uv run ty check`: it is advisory,
  so fix real bugs it finds (report them if the fix is not yours to make, e.g. another
  workstream's code), ignore pandas false positives, and do not make the code worse to silence it.
- **Commits** follow [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/):
  `type(scope): subject`, with type `feat`, `fix`, `refactor`, `test`, `docs`, `style`, `build`
  or `chore` and scope the workstream (`data`, `baselines`, `ehr2path`), omitted for repo-wide
  changes. Subject in the imperative, lowercase, no period, as short as stays descriptive
  (`feat(data): add event-clock steps`). A body only when the why is not obvious. Small, one
  topic each.
- **Decisions log.** Any gate outcome (port reproduces paper? counterfactual check passed?)
  and any change to the shared schema, cohort definition, action binning, or reward goes in
  `docs/decisions.md` with a date.

## How to work in this repo as an LLM

- Read `README.md`, this file, and the workstream's own `README.md` before editing it.
- Prefer small, verifiable steps. Run the demo pipeline after changes to `sepsis/data/` or `sepsis/mdp/`.
- When unsure whether a file is patient data, treat it as patient data.
- Do not invent cohort statistics, metrics, or results. If a number is not in a file you were
  allowed to read, say you do not have it.
- Keep `pyproject.toml` dependencies minimal and pinned to major versions.
- **Explain for learning.** This is a course project and the humans are here to learn.
  Keep explanations simple and brief, and aim them at what the reader should understand:
  why a choice matters and what it trades off, not a narration of what was done.
