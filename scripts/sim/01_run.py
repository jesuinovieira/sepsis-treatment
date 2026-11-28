"""Run a config of policies over seeds in the simulator, with the shared harness.

    uv run python scripts/sim/01_run.py --config baseline                 # here (laptop or node)
    uv run python scripts/sim/01_run.py --config sweep --seeds $(seq 0 19) --slurm

Each seed's patients and clinician logs are simulated once and cached (see
sepsis/evaluation/harness.py); later runs, yours or a teammate's, reuse them. Results go
to outputs/sim/runs/<date>-<name>-<id>/results.jsonl, one row per seed and policy; load
every run with sepsis.evaluation.results.load() or summarise with scripts/sim/02_report.py.
With --slurm, the same command is submitted as a CPU job (log in tmp/slurm-<id>.out).
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

from sepsis import paths
from sepsis.evaluation import harness, results


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--config", default="baseline", help="a name in configs/sim/ or a YAML path"
    )
    p.add_argument("--seeds", type=int, nargs="+", help="override the config's seeds")
    p.add_argument("--train", type=int, help="override: patients in the training logs")
    p.add_argument("--ope", type=int, help="override: patients in the held-out logs")
    p.add_argument("--test", type=int, help="override: patients every policy treats")
    p.add_argument(
        "--clinician-eps",
        type=float,
        help="override: the logging clinician's share of random actions (decision C2)",
    )
    p.add_argument(
        "--name",
        help="run name (default: the config's, plus -eps<percent> with --clinician-eps)",
    )
    p.add_argument(
        "--out",
        type=Path,
        help="run folder (default: outputs/sim/runs/<date>-<name>-<id>/)",
    )
    p.add_argument(
        "--save-charts",
        action="store_true",
        help="save each policy's charts on the test patients",
    )
    p.add_argument(
        "--slurm",
        action="store_true",
        help="submit as a CPU job instead of running here",
    )
    p.add_argument("--time", default="8:00:00", help="with --slurm: time limit")
    p.add_argument("--cpus", type=int, default=8, help="with --slurm: CPUs")
    p.add_argument("--mem", default="16G", help="with --slurm: memory")
    args = p.parse_args()

    if args.slurm:
        submit(args)
        return

    cfg = harness.load_config(args.config)
    if args.seeds is not None:
        cfg["seeds"] = args.seeds
    for key in ("train", "ope", "test", "clinician_eps"):
        if getattr(args, key) is not None:
            cfg["data"][key] = getattr(args, key)
    out = harness.run(cfg, run_name(args), args.out, save_charts=args.save_charts)

    df = results.load([out])
    print("\nmortality across seeds (mean, 95% interval half-width)")
    print(results.summary(df).to_string(float_format=lambda x: f"{x:.3f}"))
    print(f"\n-> {out / 'results.jsonl'}")


def run_name(args: argparse.Namespace) -> str:
    """The run's name: `--name`, or the config's, marked with an overridden clinician
    randomness so a run folder never passes for the config's own level."""
    if args.name:
        return args.name
    stem = Path(args.config).stem
    if args.clinician_eps is None:
        return stem
    return f"{stem}-eps{round(100 * args.clinician_eps)}"


def submit(args: argparse.Namespace) -> None:
    """Submit this command, without --slurm, as a CPU job on the cluster."""
    argv = [a for a in sys.argv[1:] if a != "--slurm"]
    for flag in ("--time", "--cpus", "--mem"):  # job resources, not run settings
        if flag in argv:
            i = argv.index(flag)
            del argv[i : i + 2]
    command = f"cd {shlex.quote(str(paths.REPO_ROOT))} && uv run python scripts/sim/01_run.py {shlex.join(argv)}"
    name = run_name(args)
    sbatch = [
        "sbatch",
        "--partition=long-cpu",
        f"--cpus-per-task={args.cpus}",
        f"--mem={args.mem}",
        f"--time={args.time}",
        f"--job-name=sim-{name}",
        f"--output={paths.REPO_ROOT / 'tmp' / 'slurm-%j.out'}",
        f"--wrap={command}",
    ]
    (paths.REPO_ROOT / "tmp").mkdir(exist_ok=True)
    print(
        subprocess.run(
            sbatch, check=True, capture_output=True, text=True
        ).stdout.strip()
    )


if __name__ == "__main__":
    main()
