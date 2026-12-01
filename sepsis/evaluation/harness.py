"""Shared harness for the simulator questions: the same data for everyone, any policy
plugged in by name, every result in one table.

Per seed, the harness provides (and caches on first use):

* training logs: the scripted clinician on `train` patients, for learners to fit;
* evaluation logs: the same clinician on `ope` other patients, with the exact
  probability of each of its actions (`Log.act_prob`), for off-policy estimates;
* test patients: every policy treats them, with the same charting noise, and is
  scored on its true outcome.

Seed `k` always gives the same data for the same simulator code and data settings, so
teammates who run the same config and seeds get identical patients, logs and noise.
The cache lives in `outputs/sim/cache/<key>/seed<k>/`, where the key hashes the
simulator's source and the data settings: editing the simulator starts a new cache.
Set `SEPSIS_SIM_CACHE` to put it elsewhere (e.g. a folder the team shares).

A policy is a function registered by name that builds a controller (`sim.Controller`)
from a seed's data; see `register` and the built-ins below. A config lists the
policies to run (`configs/sim/*.yaml`); `run` scores each one on each seed and writes
one row per seed and policy to `outputs/sim/runs/<date>-<name>-<id>/results.jsonl`.
Rows are plain dicts: a policy can add its own columns through `controller.info`, and
an estimator registered with `register_estimator` adds its estimate of the policy's
value. `sepsis.evaluation.results` loads every run into one table.
"""

from __future__ import annotations

import functools
import hashlib
import importlib
import inspect
import json
import os
import platform
import subprocess
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cloudpickle
import jax
import numpy as np
import yaml

from sepsis import paths
from sepsis.evaluation import true_value
from sepsis.policies import bc, fqi
from sepsis.policies.clinician import WindowClinician
from sepsis.sim import binning, model, sim

try:  # `resource` is Unix-only, absent on Windows
    import resource
except ImportError:
    resource = None

CONFIG_DIR = paths.REPO_ROOT / "configs" / "sim"
RUNS_DIR = paths.OUTPUTS_ROOT / "sim" / "runs"
# The simulator's source: a change here changes the data, so it is part of the cache key
SIM_SOURCES = ("model.py", "sim.py")
# Learners whose trained controller is saved per seed and reused while their code is
# unchanged (`policy_path`); the others are cheap to build or plan while they act.
CACHED_POLICIES = ("fqi", "cql", "bc")
CPUS = (
    len(os.sched_getaffinity(0))
    if hasattr(os, "sched_getaffinity")
    else os.cpu_count() or 1
)  # CPUs this process may use
DATA_KEYS = (
    "train",
    "ope",
    "test",
    "clinician_eps",
    "episode_hours",
    "follow_up_hours",
)
# Offsets that give each random stream of a seed its own seed
STREAMS = {
    "train": 100,
    "test": 200,
    "score": 300,
    "logs": 400,
    "ope": 500,
    "ope_logs": 600,
}


# ---------------------------------------------------------------- data, per seed
@dataclass
class SeedData:
    """Everything a policy may learn from, and the patients it is scored on."""

    seed: int
    cfg: dict[str, Any]  # the data settings (DATA_KEYS)
    train: model.Patients  # patients behind `logs`
    logs: sim.Log  # the clinician's logs, for training
    ope_patients: model.Patients
    ope_logs: sim.Log  # held-out logs, for off-policy estimates
    test: model.Patients  # every policy treats these

    @property
    def horizon(self) -> dict[str, float]:
        """Keyword arguments for `sim.simulate` and `true_value.score`."""
        return {
            "hours": self.cfg["episode_hours"],
            "follow_up": self.cfg["follow_up_hours"],
        }


def load_data(seed: int, cfg: dict[str, Any]) -> SeedData:
    """The data of `seed` under the data settings `cfg`, from the cache or simulated."""
    cfg = {k: cfg[k] for k in DATA_KEYS}
    folder = cache_dir(cfg) / f"seed{seed}"
    files = {name: folder / f"{name}.npz" for name in ("train", "ope", "test")}
    if all(f.exists() for f in files.values()):
        train, logs = _load_chart(files["train"])
        ope, ope_logs = _load_chart(files["ope"])
        test = _load_patients(files["test"])
        return SeedData(seed, cfg, train, logs, ope, ope_logs, test)

    data = simulate_data(seed, cfg)
    folder.mkdir(parents=True, exist_ok=True)
    _save_chart(files["train"], data.logs, data.train)
    _save_chart(files["ope"], data.ope_logs, data.ope_patients)
    _save_patients(files["test"], data.test)
    meta = folder.parent / "meta.json"
    if not meta.exists():
        meta.write_text(
            json.dumps(
                {"data": cfg, "sim_hash": sim_hash(), "version": code_version()},
                indent=1,
            )
        )
    return data


def simulate_data(seed: int, cfg: dict[str, Any]) -> SeedData:
    """Simulate a seed's data: patients, then the clinician's training and held-out logs."""
    horizon = {"hours": cfg["episode_hours"], "follow_up": cfg["follow_up_hours"]}
    clinician = lambda: sim.Clinician(eps=cfg["clinician_eps"])  # noqa: E731
    train = model.sample_patients(cfg["train"], seed=STREAMS["train"] + seed)
    ope = model.sample_patients(cfg["ope"], seed=STREAMS["ope"] + seed)
    test = model.sample_patients(cfg["test"], seed=STREAMS["test"] + seed)
    logs = sim.simulate(train, clinician(), seed=STREAMS["logs"] + seed, **horizon)
    ope_logs = sim.simulate(
        ope, clinician(), seed=STREAMS["ope_logs"] + seed, **horizon
    )
    return SeedData(seed, cfg, train, logs, ope, ope_logs, test)


def cache_dir(cfg: dict[str, Any]) -> Path:
    """Where the data of these settings is cached, under this simulator code."""
    root = Path(
        os.environ.get("SEPSIS_SIM_CACHE", paths.OUTPUTS_ROOT / "sim" / "cache")
    )
    key = _short_hash({"sim": sim_hash(), **{k: cfg[k] for k in DATA_KEYS}})
    return root / key


def sim_hash() -> str:
    """12-character hash of the simulator's source files."""
    h = hashlib.sha256()
    for name in SIM_SOURCES:
        h.update((paths.REPO_ROOT / "sepsis" / "sim" / name).read_bytes())
    return h.hexdigest()[:12]


def code_version() -> str:
    """Git commit of the code, with "-dirty" if the simulator side has uncommitted changes."""
    git = ["git", "-C", str(paths.REPO_ROOT)]
    commit = subprocess.run(
        [*git, "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    )
    dirty = subprocess.run(
        [*git, "status", "--porcelain", "--", "sepsis", "scripts", "configs"],
        capture_output=True,
        text=True,
    )
    return commit.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")


# ---------------------------------------------------------------- policies
# A factory builds a controller from a seed's data: factory(data, seed, **params)
type Factory = Callable[..., sim.Controller]
# An estimator gives a policy's value from the held-out logs: estimator(controller,
# data, seed, **params) -> dict of columns added to the row
type Estimator = Callable[..., dict[str, Any]]
POLICIES: dict[str, Factory] = {}
ESTIMATORS: dict[str, Estimator] = {}


def register(name: str) -> Callable[[Factory], Factory]:
    """Register a policy factory under `name`, the `policy:` key of a config entry."""

    def wrap(factory: Factory) -> Factory:
        POLICIES[name] = factory
        return factory

    return wrap


def register_estimator(name: str) -> Callable[[Estimator], Estimator]:
    """Register an off-policy estimator under `name`, listed in a config's `estimators:`."""

    def wrap(estimator: Estimator) -> Estimator:
        ESTIMATORS[name] = estimator
        return estimator

    return wrap


@register("no_treatment")
def _no_treatment(data: SeedData, seed: int) -> sim.Controller:
    return sim.NoTreatment()


@register("clinician")
def _clinician(data: SeedData, seed: int, eps: float | None = None) -> sim.Controller:
    """The scripted clinician; `eps` defaults to the one that wrote the logs."""
    return sim.Clinician(eps=data.cfg["clinician_eps"] if eps is None else eps)


@register("fqi")
def _fqi(
    data: SeedData,
    seed: int,
    hours: float = 4.0,
    align: str = "same",
    support: float | None = 0.3,
    gamma_per_hour: float = 1.0,
    trees: int = 40,
    leaf: int = 10,
) -> sim.Controller:
    """Fitted Q iteration on the training logs binned into `hours` windows; `trees`
    and `leaf` set the extra-trees regression of each sweep."""
    window = int(round(hours / model.TICK))
    coder = binning.ActionCoder.fit(data.logs, window)
    table = binning.transitions(data.logs, window, align, coder)
    t0 = time.time()
    choose = fqi.fit(
        table,
        coder,
        support=support,
        gamma_per_hour=gamma_per_hour,
        seed=seed,
        trees=trees,
        leaf=leaf,
    )
    controller = sim.GridPolicy(choose, window)
    controller.info = {"fit_seconds": time.time() - t0}  # ty: ignore[unresolved-attribute]
    controller.align = align  # ty: ignore[unresolved-attribute]  # for estimators
    return controller


@register("cql")
def _cql(
    data: SeedData,
    seed: int,
    hours: float = 4.0,
    align: str = "same",
    alpha: float = 1.0,
    steps: int = 20_000,
    gamma_per_hour: float = 1.0,
    lr: float = 3e-4,
    hidden: int = 128,
) -> sim.Controller:
    """Conservative Q-learning on the training logs binned into `hours` windows."""
    from sepsis.policies import cql  # torch is an optional extra: import it only here

    window, coder, table = _window_table(data, hours, align)
    t0 = time.time()
    choose = cql.fit(
        table,
        coder,
        alpha,
        steps,
        gamma_per_hour=gamma_per_hour,
        seed=seed,
        lr=lr,
        hidden=hidden,
    )
    controller = sim.GridPolicy(choose, window)
    controller.info = choose.info | {"fit_seconds": time.time() - t0}  # ty: ignore[unresolved-attribute]
    controller.align = align  # ty: ignore[unresolved-attribute]  # for estimators
    return controller


@register("bc")
def _bc(
    data: SeedData,
    seed: int,
    hours: float = 4.0,
    align: str = "same",
    sample: bool = False,
) -> sim.Controller:
    """Behaviour cloning on the same tables: the clinician's most likely action per
    state, or with `sample` an action drawn from its estimated probabilities (a
    control for importance sampling, which reads them from `action_probs`)."""
    window, coder, table = _window_table(data, hours, align)
    t0 = time.time()
    probs = bc.fit(table, coder, seed=seed)
    make = bc.Sampled if sample else bc.greedy
    controller = make(probs, coder, window)
    controller.info = {"fit_seconds": time.time() - t0}  # ty: ignore[unresolved-attribute]
    controller.align = align  # ty: ignore[unresolved-attribute]  # for estimators
    return controller


@register("clinician_window")
def _clinician_window(
    data: SeedData, seed: int, hours: float | None = 4.0, eps: float = 0.0
) -> sim.Controller:
    """The clinician's own rules, deciding at the first reading of each `hours` window
    (None: every reading). No learning: what deciding less often costs."""
    return WindowClinician(hours, eps=eps)


def _window_table(
    data: SeedData, hours: float, align: str
) -> tuple[int, binning.ActionCoder, dict[str, np.ndarray]]:
    """Window length in ticks, action coder and transition table of the training logs."""
    window = int(round(hours / model.TICK))
    coder = binning.ActionCoder.fit(data.logs, window)
    return window, coder, binning.transitions(data.logs, window, align, coder)


def label(entry: dict[str, Any]) -> str:
    """A policy's name in the results: the entry's `name`, or one built from it."""
    if "name" in entry:
        return entry["name"]
    params = {k: v for k, v in entry.items() if k != "policy"}
    if entry["policy"] in ("cql", "bc"):
        p = {"hours": 4.0, "align": "same"} | params
        text = f"{entry['policy'].upper()} {p.pop('hours'):g} h bins, align={p.pop('align')}"
        if p.pop("sample", False):
            text += ", sampled"
        return text + "".join(f", {k}={v}" for k, v in p.items())
    if entry["policy"] == "clinician_window":
        p = {"hours": 4.0, "eps": 0.0} | params
        text = "clinician " + (
            "every reading" if p["hours"] is None else f"every {p['hours']:g} h"
        )
        return text + (f", eps={p['eps']}" if p["eps"] else "")
    if entry["policy"] == "fqi":
        p = {
            "hours": 4.0,
            "align": "same",
            "support": 0.3,
            "gamma_per_hour": 1.0,
        } | params
        text = f"FQI {p['hours']:g} h bins, align={p['align']}"
        text += "" if p["support"] else ", no support constraint"
        if p["support"] and p["support"] != 0.3:
            text += f", support={p['support']}"
        text += (
            "" if p["gamma_per_hour"] == 1.0 else f", gamma {p['gamma_per_hour']:g}/h"
        )
        usual = ("hours", "align", "support", "gamma_per_hour")
        return text + "".join(f", {k}={v}" for k, v in p.items() if k not in usual)
    return entry["policy"].replace("_", " ") + "".join(
        f", {k}={v}" for k, v in params.items()
    )


# ---------------------------------------------------------------- runs
def load_config(name_or_path: str | Path) -> dict[str, Any]:
    """A run config: a name in configs/sim/ or a path to a YAML file."""
    path = Path(name_or_path)
    if not path.suffix:
        path = CONFIG_DIR / f"{name_or_path}.yaml"
    return yaml.safe_load(path.read_text())


def run(
    cfg: dict[str, Any],
    name: str,
    out: Path | None = None,
    save_charts: bool = False,
) -> Path:
    """Score every policy of `cfg` on every seed; return the run folder.

    The folder holds the config, a manifest (code version, simulator hash, data cache,
    times) and results.jsonl, written seed by seed so a stopped run keeps what it did.
    With `save_charts`, each policy's charts on the test patients go to charts/.
    """
    for module in cfg.get("plugins", []):
        importlib.import_module(
            module
        )  # registers the policies and estimators it defines
    unknown = [e["policy"] for e in cfg["policies"] if e["policy"] not in POLICIES]
    unknown += [
        e["estimator"]
        for e in cfg.get("estimators", [])
        if e["estimator"] not in ESTIMATORS
    ]
    if unknown:
        raise KeyError(
            f"not registered: {unknown}; add the module that defines them to plugins:"
        )

    started = datetime.now(UTC)
    run_id = f"{started:%Y-%m-%d}-{name}-{uuid.uuid4().hex[:6]}"
    out = out or RUNS_DIR / run_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    manifest = {
        "run": run_id,
        "version": code_version(),
        "sim_hash": sim_hash(),
        "data_cache": str(cache_dir(cfg["data"])),
        "seeds": cfg["seeds"],
        "host": platform.node(),
        "cpus": CPUS,
        **hardware(),
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "started": started.isoformat(timespec="seconds"),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))

    results = out / "results.jsonl"
    for seed in cfg["seeds"]:
        rows = run_seed(cfg, seed, run_id, out / "charts" if save_charts else None, out)
        with results.open("a") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)

    manifest["finished"] = datetime.now(UTC).isoformat(timespec="seconds")
    manifest["peak_memory_gb"] = _peak_memory_gb()
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return out


def run_seed(
    cfg: dict[str, Any],
    seed: int,
    run_id: str = "",
    charts: Path | None = None,
    out: Path | None = None,
) -> list[dict[str, Any]]:
    """One row per policy of `cfg` on `seed`: its settings, its true outcome, any estimates.

    Each controller is stamped with its `name` and the run folder (`run_dir`), so an
    estimator can save what it asked the policy next to the results, and with its
    config `entry`, so an estimator can build the policy again. Each row records
    the compute: training (`train_seconds`, `train_cpu_seconds`, on `train_cpus`; from
    the first run when the policy was loaded from the cache, `policy_cached`), and
    acting on the test patients (`act_seconds`, `act_cpu_seconds`: time spent deciding,
    not simulating; `act_first_seconds`, the first call alone, which holds most JIT
    compiling; `act_calls`), on `cpus` and the `hardware()` it ran on.
    """
    data = load_data(seed, cfg["data"])
    rows = []
    for entry in cfg["policies"]:
        params = {k: v for k, v in entry.items() if k not in ("policy", "name")}
        name = label(entry)
        controller, train = _build(entry, data, seed)
        controller.name = name  # ty: ignore[unresolved-attribute]
        controller.run_dir = out  # ty: ignore[unresolved-attribute]
        controller.entry = entry  # ty: ignore[unresolved-attribute]
        acting = _time_act(controller)
        log = sim.simulate(
            data.test, controller, seed=STREAMS["score"] + seed, **data.horizon
        )
        row = {
            "run": run_id,
            "seed": seed,
            "policy": name,
            "kind": entry["policy"],
            **params,
        }
        row |= true_value.summarise(log, data.test)
        row |= getattr(controller, "info", {})
        row |= train | acting | {"cpus": CPUS} | hardware()
        for est in cfg.get("estimators", []):
            est_params = {k: v for k, v in est.items() if k != "estimator"}
            row |= ESTIMATORS[est["estimator"]](controller, data, seed, **est_params)
        rows.append(row)
        print(
            f"seed {seed:3d}  {name:48s} mortality {row['mortality']:.3f}  damage {row['damage']:.3f}",
            flush=True,
        )
        if charts is not None:
            charts.mkdir(parents=True, exist_ok=True)
            log.save(charts / f"seed{seed}-{_slug(name)}.npz")
    return rows


# ---------------------------------------------------------------- helpers
def _save_chart(path: Path, log: sim.Log, patients: model.Patients) -> None:
    theta = {f"theta_{k}": v for k, v in patients["theta"].items()}
    tmp = path.with_suffix(".tmp.npz")
    log.save(tmp, x0=patients["x0"], **theta)
    tmp.replace(path)  # atomic: two jobs filling the same cache never leave half a file


def _load_chart(path: Path) -> tuple[model.Patients, sim.Log]:
    return _load_patients(path), sim.Log.load(path)


def _save_patients(path: Path, patients: model.Patients) -> None:
    theta = {f"theta_{k}": v for k, v in patients["theta"].items()}
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, x0=patients["x0"], **theta)  # ty: ignore[invalid-argument-type]
    tmp.replace(path)


def _load_patients(path: Path) -> model.Patients:
    with np.load(path) as f:
        theta = {k: f[f"theta_{k}"] for k in model.PARAM_NAMES}
        return {"theta": theta, "x0": f["x0"]}


def policy_code_hash(policy: str) -> str:
    """12-character hash of the code that trains `policy`: the simulator package, the
    learners and the policy's factory. Any edit there trains it again."""
    h = hashlib.sha256()
    for folder in ("sim", "policies"):
        for path in sorted((paths.REPO_ROOT / "sepsis" / folder).glob("*.py")):
            h.update(path.read_bytes())
    h.update(inspect.getsource(POLICIES[policy]).encode())
    return h.hexdigest()[:12]


def policy_path(data_cfg: dict[str, Any], seed: int, entry: dict[str, Any]) -> Path:
    """Where the trained controller of a config entry is cached: next to its data,
    under the hash of its code, one file per seed and settings."""
    settings = {k: v for k, v in entry.items() if k != "name"}
    folder = cache_dir(data_cfg) / "policies" / policy_code_hash(entry["policy"])
    return folder / f"seed{seed}-{entry['policy']}-{_short_hash(settings)}.pkl"


def _build(
    entry: dict[str, Any], data: SeedData, seed: int
) -> tuple[sim.Controller, dict[str, Any]]:
    """The entry's controller and its training compute: loaded if a learner was
    already trained with this code, data and settings, else built (and saved)."""
    path = (
        policy_path(data.cfg, seed, entry)
        if entry["policy"] in CACHED_POLICIES
        else None
    )
    if path is not None and path.exists():
        with path.open("rb") as f:
            saved = cloudpickle.load(f)
        return saved["controller"], saved["train"] | {"policy_cached": True}
    params = {k: v for k, v in entry.items() if k not in ("policy", "name")}
    wall, cpu = time.perf_counter(), _cpu_seconds()
    controller = POLICIES[entry["policy"]](data, seed, **params)
    train = {
        "train_seconds": time.perf_counter() - wall,
        "train_cpu_seconds": _cpu_seconds() - cpu,
        "train_cpus": CPUS,
    }
    if path is not None:  # written whole, then renamed: a parallel job never reads half
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(f"{path.name}.{uuid.uuid4().hex[:6]}.part")
        with part.open("wb") as f:
            cloudpickle.dump({"controller": controller, "train": train}, f)
        part.replace(path)
    return controller, train | {"policy_cached": False}


def _time_act(controller: sim.Controller) -> dict[str, float]:
    """Wrap the controller's `act` to add up the time it spends deciding. The first
    call is also kept alone (`act_first_seconds`): it holds most JIT compiling."""
    spent = {"act_seconds": 0.0, "act_cpu_seconds": 0.0, "act_calls": 0}
    act = controller.act

    def timed(*args: Any, **kwargs: Any) -> Any:
        wall, cpu = time.perf_counter(), _cpu_seconds()
        try:
            return act(*args, **kwargs)
        finally:
            took = time.perf_counter() - wall
            if not spent["act_calls"]:
                spent["act_first_seconds"] = took
            spent["act_seconds"] += took
            spent["act_cpu_seconds"] += _cpu_seconds() - cpu
            spent["act_calls"] += 1

    controller.act = timed  # ty: ignore[invalid-assignment]
    return spent


@functools.cache
def hardware() -> dict[str, str]:
    """What this process computes on: the CPU model and JAX's device (a GPU model, or
    `cpu`), so timings from different nodes are not compared blindly."""
    cpu_model = platform.processor() or platform.machine()
    try:
        with open("/proc/cpuinfo") as f:
            cpu_model = next(
                line.split(":", 1)[1].strip() for line in f if "model name" in line
            )
    except (OSError, StopIteration):
        pass
    return {"cpu_model": cpu_model, "device": jax.devices()[0].device_kind}


def _cpu_seconds() -> float:
    """CPU time of this process, all its threads, plus its finished child processes."""
    if resource is None:  # Windows: this process only
        return time.process_time()
    kids = resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time() + kids.ru_utime + kids.ru_stime


def _peak_memory_gb() -> float | None:
    """Peak resident memory of this process (Linux reports KB, macOS bytes).

    None on Windows, where it is not measured: `null` in the manifest, not `NaN`,
    which strict JSON readers reject.
    """
    if resource is None:
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / (1e9 if platform.system() == "Darwin" else 1e6), 2)


def _short_hash(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:12]


def _slug(text: str) -> str:
    return "".join(c if c.isalnum() else "-" for c in text.lower()).strip("-")
