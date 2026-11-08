"""Build a DuckDB database of MIMIC-IV plus the mimic-code derived concepts.

Mirrors ``third_party/mimic-code/mimic-iv/buildmimic/duckdb/build_mimic.sh`` step
for step, using the DuckDB Python package instead of the CLI so it runs unchanged
on Windows laptops and the cluster. The SQL executed is mimic-code's own, read from
the submodule and unmodified apart from the same three schema patches upstream
applies. Steps are recorded in a progress table inside the database, so an
interrupted build resumes where it stopped.

Output: ``processed_dir(mode) / "mimic.duckdb"`` with schemas ``mimiciv_hosp``,
``mimiciv_icu`` and ``mimiciv_derived`` (sepsis3, sofa, vasoactive_agent,
norepinephrine_equivalent_dose, vitalsign, ...).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import duckdb

from sepsis_mpc import paths

MIMIC_CODE = paths.REPO_ROOT / "third_party" / "mimic-code" / "mimic-iv"
POSTGRES_DIR = MIMIC_CODE / "buildmimic" / "postgres"
CONCEPTS_DIR = MIMIC_CODE / "concepts_duckdb"
PROGRESS_TABLE = "mimiciv_build_progress"
DB_NAME = "mimic.duckdb"


def db_path(mode: paths.Mode) -> Path:
    return paths.processed_dir(mode) / DB_NAME


def _check_submodule() -> None:
    if not (POSTGRES_DIR / "create.sql").is_file():
        raise SystemExit(
            f"mimic-code submodule not found at {MIMIC_CODE}. Run: git submodule update --init"
        )


def _patched_create_sql() -> str:
    """Same three patches as upstream patch_create_sql(): DuckDB rejects TIMESTAMP(n),
    and two columns contain zero-length strings that the import turns into NULL."""
    sql = (POSTGRES_DIR / "create.sql").read_text()
    sql = re.sub(r"TIMESTAMP\(\d+\)", "TIMESTAMP", sql)
    sql = re.sub(r"spec_type_desc(.+)NOT NULL", r"spec_type_desc\1", sql)
    sql = re.sub(r"drug +(VARCHAR.+)NOT NULL", r"drug \1", sql)
    return sql


def _table_exists(con: duckdb.DuckDBPyConnection, schema: str, table: str) -> bool:
    return (
        con.execute(
            "SELECT count(*) FROM information_schema.tables WHERE table_schema = ? AND table_name = ?",
            [schema, table],
        ).fetchone()[0]
        > 0
    )


def _step_done(con: duckdb.DuckDBPyConnection, step: str) -> bool:
    return (
        con.execute(
            f"SELECT count(*) FROM {PROGRESS_TABLE} WHERE step = ?", [step]
        ).fetchone()[0]
        > 0
    )


def _mark_done(con: duckdb.DuckDBPyConnection, step: str) -> None:
    con.execute(
        f"INSERT INTO {PROGRESS_TABLE} (step) VALUES (?) ON CONFLICT DO NOTHING", [step]
    )


def create_schema(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(_patched_create_sql())


def load_data(con: duckdb.DuckDBPyConnection, raw: Path) -> None:
    files = sorted(
        p
        for module in ("hosp", "icu")
        for p in (raw / module).iterdir()
        if p.name.endswith((".csv", ".csv.gz"))
    )
    for f in files:
        schema = f"mimiciv_{f.parent.name}"
        table = f.name.split(".")[0]
        if not _table_exists(con, schema, table):
            print(f"   {schema}.{table}: not in the schema, skipping {f.name}")
            continue
        if con.execute(
            f"SELECT count(*) FROM (SELECT 1 FROM {schema}.{table} LIMIT 1)"
        ).fetchone()[0]:
            print(f"   {schema}.{table}: already loaded, skipping")
            continue
        print(f"   {schema}.{table}: loading")
        con.execute(
            f"COPY {schema}.{table} FROM '{f.as_posix()}' (HEADER, DELIM ',', QUOTE '\"', ESCAPE '\"')"
        )


def concept_files() -> list[Path]:
    """The concept SQL files in the order duckdb.sql reads them."""
    driver = (CONCEPTS_DIR / "duckdb.sql").read_text()
    return [
        CONCEPTS_DIR / m.group(1) for m in re.finditer(r"^\.read\s+(\S+)", driver, re.M)
    ]


def make_concepts(con: duckdb.DuckDBPyConnection) -> None:
    for f in concept_files():
        print(f"   {f.relative_to(CONCEPTS_DIR).as_posix()}")
        con.execute(f.read_text())


def validate(con: duckdb.DuckDBPyConnection) -> None:
    n_patients = con.execute("SELECT count(*) FROM mimiciv_hosp.patients").fetchone()[0]
    script = "validate_demo.sql" if n_patients == 100 else "validate.sql"
    print(f"   {n_patients} patients, checking row counts with {script}")
    rows = con.execute((POSTGRES_DIR / script).read_text()).fetchall()
    failed = [r for r in rows if any("FAILED" in str(c) for c in r)]
    for r in rows:
        print("   ", *r)
    if failed:
        print(
            f"WARNING: {len(failed)} tables do not have the expected number of rows.",
            file=sys.stderr,
        )


def build(mode: paths.Mode) -> Path:
    _check_submodule()
    raw = paths.raw_dir(mode)
    db = db_path(mode)
    db.parent.mkdir(parents=True, exist_ok=True)
    print(f"[build_db] mode={mode} raw={raw} db={db} duckdb={duckdb.__version__}")

    con = duckdb.connect(str(db))
    try:
        con.execute(
            f"CREATE TABLE IF NOT EXISTS {PROGRESS_TABLE} "
            "(step TEXT PRIMARY KEY, completed_at TIMESTAMP NOT NULL DEFAULT now())"
        )
        steps = [
            ("create", lambda: create_schema(con)),
            ("load", lambda: load_data(con, raw)),
            ("concepts", lambda: make_concepts(con)),
            ("validate", lambda: validate(con)),
        ]
        for name, fn in steps:
            if _step_done(con, name):
                print(f"== {name}: already done, skipping")
                continue
            print(f"== {name}: starting")
            fn()
            _mark_done(con, name)
            print(f"== {name}: done")
    finally:
        con.close()
    print(f"[build_db] complete: {db}")
    return db
