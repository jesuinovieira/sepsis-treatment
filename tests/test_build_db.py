"""Build stage: mimic-code SQL is found and parsed; the demo database, if built, has what the pipeline needs."""

import duckdb
import pytest

from sepsis.data import build_db

NEEDED_CONCEPTS = [
    "sepsis3",
    "sofa",
    "suspicion_of_infection",
    "vasoactive_agent",
    "norepinephrine_equivalent_dose",
    "vitalsign",
    "icustay_hourly",
    "weight_durations",
]


def test_submodule_present():
    assert (build_db.POSTGRES_DIR / "create.sql").is_file(), (
        "run: git submodule update --init"
    )
    assert (build_db.CONCEPTS_DIR / "duckdb.sql").is_file()


def test_concept_order_parsed():
    files = build_db.concept_files()
    names = [f.stem for f in files]
    assert all(f.is_file() for f in files)
    for c in NEEDED_CONCEPTS:
        assert c in names
    # sepsis3 depends on sofa and suspicion_of_infection, which must come first.
    assert names.index("sofa") < names.index("sepsis3")
    assert names.index("suspicion_of_infection") < names.index("sepsis3")


def test_create_sql_patched():
    sql = build_db._patched_create_sql()
    assert "TIMESTAMP(" not in sql
    assert "CREATE TABLE mimiciv_icu.chartevents" in sql


@pytest.fixture(scope="module")
def demo_db():
    db = build_db.db_path("demo")
    if not db.is_file():
        pytest.skip(
            "demo database not built; run scripts/mimic/01_build_db.py --data demo"
        )
    con = duckdb.connect(str(db), read_only=True)
    yield con
    con.close()


def test_demo_db_has_concepts(demo_db):
    tables = {
        r[0]
        for r in demo_db.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = 'mimiciv_derived'"
        ).fetchall()
    }
    missing = set(NEEDED_CONCEPTS) - tables
    assert not missing, f"derived tables missing: {sorted(missing)}"
    assert (
        demo_db.execute("SELECT count(*) FROM mimiciv_hosp.patients").fetchone()[0]
        == 100
    )
    assert (
        demo_db.execute("SELECT count(*) FROM mimiciv_derived.sepsis3").fetchone()[0]
        > 0
    )
