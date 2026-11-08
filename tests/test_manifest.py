"""Provenance manifests: file inventory, PhysioNet checksum check, stable data hash."""

import hashlib
import json

import pandas as pd
import pytest

from sepsis_mpc import config, manifest, paths


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_inventory_hashes_files_and_counts_parquet_rows(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "a.txt").write_bytes(b"abc")
    pd.DataFrame({"x": [1, 2, 3]}).to_parquet(tmp_path / "sub" / "t.parquet")
    (tmp_path / "skipme").mkdir()
    (tmp_path / "skipme" / "b.txt").write_bytes(b"zzz")

    inv = manifest.inventory(tmp_path, skip={"skipme"})
    assert [f["path"] for f in inv] == ["a.txt", "sub/t.parquet"]
    assert inv[0]["sha256"] == _sha(b"abc") and inv[0]["bytes"] == 3
    assert inv[1]["rows"] == 3 and "rows" not in inv[0]


def test_sha256sums_check(tmp_path):
    (tmp_path / "hosp").mkdir()
    (tmp_path / "hosp" / "ok.csv.gz").write_bytes(b"ok")
    (tmp_path / "hosp" / "bad.csv.gz").write_bytes(b"changed")
    (tmp_path / manifest.SHA256SUMS_FILE).write_text(
        f"{_sha(b'ok')}  hosp/ok.csv.gz\n{_sha(b'original')}  hosp/bad.csv.gz\n{_sha(b'x')}  icu/missing.csv.gz\n"
    )
    files = manifest.inventory(tmp_path)
    check = manifest.check_sha256sums(tmp_path, files)
    assert check == {
        "listed": 3,
        "matched": 1,
        "mismatched": ["hosp/bad.csv.gz"],
        "not_downloaded": 1,
    }
    assert (
        manifest.check_sha256sums(tmp_path / "hosp", files) is None
    )  # no sums file there


def test_short_hash_ignores_key_order():
    assert manifest.short_hash({"a": 1, "b": [1, 2]}) == manifest.short_hash(
        {"b": [1, 2], "a": 1}
    )
    assert manifest.short_hash({"a": 1}) != manifest.short_hash({"a": 2})


def test_data_manifest_on_demo_is_stable():
    if not (paths.processed_dir("demo") / "readings.parquet").is_file():
        pytest.skip(
            "demo shared layer not built; run scripts/01 to 03 with --data demo"
        )
    cfg = config.load_data_config("demo")
    m1 = manifest.data_manifest("demo", cfg)
    m2 = manifest.data_manifest("demo", cfg)
    assert (
        m1["data_hash"] == m2["data_hash"]
    )  # build time and repo commit are not part of it
    assert m1["raw"]["files"] and all(
        len(f["sha256"]) == 64 for f in m1["raw"]["files"]
    )
    names = {f["path"] for f in m1["outputs"]}
    assert "readings.parquet" in names and "mimic.duckdb" not in names
    assert not any(n.startswith("variants/") for n in names)
    json.dumps(m1)  # serialisable
    other = dict(
        cfg,
        observations=dict(
            cfg["observations"],
            lookback_hours=cfg["observations"]["lookback_hours"] + 1,
        ),
    )
    assert manifest.data_manifest("demo", other)["data_hash"] != m1["data_hash"]


def test_run_lifecycle_and_results_table(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "OUTPUTS_ROOT", tmp_path / "outputs")
    monkeypatch.setattr(paths, "DATA_ROOT", tmp_path / "data")
    vdir = paths.variant_dir("demo", "toy")
    vdir.mkdir(parents=True)
    (vdir / manifest.MANIFEST_FILE).write_text(
        json.dumps({"variant_hash": "v123", "data_hash": "d456"})
    )

    with pytest.raises(ValueError):
        manifest.start_run("demo", "Bad_Name", {})
    with pytest.raises(FileNotFoundError):
        manifest.start_run("demo", "cql", {}, variant="missing")

    run = manifest.start_run("demo", "cql", {"alpha": 1.0}, variant="toy", seed=0)
    assert run.parent == paths.outputs_dir("demo", "runs")
    assert run.name.endswith("-cql-" + run.name.split("-")[-1])
    m = json.loads((run / manifest.MANIFEST_FILE).read_text())
    assert (m["variant_hash"], m["data_hash"], m["seed"]) == ("v123", "d456", 0)
    assert (run / manifest.RUN_CONFIG_FILE).is_file()

    manifest.finish_run(run, {"wis": 0.5})
    unfinished = manifest.start_run("demo", "fqi", {}, seed=1)
    df = manifest.collect_results("demo").set_index("name")
    assert df.loc["cql", "wis"] == 0.5 and pd.isna(df.loc["fqi", "wis"])
    assert df.loc["cql", "data_hash"] == "d456" and "repo" not in df.columns
    assert unfinished.is_dir()
