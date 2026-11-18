"""Download the open MIMIC-IV Clinical Database Demo into data/demo/raw/.

Usage: python scripts/mimic/00_download_demo.py --data demo

Only the demo is ever downloaded by a script. The credentialed data is fetched
by a human, on the cluster, with their own PhysioNet login (see data/README.md).
Standard library only, so it runs on any laptop and on the cluster without
extra dependencies.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from sepsis import paths

DEMO_VERSION = "2.2"
DEMO_ZIP_URL = (
    "https://physionet.org/static/published-projects/mimic-iv-demo/"
    f"mimic-iv-clinical-database-demo-{DEMO_VERSION}.zip"
)

# Tables the data pipeline reads. Each is "<module>/<table>.csv.gz" under raw/.
REQUIRED_TABLES = {
    "hosp": [
        "patients",
        "admissions",
        "labevents",
        "microbiologyevents",
        "prescriptions",
        "d_labitems",
    ],
    "icu": [
        "icustays",
        "chartevents",
        "inputevents",
        "outputevents",
        "procedureevents",
        "d_items",
    ],
}


def missing_tables(raw: Path) -> list[str]:
    return [
        f"{module}/{table}.csv.gz"
        for module, tables in REQUIRED_TABLES.items()
        for table in tables
        if not (raw / module / f"{table}.csv.gz").is_file()
    ]


def download(url: str, dest: Path) -> None:
    print(f"[00] downloading {url}")
    with urllib.request.urlopen(url) as resp, dest.open("wb") as f:
        shutil.copyfileobj(resp, f)
    print(f"[00] saved {dest.stat().st_size / 1e6:.1f} MB")


def find_module_dirs(extracted: Path) -> dict[str, Path]:
    """Locate hosp/ and icu/ wherever the archive put them (top-level folder name may change)."""
    found = {}
    for module in REQUIRED_TABLES:
        hits = [p for p in extracted.rglob(module) if p.is_dir()]
        if len(hits) != 1:
            raise SystemExit(
                f"[00] expected exactly one '{module}/' folder in the archive, found {len(hits)}"
            )
        found[module] = hits[0]
    return found


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--data",
        choices=["demo"],
        required=True,
        help="only the demo can be downloaded by a script",
    )
    args = p.parse_args()

    raw = paths.raw_dir(args.data)

    if not missing_tables(raw):
        print(f"[00] demo already present at {raw}, nothing to do")
        return

    raw.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="mimic-demo-") as tmp:
        tmp_path = Path(tmp)

        zip_path = tmp_path / "demo.zip"
        download(DEMO_ZIP_URL, zip_path)

        extracted = tmp_path / "extracted"
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(extracted)

        for module, src in find_module_dirs(extracted).items():
            dst = raw / module
            if dst.exists():
                shutil.rmtree(dst)
            shutil.move(str(src), str(dst))
            print(f"[00] placed {module}/ ({sum(1 for _ in dst.iterdir())} files)")

    missing = missing_tables(raw)
    if missing:
        print(
            "[00] download finished but required tables are missing:", file=sys.stderr
        )
        for m in missing:
            print(f"      {m}", file=sys.stderr)
        raise SystemExit(1)
    print(f"[00] demo v{DEMO_VERSION} ready at {raw}")


if __name__ == "__main__":
    main()
