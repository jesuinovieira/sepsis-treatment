"""Build the DuckDB database and mimic-code concepts. Usage: python scripts/mimic/01_build_db.py --data demo"""

from __future__ import annotations

import argparse

from sepsis.data import build_db


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", choices=["demo", "full"], required=True)
    args = p.parse_args()
    # paths.py refuses credentialed mode inside an AI session
    build_db.build(args.data)


if __name__ == "__main__":
    main()
