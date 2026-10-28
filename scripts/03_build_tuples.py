"""Build hourly (s, a, r, s', done) tuples. Usage: python scripts/03_build_tuples.py --data demo"""
from __future__ import annotations

import argparse

from sepsis_mpc import paths


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", choices=["demo", "full"], required=True)
    args = p.parse_args()

    out = paths.processed_dir(args.data)    # raises inside an AI session for --data full
    out.mkdir(parents=True, exist_ok=True)
    print(f"[03] mode={args.data} out={out}")
    raise SystemExit("TODO(step 1): states/actions/rewards/tuples not implemented yet")


if __name__ == "__main__":
    main()
