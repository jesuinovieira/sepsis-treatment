"""Extract the Sepsis-3 cohort. Usage: python scripts/01_extract_cohort.py --data demo"""
from __future__ import annotations

import argparse

from sepsis_mpc import paths


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", choices=["demo", "full"], required=True)
    args = p.parse_args()

    raw = paths.raw_dir(args.data)          # raises inside an AI session for --data full
    out = paths.processed_dir(args.data)
    out.mkdir(parents=True, exist_ok=True)
    print(f"[01] mode={args.data} raw={raw} out={out}")
    raise SystemExit("TODO(step 1): sepsis_mpc.data.cohort not implemented yet")


if __name__ == "__main__":
    main()
