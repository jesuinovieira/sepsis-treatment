"""Extract the Sepsis-3 cohort. Usage: python scripts/02_extract_cohort.py --data demo"""

from __future__ import annotations

import argparse
import json

from sepsis_mpc import config
from sepsis_mpc.data import cohort


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", choices=["demo", "full"], required=True)
    args = p.parse_args()

    # refuses credentialed mode inside an AI session
    cfg = config.load_data_config(args.data)
    df, summary = cohort.build_cohort(args.data, cfg)
    cohort_path, summary_path = cohort.write_cohort(args.data, df, summary)
    print(f"[02] mode={args.data} wrote {cohort_path} and {summary_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
