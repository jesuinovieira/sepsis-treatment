"""Build hourly states, actions, rewards and the tuple file. Usage: python scripts/03_build_tuples.py --data demo"""
from __future__ import annotations

import argparse

from sepsis_mpc import config
from sepsis_mpc.data import actions, cohort, states, tuples


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", choices=["demo", "full"], required=True)
    args = p.parse_args()

    cfg = config.load_data_config(args.data)   # refuses credentialed mode inside an AI session
    coh = cohort.read_cohort(args.data)

    st = states.build_states(args.data, coh, cfg)
    out = states.write_states(args.data, st)
    n_features = len([c for c in st.columns if c not in states.KEY_COLUMNS and not c.endswith(states.MEASURED_SUFFIX)])
    print(f"[03] states: {len(st)} stay-hours, {st['stay_id'].nunique()} stays, {n_features} features -> {out}")

    ac = actions.build_actions(args.data, st, cfg)
    out = actions.write_actions(args.data, ac)
    print(f"[03] actions: vaso>0 in {(ac['vaso_dose'] > 0).mean():.0%} of hours, "
          f"fluid>0 in {(ac['fluid_volume'] > 0).mean():.0%} -> {out}")

    tp, bins, medians, summary = tuples.build_tuples(coh, st, ac, cfg)
    out = tuples.write_tuples(args.data, tp, bins, medians, summary)
    print(f"[03] tuples: {summary['n_rows']} rows, {summary['n_stays']} stays, step {summary['decision_step_hours']} h, "
          f"split {summary['stays_per_split']}, bins fitted on train -> {out}")


if __name__ == "__main__":
    main()
