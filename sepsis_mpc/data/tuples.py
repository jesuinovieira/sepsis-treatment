"""tuples stage of the data pipeline. See sepsis_mpc/data/__init__.py.

TODO(step 1): implement. Must run on the demo (data/demo) and the full data unchanged.
"""
from __future__ import annotations

# Writes the (s, a, r, s', done) Parquet file with columns from schema.py.
# Split: EHR2Path's released train/val/test split, read from third_party/EHR2Path and
# joined on subject_id (decided 2026-10-28, docs/decisions.md). Patients absent from
# the released lists get the config's seeded fallback split; only the demo should hit it.
