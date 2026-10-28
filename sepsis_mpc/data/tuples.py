"""tuples stage of the data pipeline. See sepsis_mpc/data/__init__.py.

TODO(step 1): implement. Must run on the demo (data/demo) and the full data unchanged.
"""
from __future__ import annotations

# Writes the (s, a, r, s', done) Parquet file with columns from schema.py.
# Split by subject_id. If EHR2Path's released split is used (see docs/decisions.md),
# read it from third_party/EHR2Path rather than generating a new one.
