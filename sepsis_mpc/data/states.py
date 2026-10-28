"""states stage of the data pipeline. See sepsis_mpc/data/__init__.py.

TODO(step 1): implement. Must run on the demo (data/demo) and the full data unchanged.
"""
from __future__ import annotations

# Hourly state table: demographics, vitals, labs, fluid balance, SOFA.
# Last observation carried forward with missingness indicators; units normalized.
