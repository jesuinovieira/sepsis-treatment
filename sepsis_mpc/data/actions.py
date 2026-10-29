"""actions stage of the data pipeline. See sepsis_mpc/data/__init__.py.

TODO(step 1): implement. Must run on the demo (data/demo) and the full data unchanged.
"""
from __future__ import annotations

# From ``inputevents``: vasopressors in norepinephrine-equivalent mcg/kg/min and
# IV fluid volume per hour. Each binned to 5 levels -> 25 discrete actions.
# Keep the continuous values (schema.VASO_RAW, schema.FLUID_RAW) too.
