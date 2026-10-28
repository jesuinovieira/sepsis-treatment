"""rewards stage of the data pipeline. See sepsis_mpc/data/__init__.py.

TODO(step 1): implement. Must run on the demo (data/demo) and the full data unchanged.
"""
from __future__ import annotations

# 0 at every step; +1 survival / -1 in-hospital death at the end of the 72 h window.
# Optional small per-step penalty when vitals leave MIMIC-derived percentile bounds.
