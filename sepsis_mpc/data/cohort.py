"""cohort stage of the data pipeline. See sepsis_mpc/data/__init__.py.

TODO(step 1): implement. Must run on the demo (data/demo) and the full data unchanged.
"""
from __future__ import annotations

# Sepsis-3 cohort: adults, first ICU stay, 72 h window around onset, early
# withdrawal of care excluded. Follow the MIMIC Code Repository ``sepsis3``
# derivation (third_party/mimic-code) so the cohort is comparable to the
# AI Clinician papers. Expect ~15-20k stays on full data, a handful on demo.
