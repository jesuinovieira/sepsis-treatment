"""Workstream 1: behavior dataset from MIMIC-IV.

Pipeline: cohort -> hourly observations and dose signals (shared, built once per mode)
-> variant (states, actions, rewards, tuples; ``configs/variants/<name>.yaml``).
The output contract for the other workstreams is ``schema.py``.
Background on the data and the cohort filters: ``docs/data_primer.md``.
Stages, files and open decisions on one screen: ``docs/pipeline.md``.
"""
