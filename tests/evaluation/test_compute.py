"""Compute per policy: what counts as training and as deciding, per patient-hour."""

import pandas as pd
import pytest

from sepsis.evaluation import compute


def test_training_and_deciding_follow_the_policy_kind():
    df = pd.DataFrame(
        [
            # a learner: its build is training
            {
                "policy": "FQI",
                "kind": "fqi",
                "seed": 0,
                "hours": 1.0,
                "train_seconds": 60.0,
                "act_seconds": 2.0,
            },
            # the oracle: its build is the plan, made for the whole stay
            {
                "policy": "oracle",
                "kind": "mpc_oracle",
                "seed": 0,
                "hours": 1.0,
                "train_seconds": 300.0,
                "plan_seconds": 300.0,
                "act_seconds": 1.0,
            },
            # TFM: the model's training, then planning while acting
            {
                "policy": "TFM",
                "kind": "mpc_tfm",
                "seed": 0,
                "hours": 1.0,
                "train_seconds": 5.0,
                "tfm_train_seconds": 400.0,
                "act_seconds": 90.0,
                "plan_seconds": 80.0,  # inside act: not added again
            },
        ]
    )
    df["n_test"], df["episode_hours"] = 100, 10
    rows = compute.per_row(df)
    assert list(rows["train_s"]) == [60.0, 0.0, 400.0]
    assert list(rows["decide_s"]) == [2.0, 301.0, 90.0]
    # 1,000 patient-hours: 2 s is 2 ms per patient-hour
    assert rows["decide_ms_per_patient_hour"].iloc[0] == pytest.approx(2.0)
