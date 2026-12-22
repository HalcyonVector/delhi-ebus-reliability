import numpy as np
import pandas as pd

from ebus.scania import _anchor_features, _training_anchors


def test_component_x_training_excludes_unobserved_outcomes():
    frame = pd.DataFrame(
        {
            "vehicle_id": [1, 1, 1, 1, 2, 2, 2],
            "time_step": [12, 52, 90, 100, 10, 50, 70],
        }
    )
    study = pd.DataFrame(
        {"length_of_study_time_step": [100, 70], "in_study_repair": [1, 0]},
        index=[1, 2],
    )
    assert _training_anchors(frame, study).to_dict() == {0: 0, 1: 1, 2: 1, 4: 0}


def test_component_x_recent_rates_use_only_the_same_trucks_prior_readout():
    frame = pd.DataFrame({"vehicle_id": [1, 1, 2, 2], "time_step": [0, 5, 2, 9], "171_0": [10, 30, 90, 120]})
    result = _anchor_features(frame, ["171_0"], np.array([0, 1, 2]))
    assert result.reading_171_0.tolist() == [10, 30, 90]
    np.testing.assert_allclose(result.recent_rate_171_0, [np.nan, 4, np.nan], equal_nan=True)
