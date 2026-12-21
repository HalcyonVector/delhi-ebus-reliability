import numpy as np
import pandas as pd

from ebus.reconstruct import fleet_outage_bins
from ebus.review import FEATURES, adjudicate, summarize


def test_followup_features_do_not_leak_future_gps():
    anchor = 1_792_050_000
    event = pd.DataFrame(
        [
            {
                "event_id": "example",
                "feed": "stack_archive_sample",
                "service_day": "2026-10-15",
                "vehicle_id": "bus1",
                "route_id": "12",
                "last_in_service_ts": anchor,
                "stop_m": 105.0,
                "terminal_m": 900.0,
                "match_m": 17.0,
                "progress": 0.4,
                "observable": True,
            }
        ]
    )
    seconds = np.arange(-600, 901, 30)
    trace = pd.DataFrame(
        {
            "event_id": "example",
            "ts": anchor + seconds,
            "lat": 28.6,
            "lon": 77.1,
            "in_service": True,
            "route_id": "12",
            "trip_id": "run",
            "depot_id": "",
        }
    )
    moving = trace.copy()
    moving["lon"] += np.maximum(seconds, 0) * 0.000018
    stationary = summarize(event, trace)
    resumed = summarize(event, moving)
    missing = summarize(event, trace[trace.ts <= anchor])
    pd.testing.assert_frame_equal(stationary[FEATURES], resumed[FEATURES])
    pd.testing.assert_frame_equal(stationary[FEATURES], missing[FEATURES])
    assert stationary.outcome.iat[0] == "tracked_hold"
    assert resumed.outcome.iat[0] == "movement_observed"
    assert missing.outcome.iat[0] == "no_fixes_15m"
    assert adjudicate(stationary).label.iat[0] == "uncertain"
    assert adjudicate(resumed).label.iat[0] == "normal_service"


def test_outages_use_sustained_declines_and_bin_irregular_live_receipts():
    starts = np.arange(0, 3600, 30)
    counts = np.full(len(starts), 200)
    counts[20:22] = 10
    counts[70:77] = 18
    receipts = pd.DataFrame({"poll_ts": starts + np.arange(len(starts)) % 7, "vehicle_count": counts})
    assert fleet_outage_bins(receipts).tolist() == starts[70:77].tolist()
