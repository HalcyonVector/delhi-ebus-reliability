import numpy as np
import pandas as pd

from ebus.webexport import pr_curve, telemetry


def test_pr_curve_reaches_full_recall_with_prevalence_precision():
    scores = np.array([0.9, 0.8, 0.3, 0.2])
    target = np.array([1, 0, 1, 0])
    curve = pr_curve(scores, target)
    assert curve[0] == [0.5, 1.0, 0.9]
    assert curve[-1][:2] == [1.0, 0.5]


def test_telemetry_reports_each_fleet_wide_drop():
    counts = [200] * 20 + [3, 2] + [200] * 20 + [1] + [200] * 5
    manifest = pd.DataFrame(
        {
            "poll_ts": 1792000000 + 30 * np.arange(len(counts)),
            "vehicle_count": counts,
            "service_day": "2026-10-15",
        }
    )
    drops = telemetry(manifest, "2026-10-15")["drops"]
    assert [(d["from"], d["to"], d["minutes"]) for d in drops] == [(200, 2, 1.0), (200, 1, 0.5)]
