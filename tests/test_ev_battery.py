import io
import pickle
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from ebus.ev_battery import _load_record, _snippet_features


def test_numeric_record_loader_checks_payload_globals():
    record = (np.arange(16, dtype=float).reshape(2, 8), {"car": 9})
    payload = io.BytesIO()
    with ZipFile(payload, "w") as archive:
        archive.writestr("archive/data.pkl", pickle.dumps(record, protocol=2))
    readings, metadata = _load_record(payload.getvalue())
    np.testing.assert_array_equal(readings, record[0])
    assert metadata == record[1]
    with pytest.raises(pickle.UnpicklingError, match="Unsupported dataset object"):
        _load_record(pickle.dumps(Path("unexpected")))


def test_battery_features_do_not_use_timestamps():
    readings = np.array([[325, 30, 53, 4.1, 4.0, 30, 26, 0], [326, 30, 54, 4.2, 4.0, 31, 26, 10]])
    original = _snippet_features(readings)
    readings[:, -1] += 3000
    np.testing.assert_array_equal(original, _snippet_features(readings))
