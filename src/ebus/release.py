import hashlib
import hmac
import json
import secrets
from pathlib import Path

import pandas as pd

from .pipeline import current_release, parquet
from .storage import write_json


def export_dataset(output: Path, destination: Path, *, key: str | None = None, include_locations=False):
    release = current_release(output)
    metadata = json.loads((release / "manifest.json").read_text(encoding="utf-8"))
    secret = key.encode() if key else secrets.token_bytes(32)

    def pseudonym(value):
        return hmac.new(secret, value.encode(), hashlib.sha256).hexdigest()[:24]

    for name in ["vehicle_days", "events", "duties", "exposure"]:
        frame = pd.read_parquet(release / f"{name}.parquet")
        frame["vehicle_id"] = frame.vehicle_id.map(pseudonym)
        if name == "events":
            frame["event_id"] = frame.event_id.map(pseudonym)
            if not include_locations:
                frame = frame.drop(columns=["lat", "lon"])
        parquet(frame, destination / f"{name}.parquet")
    if (release / "fetch_manifest.parquet").is_file():
        parquet(pd.read_parquet(release / "fetch_manifest.parquet"), destination / "fetch_manifest.parquet")
    if metadata["classifier"]:
        metadata["classifier"].pop("held_out_event_ids", None)
    metadata["publication"] = {
        "vehicle_ids": "pseudonymized",
        "event_coordinates": include_locations,
        "cross_release_ids": bool(key),
        "source_data_terms_apply": True,
    }
    write_json(destination / "manifest.json", metadata)
    return destination
