"""Benchmark vehicle-level battery fault detection on Zhang et al.'s EV dataset."""

import argparse
import codecs
import heapq
import io
import pickle
import tarfile
import warnings
from collections import OrderedDict, defaultdict
from hashlib import file_digest, md5
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from zipfile import ZipFile

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .followup import _interval, _metrics, _select_threshold
from .storage import atomic_path, write_json

CATALOGUE = "https://doi.org/10.6084/m9.figshare.23659323"
SEED = 42
MAX_SNIPPETS = 64
ARCHIVES = {
    "battery_brand1.tar.gz": "8d32af34063c0475587c07f6021861a1",
    "battery_brand2.tar.gz": "8e16ac45307edc13630bcf8b833f361e",
    "battery_brand3.tar.gz": "038e953f199bc86f356e03c88098df99",
}
SENSOR_NAMES = ("voltage", "current", "soc", "max_cell_v", "min_cell_v", "max_temp", "min_temp")
NUMPY_MULTIARRAY = (getattr(np, "_core", None) or np.core).multiarray


class _NumericPickle(pickle.Unpickler):
    """Read the published NumPy arrays without importing globals named by the payload."""

    allowed = MappingProxyType(
        {
            ("numpy.core.multiarray", "_reconstruct"): NUMPY_MULTIARRAY._reconstruct,
            ("numpy.core.multiarray", "scalar"): NUMPY_MULTIARRAY.scalar,
            ("numpy._core.multiarray", "_reconstruct"): NUMPY_MULTIARRAY._reconstruct,
            ("numpy._core.multiarray", "scalar"): NUMPY_MULTIARRAY.scalar,
            ("numpy", "ndarray"): np.ndarray,
            ("numpy", "dtype"): np.dtype,
            ("_codecs", "encode"): codecs.encode,
            ("collections", "OrderedDict"): OrderedDict,
        }
    )

    def find_class(self, module, name):
        try:
            return self.allowed[module, name]
        except KeyError as error:
            raise pickle.UnpicklingError(f"Unsupported dataset object {module}.{name}") from error


def _load_record(data):
    if data.startswith(b"PK"):
        with ZipFile(io.BytesIO(data)) as record:
            data = record.read("archive/data.pkl")
    return _NumericPickle(io.BytesIO(data)).load()


def _snippet_features(readings):
    if readings.ndim != 2 or readings.shape[1] != 8 or len(readings) < 2:
        raise ValueError("Unexpected battery telemetry schema")
    sensors = readings[:, :7]
    signals = np.column_stack((sensors, sensors[:, 3] - sensors[:, 4], sensors[:, 5] - sensors[:, 6]))
    if not np.isfinite(signals).all():
        return None
    return np.quantile(signals, (0.1, 0.5, 0.9), axis=0).reshape(-1)


def _read_brand(path, expected_digest):
    with path.open("rb") as handle:
        if file_digest(handle, lambda: md5(usedforsecurity=False)).hexdigest() != expected_digest:
            raise ValueError(f"{path.name} does not match the public release checksum")
    keys = [
        f"snippet_p{p}_{name}" for p in (10, 50, 90) for name in (*SENSOR_NAMES, "cell_spread", "temp_spread")
    ]
    samples = defaultdict(list)
    label_parts = []
    columns_validated = False
    with tarfile.open(path, "r|gz") as archive:
        for order, member in enumerate(archive):
            name = PurePosixPath(member.name)
            if not member.isfile():
                continue
            if name.name in {"all_label.csv", "train_label.csv", "test_label.csv"}:
                label_parts.append(pd.read_csv(io.BytesIO(archive.extractfile(member).read())))
            elif name.name == "column.pkl":
                columns = _load_record(archive.extractfile(member).read())
                columns_validated = tuple(columns) == (
                    "volt",
                    "current",
                    "soc",
                    "max_single_volt",
                    "min_single_volt",
                    "max_temp",
                    "min_temp",
                    "timestamp",
                )
            elif name.suffix == ".pkl" and name.stem.isdigit():
                readings, metadata = _load_record(archive.extractfile(member).read())
                vehicle = int(metadata["car"])
                rank = (float(metadata["mileage"]), int(metadata["charge_segment"]), order)
                latest = samples[vehicle]
                if not np.isfinite(rank[0]) or (len(latest) == MAX_SNIPPETS and rank <= latest[0][:3]):
                    continue
                features = _snippet_features(readings)
                if features is None:
                    continue
                if len(latest) == MAX_SNIPPETS:
                    heapq.heapreplace(latest, (*rank, features))
                else:
                    heapq.heappush(latest, (*rank, features))
    if not label_parts:
        raise ValueError(f"No vehicle fault labels in {path.name}")
    labels = pd.concat(label_parts).set_index("car", verify_integrity=True).label
    if not columns_validated or not labels.isin({0, 1}).all():
        raise ValueError(f"Unexpected outcome or sensor schema in {path.name}")
    unlabeled = sorted(set(samples) - set(labels.index))
    if unlabeled:
        raise ValueError(f"Telemetry without a vehicle label in {path.name}: {unlabeled}")
    missing = sorted(set(labels.index) - set(samples))
    if missing:
        warnings.warn(f"Excluding labels without charging telemetry in {path.name}: {missing}", stacklevel=2)
    records = []
    for vehicle, snippets in samples.items():
        if not snippets:
            raise ValueError(f"No finite telemetry for vehicle {vehicle} in {path.name}")
        lower, typical, upper = np.quantile([snippet[3] for snippet in snippets], (0.1, 0.5, 0.9), axis=0)
        records.append(
            {
                "brand": path.name.split(".")[0],
                "vehicle_id": vehicle,
                "target": int(labels.loc[vehicle]),
                "snippets": len(snippets),
                **dict(
                    zip(
                        (f"{p}_{key}" for p in ("across_p10", "across_p50", "across_p90") for key in keys),
                        np.concatenate([lower, typical, upper]),
                        strict=True,
                    )
                ),
            }
        )
    return pd.DataFrame.from_records(records)


def train(source: Path, output: Path):
    frames = []
    for name, checksum in ARCHIVES.items():
        frame = _read_brand(source / name, checksum)
        print(
            f"Read {len(frame)} vehicles and {frame.target.sum()} confirmed faults from {name}.", flush=True
        )
        frames.append(frame)
    return _fit(pd.concat(frames, ignore_index=True), output)


def _fit(vehicles, output):
    if vehicles.duplicated(["brand", "vehicle_id"]).any():
        raise ValueError("Expected exactly one feature row per vehicle across the split")
    vehicles = vehicles.sort_values(["brand", "vehicle_id"]).reset_index(drop=True)
    strata = vehicles.brand + ":" + vehicles.target.astype(str)
    development, test = train_test_split(vehicles, test_size=0.25, stratify=strata, random_state=SEED)
    fit, validation = train_test_split(
        development, test_size=1 / 3, stratify=strata.loc[development.index], random_state=SEED
    )
    features = vehicles.columns.drop(["brand", "vehicle_id", "target", "snippets"])
    model = lgb.LGBMClassifier(
        n_estimators=300,
        learning_rate=0.04,
        num_leaves=7,
        min_child_samples=12,
        reg_lambda=5.0,
        random_state=SEED,
        deterministic=True,
        force_col_wise=True,
        metric="average_precision",
        n_jobs=4,
        verbosity=-1,
    )
    model.fit(
        fit[features],
        fit.target,
        eval_set=[(validation[features], validation.target)],
        callbacks=[lgb.early_stopping(35, first_metric_only=True, verbose=False)],
    )
    validation_scores = model.predict_proba(validation[features])[:, 1]
    threshold = _select_threshold(validation.target.to_numpy(), validation_scores)
    scores = model.predict_proba(test[features])[:, 1]
    predictions = test[["brand", "vehicle_id", "target", "snippets"]].assign(
        score=scores, flagged=scores >= threshold
    )
    output.mkdir(parents=True, exist_ok=True)
    model_file = output / "ev-battery-fault.txt"
    with atomic_path(model_file) as temporary:
        model.booster_.save_model(str(temporary), num_iteration=model.best_iteration_)
    with atomic_path(output / "heldout_predictions.parquet") as temporary:
        predictions.to_parquet(temporary, index=False)
    with model_file.open("rb") as handle:
        model_checksum = file_digest(handle, "sha256").hexdigest()
    report = {
        "catalogue": CATALOGUE,
        "target": "Engineer-confirmed battery fault at vehicle level from prior charging telemetry",
        "split": "Vehicle-disjoint, 50% fit, 25% validation, 25% test, stratified by brand and outcome",
        "archive_md5": ARCHIVES,
        "sha256": {model_file.name: model_checksum},
        "training_vehicles": len(fit),
        "positive_training_vehicles": int(fit.target.sum()),
        "total_vehicles": len(vehicles),
        "total_positive": int(vehicles.target.sum()),
        "max_snippets_per_vehicle": MAX_SNIPPETS,
        "threshold": threshold,
        "threshold_source": "Maximum validation F1",
        "features": features.tolist(),
        "boosting_iterations": int(model.best_iteration_),
        "validation": _metrics(validation.target.to_numpy(), validation_scores, threshold),
        "test": _metrics(test.target.to_numpy(), scores, threshold),
        "test_vehicle_bootstrap_95pct": _interval(
            test[["brand", "vehicle_id", "target"]].assign(
                vehicle_group=lambda frame: frame.brand + ":" + frame.vehicle_id.astype(str)
            ),
            scores,
            threshold,
            SEED,
        ),
    }
    write_json(output / "metrics.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/inputs/tsinghua-ev-battery"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/tsinghua-ev-battery"))
    args = parser.parse_args()
    report = train(args.data, args.output)
    print(
        f"Test AP {report['test']['average_precision']:.3f}. Results saved to {args.output / 'metrics.json'}."
    )


if __name__ == "__main__":
    main()
