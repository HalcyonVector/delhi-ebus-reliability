"""Predict workshop-recorded Component X repairs from Scania telemetry."""

import argparse
import re
from hashlib import file_digest
from itertools import combinations
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from .followup import _interval, _metrics, _select_threshold
from .storage import atomic_path, write_json

CATALOGUE = "https://researchdata.se/en/catalogue/dataset/2024-34/3"
HORIZON = 48
SEED = 42
SPLITS = ("train", "validation", "test")
LABEL_FILES = {"train": "train_tte.csv", **{split: f"{split}_labels.csv" for split in SPLITS[1:]}}


def _read_labels(path, valid):
    labels = pd.read_csv(path).set_index("vehicle_id", verify_integrity=True)
    if labels.index.hasnans or not labels[valid[0]].isin(valid[1]).all():
        raise ValueError(f"Invalid vehicle identifier or outcome in {path.name}")
    return labels


def _training_anchors(frame, study):
    time_left = frame.vehicle_id.map(study.length_of_study_time_step) - frame.time_step
    repaired = frame.vehicle_id.map(study.in_study_repair).eq(1)
    observed = time_left.gt(0) & (repaired | time_left.ge(HORIZON))
    eligible = frame.loc[observed, ["vehicle_id", "time_step"]].copy()
    eligible["target"] = (repaired & time_left.le(HORIZON)).loc[observed].astype("int8")
    rank = pd.util.hash_pandas_object(eligible, index=False)
    # Limit repeated outcomes from one truck without using later readouts as features.
    selected = (
        eligible.loc[rank.sort_values(kind="stable").index]
        .groupby(["vehicle_id", "target"], sort=False)
        .head(2)
    )
    return selected.sort_index().target


def _anchor_features(frame, sensors, positions):
    last = frame.iloc[positions][["vehicle_id", "time_step"]].reset_index(drop=True)
    prior = np.maximum(positions - 1, 0)
    elapsed = last.time_step.to_numpy() - frame.time_step.to_numpy()[prior]
    same_vehicle = last.vehicle_id.to_numpy() == frame.vehicle_id.to_numpy()[prior]
    available = (positions > 0) & same_vehicle & (elapsed > 0)
    last["prior_readout_gap"] = np.where(available, elapsed, np.nan).astype("float32")
    readings = frame[sensors].to_numpy(dtype=np.float32)
    current = readings[positions]
    rates = np.full_like(current, np.nan)
    np.divide(current - readings[prior], elapsed[:, None], out=rates, where=available[:, None])
    return pd.concat(
        [
            last,
            pd.DataFrame(current, columns=[f"reading_{name}" for name in sensors]),
            pd.DataFrame(rates, columns=[f"recent_rate_{name}" for name in sensors]),
        ],
        axis=1,
    )


def _read_features(path, labels, *, training=False, chunk_size=24000):
    header = pd.read_csv(path, nrows=0).columns
    sensors = [name for name in header if re.fullmatch(r"\d+_\d+", name)]
    if len(sensors) != 105 or not {"vehicle_id", "time_step"} <= set(header):
        raise ValueError(f"Unexpected Component X telemetry schema in {path.name}")
    types = {"vehicle_id": "int32", "time_step": "float64", **dict.fromkeys(sensors, "float32")}
    parts, seen = [], set()
    expected_ids = set(labels.index)
    carry = None

    def process(batch):
        if batch.empty:
            return
        frame = batch.sort_values(["vehicle_id", "time_step"], kind="stable").drop_duplicates(
            ["vehicle_id", "time_step"], keep="last", ignore_index=True
        )
        seen.update(frame.vehicle_id.unique())
        if not seen <= expected_ids or not np.isfinite(frame.time_step).all():
            raise ValueError(f"Readouts without a known vehicle or finite timestamp in {path.name}")
        if training:
            targets = _training_anchors(frame, labels)
        else:
            last = frame.loc[~frame.vehicle_id.duplicated(keep="last"), "vehicle_id"]
            targets = last.map(labels.class_label).gt(0).astype("int8")
        if not targets.empty:
            samples = _anchor_features(frame, sensors, targets.index.to_numpy())
            samples["target"] = targets.to_numpy()
            parts.append(samples)

    for chunk in pd.read_csv(path, dtype=types, usecols=list(types), chunksize=chunk_size):
        batch = chunk if carry is None else pd.concat([carry, chunk], ignore_index=True)
        if not batch.vehicle_id.is_monotonic_increasing:
            raise ValueError(f"Expected contiguous ascending vehicle IDs in {path.name}")
        last_vehicle = batch.vehicle_id.iat[-1]
        cutoff = batch.vehicle_id.searchsorted(last_vehicle, side="left")
        process(batch.iloc[:cutoff])
        carry = batch.iloc[cutoff:].copy()
    if carry is not None:
        process(carry)
    if seen != expected_ids or not parts:
        raise ValueError(f"The readout and label vehicle sets do not match in {path.name}")
    return pd.concat(parts, ignore_index=True)


def _fit(development, validation, features, *, age_only=False):
    count = development.groupby("vehicle_id").vehicle_id.transform("size")
    weights = 1 / count.to_numpy(dtype=float)
    estimator = lgb.LGBMClassifier(
        n_estimators=500,
        learning_rate=0.04,
        num_leaves=7 if age_only else 23,
        max_bin=63,
        min_child_samples=40,
        reg_lambda=3.0,
        random_state=SEED,
        deterministic=True,
        force_col_wise=True,
        importance_type="gain",
        metric="average_precision",
        n_jobs=4,
        verbosity=-1,
    )
    estimator.fit(
        development[features],
        development.target,
        sample_weight=weights / weights.mean(),
        eval_set=[(validation[features], validation.target)],
        callbacks=[lgb.early_stopping(40, first_metric_only=True, verbose=False)],
    )
    return estimator


def train(source: Path, output: Path):
    labels = {
        split: _read_labels(
            source / file, ("in_study_repair", {0, 1}) if split == "train" else ("class_label", set(range(5)))
        )
        for split, file in LABEL_FILES.items()
    }
    if any(set(labels[left].index) & set(labels[right].index) for left, right in combinations(SPLITS, 2)):
        raise ValueError("Vehicle IDs overlap across the published data splits")
    development = _read_features(source / "train_operational_readouts.csv", labels["train"], training=True)
    validation = _read_features(source / "validation_operational_readouts.csv", labels["validation"])
    features = development.columns.difference(["vehicle_id", "target"], sort=False).tolist()
    if (
        list(development) != list(validation)
        or min(development.target.nunique(), validation.target.nunique()) < 2
    ):
        raise ValueError("Both development splits must supply the same features and both outcomes")
    print(
        f"Fitting on {len(development):,} training anchors and {len(validation):,} validation trucks.",
        flush=True,
    )
    model = _fit(development, validation, features)
    age_model = _fit(development, validation, ["time_step"], age_only=True)
    validation_scores = model.predict_proba(validation[features])[:, 1]
    threshold = _select_threshold(validation.target.to_numpy(), validation_scores)
    print(f"Validation threshold frozen at {threshold:.5f}. Evaluating the official test split.", flush=True)
    test = _read_features(source / "test_operational_readouts.csv", labels["test"])
    scores = model.predict_proba(test[features])[:, 1]
    truth = test.target.to_numpy()
    baselines = {
        "prevalence_average_precision": float(truth.mean()),
        "component_age_average_precision": float(
            average_precision_score(truth, age_model.predict_proba(test[["time_step"]])[:, 1])
        ),
    }
    publish = test[["vehicle_id", "time_step", "target"]].assign(
        published_class=test.vehicle_id.map(labels["test"].class_label),
        score=scores,
        flagged=scores >= threshold,
    )
    output.mkdir(parents=True, exist_ok=True)
    model_file = output / "component-x.txt"
    with atomic_path(model_file) as tmp:
        model.booster_.save_model(str(tmp), num_iteration=model.best_iteration_)
    with atomic_path(output / "heldout_predictions.parquet") as tmp:
        publish.to_parquet(tmp, index=False)
    input_paths = [source / file for file in LABEL_FILES.values()] + [
        source / f"{split}_operational_readouts.csv" for split in SPLITS
    ]
    fingerprints = {}
    for path in input_paths + [model_file]:
        with path.open("rb") as handle:
            fingerprints[path.name] = file_digest(handle, "sha256").hexdigest()
    report = {
        "catalogue": CATALOGUE,
        "target": "workshop-recorded Component X repair within 48 anonymized time steps",
        "evaluation_positive_classes": [1, 2, 3, 4],
        "disjoint_vehicle_splits": True,
        "training_landmarks": "Up to two eligible readouts of each class per training vehicle.",
        "training_weights": "Equal total weight per contributing training vehicle.",
        "training_anchors": len(development),
        "positive_training_anchors": int(development.target.sum()),
        "training_vehicles": int(development.vehicle_id.nunique()),
        "training_vehicles_with_positive_anchors": int(
            development.loc[development.target.eq(1), "vehicle_id"].nunique()
        ),
        "threshold": threshold,
        "threshold_source": "maximum validation F1",
        "features": features,
        "boosting_iterations": int(model.best_iteration_),
        "validation": _metrics(validation.target.to_numpy(), validation_scores, threshold),
        "test": _metrics(truth, scores, threshold),
        "test_vehicle_bootstrap_95pct": _interval(
            test[["vehicle_id", "target"]].rename(columns={"vehicle_id": "vehicle_group"}),
            scores,
            threshold,
            SEED,
        ),
        "test_baselines": baselines,
        "test_by_published_class": (
            publish.groupby("published_class")
            .flagged.agg(vehicles="size", flagged="sum")
            .rename_axis("class")
            .reset_index()
            .to_dict("records")
        ),
        "sha256": fingerprints,
    }
    write_json(output / "metrics.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/inputs/scania-component-x-v3"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/scania-component-x"))
    args = parser.parse_args()
    report = train(args.data, args.output)
    print(
        f"Test AP {report['test']['average_precision']:.3f}. Results saved to {args.output / 'metrics.json'}."
    )


if __name__ == "__main__":
    main()
