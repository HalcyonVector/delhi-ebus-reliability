import json
from hashlib import sha256
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold

from .enrichment import registration
from .events import FEATURES
from .storage import atomic_path, write_json

LABELS = {
    "failure",
    "withdrawal",
    "layover",
    "traffic",
    "gps_dropout",
    "normal_service",
    "uncertain",
}


def read_labels(path: Path):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    frame["label"] = frame.label.str.strip().str.lower()
    labeled = frame[frame.label != ""]
    if labeled.event_id.duplicated().any() or not set(labeled.label) <= LABELS:
        raise ValueError(f"Use unique event IDs and one of {', '.join(sorted(LABELS))}")
    return labeled.set_index("event_id").label


def review_batch(events, release, output, size, labels=None, seed=42):
    from .pipeline import event_traces

    pending = events if labels is None else events[~events.event_id.isin(labels.index)]
    if size < 1 or pending.empty:
        raise ValueError("A positive sample size and unreviewed candidates are required")
    pending = pending.copy()
    pending["review_group"] = np.select(
        [
            pending.early_depot_return,
            pending.get("tracked_stationary_hold", pd.Series(False, index=pending.index)),
            pending.stationary_disappearance,
            pending.get("quick_descriptor_continuation", pd.Series(False, index=pending.index)),
            pending.incomplete_run,
            pending.dropout_control,
            pending.terminal_control,
        ],
        [
            "depot_return",
            "tracked_hold",
            "stationary",
            "descriptor_continuation",
            "incomplete",
            "gap",
            "terminal",
        ],
        default="other",
    )
    # Rotate through shuffled mechanism pools so common trip truncations don't swamp the queue.
    shuffled = pending.sample(frac=1, random_state=seed)
    shuffled["draw"] = shuffled.groupby(["observable", "review_group"], sort=False).cumcount()
    sample = shuffled.sort_values(["observable", "draw"], ascending=[False, True], kind="stable").head(size)
    sample = sample.drop(columns="draw")
    output.mkdir(parents=True, exist_ok=True)
    with atomic_path(output / "labels.csv") as path:
        sample.assign(label="", notes="").to_csv(path, index=False)
    traces = event_traces(release, sample.event_id.tolist(), set(sample.service_day))
    with atomic_path(output / "traces.csv") as path:
        traces.sort_values(["event_id", "ts"]).to_csv(path, index=False)
    return len(sample)


class FailureModel:
    def __init__(self, directory: Path):
        self.metadata = json.loads((directory / "model.json").read_text(encoding="utf-8"))
        if self.metadata["features"] != FEATURES or self.metadata.get("schema_version") != 1:
            raise ValueError("Classifier feature schema has changed. Retrain the model.")
        model_path = directory / self.metadata["booster_file"]
        model_bytes = model_path.read_bytes()
        if sha256(model_bytes).hexdigest() != self.metadata["booster_sha256"]:
            raise ValueError("Classifier file does not match its manifest")
        self.booster = lgb.Booster(model_str=model_bytes.decode("utf-8"))
        self.threshold = float(self.metadata["threshold"])

    def probabilities(self, events):
        return self.booster.predict(events[FEATURES].astype(float), num_threads=2)


def train(events, labels_file: Path, output: Path, threshold: float, seed=42):
    if not 0 < threshold < 1:
        raise ValueError("Prediction threshold must fall between zero and one")
    labels = read_labels(labels_file)
    if unknown := set(labels.index) - set(events.event_id):
        raise ValueError(f"{len(unknown)} reviewed IDs are missing from the candidate dataset.")
    labeled = events[events.observable].copy()
    labeled["label"] = labeled.event_id.map(labels)
    labeled = labeled[labeled.label.isin(LABELS - {"uncertain"})]
    x = labeled[FEATURES].astype(float)
    y = labeled.label.eq("failure").astype(int)
    groups = labeled.vehicle_id.map(lambda value: registration(value) or value)
    if y.sum() == 0:
        raise ValueError(
            "No observable reviewed traces are labeled failure. A failure classifier cannot be evaluated."
        )
    if len(y) < 30 or y.nunique() < 2 or min(y.value_counts()) < 5 or groups.nunique() < 5:
        raise ValueError(
            "Need at least 30 observable reviews, five per class and five distinct vehicles. Target ~400."
        )
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    split = next(
        (
            (train_idx, test_idx)
            for train_idx, test_idx in splitter.split(x, y, groups)
            if y.iloc[train_idx].nunique() == y.iloc[test_idx].nunique() == 2
        ),
        None,
    )
    if split is None:
        raise ValueError("Could not construct a vehicle-disjoint test set containing both classes.")
    train_idx, test_idx = split
    estimator = lgb.LGBMClassifier(
        n_estimators=150,
        learning_rate=0.035,
        num_leaves=11,
        min_child_samples=8,
        class_weight="balanced",
        deterministic=True,
        force_col_wise=True,
        random_state=seed,
        verbosity=-1,
        n_jobs=2,
    )
    estimator.fit(x.iloc[train_idx], y.iloc[train_idx])
    predicted = estimator.predict_proba(x.iloc[test_idx])[:, 1]
    flags = predicted >= threshold
    tn, fp, fn, tp = confusion_matrix(y.iloc[test_idx], flags, labels=[0, 1]).ravel()
    evidence = {
        "schema_version": 1,
        "features": FEATURES,
        "threshold": threshold,
        "train_events": len(train_idx),
        "held_out_events": len(test_idx),
        "train_vehicles": int(groups.iloc[train_idx].nunique()),
        "held_out_vehicles": int(groups.iloc[test_idx].nunique()),
        "precision": float(precision_score(y.iloc[test_idx], flags, zero_division=0)),
        "recall": float(recall_score(y.iloc[test_idx], flags, zero_division=0)),
        "average_precision": float(average_precision_score(y.iloc[test_idx], predicted)),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "labels_sha256": sha256(labels_file.read_bytes()).hexdigest(),
        "held_out_event_ids": labeled.iloc[test_idx].event_id.tolist(),
        "feeds": sorted(labeled.feed.unique()),
        "first_day": min(labeled.service_day),
        "last_day": max(labeled.service_day),
    }
    output.mkdir(parents=True, exist_ok=True)
    model_text = estimator.booster_.model_to_string()
    model_hash = sha256(model_text.encode()).hexdigest()
    evidence["booster_file"] = f"failure-{model_hash[:16]}.txt"
    evidence["booster_sha256"] = model_hash
    with atomic_path(output / evidence["booster_file"]) as model_path:
        model_path.write_bytes(model_text.encode("utf-8"))
    write_json(output / "model.json", evidence)
    return evidence
