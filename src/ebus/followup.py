"""Vehicle-disjoint training for a GPS follow-up priority score."""

import json
from hashlib import sha256
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .enrichment import registration
from .review import FEATURES, write_csv
from .storage import atomic_path, write_json

TARGET = "gps_followup_needed_within_15m"
POSITIVE = {"tracked_hold", "no_fixes_15m"}
NEGATIVE = "movement_observed"
METHODS = ("logistic", "lightgbm")


def eligible(evidence):
    in_service = evidence.get("anchor_in_service", pd.Series(True, index=evidence.index))
    frame = evidence[
        in_service
        & evidence.feed_observable
        & ~evidence.feed_outage_overlap
        & evidence.outcome.isin(POSITIVE | {NEGATIVE})
    ].copy()
    frame["target"] = frame.outcome.isin(POSITIVE).astype(int)
    frame["vehicle_group"] = frame.vehicle_id.map(lambda value: registration(value) or value)
    return frame.reset_index(drop=True)


def _estimate(kind, seed):
    if kind == "logistic":
        return make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
            LogisticRegression(C=0.2, max_iter=1000, random_state=seed),
        )
    return lgb.LGBMClassifier(
        n_estimators=110,
        learning_rate=0.035,
        num_leaves=7,
        max_depth=3,
        min_child_samples=12,
        reg_lambda=2.0,
        deterministic=True,
        force_col_wise=True,
        random_state=seed,
        verbosity=-1,
        n_jobs=2,
    )


def _metrics(y, prediction, threshold, weights=None):
    flags = prediction >= threshold
    tn, fp, fn, tp = (int(value) for value in confusion_matrix(y, flags, labels=[0, 1]).ravel())
    results = {
        "events": len(y),
        "positive": int(y.sum()),
        "prevalence": float(y.mean()),
        "scored_at_or_above_threshold": int(flags.sum()),
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "average_precision": float(average_precision_score(y, prediction)) if y.min() != y.max() else None,
        "roc_auc": float(roc_auc_score(y, prediction)) if y.min() != y.max() else None,
        "brier_score": float(brier_score_loss(y, prediction)),
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }
    if weights is not None:
        results["design_weighted"] = {
            "prevalence": float(np.average(y, weights=weights)),
            "average_precision": float(average_precision_score(y, prediction, sample_weight=weights)),
            "precision": float(np.average(y[flags], weights=weights[flags])) if flags.any() else None,
            "recall": float(np.average(flags[y == 1], weights=weights[y == 1])) if y.any() else None,
        }
    return results


def _weights(frame):
    if "population_weight" not in frame:
        return None
    weights = frame.population_weight.to_numpy(dtype=float)
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("Random-window population weights must be finite and positive")
    return weights


def _fit(model, kind, x, y, weights):
    if weights is None:
        return model.fit(x, y)
    weights = weights / weights.mean()
    if kind == "logistic":
        return model.fit(x, y, logisticregression__sample_weight=weights)
    return model.fit(x, y, sample_weight=weights)


def _rule(frame):
    return ((frame.trailing_dwell_s >= 5 * 60) & (frame.stop_distance_m > 75)).to_numpy(dtype=float)


def _select_threshold(y, prediction, weights=None):
    precision, recall, thresholds = precision_recall_curve(y, prediction, sample_weight=weights)
    p, r = precision[:-1], recall[:-1]
    value = np.divide(2 * p * r, p + r, out=np.zeros(len(p)), where=p + r > 0)
    tied = np.flatnonzero(np.isclose(value, value.max()))
    return float(thresholds[tied[-1]])


def _folds(frame, n, seed):
    splitter = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=seed)
    return list(splitter.split(frame[FEATURES], frame.target, frame.vehicle_group))


def _interval(frame, scores, threshold, seed):
    index = [np.asarray(indices) for indices in frame.groupby("vehicle_group").indices.values()]
    targets = frame.target.to_numpy()
    rng = np.random.default_rng(seed)
    estimates = {"average_precision": [], "precision": [], "recall": []}
    for draw in rng.integers(0, len(index), size=(500, len(index))):
        sampled = np.concatenate([index[i] for i in draw])
        truth, predicted = targets[sampled], scores[sampled]
        if truth.min() == truth.max():
            continue
        flagged = predicted >= threshold
        estimates["average_precision"].append(average_precision_score(truth, predicted))
        if flagged.any():
            estimates["precision"].append(truth[flagged].mean())
        estimates["recall"].append(flagged[truth == 1].mean())
    return {
        key: np.quantile(values, [0.025, 0.975]).astype(float).tolist() if len(values) >= 50 else None
        for key, values in estimates.items()
    }


def train(evidence, destination: Path, *, seed=42, evidence_path: Path | None = None, future_test=False):
    frame = eligible(evidence)
    if frame.target.value_counts().reindex([0, 1], fill_value=0).min() < 12:
        raise ValueError("Need at least 12 determinate observations of each follow-up outcome")
    dev, held = frame, frame.iloc[:0]
    if not future_test:
        for development, test in _folds(frame, 5, seed):
            dev, held = (
                frame.iloc[development].reset_index(drop=True),
                frame.iloc[test].reset_index(drop=True),
            )
            if min(held.target.value_counts().reindex([0, 1], fill_value=0)) >= 8:
                break
        else:
            raise ValueError("Could not make a vehicle-disjoint holdout with eight events from each class")
    folds = _folds(dev, 4, seed)
    x, y = dev[FEATURES].astype(float), dev.target.to_numpy()
    weights = _weights(dev)
    held_weights = _weights(held)
    development_scores, ap, predictions = {}, {}, {}
    for kind in METHODS:
        oof = np.full(len(dev), np.nan)
        for fit, assess in folds:
            model = _estimate(kind, seed)
            _fit(model, kind, x.iloc[fit], y[fit], weights[fit] if weights is not None else None)
            oof[assess] = model.predict_proba(x.iloc[assess])[:, 1]
        threshold = _select_threshold(y, oof, weights)
        development_scores[kind] = _metrics(y, oof, threshold, weights)
        ranked = development_scores[kind]
        ap[kind] = ranked.get("design_weighted", ranked)["average_precision"]
        predictions[kind] = threshold
    choice = max(METHODS, key=ap.__getitem__)
    threshold = predictions[choice]
    model = _estimate(choice, seed)
    _fit(model, choice, x, y, weights)
    metadata = {
        "schema_version": 1,
        "target": TARGET,
        "features": FEATURES,
        "kind": choice,
        "sampling_domain": "random_service_windows" if weights is not None else "retrospective_candidates",
        "threshold": threshold,
        "evaluated_feed": sorted(frame.feed.unique()),
        "development_days": sorted(dev.service_day.unique()),
        "review_queue_size": len(evidence),
        "modeling_events": len(frame),
        "development_vehicles": sorted(dev.vehicle_group.unique()),
        "development_events": len(dev),
        "holdout_vehicles": int(held.vehicle_group.nunique()),
        "held_out_event_ids": held.event_id.tolist(),
        "development_cv": development_scores,
        "evaluation": None,
        "evaluation_method": "future_service_days" if future_test else "vehicle_disjoint_holdout",
        "holdout_outcomes": {str(key): int(value) for key, value in held.outcome.value_counts().items()},
    }
    if evidence_path is not None:
        metadata["evidence_sha256"] = sha256(evidence_path.read_bytes()).hexdigest()
    destination.mkdir(parents=True, exist_ok=True)
    if choice == "logistic":
        scaler = model.named_steps["standardscaler"]
        fitted = model.named_steps["logisticregression"]
        metadata["predictor"] = {
            "medians": model.named_steps["simpleimputer"].statistics_.tolist(),
            "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(),
            "weights": fitted.coef_[0].tolist(),
            "intercept": float(fitted.intercept_[0]),
        }
    else:
        payload = model.booster_.model_to_string().encode("utf-8")
        digest = sha256(payload).hexdigest()
        name = f"followup-{digest[:16]}.txt"
        with atomic_path(destination / name) as path:
            path.write_bytes(payload)
        metadata["predictor"] = {"file": name, "sha256": digest}
    if not held.empty:
        held_scores = model.predict_proba(held[FEATURES].astype(float))[:, 1]
        baseline_scores = _rule(held)
        truth = held.target.to_numpy()
        evaluation = _metrics(truth, held_scores, threshold, held_weights)
        evaluation["vehicle_bootstrap_95"] = _interval(held, held_scores, threshold, seed)
        metadata["evaluation"] = evaluation
        prior = np.full(len(held), np.average(y, weights=weights), dtype=float)
        metadata["baselines"] = {
            "trailing_dwell_at_least_five_minutes_off_stop": _metrics(
                truth, baseline_scores, 0.5, held_weights
            ),
            "development_prevalence": _metrics(truth, prior, 0.5, held_weights),
        }
        metadata["holdout_positive_flags_by_outcome"] = {
            str(key): int(value)
            for key, value in held.assign(flag=held_scores >= threshold).groupby("outcome").flag.sum().items()
        }
        write_csv(
            held[["event_id", "service_day", "outcome", "target"]].assign(
                score=held_scores,
                flag=held_scores >= threshold,
                dwell_rule_score=baseline_scores,
            ),
            destination / "holdout_predictions.csv",
        )
    write_json(destination / "model.json", metadata)
    return metadata


class FollowupModel:
    def __init__(self, directory: Path):
        payload = (directory / "model.json").read_bytes()
        self.model_sha256 = sha256(payload).hexdigest()
        self.metadata = json.loads(payload)
        if self.metadata["features"] != FEATURES or self.metadata.get("target") != TARGET:
            raise ValueError("Follow-up feature schema or target changed. Retrain the model.")
        self.threshold = self.metadata["threshold"]
        self.parameters = self.metadata["predictor"]
        self.booster = None
        if self.metadata["kind"] == "lightgbm":
            payload = (directory / self.parameters["file"]).read_bytes()
            if sha256(payload).hexdigest() != self.parameters["sha256"]:
                raise ValueError("Follow-up booster hash mismatch")
            self.booster = lgb.Booster(model_str=payload.decode("utf-8"))

    def predict(self, evidence):
        if evidence.empty:
            return np.empty(0)
        if self.booster is not None:
            return self.booster.predict(evidence[FEATURES].astype(float), num_threads=2)
        x = evidence[FEATURES].to_numpy(dtype=float)
        p = self.parameters
        x = np.where(np.isnan(x), p["medians"], x)
        x = (x - p["mean"]) / p["scale"]
        return expit(x @ np.asarray(p["weights"]) + p["intercept"])


def evaluate(model, evidence, output: Path):
    frame = eligible(evidence)
    if set(frame.service_day) & set(model.metadata["development_days"]):
        raise ValueError("External evaluation must use service days outside model development.")
    seen = frame.vehicle_group.isin(model.metadata["development_vehicles"])
    scores = model.predict(frame)
    rows = frame[["event_id", "service_day", "outcome", "target"]].assign(
        score=scores,
        flag=scores >= model.threshold,
        vehicle_seen_in_development=seen,
    )
    results = {
        "dates": sorted(frame.service_day.unique()),
        "feeds": sorted(evidence.feed.unique()),
        "model_sha256": model.model_sha256,
        "evaluation_domain": "random_service_windows"
        if _weights(frame) is not None
        else "retrospective_candidates",
        "all_candidates": len(evidence),
        "variants": {},
    }
    for subgroup, mask in (
        ("all_different_day", np.ones(len(rows), dtype=bool)),
        ("different_day_and_unseen_vehicle", ~seen),
    ):
        segment = frame.loc[mask].reset_index(drop=True)
        truth = segment.target.to_numpy()
        prediction = scores[mask]
        if len(truth) < 10 or np.unique(truth).size < 2:
            results["variants"][subgroup] = {"events": len(truth), "status": "insufficient labels"}
            continue
        results["variants"][subgroup] = {
            **_metrics(truth, prediction, model.threshold, _weights(segment)),
            "vehicles": int(segment.vehicle_group.nunique()),
            "dwell_rule": _metrics(truth, _rule(segment), 0.5, _weights(segment)),
            "outcomes": {str(key): int(value) for key, value in segment.outcome.value_counts().items()},
            "vehicle_bootstrap_95": _interval(segment, prediction, model.threshold, 42),
        }
    write_csv(rows, output / "external_predictions.csv")
    write_json(output / "external_evaluation.json", results)
    return results


def release_evidence(release, day=None, *, observable_only=False):
    from .pipeline import event_traces
    from .review import summarize

    events = pd.read_parquet(release / "events.parquet")
    if day:
        events = events[events.service_day.eq(day)]
    if observable_only:
        events = events[events.observable.astype(bool)]
    if events.empty:
        raise ValueError("No candidate traces match the requested service days")
    receipts = pd.read_parquet(release / "fetch_manifest.parquet")
    evidence = []
    for current_day, events_for_day in events.groupby("service_day", sort=False):
        traces = event_traces(release, events_for_day.event_id.tolist(), {current_day})
        evidence.append(summarize(events_for_day, traces, receipts[receipts.service_day.eq(current_day)]))
    return pd.concat(evidence, ignore_index=True)


def score_release(model, release, output):
    from .pipeline import parquet

    evidence = release_evidence(release)
    if not set(evidence.feed) <= set(model.metadata["evaluated_feed"]):
        raise ValueError("This model has no evaluation on the release's feed")
    prediction = model.predict(evidence)
    available = evidence.feed_observable & ~evidence.feed_outage_overlap
    scores = evidence[["event_id", "service_day", "feed_outage_overlap"]].assign(
        gps_followup_score=np.where(available, prediction, np.nan),
        gps_followup_priority=available & (prediction >= model.threshold),
    )
    destination = output / "followup_scores" / release.name / "scores.parquet"
    parquet(scores, destination)
    write_json(
        destination.parent / "metadata.json",
        {
            "target": TARGET,
            "release": release.name,
            "threshold": float(model.threshold),
            "model_kind": model.metadata["kind"],
            "model_sha256": model.model_sha256,
            "validated_feeds": model.metadata["evaluated_feed"],
            "prioritized": int(scores.gps_followup_priority.sum()),
            "candidates": len(scores),
            "scored": int(available.sum()),
        },
    )
    return {"scores": destination, "candidates": len(scores), "scored": int(available.sum())}
