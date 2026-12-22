"""Classify recorded air pressure system failures in the UCI Scania dataset."""

import argparse
from hashlib import file_digest
from pathlib import Path
from zipfile import ZipFile

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve
from sklearn.model_selection import train_test_split

from .followup import _metrics
from .storage import atomic_path, write_json

CATALOGUE = "https://archive.ics.uci.edu/dataset/421/aps%2Bfailure%2Bat%2Bscania%2Btrucks"
SEED = 42
FALSE_POSITIVE_COST = 10
FALSE_NEGATIVE_COST = 500


def _read(archive, member, expected_rows):
    with archive.open(member) as source:
        header_line = next((index for index, line in enumerate(source) if line.startswith(b"class,")), None)
    if header_line is None:
        raise ValueError(f"Missing the class column in {member}")
    with archive.open(member) as source:
        columns = pd.read_csv(source, skiprows=header_line, nrows=0).columns
        source.seek(0)
        features = columns.drop("class")
        frame = pd.read_csv(
            source, skiprows=header_line, na_values="na", dtype=dict.fromkeys(features, "float32")
        )
    if len(frame) != expected_rows or len(features) != 170 or set(frame["class"]) != {"pos", "neg"}:
        raise ValueError(f"Unexpected rows, features, or outcome labels in {member}")
    return frame[features], frame["class"].eq("pos").to_numpy(dtype=np.int8)


def _cost_threshold(truth, scores):
    false_positive_rate, true_positive_rate, thresholds = roc_curve(truth, scores, drop_intermediate=False)
    positives = int(truth.sum())
    false_positives = np.rint(false_positive_rate * (len(truth) - positives))
    false_negatives = positives - np.rint(true_positive_rate * positives)
    costs = FALSE_POSITIVE_COST * false_positives + FALSE_NEGATIVE_COST * false_negatives
    best_threshold = thresholds[costs.argmin()]
    return float(best_threshold if np.isfinite(best_threshold) else np.nextafter(scores.max(), np.inf))


def _evaluate(truth, scores, threshold):
    metrics = _metrics(truth, scores, threshold)
    return {
        **metrics,
        "challenge_cost": FALSE_POSITIVE_COST * metrics["confusion"]["fp"]
        + FALSE_NEGATIVE_COST * metrics["confusion"]["fn"],
    }


def train(source: Path, output: Path):
    with ZipFile(source) as archive:
        features, truth = _read(archive, "aps_failure_training_set.csv", 60_000)
        development, validation, development_y, validation_y = train_test_split(
            features, truth, test_size=0.2, stratify=truth, random_state=SEED
        )
        model = lgb.LGBMClassifier(
            n_estimators=350,
            learning_rate=0.06,
            num_leaves=31,
            min_child_samples=35,
            max_bin=63,
            reg_lambda=3.0,
            random_state=SEED,
            deterministic=True,
            force_col_wise=True,
            metric="average_precision",
            n_jobs=4,
            verbosity=-1,
        )
        model.fit(
            development,
            development_y,
            eval_set=[(validation, validation_y)],
            callbacks=[lgb.early_stopping(35, first_metric_only=True, verbose=False)],
        )
        validation_scores = model.predict_proba(validation)[:, 1]
        threshold = _cost_threshold(validation_y, validation_scores)
        heldout, heldout_y = _read(archive, "aps_failure_test_set.csv", 16_000)
    if not heldout.columns.equals(features.columns):
        raise ValueError("The official train and test features differ")
    scores = model.predict_proba(heldout)[:, 1]
    output.mkdir(parents=True, exist_ok=True)
    model_file = output / "aps-failure.txt"
    with atomic_path(model_file) as temporary:
        model.booster_.save_model(str(temporary), num_iteration=model.best_iteration_)
    with atomic_path(output / "heldout_predictions.parquet") as temporary:
        pd.DataFrame(
            {
                "source_row": heldout.index,
                "target": heldout_y,
                "score": scores,
                "flagged": scores >= threshold,
            }
        ).to_parquet(temporary, index=False)
    checksums = {}
    for path in (source, model_file):
        with path.open("rb") as handle:
            checksums[path.name] = file_digest(handle, "sha256").hexdigest()
    report = {
        "catalogue": CATALOGUE,
        "target": "manufacturer-labeled APS failure among trucks with documented failures",
        "train_rows": len(development),
        "train_positives": int(development_y.sum()),
        "split": "Official test set; stratified 20% validation from official training set",
        "threshold": threshold,
        "threshold_source": "Minimum validation cost using 10 per false positive and 500 per false negative",
        "boosting_iterations": int(model.best_iteration_),
        "validation": _evaluate(validation_y, validation_scores, threshold),
        "test": _evaluate(heldout_y, scores, threshold),
        "test_prevalence_average_precision": float(heldout_y.mean()),
        "test_always_negative_cost": FALSE_NEGATIVE_COST * int(heldout_y.sum()),
        "test_always_positive_cost": FALSE_POSITIVE_COST * int((1 - heldout_y).sum()),
        "sha256": checksums,
    }
    write_json(output / "metrics.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/inputs/scania-aps/aps-421.zip"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/scania-aps"))
    args = parser.parse_args()
    report = train(args.data, args.output)
    print(
        f"Test AP {report['test']['average_precision']:.3f}. Results saved to {args.output / 'metrics.json'}."
    )


if __name__ == "__main__":
    main()
