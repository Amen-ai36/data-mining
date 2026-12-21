import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import RobustScaler


TASK_DIR = Path(__file__).resolve().parent
DEFAULT_DATA = TASK_DIR.parent / "work" / "data" / "thyroid.zip"
COURSE_DATA = TASK_DIR.parent.parent / "DM_2026_Dataset" / "thyroid.zip"
if not DEFAULT_DATA.is_file() and COURSE_DATA.is_file():
    DEFAULT_DATA = COURSE_DATA
FEATURES = [f"feature_{index}" for index in range(1, 7)]
LABEL_COLUMN = "label"
RANDOM_SEED = 42
CALIBRATION_GROUP_FRACTION = 0.20
NORMAL_FALSE_ALARM_TARGET = 0.05
NEIGHBOR_COUNT = 15
FOREST_TREES = 300


def load_splits(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    if path.is_dir():
        return pd.read_csv(path / "train-set.csv"), pd.read_csv(path / "test-set.csv")
    with ZipFile(path) as archive:
        with archive.open("thyroid/train-set.csv") as train, archive.open("thyroid/test-set.csv") as test:
            return pd.read_csv(train), pd.read_csv(test)


def feature_matrix(frame: pd.DataFrame, columns: list[str]) -> np.ndarray:
    if set(frame.columns) != set(columns):
        raise ValueError(f"Expected columns {columns}, got {frame.columns.tolist()}")
    features = frame[FEATURES].to_numpy(dtype=float)
    if len(features) == 0 or not np.isfinite(features).all():
        raise ValueError("Each split needs records with six finite numeric features.")
    return features


def score_samples(train: np.ndarray, test: np.ndarray) -> tuple[dict[str, np.ndarray], dict]:
    _, groups = np.unique(train, axis=0, return_inverse=True)
    groups = groups.ravel()
    partition = GroupShuffleSplit(n_splits=1, test_size=CALIBRATION_GROUP_FRACTION, random_state=RANDOM_SEED)
    fit_rows, calibration_rows = next(partition.split(train, groups=groups))
    if len(fit_rows) < NEIGHBOR_COUNT:
        raise ValueError(f"Need at least {NEIGHBOR_COUNT} normals in the model-fitting split.")

    scaler = RobustScaler().fit(train[fit_rows])
    reference = scaler.transform(train[fit_rows])
    query = scaler.transform(np.concatenate([train[calibration_rows], test], axis=0))
    neighbors = NearestNeighbors(n_neighbors=NEIGHBOR_COUNT, metric="euclidean").fit(reference)
    distances, _ = neighbors.kneighbors(query)
    forest = IsolationForest(n_estimators=FOREST_TREES, max_samples="auto", random_state=RANDOM_SEED).fit(reference)

    scores = {"knn": distances.mean(axis=1), "isolation_forest": -forest.score_samples(query)}
    protocol = {
        "seed": RANDOM_SEED,
        "scaling": "median and interquartile range",
        "normal_fit_rows": len(fit_rows),
        "normal_calibration_rows": len(calibration_rows),
        "calibration_group_fraction": CALIBRATION_GROUP_FRACTION,
        "normal_false_alarm_target": NORMAL_FALSE_ALARM_TARGET,
        "knn_neighbors": NEIGHBOR_COUNT,
        "isolation_forest_trees": FOREST_TREES,
        "isolation_forest_samples_per_tree": forest.max_samples_,
    }
    return scores, protocol


def evaluate(labels: np.ndarray, scores: np.ndarray, predicted: np.ndarray) -> dict:
    tn, fp, fn, tp = (int(value) for value in confusion_matrix(labels, predicted, labels=[0, 1]).ravel())
    return {
        "auroc": roc_auc_score(labels, scores),
        "average_precision": average_precision_score(labels, scores),
        "precision": precision_score(labels, predicted, zero_division=0),
        "recall": recall_score(labels, predicted, zero_division=0),
        "f1": f1_score(labels, predicted, zero_division=0),
        "false_positive_rate": fp / (tn + fp),
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect unusual thyroid feature vectors using only normal training records.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="thyroid.zip or directory with the two split CSVs")
    parser.add_argument("--output-dir", type=Path, default=TASK_DIR / "results", help="Directory for test results")
    args = parser.parse_args()

    train, test = load_splits(args.data)
    train_features = feature_matrix(train, FEATURES)
    test_features = feature_matrix(test, FEATURES + [LABEL_COLUMN])
    all_scores, protocol = score_samples(train_features, test_features)

    labels = test[LABEL_COLUMN].to_numpy(dtype=float)
    if set(labels) != {0, 1}:
        raise ValueError("Test labels must contain both 0 (normal) and 1 (disease).")
    labels = labels.astype(int)
    predictions = pd.DataFrame({"sample": np.arange(1, len(labels) + 1), "label": labels})
    results = {}
    calibration_count = protocol["normal_calibration_rows"]
    for model, scores in all_scores.items():
        normal_scores = scores[:calibration_count]
        test_scores = scores[calibration_count:]
        threshold = float(np.quantile(normal_scores, 1 - NORMAL_FALSE_ALARM_TARGET, method="higher"))
        decisions = (test_scores > threshold).astype(int)
        predictions[f"{model}_score"] = test_scores
        predictions[f"{model}_prediction"] = decisions
        results[model] = {
            "threshold": threshold,
            "calibration_false_positive_rate": float((normal_scores > threshold).mean()),
            "test_metrics": evaluate(labels, test_scores, decisions),
        }

    train_vectors = pd.MultiIndex.from_frame(train[FEATURES])
    test_vectors = pd.MultiIndex.from_frame(test[FEATURES])
    matches_train = test_vectors.isin(train_vectors)
    predictions["features_match_train"] = matches_train.astype(int)
    nonmatching = ~matches_train
    nonmatching_labels = labels[nonmatching]
    nonmatching_ranking = {}
    if set(nonmatching_labels) == {0, 1}:
        for model in results:
            nonmatching_scores = predictions.loc[nonmatching, f"{model}_score"]
            nonmatching_ranking[model] = {
                "auroc": roc_auc_score(nonmatching_labels, nonmatching_scores),
                "average_precision": average_precision_score(nonmatching_labels, nonmatching_scores),
            }
    positive = int(labels.sum())
    summary = {
        "data": {
            "train_normal_rows": len(train),
            "train_unique_feature_vectors": train_vectors.nunique(),
            "test_rows": len(test),
            "test_normal_rows": len(test) - positive,
            "test_disease_rows": positive,
            "test_disease_fraction": positive / len(test),
            "test_rows_matching_train_features": int(matches_train.sum()),
            "features": FEATURES,
        },
        "protocol": protocol,
        "models": results,
        "test_without_train_feature_matches": {
            "test_rows": int(nonmatching.sum()),
            "ranking_metrics": nonmatching_ranking,
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".task4-", dir=args.output_dir) as temporary:
        staged_predictions = Path(temporary) / "predictions.csv"
        staged_metrics = Path(temporary) / "metrics.json"
        predictions.to_csv(staged_predictions, index=False)
        staged_metrics.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        staged_predictions.replace(args.output_dir / staged_predictions.name)
        staged_metrics.replace(args.output_dir / staged_metrics.name)

    print(f"Normal fit {protocol['normal_fit_rows']:,} | Normal calibration {calibration_count:,} | Test {len(labels):,}")
    for model, result in results.items():
        scores = result["test_metrics"]
        confusion = scores["confusion"]
        print(
            f"{model:>16}  ROC-AUC {scores['auroc']:.4f}  AP {scores['average_precision']:.4f}"
            f"  Precision {scores['precision']:.4f}  Recall {scores['recall']:.4f}  F1 {scores['f1']:.4f}"
            f"  TP {confusion['tp']}  FP {confusion['fp']}  TN {confusion['tn']}  FN {confusion['fn']}"
        )
    print(f"Results written to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
