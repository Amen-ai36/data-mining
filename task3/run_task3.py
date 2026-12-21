import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.preprocessing import StandardScaler


TASK_DIR = Path(__file__).resolve().parent
DEFAULT_DATA = TASK_DIR.parent / "work" / "data" / "weather.csv"
COURSE_DATA = TASK_DIR.parent.parent / "DM_2026_Dataset" / "weather.csv"
if not DEFAULT_DATA.is_file() and COURSE_DATA.is_file():
    DEFAULT_DATA = COURSE_DATA
TIME_COLUMN = "date"
TARGET_COLUMN = "CO2 (ppm)"
INDICATOR_COUNT = 21
WINDOW_SIZE = 12
INTERVAL_MINUTES = 10
TRAIN_FRACTION = 0.8
RIDGE_ALPHA = 1.0


def load_weather(path: Path) -> tuple[pd.DataFrame, int]:
    data = pd.read_csv(path, encoding="utf-8-sig")
    required_columns = {TIME_COLUMN, TARGET_COLUMN}
    if not required_columns.issubset(data.columns) or len(data.columns) != INDICATOR_COUNT + 1:
        raise ValueError("Expected a date column and 21 numeric indicators including CO2 (ppm).")

    data[TIME_COLUMN] = pd.to_datetime(data[TIME_COLUMN], format="%Y/%m/%d %H:%M")
    if data[TIME_COLUMN].isna().any():
        raise ValueError("Each record must have a valid timestamp.")

    indicators = data.columns.drop(TIME_COLUMN)
    data[indicators] = data[indicators].astype(float).replace([-9999, np.inf, -np.inf], np.nan)
    unique = data.drop_duplicates()
    if unique[TIME_COLUMN].duplicated().any():
        raise ValueError("Conflicting measurements share a timestamp.")

    return unique.set_index(TIME_COLUMN).sort_index(), len(data) - len(unique)


def forecast(weather: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    if len(weather) <= WINDOW_SIZE:
        raise ValueError("Data needs at least 12 history records and one target record.")

    values = weather.to_numpy(dtype=float)
    target_column = weather.columns.get_loc(TARGET_COLUMN)
    target = values[WINDOW_SIZE:, target_column]
    target_times = weather.index[WINDOW_SIZE:]
    split_row = int(len(weather) * TRAIN_FRACTION)
    cutoff = weather.index[split_row]

    complete_rows = np.isfinite(values).all(axis=1)
    complete_history = sliding_window_view(complete_rows, WINDOW_SIZE)[:-1].all(axis=1)
    intervals = np.diff(weather.index.to_numpy())
    # A window must be continuous through the transition to the target time.
    ten_minute_steps = intervals == np.timedelta64(INTERVAL_MINUTES, "m")
    continuous = sliding_window_view(ten_minute_steps, WINDOW_SIZE).all(axis=1)
    usable = complete_history & continuous & np.isfinite(target)
    train_mask = usable & (target_times < cutoff)
    test_mask = usable & (target_times >= cutoff)
    if not train_mask.any() or not test_mask.any():
        raise ValueError("Both time splits must contain at least one valid forecasting window.")

    # Fit each indicator's scale only on complete observations before the cutoff.
    scaler = StandardScaler().fit(values[:split_row][complete_rows[:split_row]])
    scaled = np.full_like(values, np.nan)
    scaled[complete_rows] = scaler.transform(values[complete_rows])
    windows = sliding_window_view(scaled, WINDOW_SIZE, axis=0)[:-1].swapaxes(1, 2)
    feature_count = WINDOW_SIZE * INDICATOR_COUNT
    train_inputs = windows[train_mask].reshape(-1, feature_count)
    test_inputs = windows[test_mask].reshape(-1, feature_count)
    ridge = Ridge(alpha=RIDGE_ALPHA).fit(train_inputs, target[train_mask])

    predictions = pd.DataFrame(
        {
            "target_time": target_times[test_mask],
            "observed_co2_ppm": target[test_mask],
            "persistence_co2_ppm": values[WINDOW_SIZE - 1 : -1, target_column][test_mask],
            "ridge_co2_ppm": ridge.predict(test_inputs),
        }
    )
    experiment = {
        "step_minutes": INTERVAL_MINUTES,
        "history_steps": WINDOW_SIZE,
        "indicators_per_step": INDICATOR_COUNT,
        "train_fraction": TRAIN_FRACTION,
        "test_cutoff": cutoff.isoformat(sep=" "),
        "train_windows": len(train_inputs),
        "test_windows": len(test_inputs),
        "excluded_windows": int((~usable).sum()),
        "ridge_alpha": RIDGE_ALPHA,
    }
    return predictions, experiment


def evaluate(predictions: pd.DataFrame) -> dict:
    observed = predictions["observed_co2_ppm"]
    metrics = {}
    for model in ("persistence", "ridge"):
        forecasted = predictions[f"{model}_co2_ppm"]
        metrics[model] = {
            "mae": mean_absolute_error(observed, forecasted),
            "rmse": root_mean_squared_error(observed, forecasted),
        }
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict CO2 one time step ahead with 12 weather observations.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Path to weather.csv")
    parser.add_argument("--output-dir", type=Path, default=TASK_DIR / "results", help="Directory for test results")
    args = parser.parse_args()

    weather, duplicates = load_weather(args.data)
    predictions, experiment = forecast(weather)
    missing_counts = weather.isna().sum()
    scores = evaluate(predictions)
    summary = {
        "data": {
            "input_rows": len(weather) + duplicates,
            "duplicate_rows_removed": duplicates,
            "missing_values_by_indicator": {column: int(count) for column, count in missing_counts.items() if count},
        },
        "experiment": experiment,
        "test_metrics_ppm": scores,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".task3-", dir=args.output_dir) as temporary:
        staged_predictions = Path(temporary) / "predictions.csv"
        staged_metrics = Path(temporary) / "metrics.json"
        predictions.to_csv(staged_predictions, index=False)
        staged_metrics.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        staged_predictions.replace(args.output_dir / staged_predictions.name)
        staged_metrics.replace(args.output_dir / staged_metrics.name)

    print(f"Train windows {experiment['train_windows']:,} | Test windows {experiment['test_windows']:,}")
    for model, metrics in scores.items():
        print(f"{model:>11}  MAE {metrics['mae']:.4f} ppm  RMSE {metrics['rmse']:.4f} ppm")
    print(f"Results written to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
