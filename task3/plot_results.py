from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


TASK_DIR = Path(__file__).resolve().parent
BASELINE_COLOR = "#777777"
RIDGE_COLOR = "#176b87"
FIGURE_METADATA = {"CreationDate": None, "ModDate": None}


def plot_forecast(predictions: pd.DataFrame, output_dir: Path) -> None:
    start = predictions.index.min()
    periods = pd.date_range(start, periods=48 * 6, freq="10min")
    segment = predictions.reindex(periods)

    fig, axis = plt.subplots(figsize=(3.35, 1.83), layout="constrained")
    axis.plot(segment.index, segment["persistence_co2_ppm"], "--", color=BASELINE_COLOR,
              linewidth=0.85, label="Persistence")
    axis.plot(segment.index, segment["observed_co2_ppm"], color="#202020",
              linewidth=1.15, label="Observed")
    axis.plot(segment.index, segment["ridge_co2_ppm"], color=RIDGE_COLOR,
              linewidth=0.95, label="Ridge")
    axis.set(xlabel="Time", ylabel=r"CO$_2$ (ppm)", xlim=(periods[0], periods[-1]))
    axis.xaxis.set_major_locator(mdates.HourLocator(byhour=(0, 12)))
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d\n%H:%M"))
    handles, labels = axis.get_legend_handles_labels()
    order = [1, 0, 2]
    axis.legend([handles[index] for index in order], [labels[index] for index in order],
                ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.01), columnspacing=1.0)
    fig.savefig(output_dir / "task3_forecast.pdf", metadata=FIGURE_METADATA)
    plt.close(fig)


def plot_errors_by_change(predictions: pd.DataFrame, output_dir: Path) -> None:
    observed = predictions["observed_co2_ppm"]
    baseline_error = (predictions["persistence_co2_ppm"] - observed).abs()
    ridge_error = (predictions["ridge_co2_ppm"] - observed).abs()
    change = baseline_error.round(8)
    bands = {
        r"$\leq 1$": change <= 1,
        r"$(1,\,5]$": (change > 1) & (change <= 5),
        r"$> 5$": change > 5,
    }
    counts = [int(mask.sum()) for mask in bands.values()]
    baseline_mae = [baseline_error[mask].mean() for mask in bands.values()]
    ridge_mae = [ridge_error[mask].mean() for mask in bands.values()]
    labels = [f"{band}\n(n={count:,})" for band, count in zip(bands, counts, strict=True)]

    fig, axis = plt.subplots(figsize=(3.35, 1.83), layout="constrained")
    positions = np.arange(len(bands))
    width = 0.31
    baseline = axis.bar(positions - width / 2, baseline_mae, width, color=BASELINE_COLOR,
                        label="Persistence")
    ridge = axis.bar(positions + width / 2, ridge_mae, width, color=RIDGE_COLOR, label="Ridge")
    for bars in (baseline, ridge):
        axis.bar_label(bars, fmt="%.2f", padding=2, fontsize=7.5)
    axis.set(xlabel="Observed 10-min change magnitude (ppm)", ylabel="MAE (ppm)")
    axis.set_xticks(positions, labels)
    axis.margins(y=0.20)
    axis.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.01), columnspacing=1.0)
    fig.savefig(output_dir / "task3_error_by_change.pdf", metadata=FIGURE_METADATA)
    plt.close(fig)

    print("Observed change (ppm) | Windows | Persistence MAE | Ridge MAE")
    for label, count, base_mae, reg_mae in zip(("<=1", "(1,5]", ">5"), counts, baseline_mae, ridge_mae, strict=True):
        print(f"{label:>21} | {count:>7,} | {base_mae:>15.4f} | {reg_mae:>9.4f}")
    tail_share = (baseline_error[change > 5] ** 2).sum() / (baseline_error ** 2).sum()
    print(f"Baseline squared error from changes above 5 ppm {tail_share:.1%}")


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 7.5,
            "pdf.fonttype": 42,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.6,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "axes.axisbelow": True,
            "grid.color": "#dedede",
            "grid.linewidth": 0.5,
            "legend.frameon": False,
        }
    )
    predictions = pd.read_csv(
        TASK_DIR / "results" / "predictions.csv", index_col="target_time", parse_dates=["target_time"]
    )
    output_dir = TASK_DIR / "report" / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_forecast(predictions, output_dir)
    plot_errors_by_change(predictions, output_dir)
    print(f"Figures written to {output_dir}")


if __name__ == "__main__":
    main()
