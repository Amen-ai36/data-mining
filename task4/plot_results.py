import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MultipleLocator, PercentFormatter
from sklearn.metrics import precision_recall_curve


TASK_DIR = Path(__file__).resolve().parent
KNN_COLOR = "#176b87"
FOREST_COLOR = "#935623"
NORMAL_COLOR = "#555555"
FIGURE_METADATA = {"CreationDate": None, "ModDate": None}


def plot_precision_recall(predictions: pd.DataFrame, models: dict, output_dir: Path) -> None:
    truth = predictions["label"]
    fig, axis = plt.subplots(figsize=(3.35, 1.83), layout="constrained")
    comparisons = (
        ("knn", "k-NN", KNN_COLOR, "-"),
        ("isolation_forest", "Isolation forest", FOREST_COLOR, "--"),
    )
    for model, label, color, style in comparisons:
        precision, recall, _ = precision_recall_curve(truth, predictions[f"{model}_score"])
        axis.step(recall[::-1], precision[::-1], where="pre", color=color, linestyle=style,
                  linewidth=1.05, label=label)
        operating_point = models[model]["test_metrics"]
        axis.scatter(operating_point["recall"], operating_point["precision"], color=color, s=12, zorder=3)

    axis.axhline(truth.mean(), color="#777777", linestyle=":", linewidth=0.8, label="Positive fraction")
    axis.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1.015), ylim=(0, 1.035))
    axis.xaxis.set_major_locator(MultipleLocator(0.25))
    axis.yaxis.set_major_locator(MultipleLocator(0.25))
    axis.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.01), columnspacing=0.8)
    fig.savefig(output_dir / "task4_precision_recall.pdf", metadata=FIGURE_METADATA)
    plt.close(fig)


def plot_score_cutoffs(predictions: pd.DataFrame, knn: dict, output_dir: Path) -> None:
    fig, axis = plt.subplots(figsize=(3.35, 1.83), layout="constrained")
    cutoff = knn["threshold"]
    upper = max(float(predictions["knn_score"].max()), cutoff) * 1.08
    for code, name, color, style in ((0, "Normal", NORMAL_COLOR, "--"), (1, "Disease", KNN_COLOR, "-")):
        class_scores = predictions.loc[predictions["label"] == code, "knn_score"].to_numpy()
        scores, counts = np.unique(class_scores, return_counts=True)
        fraction_above = 1 - counts.cumsum() / len(class_scores)
        axis.step(np.r_[0, scores, upper], np.r_[1, fraction_above, 0],
                  where="post", label=name, color=color, linestyle=style, linewidth=1.05)
        axis.scatter(cutoff, (class_scores > cutoff).mean(), s=12, color=color, zorder=3)

    axis.axvline(cutoff, color=FOREST_COLOR, linestyle=":", linewidth=1, label="Calibrated cutoff")
    axis.set_xscale("symlog", linthresh=0.1)
    axis.set(xlabel="k-NN score cutoff", ylabel="Fraction flagged", xlim=(0, upper), ylim=(0, 1.035))
    axis.yaxis.set_major_locator(MultipleLocator(0.25))
    axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axis.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.01), columnspacing=0.8)
    fig.savefig(output_dir / "task4_score_cutoffs.pdf", metadata=FIGURE_METADATA)
    plt.close(fig)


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
    results = TASK_DIR / "results"
    predictions = pd.read_csv(results / "predictions.csv", float_precision="round_trip")
    summary = json.loads((results / "metrics.json").read_text(encoding="utf-8"))
    output_dir = TASK_DIR / "report" / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_precision_recall(predictions, summary["models"], output_dir)
    plot_score_cutoffs(predictions, summary["models"]["knn"], output_dir)
    print(f"Figures written to {output_dir}")


if __name__ == "__main__":
    main()
