"""Rebuild the report's diagnostic panels from per-sample outputs, without new model calls."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "figures"
FIGURE_META = {"CreationDate": None, "ModDate": None}
TEAL, RUST, INK = "#087E85", "#C34B26", "#26374B"


def records(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def image_validation():
    folder = ROOT / "实验1_2完成版/results"
    for category in ("hazelnut", "zipper"):
        for split in ("validation", "scores"):
            rows = records(folder / f"task2_{category}_{split}.csv")
            rates = []
            for label in ("1", "0"):
                group = [row for row in rows if row["label"] == label]
                rates.append(sum(row["pred"] == label for row in group) / len(group))
            print(category, split, "recall, specificity, balanced accuracy", *rates, sum(rates) / 2)


def paired_runs():
    folder = ROOT / "extensions/finance_qa/results/runs"
    first_pass = {}
    for model in ("qwen1536", "deepseek"):
        configurations = []
        for variant in ("base", "improved"):
            run = folder / f"{model}-{variant}-test"
            logs = [json.loads(s) for s in (run / "tool_logs.jsonl").read_text().splitlines()]
            original = json.loads((run / "evaluation.json").read_text())["results"]
            final = json.loads((run / "evaluation-retry.json").read_text())["results"]
            first_pass[model, variant] = {
                r["question_id"]: r["context_quality"] for r in original if r["status"] == "SCORED"
            }
            by_id = {}
            copied = Counter()
            for row, rating in zip(logs, final, strict=True):
                qid = row["question_id"]
                if qid != rating["question_id"]:
                    raise ValueError(f"Unexpected evaluation order at {qid}")
                first = row["turns"][0]["actions"]
                inputs = [entry["action"] for entry in first]
                by_id[qid] = (inputs, first, row["answer"], rating["context_quality"])
                if any(a["action"].get("query") == "a few discriminative English terms"
                       for turn in row["turns"] for a in turn["actions"]):
                    copied[rating["context_quality"]] += 1
            print(run.name, "example query reused", dict(copied))
            configurations.append(by_id)
        base, expanded = configurations
        if base.keys() != expanded.keys() or len(base) != 19:
            raise ValueError("Both configurations must include the same 19 questions.")
        print(model, "same requests, observations, answers, ratings",
              [sum(base[k][i] == expanded[k][i] for k in base) for i in range(4)])
    for variant in ("base", "improved"):
        left, right = first_pass["qwen1536", variant], first_pass["deepseek", variant]
        common = left.keys() & right.keys()
        print(variant, "first-pass paired size, supported", len(common),
              [sum(model[k] == "CORRECT_INFO" for k in common) for model in (left, right)])


def image_examples():
    groups = [(0, 0), (0, 1), (1, 0), (1, 1)]
    titles = ["True negative", "False positive", "False negative", "True positive"]
    fig, axes = plt.subplots(2, 4, figsize=(3.36, 2.14))
    fig.subplots_adjust(left=.065, right=.993, top=.881, bottom=.103, wspace=.07, hspace=.34)
    for i, category in enumerate(["hazelnut", "zipper"]):
        folder = ROOT / "实验1_2完成版/results"
        rows = records(folder / f"task2_{category}_scores.csv")
        for j, (actual, predicted) in enumerate(groups):
            group = sorted((r for r in rows if (int(r["label"]), int(r["pred"])) == (actual, predicted)),
                           key=lambda r: float(r["score"]))
            row = group[len(group) // 2]
            ax = axes[i, j]
            with Image.open(ROOT / "work/data" / row["path"]) as example:
                ax.imshow(example.convert("RGB"))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines[:].set_visible(False)
            if j == 0:
                ax.set_ylabel(category.title(), fontsize=7, labelpad=2)
            if i == 0:
                ax.set_title(titles[j], fontsize=6.4, color=INK if actual == predicted else RUST, pad=3)
            ax.set_xlabel(f"{Path(row['path']).stem} · {float(row['score']):.4f}", fontsize=6.4, labelpad=2)
    fig.savefig(OUT / "defect-examples.pdf", dpi=350, metadata=FIGURE_META)
    plt.close(fig)


def weather_errors(path):
    rows = records(path)
    observed, baseline, ridge = [
        np.array([float(r[f"{field}_co2_ppm"]) for r in rows]) for field in ("observed", "persistence", "ridge")
    ]
    a, b = abs(baseline - observed), abs(ridge - observed)
    masks = [a <= 1, (a > 1) & (a <= 5), a > 5]
    contributions = np.array([sum(a[mask] - b[mask]) / len(a) for mask in masks])
    print("Weather: n, Ridge wins, MAE contribution, MSE contribution")
    for mask, delta in zip(masks, contributions):
        print(mask.sum(), (a[mask] > b[mask]).sum(), delta, sum((a**2 - b**2)[mask]) / len(a))
    fig, ax = plt.subplots(figsize=(3.35, 1.72))
    fig.subplots_adjust(left=.31, bottom=.31, right=.96, top=.96)
    values = [*contributions, contributions.sum()]
    ax.axvline(0, color=INK, lw=.75)
    ax.axhline(2.5, color="#CBD4D8", lw=.55)
    ax.barh(range(4), values, height=.46, color=[RUST, TEAL, TEAL, INK])
    for i, value in enumerate(values):
        ax.text(value + (.005 if value > 0 else -.005), i, f"{value:+.3f}", va="center",
                ha="left" if value > 0 else "right", fontsize=7, color=INK)
    ax.set_yticks(range(4), ["≤ 1 ppm", "(1, 5] ppm", "> 5 ppm", "All windows"])
    ax.set(xlim=(-.185, .17), ylim=(3.55, -.48), xlabel="Contribution to MAE reduction (ppm)")
    ax.set_xticks([-.1, 0, .1])
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.savefig(OUT / "weather-delta.pdf", metadata=FIGURE_META)
    plt.close(fig)


def thyroid_budget(path):
    rows = records(path)
    print("Thyroid: actual, kNN flag, IF flag", Counter((int(r["label"]), int(r["knn_prediction"]),
                                                       int(r["isolation_forest_prediction"])) for r in rows))
    for model in ("knn", "isolation_forest"):
        ordered = sorted(rows, key=lambda r: -float(r[f"{model}_score"]))
        for k in (50, 100, 150, 200):
            if float(ordered[k-1][f"{model}_score"]) == float(ordered[k][f"{model}_score"]):
                raise ValueError(f"Tie at rank {k} in {model}")
            print(model, k, sum(int(r["label"]) for r in ordered[:k]))


def tool_counts():
    fig, axes = plt.subplots(2, 1, figsize=(3.36, 1.94), sharex=True)
    fig.subplots_adjust(left=.22, right=.965, top=.92, bottom=.23, hspace=.48)
    for ax, model, name in zip(axes, ("qwen1536", "deepseek"), ("Qwen", "DeepSeek")):
        folder = ROOT / "extensions/finance_qa/results/runs" / f"{model}-improved-test"
        logs = [json.loads(line) for line in (folder / "tool_logs.jsonl").read_text().splitlines()]
        tools = [[a["action"]["tool"] for t in q["turns"] for a in t["actions"]] for q in logs]
        print(name, Counter(k for calls in tools for k in set(calls)), "both sources",
              sum({"report", "facts"}.issubset(calls) for calls in tools))
        ax.bar(range(len(logs)), [len(calls) for calls in tools], width=.68, color=TEAL)
        for i, calls in enumerate(tools):
            count = calls.count("calculate")
            if count:
                ax.bar(i, count, bottom=len(calls)-count, width=.68, color=RUST)
        ax.axvline(9.5, lw=.6, color="#B0B9C2")
        ax.set_yticks([0, 3, 6])
        ax.set(ylabel=name, ylim=(0, 6.3), xlim=(-.7, 18.7))
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0, pad=1.6)
        ax.grid(axis="y", lw=.4, color="#D7E0E4")
        ax.set_axisbelow(True)
    axes[0].text(4.5, 5.2, "Palantir", ha="center", color=INK)
    axes[0].text(14, 5.2, "Abbott", ha="center", color=INK)
    axes[-1].set_xticks([0, 4, 9, 10, 14, 18], [1, 5, 10, 1, 5, 9])
    # Put the adjacent company endpoints on opposite sides of the divider.
    axes[-1].get_xticklabels()[2].set_ha("right")
    axes[-1].get_xticklabels()[3].set_ha("left")
    handles = [matplotlib.patches.Patch(color=c, label=l) for c, l in [(TEAL, "Report or database"), (RUST, "Calculation")]]
    fig.legend(handles=handles, loc="lower center", frameon=False, ncol=2, handlelength=1.0)
    fig.savefig(OUT / "tool-activity.pdf", metadata=FIGURE_META)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weather", type=Path, default=ROOT / "task3/results/predictions.csv")
    parser.add_argument("--thyroid", type=Path, default=ROOT / "task4/results/predictions.csv")
    args = parser.parse_args()
    plt.rcParams.update({"font.size": 7.4, "pdf.fonttype": 42, "axes.linewidth": .6,
                         "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})
    OUT.mkdir(exist_ok=True)
    image_validation()
    image_examples()
    weather_errors(args.weather)
    thyroid_budget(args.thyroid)
    paired_runs()
    tool_counts()
