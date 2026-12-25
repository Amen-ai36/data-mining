"""Verify saved FinanceQA runs and plot paired test judgments, without model calls."""
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

RESULTS = Path(__file__).resolve().parent / "results"
TESTS = {
    "qwen1536-base-test": "Qwen · Base",
    "qwen1536-improved-test": "Qwen · Expanded",
    "deepseek-base-test": "DeepSeek · Base",
    "deepseek-improved-test": "DeepSeek · Expanded",
}
LABELS = {
    "CORRECT_INFO": ("Supported", "#087E85", "o"),
    "INCORRECT_INFO": ("Contradicted", "#C34B26", "X"),
    "INSUFFICIENT_INFO": ("Insufficient", "#707988", "s"),
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def summarize(directory):
    config = read(directory / "config.json")
    run = read(directory / "run.json")
    predictions = read(directory / "predictions.json")
    logs = [json.loads(line) for line in (directory / "tool_logs.jsonl").read_text().splitlines()]
    initial = read(directory / "evaluation.json")
    retry = directory / "evaluation-retry.json"
    scores = read(retry) if retry.exists() else initial
    size = 19 if run["split"] == "test" else 37
    identifiers = [item["question_id"] for item in predictions]
    if not scores["evaluation_complete"] or len(identifiers) != size or len(set(identifiers)) != size:
        raise ValueError(f"Incomplete evaluation in {directory}")
    if identifiers != [item["question_id"] for item in scores["results"]]:
        raise ValueError(f"Evaluation order mismatch in {directory}")
    for log, prediction in zip(logs, predictions, strict=True):
        if log["question_id"] != prediction["question_id"] or log["answer"] != prediction["answer"]:
            raise ValueError(f"Prediction mismatch in {directory}")
    turns = [turn for log in logs for turn in log["turns"]]
    calls = Counter(action["action"]["tool"] for turn in turns for action in turn["actions"])
    if sum(calls.values()) != run["tool_calls"] or len(turns) != run["model_calls"]:
        raise ValueError(f"Usage mismatch in {directory}")
    summary = {
        "questions": size, "supported": scores["correct_info"], "contradicted": scores["incorrect_info"],
        "insufficient": scores["insufficient_info"], "support_percentage": scores["support_percentage"],
        "initial_api_failures": initial["api_failed"], "final_api_failures": scores["api_failed"],
        "index_seconds": run["index_seconds"], "model_calls": len(turns),
        "model_seconds": run["answer_seconds"], "prompt_tokens": run["prompt_tokens"],
        "generation_tokens": run["generated_tokens"], "tool_calls": sum(calls.values()),
        "tools": dict(calls), "max_tokens": config["max_generated_tokens_per_turn"],
        "model": run["model"], "judge": scores["judge_model"],
    }
    if run["model"] == "deepseek-flash":
        summary["cache_hit_tokens"] = sum(t["cache_hit_tokens"] for t in turns)
        summary["truncated_turns"] = sum(t["finish_reason"] == "length" for t in turns)
    return config, summary, scores["results"]


def plot_judgments(rows):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.4, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(3.38, 1.57))
    fig.subplots_adjust(left=.345, right=.99, top=.81, bottom=.32)
    ax.set_xlim(-.65, 19.65)
    ax.set_ylim(3.45, -.55)
    ax.set_yticks(range(4), TESTS.values())
    ticks = [0, 4, 9, 11, 15, 19]
    ax.set_xticks(ticks, ["1", "5", "10", "1", "5", "9"])
    ax.tick_params(length=0, pad=2, labelcolor="#283747", labelsize=6.7)
    for side in ax.spines.values():
        side.set_visible(False)
    for y, key in enumerate(TESTS):
        for i, item in enumerate(rows[key]):
            _, color, marker = LABELS[item["context_quality"]]
            ax.scatter(i + int(i >= 10), y, color=color, marker=marker, s=17, linewidth=0)
    ax.axhline(1.5, color="#DCE1E5", lw=.6)
    ax.axvline(10, color="#DCE1E5", lw=.6)
    for x, company in [(4.5, "Palantir"), (15, "Abbott")]:
        ax.text(x, -.87, company, ha="center", va="bottom", weight="bold", color="#243647")
    handles = [Line2D([], [], marker=marker, ls="", color=color, markersize=4.3, label=name)
               for name, color, marker in LABELS.values()]
    fig.legend(handles=handles, ncol=3, loc="lower center", frameon=False, handletextpad=.25,
               borderaxespad=.4, columnspacing=1, handlelength=1, fontsize=7)
    fig.savefig(RESULTS / "paired-test.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def main():
    metrics, rows = {}, {}
    common = None
    for path in sorted((RESULTS / "runs").iterdir()):
        if not path.is_dir():
            continue
        config, metrics[path.name], rows[path.name] = summarize(path)
        if path.name in TESTS:
            settings = [config[k] for k in ("prompt", "temperature", "max_action_rounds",
                                           "actions_per_round", "max_generated_tokens_per_turn")]
            settings.append(metrics[path.name]["judge"])
            settings.append([(row["company_cik"], row["question_id"]) for row in rows[path.name]])
            if common is not None and settings != common:
                raise ValueError(f"Comparison conditions differ in {path}")
            common = settings
    expected = ["1321655"] * 10 + ["1800"] * 9
    for key in TESTS:
        if [item["company_cik"] for item in rows[key]] != expected:
            raise ValueError(f"Unexpected company order in {key}")
    plot_judgments(rows)
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
