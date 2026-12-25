"""Verify the principal course results offline from the submitted evidence."""
import csv
import json
from collections import Counter
from math import isclose, sqrt
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def confusion(records, pred, expected):
    counts = Counter((int(row["label"]), int(row[pred])) for row in records)
    keys = ["tn", "fp", "fn", "tp"]
    result = [counts[i, j] for i in range(2) for j in range(2)]
    check(result == [int(expected[k]) for k in keys] and sum(result) == len(records), pred)
    return result


def images():
    folder = ROOT / "实验1_2完成版/results"
    matrix = [list(map(int, row.values())) for row in rows(folder / "task1_confusion.csv")]
    check(matrix == [[100 * (i == j) for j in range(6)] for i in range(6)], "Task 1")
    print("1  Cluster: 600/600 on the diagonal after cluster matching")
    metrics = {r["category"]: r for r in rows(folder / "task2_metrics.csv")}
    pooled = []
    for group in ("hazelnut", "zipper"):
        records = rows(folder / f"task2_{group}_scores.csv")
        confusion(records, "pred", metrics[group])
        pooled.extend(records)
    print("2  Detection: TN FP FN TP", *confusion(pooled, "pred", metrics["pooled"]))


def weather():
    folder = ROOT / "task3/results"
    records = rows(folder / "predictions.csv")
    metrics = read(folder / "metrics.json")
    check(len(records) == metrics["experiment"]["test_windows"], "Weather windows")
    for model, target in metrics["test_metrics_ppm"].items():
        errors = [abs(float(r["observed_co2_ppm"]) - float(r[model + "_co2_ppm"])) for r in records]
        mae, rmse = sum(errors) / len(errors), sqrt(sum(e*e for e in errors) / len(errors))
        check(isclose(mae, target["mae"]) and isclose(rmse, target["rmse"]), model)
        print(f"3  {model}: MAE {mae:.4f}, RMSE {rmse:.4f}")


def thyroid():
    folder = ROOT / "task4/results"
    records = rows(folder / "predictions.csv")
    for name, model in read(folder / "metrics.json")["models"].items():
        values = confusion(records, name + "_prediction", model["test_metrics"]["confusion"])
        print(f"4  {name}: TN FP FN TP", *values)


def finance():
    folder = ROOT / "extensions/finance_qa/results"
    metrics = read(folder / "metrics.json")
    check(len(metrics) == 10, "Expected ten FinanceQA runs")
    for name, target in metrics.items():
        run = folder / "runs" / name
        evaluation = run / "evaluation-retry.json"
        scores = read(evaluation if evaluation.exists() else run / "evaluation.json")
        predictions = read(run / "predictions.json")
        logs = [json.loads(line) for line in (run / "tool_logs.jsonl").read_text(encoding="utf-8").splitlines()]
        ids = [p["question_id"] for p in predictions]
        size = 37 if name.endswith("-train") else 19
        check(len(ids) == len(set(ids)) == size and scores["evaluation_complete"], name)
        check(ids == [r["question_id"] for r in scores["results"]], name)
        check(predictions == [dict(question_id=r["question_id"], answer=r["answer"]) for r in logs], name)
        counts = Counter(r["context_quality"] for r in scores["results"])
        for key, field in (("CORRECT_INFO","supported"), ("INCORRECT_INFO","contradicted"),
                           ("INSUFFICIENT_INFO","insufficient")):
            check(counts[key] == target[field], name)
        check(sum(len(t["actions"]) for r in logs for t in r["turns"]) == target["tool_calls"], name)
        print(f"5  {name}: {counts['CORRECT_INFO']}/{size} supported")


if __name__ == "__main__":
    images()
    weather()
    thyroid()
    finance()
