"""Retry failed course judgments after the original batch is preserved."""
import argparse
import importlib.util
import json
from pathlib import Path

import mlx.core as mx
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler

from run import CACHE_BYTES, MODEL, as_json

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("runs", type=Path, nargs="*", help="Completed run directories to check")
args = parser.parse_args()
root = Path("work/data/finance_runs")
package = Path("work/data/FinanceQA")
source = package / "evaluation_only"
spec = importlib.util.spec_from_file_location("course_evaluator", source / "evaluate.py")
evaluation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluation)
pending = []
for directory in args.runs or sorted(root.glob("serial-*")):
    if (directory / "evaluation-retry.json").exists():
        continue
    report = json.loads((directory / "evaluation.json").read_text())
    if report["api_failed"]:
        pending.append((directory, report))
if not pending:
    raise SystemExit(0)
mx.set_cache_limit(CACHE_BYTES)
model, tokenizer = load(MODEL)
system = (source / "evaluator_system.txt").read_text()
template = (source / "evaluator_user.txt").read_text()
sampler = make_sampler(temp=0)
for directory, report in pending:
    split = report["split"]
    refs_file = package / "agent_workspace/train/reference_answers.json" if split == "train" else source / "test_reference_answers.json"
    answers = {x["question_id"]: x["answer"] for x in json.loads((directory / "predictions.json").read_text())}
    refs = {x["question_id"]: x for x in json.loads(refs_file.read_text())}
    retry_count = 0
    for result in report["results"]:
        if result["context_quality"] != "API_FAILED":
            continue
        qid = result["question_id"]
        ref = refs[qid]
        question = template.format(context=answers[qid], question=ref["question"], ground_truth=ref["answer"])
        for words in (25, 12, 8):
            instruction = (f"Return the required JSON dictionary. Keep evidence_text and reasoning "
                           f"to at most {words} words each so that the JSON is complete.")
            messages = [{"role": "system", "content": system},
                        {"role": "user", "content": question + "\n\n" + instruction}]
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            raw = generate(model, tokenizer, prompt=prompt, max_tokens=768, sampler=sampler)
            retry_count += 1
            try:
                # A quoted excerpt can contain a literal line break from a filing.
                payload = as_json(raw) or json.loads(raw, strict=False)
                fields = evaluation.normalize_judgment(payload)
                break
            except ValueError:
                continue
        else:
            print(directory.name, qid, "retry still yielded invalid JSON", flush=True)
            continue
        result.pop("error", None)
        result.update(status="SCORED", **fields, raw_judge_response=raw, retry_word_limit=words)
        print(directory.name, qid, fields["context_quality"], flush=True)
    report.update(evaluation.summarize(report["results"], report["expected_questions"]))
    report["retry_model_calls"] = retry_count
    for cik in report["per_company"]:
        rows = [entry for entry in report["results"] if entry["company_cik"] == cik]
        report["per_company"][cik] = evaluation.summarize(rows, len(rows))
    percentages = [stats["support_percentage"] for stats in report["per_company"].values()]
    report["average_support_percentage"] = sum(percentages) / len(percentages) if all(x is not None for x in percentages) else None
    evaluation.write(directory / "evaluation-retry.json", report)
