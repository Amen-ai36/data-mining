"""Expose a local model to the original FinanceQA evaluation program on loopback."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer

import mlx.core as mx
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler

from run import CACHE_BYTES, MODEL, as_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--port", default=8785, type=int)
    args = parser.parse_args()
    mx.set_cache_limit(CACHE_BYTES)
    model, tokenizer = load(args.model)
    sampler = make_sampler(temp=0)

    class JudgeHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self.send_error(404)
                return
            try:
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                messages = request["messages"]
                prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                raw = generate(model, tokenizer, prompt=prompt, max_tokens=420, sampler=sampler)
                content = as_json(raw)
                if not is_judgment(content):
                    reminder = {"role": "user", "content": "Return only a JSON judgment with the three fields from the evaluator instructions."}
                    retry = tokenizer.apply_chat_template([*messages, reminder], tokenize=False, add_generation_prompt=True)
                    content = as_json(generate(model, tokenizer, prompt=retry, max_tokens=420, sampler=sampler))
                if not is_judgment(content):
                    raise ValueError("Judge did not return JSON.")
                response = json.dumps({"choices": [{"message": {"content": json.dumps(content)}}]}).encode()
            except (TypeError, ValueError, KeyError) as error:
                self.send_error(422, str(error))
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

    with HTTPServer(("127.0.0.1", args.port), JudgeHandler) as server:
        print(f"Local judge ready on port {args.port}", flush=True)
        server.serve_forever()


def is_judgment(content: dict) -> bool:
    return content.get("context_quality") in {"CORRECT_INFO", "INCORRECT_INFO", "INSUFFICIENT_INFO"} and all(
        isinstance(content.get(field), str) for field in ("evidence_text", "reasoning")
    )


if __name__ == "__main__":
    main()
