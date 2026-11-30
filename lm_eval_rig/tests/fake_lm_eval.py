#!/usr/bin/env python3
"""A stand-in for the lm_eval command, so the rig can be tested without a GPU, a model or a network.

Behaviour is chosen with the environment variable FAKE_LM_EVAL_MODE:
    ok        write a results JSON and a samples file like lm-eval does (default)
    fail      print an error and exit 1 (like a model that fails to load)
    nometric  exit 0 but write results without the expected metric
Every invocation appends its --tasks value to $FAKE_LM_EVAL_CALLS (if set), so tests can see what ran.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--tasks"); ap.add_argument("--output_path"); ap.add_argument("--model_args")
ap.add_argument("--limit", type=int)
args, _ = ap.parse_known_args()

if os.environ.get("FAKE_LM_EVAL_CALLS"):
    with open(os.environ["FAKE_LM_EVAL_CALLS"], "a") as f:
        f.write(args.tasks + "\n")

mode = os.environ.get("FAKE_LM_EVAL_MODE", "ok")
if mode == "fail":
    print("OSError: You are trying to access a gated repo.", file=sys.stderr)
    sys.exit(1)

task = args.tasks
n = args.limit or 6
out = Path(args.output_path) / "fake__model"
out.mkdir(parents=True, exist_ok=True)
ts = "2026-11-17T20-00-00.000000"
if task.startswith("tr_"):
    entry = {"chrf,none": 42.0, "chrf_stderr,none": 1.5}
else:
    entry = {"acc,none": 0.5, "acc_stderr,none": 0.02}
if mode == "nometric":
    entry = {"something_else,none": 1.0}
results = {"results": {task: {"alias": task, **entry}}, "n-samples": {task: {"original": n, "effective": n}}}
(out / f"results_{ts}.json").write_text(json.dumps(results))

# Model-specific output so two "models" differ; the prompt (and its hash) is the same for every model.
seed = hashlib.md5(args.model_args.encode()).hexdigest()
with open(out / f"samples_{task}_{ts}.jsonl", "w", encoding="utf-8") as f:
    for i in range(n):
        doc = {"id": f"item_{i}", "eng_Latn": f"sentence {i}", "tam_Taml": f"வாக்கியம் {i}"}
        prompt = f"English sentence: sentence {i}\nTamil sentence:"
        target = doc["tam_Taml"]
        output = f" வாக்கியம் {i}" if (int(seed, 16) + i) % 3 else " தவறு"
        f.write(json.dumps({"doc_id": i, "doc": doc, "target": target, "filtered_resps": [output],
                            "prompt_hash": hashlib.sha256(prompt.encode()).hexdigest()}, ensure_ascii=False) + "\n")
print(f"fake lm_eval: wrote results for {task}")
