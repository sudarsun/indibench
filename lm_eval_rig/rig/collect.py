"""Collect every run into one tidy table: one row per (model, task).

Usage:  python -m rig.collect            -> writes reports/results_long.csv and prints a summary

Reads, for each results/<model>/<task>/:
    status.json      done / error (an error stays an error: value is empty, never 0)
    provenance.json  settings and versions used
    lm_eval_out/**/results_*.json   the scores lm-eval computed

Also provides helpers the report uses: load_samples() (every scored item of a run) and
prompt_consistency() (proves every model saw byte-identical prompts, using lm-eval's prompt hashes).
"""
from __future__ import annotations

import glob
import json
import re
import sys
from pathlib import Path

import pandas as pd

from rig.common import REPORTS_DIR, RESULTS_DIR, load_suites, read_json

NOT_PERCENT = {"chrf", "bleu", "ter"}          # metrics already on a 0-100 scale; everything else is 0-1


def _metric_key(entry: dict, metric: str) -> str | None:
    """Find lm-eval's key for a metric: 'acc' -> 'acc,none'; 'exact_match,strict-match' stays as is."""
    if metric in entry:
        return metric
    for k in entry:
        if k.split(",")[0] == metric and "_stderr" not in k:
            return k
    return None


def scores_from_results(results: dict, task: str, metric: str) -> tuple[float | None, float | None, int | None]:
    """(value, stderr, n) for a task or a task group, on the report's scale (percent or chrF)."""
    entry = results.get("results", {}).get(task) or results.get("groups", {}).get(task)
    if entry is None:
        return None, None, None
    key = _metric_key(entry, metric)
    if key is None:
        return None, None, None
    value = entry[key]
    name, _, filt = key.partition(",")
    se = entry.get(f"{name}_stderr,{filt}" if filt else f"{name}_stderr")
    se = se if isinstance(se, (int, float)) else None           # lm-eval writes "N/A" when it has no stderr
    scale = 1 if name in NOT_PERCENT else 100
    # Item count: a plain task lists itself in n-samples; a group's items are the sum of its subtasks.
    ns = results.get("n-samples", {})
    if task in ns:
        n = ns[task]["effective"]
    else:
        subs = results.get("group_subtasks", {}).get(task, [])
        n = sum(ns[s]["effective"] for s in subs if s in ns) or None
    return value * scale, (se * scale if se is not None else None), n


def collect(results_dir: Path = RESULTS_DIR) -> pd.DataFrame:
    suites, _ = load_suites()
    spec_of = {s.task: s for specs in suites.values() for s in specs}
    rows = []
    for status_path in sorted(results_dir.glob("*/*/status.json")):
        run_dir = status_path.parent
        model, task = run_dir.parent.name, run_dir.name
        status = read_json(status_path)
        prov = read_json(run_dir / "provenance.json") if (run_dir / "provenance.json").exists() else {}
        tinfo = prov.get("task", {})
        spec = spec_of.get(task)
        metric = tinfo.get("metric") or (spec.metric if spec else "acc")
        row = {"model": model, "suite": tinfo.get("suite") or (spec.suite if spec else None), "task": task,
               "metric": metric, "value": None, "stderr": None, "n": None,
               "chance": spec.chance if spec else None, "shots": tinfo.get("shots"),
               "chat_template": tinfo.get("chat_template"), "limit": tinfo.get("limit"),
               "status": status.get("status"),
               "reason": (status.get("reason") or "").splitlines()[0] if status.get("reason") else None,
               "model_revision": (prov.get("model", {}).get("revision_resolved")
                                  or prov.get("model", {}).get("revision_requested")),
               "backend": prov.get("engine", {}).get("backend"), "dtype": prov.get("engine", {}).get("dtype"),
               "duration_s": prov.get("duration_s"), "run_dir": str(run_dir)}
        if status.get("status") == "done" and status.get("results_file"):
            res = read_json(run_dir / status["results_file"])
            v, se, n = scores_from_results(res, task, metric)
            if v is None:     # finished, but the metric we asked for is missing: that is an error, not a zero
                row["status"], row["reason"] = "error", f"metric '{metric}' not found in results"
            row.update(value=v, stderr=se, n=n)
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- per-item data

def load_samples(run_dir: Path) -> list[dict]:
    """Every scored item of one run: id, prompt hash, model output, reference, per-item metrics."""
    out = []
    for f in sorted(glob.glob(str(Path(run_dir) / "lm_eval_out" / "**" / "samples_*.jsonl"), recursive=True)):
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                s = json.loads(line)
                doc = s.get("doc", {})
                resp = s.get("filtered_resps", [None])
                out.append({"id": doc.get("id", s.get("doc_id")), "doc": doc, "prompt_hash": s.get("prompt_hash"),
                            "output": (resp[0] if isinstance(resp, list) and resp else resp),
                            "target": s.get("target"), "file": Path(f).name})
    return out


def subtask_of(sample_file: str) -> str:
    """'samples_include_..._stem_2026-11-17T20-08-21.6.jsonl' -> 'include_..._stem' (groups have one file per subtask)."""
    m = re.match(r"^samples_(.+)_\d{4}-\d{2}-\d{2}T", sample_file)
    return m.group(1) if m else sample_file


def prompt_consistency(results_dir: Path = RESULTS_DIR) -> pd.DataFrame:
    """For each task, check every model saw the same items with the same prompts (same prompt hashes).

    Expected to differ only when the chat template is applied (each model wraps the prompt in its own
    template) — those tasks are reported as 'not comparable by hash' rather than as failures.
    """
    rows = []
    by_task: dict[str, dict[str, dict]] = {}
    for status_path in results_dir.glob("*/*/status.json"):
        run_dir = status_path.parent
        if read_json(status_path).get("status") != "done":
            continue
        prov = read_json(run_dir / "provenance.json")
        key = (run_dir.name, prov["task"].get("limit"))
        hashes = {(subtask_of(s["file"]), str(s["id"])): s["prompt_hash"] for s in load_samples(run_dir)}
        by_task.setdefault(key, {})[run_dir.parent.name] = {"hashes": hashes, "chat": prov["task"].get("chat_template")}
    # limit is None for full runs and a number for smoke runs: sort None first, never compare None with int
    for (task, limit), models in sorted(by_task.items(), key=lambda kv: (kv[0][0], kv[0][1] is not None, kv[0][1] or 0)):
        names = sorted(models)
        chat = any(m["chat"] for m in models.values())
        ref = models[names[0]]["hashes"]
        same = all(models[n]["hashes"] == ref for n in names[1:])
        rows.append({"task": task, "limit": limit, "models": len(names), "items": len(ref),
                     "identical_prompts": None if chat else same,
                     "note": "chat template: prompts differ by design" if chat else ("" if same else "MISMATCH")})
    return pd.DataFrame(rows)


def main() -> int:
    df = collect()
    if df.empty:
        print(f"no runs found under {RESULTS_DIR}")
        return 1
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORTS_DIR / "results_long.csv"
    df.to_csv(out, index=False)
    pd.set_option("display.width", 200)
    show = df[["model", "task", "metric", "value", "stderr", "n", "status"]].copy()
    print(show.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    errors = df[df.status != "done"]
    if len(errors):
        print(f"\n{len(errors)} run(s) not done:")
        for _, r in errors.iterrows():
            print(f"  {r.model} / {r.task}: {r.reason}")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
