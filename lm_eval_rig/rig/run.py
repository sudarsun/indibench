"""Run the benchmark suites: one lm-eval invocation per (model, task), resumable, with provenance.

Usage (from the tamil-rig folder):
    python -m rig.run --dry-run                                   # print every command, run nothing
    python -m rig.run --models dhir-5b --suites tamil_knowledge   # run one model on one suite
    python -m rig.run --models qwen2.5-1.5b-instruct --suites tamil_knowledge --limit 50   # smoke test
    python -m rig.run --list-jobs ...  /  --job-index N ...       # for SLURM arrays (one job per task)

What one job does:
    1. skip if results/<model>/<task>/status.json says "done" (resume), unless --force
    2. check our task's data files exist (else: recorded as an error, not run)
    3. render our task YAMLs into the run directory (so the run records what it used)
    4. build and run the lm_eval command, logging everything to log.txt
    5. write provenance.json (model, data, settings, versions, GPU) and status.json (done / error)

Why one invocation per task rather than one per suite: a failure in one task is isolated and
recorded as that task's error; resume works per task. The cost is reloading the model per task
(seconds for 2-5B models).
"""
from __future__ import annotations

import argparse
import glob
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

from rig.common import (DATA_DIR, RESULTS_DIR, Job, custom_task_index, data_files_of, environment,
                        load_models, load_suites, local_model_fingerprint, read_json, render_tasks,
                        sha256_file, write_json)


# ----------------------------------------------------------------------------- planning

def plan_jobs(models: dict, suites: dict, model_names: list[str] | None, suite_names: list[str] | None,
              task_names: list[str] | None = None, limit_override: int | None = None) -> list[Job]:
    """Every (model, task) pair selected on the command line, in a stable order."""
    model_names = model_names or list(models)
    suite_names = suite_names or list(suites)
    for m in model_names:
        if m not in models:
            raise SystemExit(f"unknown model '{m}'; known: {', '.join(models)}")
    for s in suite_names:
        if s not in suites:
            raise SystemExit(f"unknown suite '{s}'; known: {', '.join(suites)}")
    jobs = []
    for m in model_names:
        for s in suite_names:
            for spec in suites[s]:
                if task_names and spec.task not in task_names:
                    continue
                job = Job(model=m, model_cfg=models[m], spec=spec)
                if limit_override is not None:
                    job.extra["limit"] = limit_override
                jobs.append(job)
    return jobs


def effective_limit(job: Job) -> int | None:
    return job.extra.get("limit", job.spec.limit)


# ----------------------------------------------------------------------------- the command

def model_args(cfg: dict) -> str:
    """The --model_args string. Revision only for Hub models; a local folder has no revision."""
    parts = [f"pretrained={cfg['path']}", f"dtype={cfg.get('dtype', 'bfloat16')}"]
    if cfg.get("revision") and not Path(cfg["path"]).exists():
        parts.append(f"revision={cfg['revision']}")
    if cfg.get("trust_remote_code"):
        parts.append("trust_remote_code=True")
    if cfg.get("backend") == "vllm":
        parts.append(f"gpu_memory_utilization={cfg.get('gpu_memory_utilization', 0.85)}")
    return ",".join(parts)


def build_command(job: Job, lm_eval_bin: list[str], include_path: Path | None, seed: str,
                  device: str | None = None, batch_size: str | None = None) -> list[str]:
    cfg, spec = job.model_cfg, job.spec
    cmd = list(lm_eval_bin) + [
        "--model", cfg.get("backend", "hf"),
        "--model_args", model_args(cfg),
        "--tasks", spec.task,
        "--batch_size", str(batch_size or cfg.get("batch_size", 16)),
        "--output_path", str(job.run_dir / "lm_eval_out"),
        "--log_samples",                       # keep every prompt and output (principle: raw outputs kept)
        "--seed", seed,
    ]
    if spec.shots is not None:
        cmd += ["--num_fewshot", str(spec.shots)]
    if spec.chat:
        cmd += ["--apply_chat_template"]
        if spec.shots:
            cmd += ["--fewshot_as_multiturn"]
    limit = effective_limit(job)
    if limit is not None:
        cmd += ["--limit", str(limit)]
    if include_path is not None:
        cmd += ["--include_path", str(include_path)]
    if device:
        cmd += ["--device", device]
    return cmd


# ----------------------------------------------------------------------------- status / resume

def find_results_file(run_dir: Path) -> Path | None:
    hits = sorted(glob.glob(str(run_dir / "lm_eval_out" / "**" / "results_*.json"), recursive=True))
    return Path(hits[-1]) if hits else None


def is_done(run_dir: Path, limit: int | None = None) -> bool:
    """Finished with the same item limit as now. A smoke-test result (--limit 20) never counts as a full run."""
    status, prov = run_dir / "status.json", run_dir / "provenance.json"
    if not (status.exists() and read_json(status).get("status") == "done" and find_results_file(run_dir) is not None):
        return False
    done_limit = read_json(prov).get("task", {}).get("limit") if prov.exists() else None
    return done_limit == limit


def model_provenance(cfg: dict) -> dict:
    """Which exact weights: commit SHA for Hub models, file fingerprints for local folders."""
    prov = {"path": cfg["path"], "revision_requested": cfg.get("revision")}
    p = Path(cfg["path"])
    if p.exists():
        prov["local_fingerprint"] = local_model_fingerprint(p)
    else:
        try:
            from huggingface_hub import HfApi
            prov["revision_resolved"] = HfApi().model_info(cfg["path"], revision=cfg.get("revision")).sha
        except Exception as e:                                  # offline or gated: record why
            prov["revision_resolved"] = f"unresolved ({type(e).__name__})"
    return prov


# ----------------------------------------------------------------------------- one job

def run_job(job: Job, lm_eval_bin: list[str], seed: str, force: bool = False, dry_run: bool = False,
            device: str | None = None, batch_size: str | None = None, data_dir: Path = DATA_DIR) -> dict:
    run_dir, spec = job.run_dir, job.spec
    custom = custom_task_index()
    is_custom = spec.task in custom

    if dry_run:
        cmd = build_command(job, lm_eval_bin, run_dir / "tasks_used" if is_custom else None, seed, device, batch_size)
        print(shlex.join(cmd))
        return {"status": "dry-run"}

    if is_done(run_dir, effective_limit(job)) and not force:
        print(f"[skip] {job.model} / {spec.task}: already done")
        return {"status": "skipped"}

    if run_dir.exists():
        shutil.rmtree(run_dir)            # a previous failed or forced run: start clean
    run_dir.mkdir(parents=True)

    prov = {"model_name": job.model, "model": model_provenance(job.model_cfg),
            "task": {"suite": spec.suite, "name": spec.task, "ours": is_custom, "metric": spec.metric,
                     "shots": spec.shots, "chat_template": spec.chat, "limit": effective_limit(job), "seed": seed},
            "engine": {"backend": job.model_cfg.get("backend", "hf"), "dtype": job.model_cfg.get("dtype"),
                       "batch_size": batch_size or job.model_cfg.get("batch_size")},
            "environment": environment()}

    include_path = None
    if is_custom:
        missing = [f for f in data_files_of(custom[spec.task]) if not (data_dir / f).exists()]
        if missing:
            return _finish(run_dir, prov, "error", reason=f"data not prepared: {missing}; run python -m rig.prepare_data")
        include_path = run_dir / "tasks_used"
        render_tasks(include_path, data_dir=data_dir)
        prov["task"]["yaml_sha256"] = sha256_file(custom[spec.task])
        manifest = data_dir / "MANIFEST.json"
        prov["data_manifest"] = read_json(manifest) if manifest.exists() else None

    cmd = build_command(job, lm_eval_bin, include_path, seed, device, batch_size)
    prov["command"] = shlex.join(cmd)
    (run_dir / "command.txt").write_text(prov["command"] + "\n", encoding="utf-8")
    print(f"[run]  {job.model} / {spec.task}")

    t0 = time.time()
    with open(run_dir / "log.txt", "w", encoding="utf-8") as log:
        try:
            p = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, text=True)
            code = p.returncode
        except FileNotFoundError as e:
            code, prov["launch_error"] = 127, str(e)
    prov["duration_s"] = round(time.time() - t0, 1)
    prov["exit_code"] = code

    results = find_results_file(run_dir)
    if code == 0 and results is not None:
        return _finish(run_dir, prov, "done", results_file=str(results.relative_to(run_dir)))
    tail = (run_dir / "log.txt").read_text(encoding="utf-8", errors="replace").splitlines()[-15:]
    reason = f"exit code {code}" + ("" if results else "; no results file") + "\n" + "\n".join(tail)
    return _finish(run_dir, prov, "error", reason=reason)


def _finish(run_dir: Path, prov: dict, status: str, reason: str | None = None, results_file: str | None = None) -> dict:
    """Write provenance.json and status.json. An error is always written as an error."""
    write_json(run_dir / "provenance.json", prov)
    st = {"status": status, "reason": reason, "results_file": results_file,
          "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    write_json(run_dir / "status.json", st)
    msg = f"[{status}] {prov['model_name']} / {prov['task']['name']}"
    if status == "error":
        msg += f" — {reason.splitlines()[0] if reason else ''} (see {run_dir / 'log.txt'})"
    elif "duration_s" in prov:
        msg += f" ({prov['duration_s']}s)"
    print(msg)
    return st


# ----------------------------------------------------------------------------- CLI

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="*", help="model names from config/models.yaml (default: all)")
    ap.add_argument("--suites", nargs="*", help="suite names from config/suites.yaml (default: all)")
    ap.add_argument("--tasks", nargs="*", help="restrict to these task names")
    ap.add_argument("--limit", type=int, help="override: first N items of every task (smoke tests; marked in reports)")
    ap.add_argument("--device", help="lm-eval --device (e.g. cuda:0, cpu)")
    ap.add_argument("--batch-size", help="override batch size for every model (e.g. 4, auto)")
    ap.add_argument("--dtype", help="override precision for EVERY model (e.g. float32 on a T4); never per model")
    ap.add_argument("--force", action="store_true", help="re-run jobs even if already done")
    ap.add_argument("--dry-run", action="store_true", help="print the lm_eval commands; run nothing")
    ap.add_argument("--list-jobs", action="store_true", help="print the numbered job list (for SLURM arrays)")
    ap.add_argument("--job-index", type=int, help="run only job number N from --list-jobs")
    ap.add_argument("--lm-eval-bin", default=None, help="lm_eval executable (default: lm_eval on PATH)")
    args = ap.parse_args(argv)

    models = load_models()
    if args.dtype:                                  # one precision for the whole comparison (idea 7)
        models = {name: {**cfg, "dtype": args.dtype} for name, cfg in models.items()}
    suites, seed = load_suites()
    jobs = plan_jobs(models, suites, args.models, args.suites, args.tasks, args.limit)

    if args.list_jobs:
        for i, j in enumerate(jobs):
            print(f"{i}\t{j.model}\t{j.spec.suite}\t{j.spec.task}")
        return 0
    if args.job_index is not None:
        jobs = [jobs[args.job_index]]

    # --lm-eval-bin may be a full command ("python tests/fake_lm_eval.py") — tests use this to fake lm-eval.
    lm_eval_bin = (shlex.split(args.lm_eval_bin, posix=(os.name != "nt")) if args.lm_eval_bin
                   else [shutil.which("lm_eval") or "lm_eval"])
    statuses = [run_job(j, lm_eval_bin, seed, args.force, args.dry_run, args.device, args.batch_size) for j in jobs]

    if not args.dry_run:
        n = {s: sum(1 for st in statuses if st["status"] == s) for s in ("done", "skipped", "error")}
        print(f"\n{len(jobs)} jobs: {n['done']} done, {n['skipped']} skipped (already done), {n['error']} errors")
        return 1 if n["error"] else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
