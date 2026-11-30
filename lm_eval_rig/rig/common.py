"""Shared helpers: paths, config loading, task rendering, hashing, environment capture.

Nothing here talks to a GPU. Everything that run.py, collect.py and report.py need to agree on
(where files live, what a job is, how a run directory is named) is defined once, here.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent          # the tamil-rig/ folder
# Each location can be moved with an environment variable, e.g. RIG_RESULTS_DIR=/shared/scratch/results
# on a cluster where every job writes to shared storage. Tests use this to work in a temporary folder.
CONFIG_DIR = Path(os.environ.get("RIG_CONFIG_DIR", ROOT / "config"))
TASKS_DIR = Path(os.environ.get("RIG_TASKS_DIR", ROOT / "tasks"))
DATA_DIR = Path(os.environ.get("RIG_DATA_DIR", ROOT / "data"))
RESULTS_DIR = Path(os.environ.get("RIG_RESULTS_DIR", ROOT / "results"))
REPORTS_DIR = Path(os.environ.get("RIG_REPORTS_DIR", ROOT / "reports"))
DATA_PLACEHOLDER = "__DATA_DIR__"


# ----------------------------------------------------------------------------- config

def load_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_models(path: Path = CONFIG_DIR / "models.yaml") -> dict[str, dict]:
    """name -> model settings, with `defaults` merged in (a model's own keys win)."""
    cfg = load_yaml(path)
    defaults = cfg.get("defaults", {})
    return {name: {**defaults, **(m or {})} for name, m in cfg["models"].items()}


@dataclass
class TaskSpec:
    """One task inside one suite, with its settings (see config/suites.yaml)."""
    suite: str
    task: str
    shots: int | None = None
    metric: str = "acc"
    chance: float | None = None
    chat: bool = False
    limit: int | None = None


def load_suites(path: Path = CONFIG_DIR / "suites.yaml") -> tuple[dict[str, list[TaskSpec]], str]:
    """Returns ({suite: [TaskSpec, ...]}, seed string)."""
    cfg = load_yaml(path)
    suites = {}
    for suite, entries in cfg["suites"].items():
        suites[suite] = [TaskSpec(suite=suite, **e) for e in entries]
    return suites, str(cfg.get("seed", "0,1234,1234,1234"))


# ----------------------------------------------------------------------------- jobs

@dataclass
class Job:
    """One unit of work = one model on one task. Each job gets its own run directory."""
    model: str
    model_cfg: dict
    spec: TaskSpec
    extra: dict = field(default_factory=dict)

    @property
    def run_dir(self) -> Path:
        return RESULTS_DIR / self.model / self.spec.task


def safe_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s)


# ----------------------------------------------------------------------------- our task files

def custom_task_index(tasks_dir: Path = TASKS_DIR) -> dict[str, Path]:
    """task name -> YAML file, for every task defined in tasks/ (our own tasks)."""
    index = {}
    for p in sorted(tasks_dir.rglob("*.yaml")):
        m = re.search(r"^task:\s*(\S+)\s*$", p.read_text(encoding="utf-8"), re.M)
        if m:
            index[m.group(1)] = p
    return index


def render_tasks(dst: Path, data_dir: Path = DATA_DIR, tasks_dir: Path = TASKS_DIR) -> list[Path]:
    """Copy our task YAMLs into `dst`, replacing __DATA_DIR__ with the absolute data path.

    The rendered copy is kept inside the run directory, so every run records exactly
    which task definitions it used (provenance), and lm-eval reads them via --include_path.
    """
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    out = []
    for src in sorted(tasks_dir.rglob("*.yaml")):
        text = src.read_text(encoding="utf-8").replace(DATA_PLACEHOLDER, str(data_dir.resolve()))
        target = dst / src.relative_to(tasks_dir)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        out.append(target)
    return out


def data_files_of(task_yaml: Path) -> list[str]:
    """File names under __DATA_DIR__ that a task needs (so run.py can check they exist first)."""
    return re.findall(re.escape(DATA_PLACEHOLDER) + r"/([^\s'\"]+)", task_yaml.read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------- hashing / provenance

def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def local_model_fingerprint(path: Path) -> dict:
    """For a local model folder: hashes of config/tokenizer files and sizes of weight files.

    Weight files are recorded by size only (hashing 10 GB takes minutes); config and tokenizer
    files are small and fully hashed. Enough to tell two downloads apart.
    """
    small = ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
             "special_tokens_map.json", "tokenizer.model", "chat_template.jinja"]
    fp = {"files_sha256": {}, "weights_bytes": {}}
    for name in small:
        p = path / name
        if p.exists():
            fp["files_sha256"][name] = sha256_file(p)
    for p in sorted(path.glob("*.safetensors")) + sorted(path.glob("*.bin")):
        fp["weights_bytes"][p.name] = p.stat().st_size
    return fp


def package_versions(names=("lm_eval", "transformers", "torch", "datasets", "sacrebleu", "vllm", "accelerate")) -> dict:
    out = {}
    for n in names:
        try:
            out[n] = metadata.version(n.replace("_", "-")) if n == "lm_eval" else metadata.version(n)
        except metadata.PackageNotFoundError:
            out[n] = None
    return out


def gpu_info() -> list[str]:
    if not shutil.which("nvidia-smi"):
        return []
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=20)
        return [l.strip() for l in r.stdout.splitlines() if l.strip()]
    except Exception:
        return []


def environment() -> dict:
    return {"python": platform.python_version(), "platform": platform.platform(),
            "packages": package_versions(), "gpus": gpu_info()}


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)        # atomic: a crash never leaves a half-written status file


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))
