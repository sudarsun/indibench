"""Shared test fixtures.

`rig_env` builds a throw-away rig workspace (config, data, results, reports in a temp folder) and returns
a function that runs any rig command (`python -m rig.run ...`) inside it, with the fake lm_eval.
The real config/ and tasks/ files are used, so the tests check the configuration you will actually run.
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
FAKE = Path(__file__).resolve().parent / "fake_lm_eval.py"


def write_translation_data(data_dir: Path, sizes=None):
    """Tiny but well-formed versions of the four translation data files."""
    sizes = sizes or {"flores_dev.jsonl": 12, "flores_devtest.jsonl": 6, "in22conv_test.jsonl": 6, "in22gen_test.jsonl": 6}
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, n in sizes.items():
        prefix = name.split(".")[0]
        with open(data_dir / name, "w", encoding="utf-8") as f:
            for i in range(n):     # text includes the file name, so dev and test sentences never coincide
                f.write(json.dumps({"id": f"{prefix}_{i}", "eng_Latn": f"{prefix} sentence {i}.",
                                    "tam_Taml": f"{prefix} வாக்கியம் {i}."}, ensure_ascii=False) + "\n")


@pytest.fixture
def rig_env(tmp_path):
    cfg = tmp_path / "config"
    shutil.copytree(ROOT / "config", cfg)
    # Two cheap fake models instead of the real list.
    (cfg / "models.yaml").write_text(yaml.safe_dump({
        "defaults": {"backend": "hf", "dtype": "bfloat16", "batch_size": 4},
        "models": {"model-a": {"path": "org/model-a", "revision": "abc123"},
                   "model-b": {"path": "org/model-b"}}}))
    (cfg / "report.yaml").write_text(yaml.safe_dump({"bootstrap": {"resamples": 50, "seed": 0, "pairs": [["model-a", "model-b"]]},
                                                     "worst_items_per_task": 2}))
    env = dict(os.environ, RIG_CONFIG_DIR=str(cfg), RIG_DATA_DIR=str(tmp_path / "data"),
               RIG_RESULTS_DIR=str(tmp_path / "results"), RIG_REPORTS_DIR=str(tmp_path / "reports"),
               FAKE_LM_EVAL_CALLS=str(tmp_path / "calls.txt"), HF_HUB_OFFLINE="1", PYTHONPATH=str(ROOT))

    def run(*args, mode="ok"):
        e = dict(env, FAKE_LM_EVAL_MODE=mode)
        cmd = [sys.executable, "-m", *args]
        if args[0] == "rig.run":
            cmd += ["--lm-eval-bin", f'"{sys.executable}" "{FAKE}"']
        return subprocess.run(cmd, cwd=ROOT, env=e, capture_output=True, text=True)

    run.tmp = tmp_path
    run.calls = lambda: (tmp_path / "calls.txt").read_text().split() if (tmp_path / "calls.txt").exists() else []
    return run
