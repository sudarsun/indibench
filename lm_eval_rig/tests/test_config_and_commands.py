"""The configuration files are consistent, and the lm_eval commands are built correctly."""
from pathlib import Path

import pytest
import yaml

from rig.common import Job, TaskSpec, custom_task_index, data_files_of, load_models, load_suites, render_tasks
from rig.run import build_command, model_args, plan_jobs

ROOT = Path(__file__).resolve().parent.parent
BIN = ["lm_eval"]


# ----------------------------------------------------------------------------- config consistency

def test_every_rig_task_in_suites_has_a_yaml():
    suites, _ = load_suites(ROOT / "config" / "suites.yaml")
    ours = custom_task_index(ROOT / "tasks")
    for specs in suites.values():
        for s in specs:
            if s.task.startswith("tr_"):
                assert s.task in ours, f"{s.task} listed in suites.yaml but no YAML in tasks/"


def test_our_task_yamls_parse_and_use_the_data_placeholder():
    for name, path in custom_task_index(ROOT / "tasks").items():
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert cfg["task"] == name
        assert cfg["fewshot_split"] == "dev" and "flores_dev.jsonl" in data_files_of(path), \
            "demonstrations must come from FLORES dev, never from the test file"


def test_render_replaces_placeholder(tmp_path):
    out = render_tasks(tmp_path / "rendered", data_dir=tmp_path / "data", tasks_dir=ROOT / "tasks")
    assert out and all("__DATA_DIR__" not in p.read_text(encoding="utf-8") for p in out)


def test_bootstrap_pairs_name_real_models():
    models = load_models(ROOT / "config" / "models.yaml")
    report = yaml.safe_load((ROOT / "config" / "report.yaml").read_text())
    for a, b in report["bootstrap"]["pairs"]:
        assert a in models and b in models


def test_one_backend_and_dtype_for_all_models():
    models = load_models(ROOT / "config" / "models.yaml")
    assert len({(m["backend"], m["dtype"]) for m in models.values()}) == 1, \
        "every model in a comparison must use the same engine and precision"


# ----------------------------------------------------------------------------- commands

def job(task="belebele_tam_Taml", shots=5, chat=False, limit=None, **cfg):
    model_cfg = {"path": "org/m", "dtype": "bfloat16", "batch_size": 8, "backend": "hf", **cfg}
    return Job(model="m", model_cfg=model_cfg, spec=TaskSpec(suite="s", task=task, shots=shots, chat=chat, limit=limit))


def test_command_has_the_required_flags():
    cmd = build_command(job(), BIN, None, "0,1234,1234,1234")
    for flag in ["--log_samples", "--seed", "--num_fewshot", "--output_path", "--tasks"]:
        assert flag in cmd
    assert cmd[cmd.index("--num_fewshot") + 1] == "5"
    assert "--apply_chat_template" not in cmd and "--limit" not in cmd


def test_chat_template_flags():
    cmd = build_command(job(chat=True, shots=5), BIN, None, "0")
    assert "--apply_chat_template" in cmd and "--fewshot_as_multiturn" in cmd
    cmd0 = build_command(job(chat=True, shots=0), BIN, None, "0")
    assert "--apply_chat_template" in cmd0 and "--fewshot_as_multiturn" not in cmd0


def test_limit_and_include_path():
    cmd = build_command(job(limit=50), BIN, Path("/x/tasks_used"), "0")
    assert cmd[cmd.index("--limit") + 1] == "50"
    assert cmd[cmd.index("--include_path") + 1] == "/x/tasks_used"


def test_revision_pinned_for_hub_models_only(tmp_path):
    assert "revision=abc" in model_args({"path": "org/m", "revision": "abc"})
    assert "revision=" not in model_args({"path": str(tmp_path), "revision": "abc"})  # local folder


def test_vllm_backend():
    cmd = build_command(job(backend="vllm"), BIN, None, "0")
    assert cmd[cmd.index("--model") + 1] == "vllm"


def test_plan_jobs_order_limit_and_unknown_names():
    models = {"a": {"path": "org/a"}, "b": {"path": "org/b"}}
    suites = {"s": [TaskSpec("s", "t1"), TaskSpec("s", "t2")]}
    jobs = plan_jobs(models, suites, None, None, limit_override=5)
    assert [(j.model, j.spec.task) for j in jobs] == [("a", "t1"), ("a", "t2"), ("b", "t1"), ("b", "t2")]
    assert all(j.extra["limit"] == 5 for j in jobs)
    with pytest.raises(SystemExit):
        plan_jobs(models, suites, ["nope"], None)
