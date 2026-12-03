"""Descriptive output names, resume keeps timings, model-change guard, GPU memory pre-flight, OOM abort."""
import json
import os

import pytest

from indibench.config import load_config
from indibench.runner import Evaluator, RunConflict


def _cfg(fixture_dir, tmp_path, **kv):
    base = {"model.backend": "dummy", "model.name_or_path": "org/model-a", "run.tasks": ["local_mcq_ta"],
            "run.limit": 4, "run.task_files": [str(fixture_dir / "tasks.yaml")], "run.output_dir": str(tmp_path),
            "run.run_name": "same", "run.pdf": False}
    base.update(kv)
    return load_config(None, base, [])


# ------------------------------------------------------------------ file names
def test_output_names():
    from indibench.summary import output_basename

    a = {"model": {"name": "Qwen/Qwen2.5-VL-7B-Instruct"}}
    b = {"model": {"name": "google/gemma-3-12b-it"}}
    assert output_basename("executive_summary", a) == "executive_summary__Qwen2.5-VL-7B-Instruct"
    assert output_basename("detailed_report", a, b) == \
        "detailed_report_comparison__Qwen2.5-VL-7B-Instruct__vs__gemma-3-12b-it"
    assert output_basename("executive_summary", a, a, "run-2026-11") == \
        "executive_summary_comparison__Qwen2.5-VL-7B-Instruct__vs__run-2026-11"


def test_run_writes_named_summary(fixture_dir, tmp_path):
    ev = Evaluator(_cfg(fixture_dir, tmp_path))
    ev.run()
    names = os.listdir(ev.run_dir)
    assert any(n.startswith("executive_summary__") and n.endswith(".html") for n in names)
    assert "executive_summary.html" not in names


# ------------------------------------------------------------------ resume
def test_resume_keeps_time_of_finished_tasks(fixture_dir, tmp_path):
    ev = Evaluator(_cfg(fixture_dir, tmp_path))
    first = ev.run()["results"]["local_mcq_ta"]["timing"]
    path = os.path.join(ev.run_dir, "results.json")
    data = json.load(open(path))
    data["results"]["local_mcq_ta"]["timing"]["seconds"] = 1234.5      # pretend it took long
    json.dump(data, open(path, "w"))
    again = Evaluator(_cfg(fixture_dir, tmp_path)).run()
    t = again["results"]["local_mcq_ta"]["timing"]
    assert t["seconds"] == 1234.5 and t["retained_from_earlier_run"]
    assert len(again["sessions"]) == 2 and again["total_s"] >= sum(s["elapsed_s"] for s in again["sessions"])
    assert first["load_s"] == t["load_s"]


def test_resume_adds_time_for_partly_done_task(fixture_dir, tmp_path):
    ev = Evaluator(_cfg(fixture_dir, tmp_path, **{"run.limit": 2, "run.sampling": "first"}))
    ev.run()
    path = os.path.join(ev.run_dir, "results.json")
    data = json.load(open(path))
    data["results"]["local_mcq_ta"]["timing"]["seconds"] = 100.0
    json.dump(data, open(path, "w"))
    res = Evaluator(_cfg(fixture_dir, tmp_path, **{"run.limit": 4, "run.sampling": "first"})).run()
    t = res["results"]["local_mcq_ta"]["timing"]
    assert t["resumed"] and t["seconds"] >= 100.0 and t["this_session_s"] < 100


def test_results_of_other_tasks_are_kept(fixture_dir, tmp_path):
    Evaluator(_cfg(fixture_dir, tmp_path)).run()
    res = Evaluator(_cfg(fixture_dir, tmp_path, **{"run.tasks": ["local_vqa_xl_ta"]})).run()
    assert set(res["results"]) == {"local_mcq_ta", "local_vqa_xl_ta"}


def test_different_model_is_refused(fixture_dir, tmp_path):
    Evaluator(_cfg(fixture_dir, tmp_path)).run()
    with pytest.raises(RunConflict, match="model-a.*model-b"):
        Evaluator(_cfg(fixture_dir, tmp_path, **{"model.name_or_path": "org/model-b"})).run()
    with pytest.raises(RunConflict, match="quantization"):
        Evaluator(_cfg(fixture_dir, tmp_path, **{"model.quantization": "4bit"})).run()
    res = Evaluator(_cfg(fixture_dir, tmp_path, **{"model.name_or_path": "org/model-b",
                                                   "run.allow_model_change": True})).run()
    assert res["model"]["name"].endswith("model-b") or res["config"]["model"]["name_or_path"] == "org/model-b"


def test_cli_exit_codes(fixture_dir, tmp_path):
    from indibench.cli import main

    args = ["run", "-b", "dummy", "-m", "org/model-a", "-t", "local_mcq_ta", "--task-file",
            str(fixture_dir / "tasks.yaml"), "-n", "2", "-o", str(tmp_path), "--run-name", "x", "--no-pdf"]
    with pytest.raises(SystemExit) as ex:
        main(args)
    assert ex.value.code == 0
    args[args.index("org/model-a")] = "org/model-b"
    with pytest.raises(SystemExit) as ex:
        main(args)
    assert ex.value.code == 4


# ------------------------------------------------------------------ memory pre-flight
@pytest.fixture
def gpu24(monkeypatch):
    from indibench import memory_fit as mf
    from indibench.hardware import GPUInfo

    g = GPUInfo("NVIDIA GeForce RTX 4090", (8, 9), 24.0, 1)
    monkeypatch.setattr("indibench.hardware.detect_gpus", lambda: [g])
    monkeypatch.setattr(mf, "_free_gb", lambda n: [(23.5, 24.0)])
    monkeypatch.setattr(mf, "_hub_quantized", lambda ck, avail, extra, prefix="": [
        f"{prefix}✓ -m org/model-14B-AWQ  (AWQ 4-bit, ~10 GB)"])
    monkeypatch.setattr(mf, "_gpu", lambda: g)
    return g


def _ck(params_b, **kw):
    from indibench.memory_fit import Checkpoint

    return Checkpoint("org/model-14B", params=params_b * 1e9, stored_bytes=params_b * 2e9,
                      config={"num_hidden_layers": 48, "num_attention_heads": 40, "num_key_value_heads": 8,
                              "hidden_size": 5120}, source="test", **kw)


def test_fit_check_hf_suggests_bitsandbytes(gpu24, monkeypatch):
    from indibench import memory_fit as mf

    monkeypatch.setattr(mf, "inspect_checkpoint", lambda name, revision=None: _ck(14))
    cfg = load_config(None, {"model.backend": "hf", "model.name_or_path": "org/model-14B"}, [])
    fit = mf.check(cfg)
    assert fit.verdict == "no" and fit.weights_gb == pytest.approx(28)
    text = fit.message(cfg)
    assert "✓ --quantization 8bit" in text and "✓ --quantization 4bit" in text and "--max-gpu-memory" in text
    cfg.model.quantization = "4bit"
    assert mf.check(cfg).verdict in ("ok", "tight")


def test_fit_check_vllm_suggests_fp8_awq_and_context(gpu24, monkeypatch):
    from indibench import memory_fit as mf

    monkeypatch.setattr(mf, "inspect_checkpoint", lambda name, revision=None: _ck(14))
    cfg = load_config(None, {"model.backend": "vllm", "model.name_or_path": "org/model-14B"}, [])
    text = mf.check(cfg).message(cfg)
    assert "--quantization fp8" in text and "native FP8" in text and "model-14B-AWQ" in text
    # weights fit, only the KV cache for a long context does not -> suggest a shorter max-model-len
    monkeypatch.setattr(mf, "inspect_checkpoint", lambda name, revision=None: _ck(7))
    cfg = load_config(None, {"model.backend": "vllm", "model.name_or_path": "org/model-7B",
                             "model.max_model_len": 131072}, [])
    fit = mf.check(cfg)
    assert fit.verdict == "no" and "--max-model-len" in fit.message(cfg)


def test_kv_and_prequantized_sizes():
    from indibench.memory_fit import Checkpoint, kv_bytes_per_token, weights_gb

    assert kv_bytes_per_token({"num_hidden_layers": 32, "num_attention_heads": 32, "num_key_value_heads": 8,
                               "hidden_size": 4096}) == 2 * 32 * 8 * 128 * 2
    ck = Checkpoint("x", params=14e9, stored_bytes=9.5e9, prequantized="awq")
    assert weights_gb(ck, "bfloat16", None, "vllm") == pytest.approx(9.5)


def test_runner_stops_before_loading(fixture_dir, tmp_path, monkeypatch):
    from indibench import memory_fit as mf
    from indibench.memory_fit import FitResult, ModelDoesNotFit

    monkeypatch.setattr(mf, "check", lambda cfg, gpus=None: FitResult("no", 40, 23, 38, "Needs ~40 GB", ["✓ x"]))
    monkeypatch.setattr("indibench.runner.load_model", lambda c: pytest.fail("must not load"))
    monkeypatch.setattr("indibench.hardware.harden_config", lambda cfg: [])
    cfg = _cfg(fixture_dir, tmp_path, **{"model.backend": "hf", "run.run_name": "fit"})
    with pytest.raises(ModelDoesNotFit, match="does not fit"):
        Evaluator(cfg).run()


def test_oom_during_a_task_stops_the_run(fixture_dir, tmp_path, monkeypatch):
    from indibench.models.dummy import DummyModel

    def boom(self, requests, gen):
        raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
    monkeypatch.setattr(DummyModel, "generate", boom)
    cfg = _cfg(fixture_dir, tmp_path, **{"run.tasks": ["local_mcq_ta", "local_vqa_xl_ta"], "run.run_name": "oom"})
    res = Evaluator(cfg).run()
    assert res["aborted"] and "Ran out of GPU memory while running local_mcq_ta" in res["aborted"]
    assert "out of GPU memory" in res["results"]["local_mcq_ta"]["error"]
    assert "local_vqa_xl_ta" not in res["results"]
