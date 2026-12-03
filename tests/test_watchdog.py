"""Run observability: run.log, heartbeat, stall stack dumps, sympy time limit, HF token progress."""
import logging
import os
import time

import pytest

from indibench.watchdog import Watchdog, activity, add_file_logging, thread_stacks


def test_heartbeat_and_stall_dump(tmp_path, caplog):
    log_path = str(tmp_path / "run.log")
    caplog.set_level(logging.INFO, logger="indibench")
    dog = Watchdog(log_path, heartbeat=0.3, stall_timeout=0.8).start()
    try:
        activity.set_task("math500", 10)
        with activity.step("generate", "batch 1: 4 prompts, max_new_tokens 2048"):
            activity.tokens(37, 2048)
            time.sleep(2.0)                                  # no progress -> heartbeat + stall dump
    finally:
        dog.stop()
        activity.task = ""
    msgs = " ".join(r.getMessage() for r in caplog.records)
    assert "still working [math500] generate: batch 1" in msgs and "37/2048 tokens" in msgs
    assert "No progress for" in msgs
    text = open(log_path, encoding="utf-8").read()
    assert "test_heartbeat_and_stall_dump" in text            # the stack shows the stuck frame
    assert "Thread" in text or "thread" in text


def test_thread_stacks_names_threads():
    assert "MainThread" in thread_stacks()


def test_run_writes_run_log(tmp_path, fixture_dir):
    from indibench.config import load_config
    from indibench.runner import Evaluator

    cfg = load_config(None, {"model.backend": "dummy", "run.tasks": ["local_mcq_ta"], "run.limit": 3,
                             "run.task_files": [str(fixture_dir / "tasks.yaml")], "run.output_dir": str(tmp_path)}, [])
    ev = Evaluator(cfg)
    ev.run()
    text = open(os.path.join(ev.run_dir, "run.log"), encoding="utf-8").read()
    assert "indibench PID" in text and "generate started: batch 1" in text and "local_mcq_ta" in text


def test_sympy_check_cannot_hang():
    from indibench.tasks import reasoning as R

    t = time.time()
    assert R.math_equal("x^2-1", "(x-1)(x+1)")             # still works
    assert not R.math_equal("2^{2^{2^{2^{100}}}}", "5")      # used to hang forever
    assert time.time() - t < R.SYMPY_TIMEOUT + 30
    assert not R._sympy_equal("__import__('os').system('true')", "0")   # never evaluated


def test_hf_reports_tokens_while_generating(tiny_llava):
    from indibench.config import GenerationConfig, ModelConfig
    from indibench.models.base import Request
    from indibench.models.hf import HFModel

    m = HFModel(ModelConfig(backend="hf", name_or_path=tiny_llava, dtype="float32", device_map="cpu"))
    seen = []
    orig = activity.tokens
    activity.tokens = lambda n, budget=None: seen.append((n, budget))
    try:
        m.generate([Request(messages=[{"role": "user", "content": [{"type": "text", "text": "A B"}]}],
                            max_new_tokens=5)], GenerationConfig())
    finally:
        activity.tokens = orig
    assert seen and seen[-1][1] == 5 and 1 <= seen[-1][0] <= 5   # may stop early at EOS
