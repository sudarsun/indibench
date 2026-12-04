"""The whole rig (run -> collect -> report) with a fake lm_eval: errors, resume, missing data, smoke tests."""
import shutil

import pandas as pd

from tests.conftest import write_translation_data


def test_full_pipeline_produces_a_report(rig_env):
    write_translation_data(rig_env.tmp / "data")
    r = rig_env("rig.run", "--models", "model-a", "model-b", "--suites", "tamil_translation", "tamil_grammar")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "14 jobs: 14 done" in r.stdout
    rep = rig_env("rig.report")
    assert rep.returncode == 0, rep.stderr
    text = (rig_env.tmp / "reports" / "report.md").read_text(encoding="utf-8")
    assert "tamil_translation" in text and "Paired bootstrap" in text
    assert "all identical" in text                       # both models saw the same prompts


def test_failed_run_is_an_error_never_a_zero(rig_env):
    r = rig_env("rig.run", "--models", "model-a", "--tasks", "multiblimp_tam", mode="fail")
    assert r.returncode == 1 and "1 errors" in r.stdout
    rig_env("rig.collect")
    df = pd.read_csv(rig_env.tmp / "reports" / "results_long.csv")
    row = df[df.task == "multiblimp_tam"].iloc[0]
    assert row.status == "error" and pd.isna(row.value)
    assert "gated repo" in (rig_env.tmp / "results" / "model-a" / "multiblimp_tam" / "log.txt").read_text()
    rig_env("rig.report")
    assert "ERROR" in (rig_env.tmp / "reports" / "report.md").read_text(encoding="utf-8")


def test_missing_metric_is_an_error(rig_env):
    rig_env("rig.run", "--models", "model-a", "--tasks", "multiblimp_tam", mode="nometric")
    rig_env("rig.collect")
    df = pd.read_csv(rig_env.tmp / "reports" / "results_long.csv")
    assert df.iloc[0].status == "error" and pd.isna(df.iloc[0].value)


def test_resume_reruns_only_what_is_missing(rig_env):
    args = ("rig.run", "--models", "model-a", "--suites", "tamil_grammar", "tamil_reasoning")
    assert rig_env(*args).returncode == 0
    first = rig_env.calls()
    assert len(first) == 3
    again = rig_env(*args)
    assert "3 skipped" in again.stdout and rig_env.calls() == first          # nothing re-ran
    shutil.rmtree(rig_env.tmp / "results" / "model-a" / "xcopa_ta")
    rig_env(*args)
    assert rig_env.calls()[len(first):] == ["xcopa_ta"]                      # only the missing one


def test_failed_job_is_retried_on_next_run(rig_env):
    rig_env("rig.run", "--models", "model-a", "--tasks", "xcopa_ta", mode="fail")
    r = rig_env("rig.run", "--models", "model-a", "--tasks", "xcopa_ta")
    assert "1 done" in r.stdout


def test_translation_without_data_is_an_error_and_lm_eval_is_not_called(rig_env):
    r = rig_env("rig.run", "--models", "model-a", "--tasks", "tr_flores_en_ta")
    assert r.returncode == 1 and "data not prepared" in r.stdout
    assert rig_env.calls() == []


def test_smoke_test_runs_are_flagged_in_the_report(rig_env):
    rig_env("rig.run", "--models", "model-a", "--tasks", "xcopa_ta", "--limit", "3")
    rig_env("rig.report")
    assert "Smoke test" in (rig_env.tmp / "reports" / "report.md").read_text(encoding="utf-8")


def test_provenance_records_settings_and_model(rig_env):
    import json
    rig_env("rig.run", "--models", "model-a", "--tasks", "xcopa_ta")
    prov = json.loads((rig_env.tmp / "results" / "model-a" / "xcopa_ta" / "provenance.json").read_text())
    assert prov["model"]["revision_requested"] == "abc123"
    assert prov["task"]["shots"] == 0 and prov["task"]["seed"] == "0,1234,1234,1234"
    assert "packages" in prov["environment"] and prov["exit_code"] == 0


def test_list_jobs_and_job_index(rig_env):
    lst = rig_env("rig.run", "--models", "model-a", "model-b", "--suites", "tamil_grammar", "--list-jobs")
    lines = lst.stdout.strip().splitlines()
    assert len(lines) == 2 and lines[1].split("\t")[1] == "model-b"
    rig_env("rig.run", "--models", "model-a", "model-b", "--suites", "tamil_grammar", "--job-index", "1")
    assert (rig_env.tmp / "results" / "model-b" / "multiblimp_tam" / "status.json").exists()
    assert not (rig_env.tmp / "results" / "model-a").exists()


def test_dtype_override_applies_to_every_model(rig_env):
    import json
    rig_env("rig.run", "--models", "model-a", "model-b", "--tasks", "xcopa_ta", "--dtype", "float32")
    for m in ("model-a", "model-b"):
        prov = json.loads((rig_env.tmp / "results" / m / "xcopa_ta" / "provenance.json").read_text())
        assert prov["engine"]["dtype"] == "float32" and "dtype=float32" in prov["command"]


def test_smoke_result_does_not_count_as_full_run(rig_env):
    rig_env("rig.run", "--models", "model-a", "--tasks", "xcopa_ta", "--limit", "3")
    r = rig_env("rig.run", "--models", "model-a", "--tasks", "xcopa_ta")
    assert "1 done" in r.stdout and rig_env.calls() == ["xcopa_ta", "xcopa_ta"]   # full run re-ran
    again = rig_env("rig.run", "--models", "model-a", "--tasks", "xcopa_ta")
    assert "1 skipped" in again.stdout                                          # and now it is kept


def test_report_handles_smoke_and_full_runs_of_the_same_task(rig_env):
    rig_env("rig.run", "--models", "model-a", "--tasks", "xcopa_ta", "--limit", "3")
    rig_env("rig.run", "--models", "model-b", "--tasks", "xcopa_ta")
    r = rig_env("rig.report")
    assert r.returncode == 0, r.stderr
