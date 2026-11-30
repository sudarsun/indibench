"""Reading lm-eval's results files: scaling, groups, missing metrics. Formats taken from real lm-eval 0.4.13 output."""
from rig.collect import scores_from_results, subtask_of

PLAIN = {"results": {"belebele_tam_Taml": {"acc,none": 0.5, "acc_stderr,none": 0.02, "acc_norm,none": 0.6}},
         "n-samples": {"belebele_tam_Taml": {"original": 900, "effective": 900}}}
CHRF = {"results": {"tr_flores_en_ta": {"chrf,none": 57.3, "chrf_stderr,none": 0.8}},
        "n-samples": {"tr_flores_en_ta": {"original": 1012, "effective": 1012}}}
GROUP = {"results": {"g": {"acc,none": 0.4, "acc_stderr,none": 0.01}, "g_a": {"acc,none": 0.3}, "g_b": {"acc,none": 0.5}},
         "groups": {"g": {"acc,none": 0.4, "acc_stderr,none": 0.01}},
         "group_subtasks": {"g": ["g_a", "g_b"]},
         "n-samples": {"g_a": {"original": 250, "effective": 250}, "g_b": {"original": 300, "effective": 300}}}


def test_accuracy_is_reported_in_percent():
    assert scores_from_results(PLAIN, "belebele_tam_Taml", "acc") == (50.0, 2.0, 900)


def test_other_metric_of_same_task():
    v, _, _ = scores_from_results(PLAIN, "belebele_tam_Taml", "acc_norm")
    assert v == 60.0


def test_chrf_is_not_rescaled():
    assert scores_from_results(CHRF, "tr_flores_en_ta", "chrf") == (57.3, 0.8, 1012)


def test_group_items_are_summed_over_subtasks():
    v, se, n = scores_from_results(GROUP, "g", "acc")
    assert (v, se, n) == (40.0, 1.0, 550)


def test_missing_metric_returns_none_not_zero():
    assert scores_from_results(PLAIN, "belebele_tam_Taml", "exact_match") == (None, None, None)


def test_missing_task_returns_none():
    assert scores_from_results(PLAIN, "not_a_task", "acc") == (None, None, None)


def test_stderr_na_is_none():
    r = {"results": {"t": {"acc,none": 0.5, "acc_stderr,none": "N/A"}}, "n-samples": {"t": {"effective": 10}}}
    assert scores_from_results(r, "t", "acc") == (50.0, None, 10)


def test_filtered_metric_key():
    r = {"results": {"gsm8k": {"exact_match,strict-match": 0.3, "exact_match_stderr,strict-match": 0.01,
                               "exact_match,flexible-extract": 0.35}}, "n-samples": {"gsm8k": {"effective": 1319}}}
    assert scores_from_results(r, "gsm8k", "exact_match,strict-match") == (30.0, 1.0, 1319)


def test_subtask_name_from_samples_file():
    assert subtask_of("samples_include_base_44_tamil_few_shot_en_stem_2026-11-17T20-08-21.691202.jsonl") == \
        "include_base_44_tamil_few_shot_en_stem"
