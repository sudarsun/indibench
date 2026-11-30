"""The scorer and the bootstrap, on cases where the right answer is known by hand."""
import pytest

from rig.bootstrap import clean, corpus_chrf, paired_bootstrap

REFS = ["கடை ஒன்பது மணிக்கு திறக்கிறது.", "இரவு முழுவதும் மழை பெய்தது.", "மாணவர்கள் பள்ளிக்குச் சென்றனர்.",
        "நாளை காலை கூட்டம் நடைபெறும்.", "தமிழ் ஒரு பழமையான மொழி."] * 4


def test_perfect_translation_scores_100():
    assert corpus_chrf(REFS, REFS) == pytest.approx(100.0)


def test_empty_output_scores_0():
    assert corpus_chrf([""] * len(REFS), REFS) == pytest.approx(0.0)


def test_clean_keeps_first_line_only():
    assert clean(" வணக்கம்\nEnglish sentence: next") == "வணக்கம்"
    assert clean(None) == ""


def test_identical_systems_have_zero_gap():
    r = paired_bootstrap(REFS, REFS, REFS, resamples=100)
    assert r["delta"] == 0 and r["ci_low"] == 0 and r["ci_high"] == 0


def test_clearly_better_system_has_positive_interval():
    worse = [r[:3] for r in REFS]                     # truncated translations
    r = paired_bootstrap(REFS, REFS, worse, resamples=200)
    assert r["delta"] > 0 and r["ci_low"] > 0 and r["p"] == 0.0


def test_gap_sign_follows_order_a_minus_b():
    worse = [r[:3] for r in REFS]
    assert paired_bootstrap(REFS, worse, REFS, resamples=50)["delta"] < 0


def test_mismatched_lengths_are_refused():
    with pytest.raises(ValueError):
        paired_bootstrap(REFS, REFS, REFS[:-1])
