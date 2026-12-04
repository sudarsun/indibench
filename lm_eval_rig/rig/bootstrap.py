"""chrF and the paired bootstrap, the same method as section 11 of the Agaram translation notebook.

Paired bootstrap, in one paragraph: both models translated the same N sentences. Draw N sentences
at random *with replacement* (some twice, some not at all), compute both models' corpus chrF on that
draw, record the difference. Repeat many times. The middle 95% of the recorded differences is the
confidence interval for the gap; if it excludes zero, the gap does not depend on which sentences
happened to be in the test set. "Paired" = both models are always scored on the same draw.
"""
from __future__ import annotations

import numpy as np
from sacrebleu.metrics import CHRF

_CHRF = CHRF()                    # char order 6, word order 0, beta 2: what lm-eval's "chrf" computes
_CHRF_PP = CHRF(word_order=2)     # chrF++, reported alongside for transparency only


def clean(output: str | None) -> str:
    """The model's answer as scored: first line, trimmed. None (a missing output) becomes ''."""
    return (output or "").split("\n")[0].strip()


def corpus_chrf(hyps: list[str], refs: list[str], plus_plus: bool = False) -> float:
    return (_CHRF_PP if plus_plus else _CHRF).corpus_score(hyps, [refs]).score


def sentence_chrf(hyp: str, ref: str) -> float:
    return _CHRF.sentence_score(hyp, [ref]).score


def paired_bootstrap(refs: list[str], hyps_a: list[str], hyps_b: list[str],
                     resamples: int = 1000, seed: int = 0) -> dict:
    """Gap = chrF(A) - chrF(B) on the full set, its 95% interval, and a one-sided p-value.

    p = fraction of resamples where the gap has the opposite sign to the full-set gap.
    """
    if not (len(refs) == len(hyps_a) == len(hyps_b)):
        raise ValueError("A, B and references must cover the same items in the same order")
    n = len(refs)
    full = corpus_chrf(hyps_a, refs) - corpus_chrf(hyps_b, refs)
    # Corpus chrF is computed from character n-gram counts summed over sentences. Extract each sentence's
    # counts once, then a resample is just a sum of rows: identical scores, ~100x faster than re-tokenising.
    stats_a = np.array(_CHRF._extract_corpus_statistics(hyps_a, [refs]), dtype=float)
    stats_b = np.array(_CHRF._extract_corpus_statistics(hyps_b, [refs]), dtype=float)
    score = lambda rows: _CHRF._compute_score_from_stats(list(rows.sum(axis=0))).score
    rng = np.random.default_rng(seed)
    deltas = np.empty(resamples)
    for i in range(resamples):
        idx = rng.integers(0, n, n)
        deltas[i] = score(stats_a[idx]) - score(stats_b[idx])
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    p = float(np.mean(deltas <= 0) if full > 0 else np.mean(deltas >= 0)) if full != 0 else 1.0
    return {"delta": full, "ci_low": float(lo), "ci_high": float(hi), "p": p, "n": n, "resamples": resamples}
