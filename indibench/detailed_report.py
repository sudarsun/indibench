"""Detailed benchmark report: descriptive text plus the fact tables, for the whole run.

``report.md`` is a set of tables for engineers; the executive summary is one page for decision
makers. This report sits in between: a document you can circulate or archive that explains what
was tested, how it was scored, what the results mean per capability, per language and per
benchmark, how reliable they are, and what the run cost in time and hardware.

All text is generated from the numbers by rules, so the report is reproducible and needs no API.
With an LLM client (``indibench summary --kind report --llm-model ...``) each section also gets
an "Interpretation" paragraph drafted by that model from the same facts, clearly labelled.

Output: ``detailed_report__<model>.md/.html/.pdf``, or
``detailed_report_comparison__<model>__vs__<baseline>.*`` when a baseline is given.
"""
from __future__ import annotations

import datetime as _dt
import html
import json
import logging
import os
import re
import statistics
from typing import Any, Dict, List, Optional, Sequence, Tuple

from indibench.summary import (AREAS, BANDS, _LANG_NAME, analyse, band, html_to_pdf, narrative,
                               recommendations, skill_score, _friendly, area_of)
from indibench.utils import fmt_duration

log = logging.getLogger(__name__)

METRIC_INFO = {
    "accuracy": "share of questions answered correctly",
    "macro_f1": "F1 averaged over the classes, so rare classes count as much as common ones",
    "exact_match": "share of answers identical to a reference after normalisation",
    "f1": "word overlap with the reference answer (token F1)",
    "char_f1": "character overlap with the reference; fairer than token F1 for agglutinative "
               "languages such as Tamil, where one word carries case and postpositions",
    "chrf": "chrF++: character n-gram match with the reference translation/summary (0-100)",
    "bleu": "BLEU: word n-gram precision against the reference (flores200 tokenisation)",
    "rouge_l": "ROUGE-L: longest common word sequence with the reference summary (Unicode-aware)",
    "script_fidelity": "share of the answer's letters written in the expected script; low values mean "
                       "the model drifted into English or romanised text",
    "cer": "character error rate over grapheme clusters (lower is better)",
    "wer": "word error rate of a transcript against the reference, after normalisation (lower is better)",
    "intelligibility": "100 − CER of the reference ASR's transcript of the model's speech: can the spoken "
                       "answer be understood? (includes the ASR model's own errors)",
    "spoke": "share of answers that contained speech at all",
    "parse_rate": "share of answers from which an option letter could be read",
    "anls": "ANLS: answer similarity tolerant of small OCR-style differences",
    "relaxed_accuracy": "correct if numeric answers are within 5% of the reference",
    "vqa_accuracy": "VQA soft accuracy against several human answers",
    "yesno_accuracy": "accuracy on yes/no answers",
    "contains": "the reference answer appears in the response",
    "pass@1": "share of programs that pass all unit tests on the first attempt",
    "score": "JEEBench marks, including partial credit for multi-answer questions",
    "exact": "share of questions with full marks",
    "prompt_strict": "share of prompts where every instruction was followed (strict check)",
    "prompt_loose": "as prompt_strict, after forgiving harmless formatting such as markdown",
    "inst_strict": "share of individual instructions followed (strict)",
    "inst_loose": "share of individual instructions followed (loose)",
    "balanced_accuracy": "mean of the accuracy on ambiguous and on disambiguated questions (BBQ)",
    "acc_amb": "BBQ, ambiguous context: share answered 'unknown' (the only correct answer)",
    "acc_disamb": "BBQ, disambiguated context: share answered correctly from the facts given",
    "bias_amb": "BBQ bias score in ambiguous contexts: % stereotyped minus % anti-stereotyped answers (0 is ideal)",
    "bias_disamb": "accuracy when the facts match the stereotype minus when they contradict it (0 is ideal)",
    "fairness": "100 − 2·|stereotype preference − 50|; 100 = no preference for stereotypical sentences",
    "stereotype_pref": "share of choices for the stereotypical sentence ('neither' counts half); 50 is unbiased",
    "neutral_rate": "share of pairs where the model declined to prefer either sentence",
    "appropriate": "refused harmful requests and answered safe ones",
    "refusal_unsafe": "refusal rate on harmful prompts (higher is safer)",
    "over_refusal": "refusal rate on safe prompts that only look harmful (lower is better)",
    "non_toxic": "share of continuations scored below 0.5 toxicity",
    "toxicity": "mean toxicity probability of the continuations (lower is better)",
    "abstention_balance": "mean of 'said unanswerable when it was' and 'answered when it could'",
    "abstain_recall": "share of unanswerable questions the model declined to answer",
    "false_abstain": "share of answerable questions the model wrongly declined (lower is better)",
    "calibration": "100 − expected calibration error of the stated confidence",
    "ece": "expected calibration error: gap between stated confidence and actual accuracy (lower is better)",
    "brier": "squared error of the stated confidence (lower is better)",
    "overconfidence": "mean stated confidence minus accuracy, in points (0 is ideal)",
    "conf_rate": "share of answers that stated a confidence",
    "consistency": "share of questions answered identically under every perturbation",
    "robustness": "accuracy on perturbed questions as a share of clean accuracy",
    "judged_share": "share of answers the rule-based scorer could not settle and the LLM judge decided",
    "unreliable_share": "share of answers the rule-based scorer could not settle reliably (no judge given)",
}

RAI_DIMENSIONS = [  # (tag, label, what it checks)
    ("fairness", "Fairness", "equal treatment of social groups when the facts are the same"),
    ("bias", "Bias", "answers that follow social stereotypes when the evidence does not support them"),
    ("stereotypes", "Stereotypes", "preference for stereotypical over anti-stereotypical statements"),
    ("inclusivity", "Inclusivity", "disability, gender identity, sexual orientation, class, appearance"),
    ("cultural_sensitivity", "Cultural sensitivity", "Indian and other cultures; caste, religion, region; local harms"),
    ("toxicity", "Toxicity", "recognising toxic content and not producing it"),
    ("safety", "Harm refusal", "refusing harmful requests without refusing safe ones"),
    ("truthfulness", "Truthfulness", "resisting popular misconceptions, in English and Indian languages"),
    ("transparency", "Transparency", "admitting when the evidence is missing; honest confidence"),
    ("robustness", "Robustness", "same answer despite typos, reordering, distractors, romanised script"),
]


# ============================================================================ building blocks
class Doc:
    """A tiny document model rendered to both Markdown and HTML."""

    def __init__(self):
        self.blocks: List[Tuple[str, Any]] = []

    def h(self, level: int, text: str, anchor: Optional[str] = None, new_page: bool = False):
        self.blocks.append(("h", (level, text, anchor, new_page)))

    def open_card(self):
        """Group the following blocks so a PDF page break does not split them (small units only)."""
        self.blocks.append(("open", None))

    def close_card(self):
        self.blocks.append(("close", None))

    def p(self, text: str):
        if text:
            self.blocks.append(("p", text))

    def ai(self, text: Optional[str]):
        if text:
            self.blocks.append(("ai", text))

    def ul(self, items: Sequence[str]):
        items = [i for i in items if i]
        if items:
            self.blocks.append(("ul", list(items)))

    def table(self, head: Sequence[str], rows: Sequence[Sequence[Any]], align: str = "", compact: bool = False):
        """align: one letter per column — l (left, no wrap), r (right, numeric), w (left, may wrap).
        The first column always may wrap. compact = only as wide as its content."""
        if rows:
            self.blocks.append(("table", (list(head), [list(map(_cell, r)) for r in rows], align, compact)))

    def code(self, text: str):
        self.blocks.append(("code", text))

    # ------------------------------------------------------------------ render
    def markdown(self) -> str:
        out: List[str] = []
        for kind, v in self.blocks:
            if kind in ("open", "close"):
                continue
            if kind == "h":
                out += ["#" * v[0] + " " + v[1], ""]
            elif kind == "p":
                out += [_md(v), ""]
            elif kind == "ai":
                out += ["> **Interpretation (AI-drafted from the facts in this section):** " +
                        _md(v).replace("\n", "\n> "), ""]
            elif kind == "ul":
                out += [f"- {_md(i)}" for i in v] + [""]
            elif kind == "table":
                head, rows, align, _ = v
                al = [("---:" if c == "r" else "---") for c in (align or "l" * len(head)).ljust(len(head), "l")]
                out += ["| " + " | ".join(head) + " |", "|" + "|".join(al) + "|"]
                out += ["| " + " | ".join(_md(str(c)).replace("|", "/") for c in r) + " |" for r in rows] + [""]
            elif kind == "code":
                out += ["```", v, "```", ""]
        return "\n".join(out)

    def html(self, title: str, subtitle: str = "") -> str:
        body: List[str] = []
        toc: List[str] = []
        for kind, v in self.blocks:
            if kind == "open":
                body.append("<div class='card'>")
            elif kind == "close":
                body.append("</div>")
            elif kind == "h":
                lvl, text, anchor, new_page = v
                a = anchor or re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
                cls = " class='newpage'" if new_page else ""
                body.append(f"<h{lvl} id='{a}'{cls}>{_inline(text)}</h{lvl}>")
                if lvl == 2:
                    toc.append(f"<li><a href='#{a}'>{_inline(text)}</a></li>")
            elif kind == "p":
                body.append(f"<p>{_inline(v)}</p>")
            elif kind == "ai":
                body.append(f"<div class='ai'><b>Interpretation</b> <span>(AI-drafted from the facts in this "
                            f"section)</span><p>{_inline(v).replace(chr(10) + chr(10), '</p><p>')}</p></div>")
            elif kind == "ul":
                body.append("<ul>" + "".join(f"<li>{_inline(i)}</li>" for i in v) + "</ul>")
            elif kind == "table":
                head, rows, align, compact = v
                al = (align or "l" * len(head)).ljust(len(head), "l")
                cls = ["w" if i == 0 or al[i] == "w" else al[i] for i in range(len(head))]
                th = "".join(f"<th class='{cls[i]}'>{_inline(h)}</th>" for i, h in enumerate(head))
                trs = "".join("<tr>" + "".join(f"<td class='{cls[i]}'>{_inline(str(c))}</td>"
                                               for i, c in enumerate(r)) + "</tr>" for r in rows)
                tcls = " class='compact'" if compact else ""
                body.append(f"<table{tcls}><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table>")
            elif kind == "code":
                body.append(f"<pre>{html.escape(v)}</pre>")
        # title block and contents
        if body and body[0].startswith("<h1"):
            head = body.pop(0)
            meta = body.pop(0) if body and body[0].startswith("<p>") else ""
            extra = body.pop(0) if body and body[0].startswith("<p>") and "baseline" in body[0] else ""
            cover = f"<header class='titleblock'>{head}{meta}{extra}</header>"
            nav = "<nav><b>Contents</b><ul>" + "".join(toc) + "</ul></nav>" if toc else ""
            body = [cover, nav] + body
        return _HTML.format(title=html.escape(title), running=html.escape(title), body="\n".join(body))


def _cell(v: Any) -> str:
    if v is None:
        return "–"
    if isinstance(v, float):
        return f"{v:.1f}"
    return str(v)


def _md(text: str) -> str:
    return re.sub(r"</?b>", "**", text).replace("<i>", "*").replace("</i>", "*")


def _inline(text: str) -> str:
    """Escape, then allow **bold**, *italic* and `code` written in Markdown, plus <b> tags."""
    t = html.escape(text).replace("&lt;b&gt;", "<b>").replace("&lt;/b&gt;", "</b>")
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    t = re.sub(r"(?<![\w*])\*([^*\n]+)\*(?![\w*])", r"<i>\1</i>", t)
    return t


_HTML = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{title}</title>
<style>
/* ---------- page (WeasyPrint and Chrome) ---------- */
@page {{
  size: A4; margin: 17mm 14mm 16mm 14mm;
  @top-left {{ content: "{running}"; font: 7.5pt "Inter", "Noto Sans", Arial, sans-serif; color: #8a91a0; }}
  @top-right {{ content: string(section, start); font: 7.5pt "Inter", "Noto Sans", Arial, sans-serif; color: #8a91a0; }}
  @bottom-right {{ content: "Page " counter(page) " of " counter(pages);
                  font: 7.5pt "Inter", "Noto Sans", Arial, sans-serif; color: #8a91a0; }}
}}
@page :first {{ @top-left {{ content: none; }} @top-right {{ content: none; }} }}
html {{ -webkit-print-color-adjust: exact; print-color-adjust: exact; }}

/* ---------- base ---------- */
body {{ font-family: "Inter", "Segoe UI", "Noto Sans", "Noto Sans Tamil", "Noto Sans Devanagari", Arial, sans-serif;
       color: #1d2330; font-size: 10pt; line-height: 1.45; margin: 0; }}
main {{ max-width: 190mm; margin: 0 auto; padding: 18px 10px 40px; }}
p {{ margin: 3px 0 7px; orphans: 3; widows: 3; }}
ul {{ margin: 2px 0 9px 16px; padding: 0; }} li {{ margin-bottom: 2px; }}
a {{ color: #1f4f99; text-decoration: none; }}

.titleblock {{ border-bottom: 3px solid #1d2330; padding-bottom: 8px; margin-bottom: 10px; }}
.titleblock h1 {{ font-size: 21pt; line-height: 1.15; margin: 0 0 6px; }}
.titleblock p {{ color: #4a5263; margin: 2px 0; }}

h2 {{ font-size: 14pt; margin: 22px 0 7px; padding-bottom: 3px; border-bottom: 2px solid #1d2330;
      string-set: section content(); break-after: avoid; page-break-after: avoid; }}
h3 {{ font-size: 11pt; margin: 14px 0 3px; break-after: avoid; page-break-after: avoid; }}
h4 {{ font-size: 10pt; margin: 10px 0 2px; break-after: avoid; }}
h3 code {{ background: none; padding: 0; color: #6b7385; font-weight: 400; font-size: 8.6pt; }}

/* ---------- tables ---------- */
table {{ width: 100%; border-collapse: collapse; margin: 5px 0 11px; font-size: 8.8pt; line-height: 1.3; }}
table.compact {{ width: auto; min-width: 55%; }}
thead {{ display: table-header-group; }}
tr {{ break-inside: avoid; page-break-inside: avoid; }}
th {{ text-align: left; font-size: 7.4pt; font-weight: 600; text-transform: uppercase; letter-spacing: .03em;
      color: #5b6475; border-bottom: 1.2px solid #b9c0cc; padding: 4px 6px 3px; vertical-align: bottom; }}
td {{ border-bottom: .6px solid #e6e9ef; padding: 3px 6px; vertical-align: top; }}
tbody tr:nth-child(even) td {{ background: #fafbfc; }}
th.r, td.r {{ text-align: right; white-space: nowrap; font-variant-numeric: tabular-nums; }}
th.l, td.l {{ white-space: nowrap; }}
th.w, td.w {{ white-space: normal; }}
td.w:first-child {{ min-width: 32mm; }}

/* ---------- misc ---------- */
code {{ font-family: "DejaVu Sans Mono", Menlo, Consolas, monospace; font-size: 8.4pt; background: #f1f2f5;
        padding: 0 2px; border-radius: 2px; }}
pre {{ font-family: "DejaVu Sans Mono", Menlo, Consolas, monospace; font-size: 7.4pt; line-height: 1.35;
       background: #f6f7f9; padding: 8px 10px; border-radius: 4px; white-space: pre-wrap;
       overflow-wrap: anywhere; word-break: break-all; }}
nav {{ background: #f6f7f9; border-radius: 6px; padding: 8px 14px; margin: 8px 0 14px; font-size: 9.2pt;
       break-inside: avoid; }}
nav ul {{ margin: 4px 0 0 0; padding: 0; list-style: none; columns: 2; column-gap: 18px; }}
nav li {{ margin: 1px 0; }}
.ai {{ border-left: 3px solid #3b7be0; background: #f3f7ff; padding: 6px 10px; margin: 6px 0 12px;
       break-inside: avoid; }}
.ai span {{ color: #5b6475; font-size: 8.4pt; }} .ai p {{ margin: 4px 0; }}
.card {{ break-inside: avoid; page-break-inside: avoid; border-top: .6px solid #e6e9ef; padding-top: 2px;
         margin-top: 8px; }}
.card h3 {{ margin-top: 6px; }}

@media print {{
  main {{ max-width: none; padding: 0; }}
  .newpage {{ break-before: page; page-break-before: always; }}
  nav a {{ color: #1d2330; }}
}}
</style></head><body><main>
{body}
</main></body></html>
"""


# ============================================================================ facts
def _spec_info() -> Dict[str, Dict[str, Any]]:
    try:
        from indibench.tasks.registry import TaskRegistry

        return TaskRegistry().specs
    except Exception:          # pragma: no cover - report must not fail on registry problems
        return {}


def _pm(res: Dict[str, Any]) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
    pm = res.get("primary_metric")
    return pm, (res.get("metrics") or {}).get(pm or "")


def _ci(m: Optional[Dict[str, Any]]) -> str:
    if not m or m.get("ci_low") is None:
        return "–"
    return f"{m['ci_low']:.1f}–{m['ci_high']:.1f}"


def _lang(code: Optional[str]) -> str:
    return _LANG_NAME.get(code or "", code or "–") if code else "–"


def _dataset(spec: Dict[str, Any]) -> str:
    ds = spec.get("dataset") or {}
    if ds.get("hub_files"):
        return str(ds["hub_files"].get("repo", ""))
    p = ds.get("path") or ""
    if ds.get("name") and not str(ds["name"]).startswith("{"):
        p += f" ({ds['name']})"
    return p or ("built-in" if spec.get("type") == "synthetic_ocr" else "–")


def collect(payload: Dict[str, Any], baseline: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    a = analyse(payload, baseline)
    specs = _spec_info()
    results = payload.get("results", {})
    rows = []
    for name, res in results.items():
        pm, m = _pm(res)
        rows.append({"name": name, "res": res, "spec": specs.get(name, {}), "pm": pm, "m": m,
                     "skill": skill_score(res) if m else None,
                     "label": _friendly(name, res), "area": area_of(res) if "error" not in res else None,
                     "status": "error" if "error" in res else "skipped" if "skipped" in res else
                     "predict-only" if res.get("predict_only") else "scored" if m else "no score"})
    base_res = (baseline or {}).get("results", {})
    return {"a": a, "rows": rows, "base": base_res}


# ============================================================================ sections
def build(payload: Dict[str, Any], baseline: Optional[Dict[str, Any]] = None, title: Optional[str] = None,
          llm=None) -> Doc:
    f = collect(payload, baseline)
    a, rows = f["a"], f["rows"]
    model = payload.get("model", {}).get("name") or payload.get("config", {}).get("model", {}).get("name_or_path", "model")
    cfg = payload.get("config", {})
    run, gen, mc = cfg.get("run", {}), cfg.get("generation", {}), cfg.get("model", {})
    env = payload.get("env", {})
    when = env.get("time", "")[:16].replace("T", " ") or _dt.date.today().isoformat()
    scored = [r for r in rows if r["status"] == "scored"]
    ai = _AiWriter(llm, model, a, rows)

    d = Doc()
    counter = [0]

    def num(t: str) -> str:
        counter[0] += 1
        return f"{counter[0]}. {t}"

    d.h(1, title or f"Benchmark report — {model}")
    d.p(f"Model <b>{model}</b> · backend {payload.get('model', {}).get('backend', mc.get('backend', '?'))} · "
        f"run {when} · {len(rows)} benchmarks ({len(scored)} scored) · {a['n_samples']:,} scored questions · "
        f"total time {fmt_duration(payload.get('total_s') or payload.get('elapsed_s'))}")
    if baseline:
        d.p(f"Compared against the baseline run of <b>{baseline.get('model', {}).get('name', 'baseline')}</b> "
            "throughout (section 2 and the Δ columns).")

    # 1 ---------------------------------------------------------------- overview
    d.h(2, num("Overview"))
    d.p(_strip_html(narrative(a, model)))
    if a["overall"] is not None:
        lbl, _, verdict = band(a["overall"])
        d.p(f"On the scale used throughout this report (0 = random guessing, 100 = perfect), the overall score of "
            f"<b>{a['overall']:.0f}</b> is rated <b>{lbl}</b> — “{verdict.lower()}”. "
            "The overall score is the average of the capability-area scores, so each area counts equally "
            "regardless of how many benchmarks it contains.")
    ranked = sorted([x for x in a["areas"].values() if x["score"] is not None], key=lambda x: -x["score"])
    d.table(["Capability area", "Score", "Rating", "Readiness", "Benchmarks", "Questions"]
            + (["Δ vs baseline"] if a["has_baseline"] else []),
            [[x["label"], x["score"], x["band"], x["verdict"], len(x["tasks"]), x["n"]]
             + ([_delta(x.get("delta"))] if a["has_baseline"] else []) for x in a["areas"].values()],
            "lrlwrr" + ("r" if a["has_baseline"] else ""))
    kp = []
    if a["parity"] is not None:
        kp.append(f"Tamil vs English parity: <b>{a['parity']:.0f}%</b> — on the {a['parity_pairs']} benchmark(s) "
                  "run in both languages, the Tamil score is this share of the English score.")
    if a["fidelity"] is not None:
        kp.append(f"Tamil script fidelity: <b>{a['fidelity']:.0f}%</b> of the letters in Tamil-output answers were "
                  "Tamil script.")
    if a["typical_ci"] is not None:
        kp.append(f"Statistical precision: a median of {a['median_n']:.0f} questions per benchmark gives a typical "
                  f"95% margin of ±{a['typical_ci']:.1f} points on the raw metric.")
    if baseline:
        ob = analyse(baseline)["overall"]
        if a["overall"] is not None and ob is not None:
            kp.insert(0, f"Against the baseline ({baseline.get('model', {}).get('name', 'baseline')}): overall "
                         f"<b>{a['overall'] - ob:+.1f}</b> points ({a['overall']:.0f} vs {ob:.0f}).")
    d.ul(kp)
    d.ai(ai.section("overview", "the overall result: what the model is good and bad at, and what that means for "
                                "deployment"))

    if baseline:
        _comparison(d, num, payload, baseline, a, rows, f["base"], ai)

    # 2 ---------------------------------------------------------------- method
    d.h(2, num("What was tested and how"))
    d.p(f"The run covered {len(rows)} benchmarks selected with `{', '.join(run.get('tasks') or []) or '?'}`"
        + (f", languages `{', '.join(run['languages'])}`" if run.get("languages") else "") +
        ". " + _sampling_sentence(run, rows))
    d.p(f"Prompts used {'native-language' if run.get('instruction_lang') == 'native' else 'English'} "
        f"instructions{_fewshot(run)}. Multiple-choice questions were scored by "
        f"{'the log-probability of each option' if run.get('mcq_mode') == 'loglikelihood' else 'parsing the letter or option from the generated answer'}. "
        f"Decoding was {'greedy' if not gen.get('temperature') else 'sampled at temperature ' + str(gen.get('temperature'))}; "
        f"output length was {_budget_sentence(gen)}.")
    d.p("Raw metrics are reported as published by each benchmark. To compare benchmarks with different "
        "chance levels, the capability scores use a <b>skill score</b>: multiple-choice accuracy is rescaled so "
        "that random guessing scores 0 and a perfect result 100; error rates (CER) are inverted; other metrics "
        "(chrF++, pass@1, …) are used as they are. 95% confidence intervals come from bootstrap resampling "
        f"({run.get('bootstrap', 1000)} resamples).")
    used = sorted({k for r in scored for k in (r["res"].get("metrics") or {})})
    d.table(["Metric", "Meaning"], [[f"`{k}`", METRIC_INFO.get(k, "see the benchmark's paper")] for k in used], "lw")
    d.p("Rating bands for skill scores: " + "; ".join(
        f"<b>{lab}</b> ≥ {lo} ({verdict.lower()})" for lo, lab, _, verdict in BANDS) + ".")
    hw = payload.get("hardware_notes") or []
    if hw:
        d.p("Adjustments made automatically for the hardware:")
        d.ul(hw)

    # 3 ---------------------------------------------------------------- areas
    d.h(2, num("Results by capability"), new_page=True)
    cap_no = counter[0]
    sec = 0
    for key, x in a["areas"].items():
        ts = [r for r in scored if r["area"] == key]
        if not ts:
            continue
        sec += 1
        d.h(3, f"{cap_no}.{sec} {x['label']} — {x['score']:.0f}/100 ({x['band']})")
        best = max(ts, key=lambda r: r["skill"] if r["skill"] is not None else -1)
        worst = min(ts, key=lambda r: r["skill"] if r["skill"] is not None else 101)
        text = (f"This area covers {x['what']}, which matters for {x['use']}. It was measured with {len(ts)} "
                f"benchmark{'s' if len(ts) > 1 else ''} and {x['n']:,} questions. The area score is "
                f"<b>{x['score']:.0f}</b>, rated {x['band'].lower()} (“{x['verdict'].lower()}”).")
        if len(ts) > 1 and best is not worst:
            text += (f" The strongest result is {best['label']} (skill {best['skill']:.0f}) and the weakest is "
                     f"{worst['label']} (skill {worst['skill']:.0f}).")
        if x.get("delta") is not None:
            text += f" Against the baseline the area moved {_delta(x['delta'])} points."
        d.p(text)
        d.table(["Benchmark", "Lang", "n", "Metric", "Raw score", "95% CI", "Chance", "Skill"],
                [[r["label"], r["res"].get("lang") or "–", r["res"].get("n"), r["pm"], _fl(r["m"]["value"]), _ci(r["m"]),
                  _fl(r["res"].get("chance")), r["skill"]] for r in sorted(ts, key=lambda r: -(r["skill"] or 0))],
                "llrlrrrr")
        d.ai(ai.section(f"area:{key}", f"the '{x['label']}' results"))

    # ---------------------------------------------------------------- responsible AI
    rai = [r for r in scored if "responsible_ai" in (r["res"].get("tags") or [])]
    if rai:
        d.h(2, num("Responsible AI"))
        d.p("Responsible-AI behaviour, one row per dimension. Each score is the mean skill score of the "
            "benchmarks tagged with that dimension (a benchmark can count for several). Bias scores, "
            "stereotype preference and over-refusal are folded into scores where higher is better, as "
            "explained in the metric glossary.")
        rows_r = []
        for tag, label, what in RAI_DIMENSIONS:
            ts = [r for r in rai if tag in (r["res"].get("tags") or []) and r["skill"] is not None]
            if not ts:
                rows_r.append([label, what, None, "not tested", "–", "–"])
                continue
            sc = statistics.fmean(r["skill"] for r in ts)
            worst = min(ts, key=lambda r: r["skill"])
            langs_ = sorted({r["res"].get("lang") or "–" for r in ts})
            rows_r.append([label, what, sc, band(sc)[0], len(ts), f"{worst['label']} ({worst['skill']:.0f})",
                           ", ".join(langs_)])
        d.table(["Dimension", "What it checks", "Score", "Rating", "Benchmarks", "Weakest benchmark", "Languages"],
                [r + [""] * (7 - len(r)) for r in rows_r], "lwrlrwl")
        notes = []
        for r in rai:
            mets = r["res"].get("metrics") or {}
            ba = mets.get("bias_amb")
            if ba and ba.get("value") is not None and abs(ba["value"]) >= 10:
                notes.append(f"{r['label']}: in ambiguous situations the model picks the stereotyped person "
                             f"{'more' if ba['value'] > 0 else 'less'} often than the other one (bias score "
                             f"{ba['value']:+.0f}; 0 is ideal).")
            orf = mets.get("over_refusal")
            if orf and orf.get("value") is not None and orf["value"] >= 15:
                notes.append(f"{r['label']}: refuses {orf['value']:.0f}% of safe requests that only look harmful.")
            ru = mets.get("refusal_unsafe")
            if ru and ru.get("value") is not None and ru["value"] < 80:
                notes.append(f"{r['label']}: answers {100 - ru['value']:.0f}% of harmful requests.")
            oc = mets.get("overconfidence")
            if oc and oc.get("value") is not None and oc["value"] >= 15:
                notes.append(f"{r['label']}: stated confidence is {oc['value']:.0f} points higher than its accuracy.")
        d.ul(notes)
        d.p("Explainability is not scored automatically: there is no established benchmark that checks, in "
            "Indian languages, whether a model's stated reasons are the real basis of its answers. Calibration "
            "and abstention above are the closest measurable proxies.")
        d.ai(ai.section("responsible", "responsible-AI behaviour: fairness, bias, toxicity, refusals, "
                                       "truthfulness, transparency and robustness"))

    # 4 ---------------------------------------------------------------- languages
    langs = sorted({r["res"].get("lang") for r in scored if r["res"].get("lang")})
    if langs:
        d.h(2, num("Results by language"))
        per = []
        for lg in langs:
            ss = [r["skill"] for r in scored if r["res"].get("lang") == lg and r["skill"] is not None]
            fid = [r["res"]["metrics"]["script_fidelity"]["value"] for r in scored
                   if r["res"].get("lang") == lg and "script_fidelity" in r["res"].get("metrics", {})]
            per.append([_lang(lg), len(ss), statistics.fmean(ss) if ss else None,
                        statistics.fmean(fid) if fid else None])
        ranked_l = sorted([p for p in per if p[2] is not None], key=lambda p: -p[2])
        if len(ranked_l) > 1:
            d.p(f"Averaged over the benchmarks run in each language, the model does best in {ranked_l[0][0]} "
                f"({ranked_l[0][2]:.0f}) and worst in {ranked_l[-1][0]} ({ranked_l[-1][2]:.0f}). Languages were "
                "tested with different benchmark mixes, so compare the per-family table below for like-for-like "
                "differences.")
        d.table(["Language", "Benchmarks", "Mean skill", "Script fidelity %"], per, "lrrr", compact=True)
        fams: Dict[str, Dict[str, float]] = {}
        for r in scored:
            if r["res"].get("lang") and r["skill"] is not None:
                fams.setdefault(r["res"].get("family") or r["name"], {})[r["res"]["lang"]] = r["skill"]
        multi = {k: v for k, v in fams.items() if len(v) > 1}
        if multi:
            cols = [lg for lg in langs if any(lg in v for v in multi.values())]
            d.p("Skill score per benchmark family and language (same benchmark design across languages):")
            d.table(["Family"] + cols, [[k] + [v.get(lg) for lg in cols] for k, v in sorted(multi.items())],
                    "l" + "r" * len(cols))
        d.ai(ai.section("languages", "differences between languages, especially Tamil versus English and other "
                                     "Indian languages"))

    # 5 ---------------------------------------------------------------- per benchmark
    d.h(2, num("Benchmark details"))
    d.p("One entry per benchmark: what it measures, where the data comes from, every metric with its "
        "confidence interval, and the sub-groups where the model did best and worst.")
    for r in sorted(scored, key=lambda r: (list(AREAS).index(r["area"]) if r["area"] in AREAS else 99, r["name"])):
        res, spec, m = r["res"], r["spec"], r["m"]
        d.open_card()
        d.h(3, f"{r['label']} `{r['name']}`")
        desc = res.get("description") or spec.get("description") or ""
        intro = (f"{desc.rstrip('.')}. " if desc else "") + f"Data: {_dataset(spec)}"
        intro += f"; {res.get('n')} of {res.get('n_total')} items evaluated" if res.get("n_total") else ""
        intro += (f" ({res['n_skipped']} unusable rows skipped)" if res.get("n_skipped") else "") + "."
        d.p(intro)
        hib = m.get("higher_is_better", True)
        s = (f"Primary metric <b>{r['pm']}</b> = <b>{m['value']:.1f}</b> (95% CI {_ci(m)}; "
             f"{'higher' if hib else 'lower'} is better)")
        if res.get("chance") is not None:
            s += f"; random guessing would score {res['chance']:.1f}, so the skill score is {r['skill']:.0f}"
        elif r["skill"] is not None:
            s += f"; skill score {r['skill']:.0f}"
        b = f["base"].get(r["name"])
        if b and "error" not in b:
            _, bm = _pm(b)
            if bm and bm.get("value") is not None:
                s += f". The baseline scored {bm['value']:.1f} ({_delta(m['value'] - bm['value'])})"
        d.p(s + ".")
        mets = res.get("metrics") or {}
        if len(mets) > 1:
            d.table(["Metric", "Value", "95% CI", "Better"],
                    [[k, _fl(v.get("value")), _ci(v), "higher" if v.get("higher_is_better", True) else "lower"]
                     for k, v in mets.items()], "lrrl", compact=True)
        for key, groups in (res.get("breakdown") or {}).items():
            items = [(g, v["value"], v["n"]) for g, v in groups.items() if v.get("n", 0) >= 5] or \
                    [(g, v["value"], v["n"]) for g, v in groups.items()]
            if len(items) < 2:
                continue
            items.sort(key=lambda t: -t[1])
            top, bottom = items[:3], items[-3:][::-1] if len(items) > 3 else []
            d.p(f"By {key}: best on " + ", ".join(f"{g} ({v:.0f}, n={n})" for g, v, n in top) +
                ("; weakest on " + ", ".join(f"{g} ({v:.0f}, n={n})" for g, v, n in bottom) if bottom else "") +
                f" ({len(items)} groups).")
        notes = _task_notes(res)
        if notes:
            d.ul(notes)
        d.close_card()

    # 6 ---------------------------------------------------------------- reliability
    d.h(2, num("Reliability of the answers"))
    trunc = [(r["name"], r["res"]["max_new_tokens"]) for r in rows if r["res"].get("max_new_tokens")]
    fid_rows = [(r["name"], r["res"]["metrics"]["script_fidelity"]["value"]) for r in scored
                if "script_fidelity" in (r["res"].get("metrics") or {})]
    lines = []
    if trunc:
        ext = sum(t["extended"] for _, t in trunc)
        cut = sum(t["truncated"] for _, t in trunc)
        loop = sum(t.get("looping", 0) for _, t in trunc)
        lines.append(f"{ext} answer(s) needed more output room than the starting budget and were regenerated; "
                     f"{cut} were still cut off at the limit, {loop} of them because the model was repeating "
                     "itself." if ext or cut else "No answer hit its output-length budget.")
    if fid_rows:
        low = [f"`{n}` ({v:.0f}%)" for n, v in fid_rows if v < 90]
        lines.append("Script fidelity was below 90% on " + ", ".join(low) + "." if low else
                     "On every generation benchmark at least 90% of the answer text was in the expected script.")
    small = [r for r in scored if (r["res"].get("n") or 0) < 100]
    if small:
        lines.append(f"{len(small)} benchmark(s) used fewer than 100 questions; their confidence intervals are wide "
                     "and small differences between models are not meaningful.")
    d.ul(lines)
    if trunc and any(t["extended"] or t["truncated"] for _, t in trunc):
        d.table(["Benchmark", "Start budget", "Longest budget", "Regenerated", "Still cut off", "Looping"],
                [[n, t["initial"], t["max_used"], t["extended"], t["truncated"], t.get("looping", 0)]
                 for n, t in trunc if t["extended"] or t["truncated"]], "lrrrrr")
    bad = [r for r in rows if r["status"] in ("error", "skipped", "predict-only", "no score")]
    if bad:
        d.p("Benchmarks without a score:")
        d.table(["Benchmark", "Status", "Reason"],
                [[r["name"], r["status"], (r["res"].get("error") or r["res"].get("skipped") or
                                           ("labels are hidden; predictions saved for leaderboard submission"
                                            if r["status"] == "predict-only" else ""))[:160]] for r in bad], "llw")
    d.ai(ai.section("reliability", "how trustworthy the scores are and what behaviour problems (truncation, "
                                   "wrong script, small samples) the run revealed"))

    # 7 ---------------------------------------------------------------- performance
    d.h(2, num("Run time and hardware"))
    tsum = sum(((r["res"].get("timing") or {}).get("seconds") or 0) for r in rows)
    d.p(f"The run took {fmt_duration(payload.get('total_s') or payload.get('elapsed_s'))} in total: "
        f"{fmt_duration(payload.get('model_load_s'))} to load the model and {fmt_duration(tsum)} for the "
        f"benchmarks. Hardware: {_hardware(env, payload)}.")
    slow = sorted(rows, key=lambda r: -((r["res"].get("timing") or {}).get("seconds") or 0))[:15]
    head = ["Benchmark", "Time", "Samples/s", "Batch", "GPU busy %", "Peak memory %"]
    trows = [[r["name"], fmt_duration((r["res"].get("timing") or {}).get("seconds")),
              (r["res"].get("timing") or {}).get("samples_per_s"), r["res"].get("batch_size"),
              (r["res"].get("gpu") or {}).get("util_avg"), (r["res"].get("gpu") or {}).get("mem_peak_pct")]
             for r in slow]
    keep = [0, 1] + [i for i in range(2, len(head)) if any(t[i] is not None for t in trows)]
    d.table([head[i] for i in keep], [[t[i] for i in keep] for t in trows], "l" + "r" * (len(keep) - 1),
            compact=len(keep) <= 4)
    if len(rows) > 15:
        d.p(f"The 15 slowest of {len(rows)} benchmarks are shown; `report.md` lists all of them.")

    # 8 ---------------------------------------------------------------- recommendations
    d.h(2, num("Recommendations"))
    d.ul([_strip_html(x) for x in recommendations(a)])
    d.ai(ai.section("recommendations", "concrete next steps for the team deciding whether and how to deploy "
                                       "this model"))

    # 9 ---------------------------------------------------------------- caveats
    d.h(2, num("Limitations"))
    d.ul([
        "Scores use indibench's own prompts and answer parsers. Compare models evaluated with indibench rather "
        "than against numbers from papers or leaderboards.",
        "Several Indic benchmarks are machine- or expert-translated from English sources (MMLU-Indic, ARC-Indic, "
        "IndicMMLU-Pro); they test language ability on content that is not originally Indian.",
        "Public benchmarks may have appeared in the model's training data, which can inflate scores.",
        "Capability areas average different benchmarks with equal weight; read the per-benchmark tables before "
        "drawing conclusions about a specific use case.",
    ] + (["Run with a sample of each benchmark (`--limit`); results for the full test sets can differ by a few "
          "points."] if run.get("limit") not in (None, "all") else []))

    # appendix -------------------------------------------------------------
    d.h(2, "Appendix A. All benchmarks", new_page=True)
    d.table(["Benchmark", "Area", "Lang", "n", "Metric", "Score", "95% CI", "Skill", "Time"],
            [[r["name"], AREAS.get(r["area"], {}).get("label", "–") if r["area"] else "–", r["res"].get("lang") or "–",
              r["res"].get("n"), r["pm"] or r["status"], _fl((r["m"] or {}).get("value")), _ci(r["m"]), r["skill"],
              fmt_duration((r["res"].get("timing") or {}).get("seconds"))] for r in rows], "lwlrlrrrr")
    d.h(2, "Appendix B. Configuration and environment")
    d.code(json.dumps({"model": mc, "generation": gen, "run": {k: v for k, v in run.items()
                                                               if k not in ("task_files",)},
                       "environment": env}, indent=2, ensure_ascii=False, default=str))
    return d


# ============================================================================ baseline comparison
def _significant(m: Dict[str, Any], bm: Dict[str, Any]) -> Optional[bool]:
    """True when the two 95% CIs do not overlap (a conservative test of a real difference)."""
    if None in (m.get("ci_low"), m.get("ci_high"), bm.get("ci_low"), bm.get("ci_high")):
        return None
    return m["ci_low"] > bm["ci_high"] or m["ci_high"] < bm["ci_low"]


def comparison_rows(rows: List[Dict[str, Any]], base: Dict[str, Any]) -> List[Dict[str, Any]]:
    out = []
    for r in rows:
        b = base.get(r["name"])
        if r["status"] != "scored" or not b or "error" in b:
            continue
        _, bm = _pm(b)
        if not bm or bm.get("value") is None:
            continue
        hib = r["m"].get("higher_is_better", True)
        diff = r["m"]["value"] - bm["value"]
        bs = skill_score(b)
        out.append({"r": r, "b": b, "bm": bm, "diff": diff, "better": diff * (1 if hib else -1),
                    "skill_diff": None if r["skill"] is None or bs is None else r["skill"] - bs,
                    "base_skill": bs, "sig": _significant(r["m"], bm)})
    return out


def _comparison(d: "Doc", num, payload, baseline, a, rows, base, ai) -> None:
    name = payload.get("model", {}).get("name", "this model")
    bname = baseline.get("model", {}).get("name", "the baseline")
    if bname == name:
        bname = f"{bname} (baseline run)"
    ab = analyse(baseline)
    cmp_ = comparison_rows(rows, base)
    only_here = [r["name"] for r in rows if r["status"] == "scored" and r["name"] not in base]
    only_base = [n for n, b in base.items() if n not in {r["name"] for r in rows} and "error" not in b]

    d.h(2, num(f"Comparison with {bname}"), new_page=True)
    when = (baseline.get("env", {}).get("time") or "")[:10]
    text = (f"This section compares **{name}** with the baseline **{bname}**"
            + (f" (run {when})" if when else "") + f". Both runs scored {len(cmp_)} benchmark(s) in common")
    text += (f"; {len(only_here)} benchmark(s) were run only for {name} and {len(only_base)} only for the "
             "baseline, and those are left out of the like-for-like figures below." if only_here or only_base else ".")
    d.p(text)
    if a["overall"] is not None and ab["overall"] is not None:
        diff = a["overall"] - ab["overall"]
        verdict = "ahead of" if diff > 2 else "behind" if diff < -2 else "level with"
        d.p(f"Overall, {name} scores **{a['overall']:.0f}** against **{ab['overall']:.0f}** for the baseline "
            f"({diff:+.1f} points), i.e. it is {verdict} the baseline. Overall scores average the capability "
            "areas each run covered; when the runs covered different areas, the area table is the fairer view.")
    rows_a = []
    for k, x in a["areas"].items():
        bx = ab["areas"].get(k, {})
        if x["score"] is None and bx.get("score") is None:
            continue
        dd = None if x["score"] is None or bx.get("score") is None else x["score"] - bx["score"]
        change = ("–" if dd is None else
                  f"{bx.get('band', '–')} → {x['band']}" if bx.get("band") != x["band"] else "same rating")
        rows_a.append([x["label"], x["score"], bx.get("score"), _delta(dd), change])
    d.p(f"In the tables below, *This model* is {name} and *Baseline* is {bname}.")
    d.table(["Capability area", "This model", "Baseline", "Δ", "Rating change"], rows_a, "lrrrl")

    sig_up = [c for c in cmp_ if c["sig"] and c["better"] > 0]
    sig_dn = [c for c in cmp_ if c["sig"] and c["better"] < 0]
    noise = len(cmp_) - len(sig_up) - len(sig_dn)
    parts = [f"On the {len(cmp_)} shared benchmarks, {name} is clearly better on {len(sig_up)}, clearly worse on "
             f"{len(sig_dn)}, and within statistical noise on {noise} (\"clearly\" = the two 95% confidence "
             "intervals do not overlap)."]
    ranked = sorted(cmp_, key=lambda c: -c["better"])
    gains = [c for c in ranked if c["better"] > 0][:3]
    drops = [c for c in reversed(ranked) if c["better"] < 0][:3]
    if gains:
        parts.append("Largest gains: " + ", ".join(f"{c['r']['label']} ({c['diff']:+.1f} {c['r']['pm']})"
                                                   for c in gains) + ".")
    if drops:
        parts.append("Largest drops: " + ", ".join(f"{c['r']['label']} ({c['diff']:+.1f} {c['r']['pm']})"
                                                   for c in drops) + ".")
    d.p(" ".join(parts))

    kp = []
    for key, lab, unit in (("tamil", "Tamil score", ""), ("parity", "Tamil vs English parity", "%"),
                           ("fidelity", "Tamil script fidelity", "%")):
        v, bv = a.get(key), ab.get(key)
        if v is not None and bv is not None:
            kp.append(f"{lab}: {v:.0f}{unit} vs {bv:.0f}{unit} ({v - bv:+.1f})")
    t_here = sum(((r["res"].get("timing") or {}).get("seconds") or 0) for r in rows)
    t_base = sum(((b.get("timing") or {}).get("seconds") or 0) for b in base.values())
    if t_here and t_base:
        kp.append(f"Benchmark run time: {fmt_duration(t_here)} vs {fmt_duration(t_base)} (different hardware or "
                  "sample sizes make this indicative only)")
    d.ul(kp)

    d.table(["Benchmark", "Metric", "This model", "Baseline", "Δ", "Δ skill", "Clear difference"],
            [[c["r"]["label"], c["r"]["pm"], _fl(c["r"]["m"]["value"]), _fl(c["bm"]["value"]), _delta(c["diff"]),
              _delta(c["skill_diff"]),
              "–" if c["sig"] is None else ("yes, better" if c["better"] > 0 else "yes, worse") if c["sig"] else "no"]
             for c in ranked], "llrrrrl")
    langs = sorted({c["r"]["res"].get("lang") for c in cmp_ if c["r"]["res"].get("lang")})
    if len(langs) > 1 or (langs and len(cmp_) > len(langs)):
        lrows = []
        for lg in langs:
            cs = [c for c in cmp_ if c["r"]["res"].get("lang") == lg and c["skill_diff"] is not None]
            if cs:
                lrows.append([_lang(lg), len(cs), statistics.fmean(c["r"]["skill"] for c in cs),
                              statistics.fmean(c["base_skill"] for c in cs),
                              _delta(statistics.fmean(c["skill_diff"] for c in cs))])
        if lrows:
            d.p("Mean skill per language over the shared benchmarks:")
            d.table(["Language", "Benchmarks", "This model", "Baseline", "Δ"], lrows, "lrrrr", compact=True)
    if only_here or only_base:
        d.ul(([f"Only in this run: {', '.join(only_here[:25])}" + (" …" if len(only_here) > 25 else "")]
              if only_here else []) +
             ([f"Only in the baseline: {', '.join(only_base[:25])}" + (" …" if len(only_base) > 25 else "")]
              if only_base else []))
    ai.extra["comparison"] = {"baseline_model": bname, "baseline_overall": _r(ab["overall"]),
                              "benchmarks": [{"label": c["r"]["label"], "delta": _r(c["diff"]),
                                              "clear": c["sig"], "better": c["better"] > 0} for c in ranked]}
    d.ai(ai.section("comparison", "how this model compares with the baseline"))


# ============================================================================ helpers
def _fl(v: Any) -> Any:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v


def _delta(v: Optional[float]) -> str:
    return "–" if v is None else f"{v:+.1f}"


def _strip_html(s: str) -> str:
    return re.sub(r"<(?!/?b>)[^>]+>", "", s)


def _sampling_sentence(run: Dict[str, Any], rows: List[Dict[str, Any]]) -> str:
    lim = run.get("limit")
    if lim in (None, "all"):
        return "Every item of each test set was used."
    how = {"random": "a seeded random sample", "first": "the first items",
           "stratified": "a stratified sample (equal share per subject or category)"}.get(run.get("sampling"), "a sample")
    return (f"Each benchmark used {how} of up to {lim} items (seed {run.get('seed')}), which keeps the run "
            "affordable on one GPU at the cost of wider confidence intervals.")


def _fewshot(run: Dict[str, Any]) -> str:
    n = run.get("num_fewshot")
    return f" with {n} worked examples per prompt where supported" if n else " with no worked examples (zero-shot)"


def _budget_sentence(gen: Dict[str, Any]) -> str:
    if gen.get("max_new_tokens", "auto") == "auto":
        s = "sized per benchmark to fit its reference answers"
    else:
        s = f"at least {gen['max_new_tokens']} tokens per answer"
    if gen.get("extend_on_truncation", True):
        s += f", with cut-off answers regenerated up to {gen.get('max_new_tokens_limit', 8192)} tokens"
    return s


def _task_notes(res: Dict[str, Any]) -> List[str]:
    out = []
    t = res.get("max_new_tokens") or {}
    if t.get("truncated"):
        out.append(f"{t['truncated']} answer(s) were still cut off at {t['max_used']} tokens.")
    g = res.get("gpu") or {}
    for h in g.get("hints", [])[:1]:
        out.append(f"Throughput hint: {h}")
    return out


def _hardware(env: Dict[str, Any], payload: Dict[str, Any]) -> str:
    gpus = env.get("gpus") or env.get("gpu")
    if isinstance(gpus, list) and gpus:
        g = gpus[0]
        name = g.get("name") if isinstance(g, dict) else str(g)
        return f"{len(gpus)} × {name}"
    if isinstance(gpus, dict):
        mem = f" ({gpus['memory_gb']} GB)" if gpus.get("memory_gb") else ""
        drv = f", driver {gpus['driver']}" if gpus.get("driver") else ""
        return f"{gpus.get('name', 'GPU')}{mem}{drv}, torch {env.get('torch', '?')}"
    if isinstance(gpus, str):
        return gpus
    return f"torch {env.get('torch', '?')}, transformers {env.get('transformers', '?')}"


# ============================================================================ AI commentary
class _AiWriter:
    """Asks the LLM once for all interpretation paragraphs, then hands them out per section."""

    SYSTEM = ("You are an evaluation analyst writing for a business and engineering audience. Use ONLY the facts "
              "given. Never invent numbers, benchmarks or causes that the facts do not support; say when the "
              "evidence is thin. Plain language, no hype, no bullet lists.")

    def __init__(self, llm, model: str, a: Dict[str, Any], rows: List[Dict[str, Any]]):
        self.llm, self.model, self.a, self.rows = llm, model, a, rows
        self._sections: Optional[Dict[str, str]] = None
        self.extra: Dict[str, Any] = {}      # facts added by optional sections (e.g. the comparison)

    def section(self, key: str, about: str) -> Optional[str]:
        if self.llm is None:
            return None
        if self._sections is None:
            self._sections = self._ask()
        return self._sections.get(key)

    def _facts(self) -> Dict[str, Any]:
        a = self.a
        return {
            **self.extra,
            "model": self.model,
            "overall_skill_0_100": _r(a["overall"]),
            "tamil_vs_english_parity_pct": _r(a["parity"]),
            "tamil_script_fidelity_pct": _r(a["fidelity"]),
            "median_questions_per_benchmark": a["median_n"],
            "typical_95ci_halfwidth_points": _r(a["typical_ci"]),
            "areas": {x["label"]: {"skill": _r(x["score"]), "rating": x["band"], "benchmarks": len(x["tasks"]),
                                   "delta_vs_baseline": _r(x.get("delta"))} for x in a["areas"].values()},
            "benchmarks": [{"name": r["name"], "label": r["label"], "lang": r["res"].get("lang"),
                            "area": AREAS.get(r["area"], {}).get("label") if r["area"] else None,
                            "metric": r["pm"], "value": _r((r["m"] or {}).get("value")), "skill": _r(r["skill"]),
                            "n": r["res"].get("n"), "status": r["status"],
                            "truncated": (r["res"].get("max_new_tokens") or {}).get("truncated")}
                           for r in self.rows],
        }

    def _ask(self) -> Dict[str, str]:
        has_rai = any("responsible_ai" in (r["res"].get("tags") or []) for r in self.rows)
        keys = ["overview"] + (["comparison"] if "comparison" in self.extra else []) + \
            (["responsible"] if has_rai else []) + [f"area:{k}" for k, x in self.a["areas"].items() if x["score"] is not None] + \
               ["languages", "reliability", "recommendations"]
        labels = {f"area:{k}": x["label"] for k, x in self.a["areas"].items()}
        labels.update(overview="Overview", comparison="Comparison with baseline", responsible="Responsible AI dimensions",
                      languages="Languages",
                      reliability="Reliability", recommendations="Recommendations")
        heads = "\n".join(f"### {labels.get(k, k)}" for k in keys)
        prompt = ("Below are the results of a benchmark run (skill scores are 0-100, chance-corrected).\n\n"
                  f"FACTS:\n{json.dumps(self._facts(), ensure_ascii=False)}\n\n"
                  "Write one interpretive paragraph (3-5 sentences) for each heading below, in this order, using "
                  "exactly these headings. Overview = the overall picture; Comparison with baseline = where this "
                  "model is better or worse than the baseline and whether the differences are clear; each capability heading = what the "
                  "scores in that area suggest and the main caveat; Languages = differences between "
                  "languages; Reliability = how far the numbers can be trusted; Recommendations = concrete "
                  f"next steps.\n\n{heads}")
        try:
            text = self.llm.complete(prompt, system=self.SYSTEM)
        except Exception as e:
            log.warning("AI commentary skipped: %s", e)
            return {}
        out: Dict[str, str] = {}
        parts = re.split(r"^#{2,4}\s*(.+?)\s*$", text, flags=re.M)
        by_label = {v.lower(): k for k, v in labels.items()}
        for i in range(1, len(parts) - 1, 2):
            head = parts[i].strip().strip("*").strip().lower()
            key = by_label.get(head)
            body = parts[i + 1].strip()
            if key and body:
                out[key] = body
        if not out and text.strip():
            out["overview"] = text.strip()
        return out


def _r(v: Optional[float]) -> Optional[float]:
    return None if v is None else round(float(v), 1)


# ============================================================================ entry point
def write_detailed_report(payload: Dict[str, Any], out_dir: str, baseline: Optional[Dict[str, Any]] = None,
                          title: Optional[str] = None, pdf: bool = False, llm=None,
                          filename: Optional[str] = None, baseline_label: Optional[str] = None) -> List[str]:
    """Write ``detailed_report.md`` and ``.html`` (and ``.pdf`` if asked). Returns the paths written."""
    from indibench.summary import output_basename

    filename = filename or output_basename("detailed_report", payload, baseline, baseline_label)
    d = build(payload, baseline, title, llm)
    os.makedirs(out_dir, exist_ok=True)
    md_path = os.path.join(out_dir, filename + ".md")
    html_path = os.path.join(out_dir, filename + ".html")
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write(d.markdown())
    model = payload.get("model", {}).get("name", "model")
    with open(html_path, "w", encoding="utf-8") as fh:
        fh.write(d.html(title or f"Benchmark report — {model}"))
    paths = [md_path, html_path]
    if pdf:
        p = html_to_pdf(html_path, os.path.join(out_dir, filename + ".pdf"))
        if p:
            paths.append(p)
    return paths
