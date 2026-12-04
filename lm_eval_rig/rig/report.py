"""Build the report: reports/report.md plus CSVs.

Usage:  python -m rig.report

What it contains, in order:
    1. Checks first: errors, smoke-test limits, mixed engines/precisions, prompt consistency.
       A reader should know what NOT to trust before reading any number.
    2. One table per suite: value ± stderr, item count, chance level, published value where known.
    3. Translation: chrF recomputed from the saved outputs (and checked against lm-eval's),
       chrF++, paired-bootstrap intervals for the pairs in config/report.yaml, and the worst items.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

from rig.bootstrap import clean, corpus_chrf, paired_bootstrap, sentence_chrf
from rig.collect import collect, load_samples, prompt_consistency
from rig.common import CONFIG_DIR, REPORTS_DIR, RESULTS_DIR, load_suites, load_yaml


def fmt(v, se=None, digits=1) -> str:
    if v is None or pd.isna(v):
        return "—"
    s = f"{v:.{digits}f}"
    if se is not None and not pd.isna(se):
        s += f" ± {se:.{digits}f}"
    return s


def md_table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def published_values() -> tuple[dict, dict]:
    p = CONFIG_DIR / "published.yaml"
    cfg = load_yaml(p) if p.exists() else {}
    notebook = cfg.pop("_notebook_reproduction", {})
    return cfg, notebook


def translation_items(run_dir: str) -> dict[str, dict]:
    """id -> {output, target, source} for one translation run."""
    items = {}
    for s in load_samples(Path(run_dir)):
        doc = s["doc"]
        src = doc.get("eng_Latn") if s["target"] == doc.get("tam_Taml") else doc.get("tam_Taml")
        items[str(s["id"])] = {"output": clean(s["output"]), "target": s["target"], "source": src}
    return items


def build(results_dir: Path = RESULTS_DIR, reports_dir: Path = REPORTS_DIR) -> Path:
    df = collect(results_dir)
    if df.empty:
        raise SystemExit(f"no runs under {results_dir}; run python -m rig.run first")
    suites, seed = load_suites()
    pub, notebook = published_values()
    rcfg = load_yaml(CONFIG_DIR / "report.yaml") if (CONFIG_DIR / "report.yaml").exists() else {}
    reports_dir.mkdir(parents=True, exist_ok=True)
    L: list[str] = []
    done = df[df.status == "done"]

    L.append("# Tamil benchmark report")
    L.append(f"Generated {time.strftime('%Y-%m-%d %H:%M')} from `{results_dir}` · {len(df)} runs · "
             f"{done.model.nunique()} models · seed `{seed}`")

    # ------------------------------------------------------------------ 1. checks
    L.append("\n## 1. Read this first")
    errors = df[df.status != "done"]
    if len(errors):
        L.append(f"\n**{len(errors)} run(s) failed — shown as ERROR below, never as zero:**\n")
        L.append(md_table(["model", "task", "reason"], [[r.model, r.task, r.reason or ""] for r in errors.itertuples()]))
    else:
        L.append("\n- All runs completed.")
    limited = done[done.limit.notna()]
    if len(limited):
        L.append(f"- **Smoke test:** {len(limited)} run(s) used only the first N items "
                 f"({sorted(set(int(x) for x in limited.limit))}). Do not report these numbers.")
    engines = done[["backend", "dtype"]].drop_duplicates()
    if len(engines) > 1:
        L.append(f"- **Mixed engines/precisions:** {engines.to_dict('records')}. Comparisons across them are not clean.")
    else:
        L.append(f"- One engine and precision for every run: {engines.to_dict('records')}.")
    pc = prompt_consistency(results_dir)
    pc = pc[pc.models >= 2] if not pc.empty else pc          # a check needs at least two models
    if not pc.empty:
        bad = pc[pc.identical_prompts == False]  # noqa: E712  (None means 'chat template', not a failure)
        L.append(f"- Identical prompts across models: checked on {int((pc.identical_prompts == True).sum())} task(s)"  # noqa: E712
                 + (f"; **mismatch on {list(bad.task)}**" if len(bad) else ", all identical."))

    # ------------------------------------------------------------------ 2. suites
    L.append("\n## 2. Results by suite")
    L.append("Cells: score ± standard error. Accuracy in %, translation in chrF. "
             "*paper* = value published by the model's authors, where one exists.")
    wide_rows = []
    for suite, specs in suites.items():
        sd = df[df.suite == suite]
        if sd.empty:
            continue
        L.append(f"\n### {suite}")
        tasks = [s.task for s in specs if s.task in set(sd.task)]
        header = ["model"] + tasks
        rows = []
        for model in sorted(sd.model.unique()):
            row = [model]
            for t in tasks:
                r = sd[(sd.model == model) & (sd.task == t)]
                if r.empty:
                    row.append("—"); continue
                r = r.iloc[0]
                cell = "ERROR" if r.status != "done" else fmt(r.value, r.stderr)
                if r.status == "done" and not pd.isna(r.limit):
                    cell += f" (n={int(r.n)}, smoke)"
                p = pub.get(model, {}).get(t)
                if p is not None:
                    cell += f" · *paper {p}*"
                row.append(cell)
                wide_rows.append({"suite": suite, "model": model, "task": t, "value": r.value, "stderr": r.stderr,
                                  "n": r.n, "status": r.status, "published": p})
            rows.append(row)
        spec_of = {s.task: s for s in specs}
        info = ["*settings*"] + [f"{spec_of[t].shots}-shot · {spec_of[t].metric}"
                                  + (f" · chance {spec_of[t].chance:g}" if spec_of[t].chance else "")
                                  + (" · chat" if spec_of[t].chat else "") for t in tasks]
        ns = ["*items*"] + [str(int(sd[sd.task == t].n.dropna().iloc[0])) if sd[sd.task == t].n.notna().any() else "—"
                            for t in tasks]
        L.append(md_table(header, rows + [info, ns]))
    pd.DataFrame(wide_rows).to_csv(reports_dir / "results_wide.csv", index=False)

    # ------------------------------------------------------------------ 3. translation
    tr = done[done.task.str.startswith("tr_")]
    if not tr.empty:
        L.append("\n## 3. Translation detail")
        L.append("chrF recomputed from the saved outputs (must equal lm-eval's), chrF++ for reference only, "
                 "and our earlier notebook result where one exists (phase-3 validation target).")
        rows, items_cache = [], {}
        for r in tr.sort_values(["task", "model"]).itertuples():
            it = translation_items(r.run_dir)
            items_cache[(r.model, r.task)] = it
            ids = sorted(it)
            hyps, refs = [it[i]["output"] for i in ids], [it[i]["target"] for i in ids]
            ours = corpus_chrf(hyps, refs)
            check = "ok" if abs(ours - r.value) < 0.05 else f"**differs from lm-eval ({r.value:.2f})**"
            nb = notebook.get(r.model, {}).get(r.task)
            rows.append([r.task, r.model, f"{ours:.2f}", check, f"{corpus_chrf(hyps, refs, plus_plus=True):.2f}",
                         str(len(ids)), f"{nb}" if nb is not None else "—",
                         f"{ours - nb:+.2f}" if nb is not None else "—"])
        L.append(md_table(["task", "model", "chrF", "check", "chrF++", "items", "notebook", "diff"], rows))

        bcfg = rcfg.get("bootstrap", {})
        boot_rows, skipped = [], []
        for a, b in bcfg.get("pairs", []):
            for task in sorted(tr.task.unique()):
                ia, ib = items_cache.get((a, task)), items_cache.get((b, task))
                if ia is None or ib is None:
                    skipped.append(f"{a} − {b} on {task}")
                    continue
                ids = sorted(set(ia) & set(ib))
                res = paired_bootstrap([ia[i]["target"] for i in ids], [ia[i]["output"] for i in ids],
                                       [ib[i]["output"] for i in ids], bcfg.get("resamples", 1000), bcfg.get("seed", 0))
                boot_rows.append({"a": a, "b": b, "task": task, **res})
        if boot_rows:
            bdf = pd.DataFrame(boot_rows)
            bdf.to_csv(reports_dir / "bootstrap.csv", index=False)
            L.append("\n### Paired bootstrap (A − B, chrF)")
            L.append(f"{bcfg.get('resamples', 1000)} resamples of the test sentences. If the 95% interval excludes "
                     "zero, the gap does not depend on which sentences were in the test set.")
            L.append(md_table(["A − B", "task", "gap", "95% interval", "p", "items"],
                              [[f"{r.a} − {r.b}", r.task, f"{r.delta:+.2f}", f"[{r.ci_low:+.2f}, {r.ci_high:+.2f}]",
                                f"{r.p:.3f}", r.n] for r in bdf.itertuples()]))
        if skipped:
            L.append(f"\n*Pairs skipped (a run is missing):* {len(skipped)}")

        k = rcfg.get("worst_items_per_task", 5)
        if k:
            L.append(f"\n### Worst {k} items per model and task (lowest sentence chrF)")
            for (model, task), it in sorted(items_cache.items()):
                scored = sorted(((sentence_chrf(v["output"], v["target"]), i, v) for i, v in it.items()),
                                key=lambda x: x[0])[:k]
                L.append(f"\n**{model} · {task}**\n")
                for sc, i, v in scored:
                    out = v["output"] or "(empty)"
                    out = out if len(out) <= 300 else out[:300] + f" … [{len(out)} chars]"
                    L.append(f"- `{i}` chrF {sc:.1f}  \n  src: {v['source']}  \n  out: {out}  \n  ref: {v['target']}")

    # ------------------------------------------------------------------ 4. caveats
    L.append("\n## 4. Settings and caveats")
    L.append("- Shots, metrics and chat-template policy per task are in `config/suites.yaml`; per-run details "
             "(model revision or file checksums, versions, GPU, exact command) in each run's `provenance.json`.\n"
             "- Translation tasks use our own template and FLORES-200 dev demonstrations; built-in lm-eval tasks "
             "use lm-eval 0.4.13's templates. Published numbers may have used other settings.\n"
             "- Training-data contamination is not controlled for: the developers of the evaluated models have not "
             "published their training data.\n"
             "- Accuracy differences smaller than about two standard errors are not distinguishable.")

    out = reports_dir / "report.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    df.to_csv(reports_dir / "results_long.csv", index=False)
    return out


def main() -> int:
    out = build()
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
