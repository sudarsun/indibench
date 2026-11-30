# Tamil LLM benchmark rig (lm-eval cross-check for indibench)

> **In indibench:** this folder is a separate, self-contained tool. It does not import indibench and indibench
> does not depend on it. It evaluates models with a second, independent engine (lm-evaluation-harness), so its
> numbers can be used to cross-check indibench's. The Dhīr results it produced are in
> [`docs/dhir_benchmark/`](../docs/dhir_benchmark/). The easiest way to run it is the notebook
> [`notebooks/tamil_rig_dhir.ipynb`](notebooks/tamil_rig_dhir.ipynb) on a single-GPU RunPod pod; run commands
> from this folder (`cd lm_eval_rig`).

An independent, reproducible evaluation of language models in Tamil (with English as a baseline), built for
Dr. Santhiappan's assessment of Dhīr 2B / 5B (ZenteiQ, IndiaAI Mission) alongside Agaram 2.5B, Sarvam-1 and
small Gemma 3 / 4 models.

It is a thin layer over [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) 0.4.13, the
neutral community harness: **our** task selection, prompts, settings and code; lm-eval only does the model
loading and scoring. The vendor's own rig (BrahmAI Eval) is reserved for a later cross-check.

## Principles

1. **Independence** — our tasks, our prompts, our sampling, our code.
2. **Same inputs for every model** — one task file, one data file, one seed; verified per task in every report
   (lm-eval's prompt hashes must match across models).
3. **Raw outputs kept** — every prompt, output and per-item score, for every run.
4. **Provenance** — every run records model revision or file checksums, data checksums, settings, versions, GPU.
5. **Honest uncertainty** — standard errors on accuracy, paired-bootstrap intervals on translation gaps,
   chance levels stated.
6. **Errors are errors** — a failed run is reported as ERROR, never as a score of zero.

## Layout

```
config/
  models.yaml        which models, where their weights are, pinned revisions, precision, batch size
  suites.yaml        which tasks, grouped into suites, with shots / metric / chance / chat-template policy
  published.yaml     published numbers shown next to ours (and our own earlier notebook results)
  report.yaml        which model pairs get a paired bootstrap; how many worst items to show
tasks/translation/   OUR six lm-eval task files (FLORES-200, IN22-Conv, IN22-Gen; both directions)
data/                translation data, prepared by rig.prepare_data (not in git)
rig/
  common.py          paths, config loading, task rendering, hashing, environment capture
  prepare_data.py    builds data/*.jsonl + MANIFEST.json (from downloads or from the Agaram notebook)
  run.py             one lm_eval invocation per (model, task): resume, logging, provenance, status
  collect.py         every run -> one table; per-item samples; prompt-identity check
  bootstrap.py       chrF and the paired bootstrap (same method as the Agaram notebook, section 11)
  report.py          reports/report.md + CSVs
tests/               54 tests; run without a GPU (a fake lm_eval stands in), one uses the real lm-eval
scripts/
  setup_gpu_machine.sh   install + login + run the tests on RunPod or a cluster node
  slurm_array.sh         one SLURM array element per (model, task)
results/<model>/<task>/  one folder per run (not in git), see "Reading a run" below
reports/                 generated report and tables (not in git)
```

## Quick start (RunPod or any Linux GPU machine)

```bash
# 0. Setup (once). Accept the licences on Hugging Face first: the Gemma repos, ai4bharat/IN22-Conv and IN22-Gen.
git clone <this repo> && cd tamil-rig
export HF_TOKEN=hf_...           # or set it in the pod's environment variables
bash scripts/setup_gpu_machine.sh   # installs, logs in, runs the tests

# 1. Data for the translation tasks (FLORES-200 tarball + IN22 from the Hub)
python -m rig.prepare_data --download
#    ...or reuse what the Agaram notebook already prepared, and fetch only IN22-Gen:
#    python -m rig.prepare_data --from-notebook /path/to/agaram_repro/data --in22-gen

# 2. See exactly what would run — nothing executes
python -m rig.run --dry-run --models qwen2.5-1.5b-instruct --suites tamil_knowledge

# 3. Run, collect, report
python -m rig.run --models qwen2.5-1.5b-instruct --suites tamil_knowledge --limit 50   # smoke test
python -m rig.report        # -> reports/report.md
```

`python -m rig.run --help` lists every option. Re-running the same command skips finished jobs; `--force` re-runs.

## Build phases

| Phase | What | Status |
|---|---|---|
| 0. Scaffold | folders, configs, README | **done** |
| 1. Dry rig | dry-run, collector, report, tests passing without a GPU | **done** — 51 tests pass; pipeline also exercised end to end with a tiny real model through real lm-eval |
| 2. First real run | `qwen2.5-1.5b-instruct` × `tamil_knowledge`, `--limit 50`, on a GPU | next |
| 3. Validate the rig | `agaram-2.5b-instruct`, `agaram-2.5b`, `sarvam-1` × `tamil_translation`: chrF must land within noise of our notebook results (the report's *notebook* column: 57.3, 55.9, 42.1, 45.9 …) | |
| 4. Dhīr | Dhīr 2B / 5B on every suite | gated on the model format, see below |
| 5. Baselines + report | all models, full sets, report to Dr. Santhiappan | |
| 6. Cross-check & extend | BrahmAI Eval on shared datasets; IndicIFEval; collaborator's sets | |

Phase 3 is the important one: the rig is pointed at a model we don't know only after it has reproduced
results we already trust.

## Reading a run: `results/<model>/<task>/`

| File | What it is |
|---|---|
| `status.json` | `done` or `error`, and the reason |
| `provenance.json` | model (revision, or checksums of a local folder), task settings, data manifest, engine, package versions, GPU, the exact command, duration |
| `command.txt` | the lm_eval command, copy-pasteable |
| `log.txt` | everything lm-eval printed |
| `tasks_used/` | the exact task files used (our tasks only) |
| `lm_eval_out/**/results_*.json` | lm-eval's scores |
| `lm_eval_out/**/samples_*.jsonl` | every item: the document, the prompt hash, the model's output, the reference |

## Adding things

- **A model:** add an entry to `config/models.yaml` (`path` = Hub id or local folder; pin `revision` for Hub
  models). Keep `backend` and `dtype` the same as every other model.
- **A built-in lm-eval task:** add a line to a suite in `config/suites.yaml`. Check the name exists:
  `lm_eval --tasks list | grep <name>`.
- **Our own task:** write a YAML in `tasks/` (copy a translation task as a template), name it with a prefix
  that cannot collide with built-ins, use `__DATA_DIR__/<file>` for local data, add it to a suite.
  `tests/test_same_items.py` picks it up automatically.

## Open decisions (to confirm with Dr. Santhiappan)

- **Shots:** 5-shot for knowledge and translation, 0-shot where the task fixes it. Published numbers may differ.
- **Chat template for Dhīr and other instruct models:** currently off everywhere except IFEval. Proposal: also
  run Dhīr's generation tasks with the chat template on (a second suite) and report both.
- **Full sets vs samples:** Tamil MMLU (`m_mmlu_ta`) is ~14k items; full set for the final table, `--limit` only
  for iteration (limited runs are flagged in the report).

## Known unknowns

- **Dhīr's format** gates phase 4. The AIKosh folder must be standard Hugging Face format (`config.json`,
  `*.safetensors`, tokenizer files; `chat_template.jinja` or a template in `tokenizer_config.json` for the chat
  runs). It is a mixture-of-experts model trained on TPUs: if Transformers cannot load it, loading becomes the
  first engineering task. Check with: `python -c "from transformers import AutoModelForCausalLM as M; M.from_pretrained('/workspace/models/dhir-2b')"`.
- **Gemma repo ids** in `models.yaml` are to be verified on Hugging Face before the run.
- **Contamination** is not controlled: the evaluated models' training data is unpublished.
