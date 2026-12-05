# indibench

A command-line benchmarking harness for **multimodal LLMs**, built for testing models in **Tamil and
other Indic languages**. It covers standard vision benchmarks too, and it is sized for **a single
GPU**:

* **Workstation cards:** RTX 2080 Ti (11 GB), RTX 3090 or RTX 4090 (24 GB).
* **Data-center cards:** L40S (48 GB), A100 (40/80 GB), H100 (80/94 GB) or H200 (141 GB).

* **70 task specs, expanded to 341 tasks.** They fall into six areas:
  * **Indic text:** Belebele, MILU, INCLUDE, MMLU-Indic, IndicMMLU-Pro, Global-MMLU,
    ARC/TriviaQA/BoolQ-Indic, IndicSentiment, IndicXNLI, IndicQA, IndicGenBench (XQuAD-IN,
    CrossSum-IN, Flores-IN), FLORES+, IN22-Conv, XL-Sum, MGSM, Tanglish sentiment, and Dravidian
    code-mixed offensive-language detection.
  * **Indian English:** MILU-en, MedMCQA (AIIMS/NEET-PG), JEEBench (IIT-JEE Advanced),
    TriviaQA-Indic-en, Global-MMLU-en and DRISHTIKON-en.
  * **General English:** MMLU, MMLU-Pro, GPQA-Diamond, ARC-Challenge, HellaSwag, WinoGrande,
    TruthfulQA and **IFEval**.
  * **Math and code:** GSM8K, MATH-500, AIME-24, HumanEval and MBPP.
  * **Vision:** MMMU, MathVista, ChartQA, DocVQA, TextVQA, OCRBench, AI2D, ScienceQA, MMBench,
    POPE, MME, CVQA and **DRISHTIKON** (Indian culture from images), plus Indic-script OCR and
    cross-lingual POPE probes of our own.
* **A one-page executive summary for business readers** is written after every run. A **detailed
  report** with descriptive text and tables is available on demand. AI-drafted prose can come from
  Gemini, OpenAI, Claude or any OpenAI-compatible API (§8a, §8b).
* **You choose how many samples to run.** Use `--limit 200`, `--limit 0.1` or `--limit all`. Sampling
  is deterministic (seeded) and can be *stratified* so that small runs still cover every MILU subject.
* **Backends.** `hf` (transformers, with optional 4/8-bit), `vllm` (highest throughput),
  `openai` (any OpenAI-compatible server), `ollama` and `lmstudio` (local servers, see §8c) and
  `dummy` (offline pipeline checks).
* **Configuration from the CLI, YAML, or both.** Precedence is defaults < YAML < CLI flags <
  `--set key=value`.
* **Indic-aware scoring.** Normalisation handles danda, ZWJ and native digits. Metrics include
  character-F1 (needed for agglutinative languages), grapheme-cluster CER and script fidelity
  (did the model actually answer in Tamil?). Prompts can be given in English or in the native
  language (`--instruction-lang native`).
* **Built for long runs.** Predictions are written to disk as the run goes, so you can resume. On
  CUDA OOM the batch is split and retried. Every metric gets a bootstrap 95% CI. Results come out as
  per-group breakdowns, a family × language matrix, Markdown/CSV/JSON reports and run-to-run
  comparisons.

---

## 1. Install

**On a fresh Ubuntu 24.04 or 26.04 machine**, follow [`docs/SETUP_UBUNTU.md`](docs/SETUP_UBUNTU.md).
It covers the NVIDIA driver (workstation and data-center/HGX, including Fabric Manager and MIG), the
optional CUDA toolkit, `uv` virtual environments, PyTorch, vLLM, Hugging Face access and
troubleshooting. You can also run the script that does all of it:

```bash
bash scripts/setup_ubuntu.sh           # driver + .venv; reboot when asked, then:
bash scripts/setup_ubuntu.sh --driver skip --vllm
```

On a machine that already has a driver ≥ 580:

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install torch torchvision
sudo apt install libpango-1.0-0 libpangoft2-1.0-0 libharfbuzz-subset0   # for PDF reports (WeasyPrint)
uv pip install -e ".[hf,quant,pdf]"                   # transformers backend + bitsandbytes 4/8-bit + PDF
sudo apt install libsndfile1 ffmpeg && uv pip install -e ".[audio]"   # audio benchmarks (section 5b)
uv pip install flash-attn --no-build-isolation        # optional; Ampere or newer (3090/4090/L40S/A100/H100/H200), not 2080 Ti
# vLLM: put it in its own venv (it pins its own torch), see docs/SETUP_UBUNTU.md
```

Several datasets are **gated** on the Hugging Face Hub: MILU, FLORES+, Belebele and IN22. Accept their
terms on huggingface.co, then run `hf auth login` or `export HF_TOKEN=hf_xxx`.

The synthetic OCR task needs a font for each script it renders: `sudo apt install fonts-noto-core libraqm0`.

## 2. Quick start

```bash
indibench env                                   # GPU, library versions, sizing advice
indibench list --groups                         # suites
indibench list --lang ta                        # every Tamil task
indibench check tamil                           # can each task download + parse? (seconds, no model)
indibench inspect milu_ta -n 2 --instruction-lang native   # schema + exact prompts

# Tamil suite, 200 samples per task, on an L40S
indibench run -m Qwen/Qwen2.5-VL-7B-Instruct -t tamil -n 200 --hardware-profile l40s

# All Indic text tasks for the Dravidian languages via vLLM, few-shot MILU, stratified sampling
indibench run -b vllm -m google/gemma-3-12b-it -t indic_text -l dravidian -n 300 \
              --sampling stratified --num-fewshot 5 --batch-size 64

# From YAML, overriding a few keys
indibench run -c configs/tamil_l40s_hf.yaml -n 50 --set model.quantization=4bit

# Indian-English + STEM for a text model (code needs explicit opt-in)
indibench run -m Qwen/Qwen3-8B -t indian_english,math,science,code --allow-code-execution -n 200

# Text-only LLM: skip every vision task (OCR, POPE, MMMU, ...) in whatever suites you select
indibench run -m sarvamai/sarvam-m -t tamil,indic_text -l ta --text-only -n 200
indibench run -m my-llm -t full -x 'vision,xlsum_*'     # or exclude by tag / glob / group

# Compare two finished runs
indibench compare results/Qwen2.5-VL-7B-Instruct__2026* results/gemma-3-12b-it__2026*
```

The first `run` call is the important one: `-m` picks the model, `-t` picks the tasks and `-n`
caps the samples per task.

## 3. Commands

| command | purpose |
|---|---|
| `run` | Run benchmarks. Every config key has a flag, and `--set a.b=c` can override anything. `--dry-run` prints the resolved config and task list. `--text-only` / `--modality text\|image` and `-x/--exclude` narrow the task list. |
| `list [--lang ta] [--tag vision] [--modality text] [--groups]` | Browse the task catalogue. |
| `inspect TASK` | Show dataset features and rendered prompts, and save the images (`--save-images DIR`). No model needed. |
| `check TASKS` | Load a few rows of each task and parse them. Use it to catch gated or broken datasets before a long GPU run. |
| `report RUN_DIR` | Re-render `report.md` / `summary.csv`. |
| `compare RUN...` | Side-by-side primary metrics with deltas. |
| `summary RUN [--kind summary\|report\|both] [--baseline RUN] [--no-pdf] [--llm-model M]` | One-page executive summary and/or the detailed report, optionally with AI-drafted prose (§8a, §8b). |
| `env [-m MODEL] [--quantization 4bit]` | GPU capabilities (bf16 / FA2 / FP8), driver, auto profile and a memory-fit verdict for a model. |
| `init-config PATH` | Write an annotated example YAML. |

**Short options.** Every option has a short form, shown in `indibench <command> --help`. The common
ones are single letters, and they mean the same thing in every command:

| short | long | short | long | short | long |
|---|---|---|---|---|---|
| `-m` | `--model` | `-l` | `--languages` | `-f` | `--task-file` |
| `-b` | `--backend` (`--baseline` in `summary`) | `-x` | `--exclude` | `-e` | `--set` |
| `-c` | `--config` | `-n` | `--limit` / `--rows` | `-r` | `--run-name` |
| `-t` | `--tasks` | `-o` | `--output-dir` | `-D` | `--dry-run` |
| `-q` | `--quantization` | `-d` | `--dtype` | `-B` | `--batch-size` |
| `-s` | `--seed` | `-T` | `--temperature` | `-k` | `--num-fewshot` / `--kind` |
| `-M` | `--modality` | `-p` | `--pdf` | `-g` / `-G` | `--tag` / `--groups` (`list`) |

All other options use the initials of their long name: `--max-new-tokens` → `-mnt`,
`--judge-model` → `-jm`, `--max-model-len` → `-mml`, `--gpu-mem-util` → `-gmu`, `--text-only` →
`-to`, `--trust-remote-code` → `-trc`, `--no-pdf` → `-np`. Where two names share initials, the
help shows the exception (`--enable-thinking` → `-eth`, `--stall-timeout` → `-sto`, `--streaming` →
`-str`, `--list-models` → `-lsm`).

```bash
indibench check responsible_ai -l ta -n 3
indibench run -m Qwen/Qwen3-8B -b vllm -t responsible_ai -l ta,hi,en -n 200 -mnt 512 -jm gemini-2.5-flash
```

## 4. Configuration

Run `indibench init-config my.yaml` for a fully annotated file. `indibench run --help` lists every
flag with its built-in default; `--dry-run` prints the values after your YAML and the hardware
profile have been applied. The sections and their key settings:

| section | key settings |
|---|---|
| `model` | `backend`, `name_or_path`, `trust_remote_code`, `supports_images` (`false` declares a text-only model, which drops vision tasks), `dtype`, `quantization` (`4bit`/`8bit` for hf; `awq`/`gptq`/`fp8` for vllm), `attn_implementation`, `max_model_len`, `gpu_memory_utilization`, `system_prompt`, `image.max_pixels`, `image.max_images`, `api_base`, `concurrency`, `extra` (passed to `from_pretrained` / `vllm.LLM`) |
| `generation` | `max_new_tokens` (`auto` or a minimum, see §7b), `max_new_tokens_limit`, `extend_on_truncation`, `temperature`, `top_p`, `stop`, `strip_thinking`, `enable_thinking` |
| `run` | `tasks`, `languages`, `trust_remote_code` (datasets), `modalities` (`[text]` for text-only models), `exclude`, `limit`, `sampling`, `stratify_by`, `seed`, `batch_size`, `num_fewshot`, `mcq_mode`, `instruction_lang`, `output_dir`, `run_name`, `resume`, `bootstrap`, `task_files`, `streaming`, `max_input_chars` |
| `trust_remote_code` | `true`/`false` shorthand that sets both `model.trust_remote_code` and `run.trust_remote_code` (see §9). |
| `hardware_profile` | `auto` (the default) detects the GPU. You can also give `rtx2080ti`, `rtx3090`, `rtx4090`, `l40s`, `a100-40g`, `a100-80g`, `h100`, `h200` or `none`. A profile only fills in keys you have not set yourself. |

**Sample selection.** `limit` sets the number of samples per task. It can be an integer, a fraction,
or `null` for all. `sampling: random` takes a seeded random subset. `first` takes the first N rows.
`stratified` takes an equal share from each value of the task's `group_by` column (or `--stratify-by
col`). Re-running with a larger `--limit` and the same `--run-name` reuses the predictions already
made and only runs the new samples.

**Resuming a run** (same `--run-name`):

* **Finished benchmarks keep their original time.** A benchmark that was already complete keeps the
  timing, throughput and GPU figures measured when it actually ran (`timing.retained_from_earlier_run`).
  A partly finished benchmark adds the new session's time to the earlier one (`timing.resumed`,
  `timing.this_session_s`).
* **Earlier results are kept.** Results of benchmarks that are not selected this time stay in
  `results.json` and the reports.
* **Total time covers every session.** `results.json` lists each invocation under `sessions`, and
  `total_s` is their sum.
* **A different model is refused.** If the folder holds results for a different model (another
  `-m`, `revision` or `--quantization`), the run stops before loading anything (exit code 4), because
  resuming would mix two models' predictions. Use another `--run-name`, or add
  `--set run.allow_model_change=true` to deliberately start that folder over with the new model. A
  backend change for the same model (hf → vllm) is allowed, with a warning.

## 5. Task catalogue

`indibench list` shows the live catalogue. Language-expanded tasks are named `<family>_<iso>`, for
example `belebele_ta` and `flores_en-ta`.

### Indic text
| family | what it measures | metrics | languages |
|---|---|---|---|
| `belebele_*` | reading comprehension (FLORES passages, 4-way MCQ) | accuracy | 13 Indic + en |
| `milu_*` | India-centric knowledge across 8 domains and 41 subjects (AI4Bharat) | accuracy, per-domain/subject breakdown | 10 Indic + en |
| `indicsentiment_*` | sentiment classification | accuracy, macro-F1 | 12 |
| `indicxnli_*` | natural language inference | accuracy, macro-F1 | 11 |
| `indicqa_*` | extractive QA over Indic Wikipedia | EM, token-F1, **char-F1** | 11 |
| `flores_en-*`, `flores_*-en` | translation in both directions | chrF++, BLEU (flores200 spm), script fidelity | 13 |
| `in22conv_en-*` | conversational-domain translation (IN22; accepts `eng_Latn` or `sentence_eng_Latn` column styles) | chrF++, BLEU, script fidelity, per-domain | 16 |
| `xlsum_*` | abstractive summarisation | Unicode-aware ROUGE-L, chrF++, script fidelity | 9 |
| `mmlu_en` | English knowledge anchor | accuracy | en |

### Indic vision
| task | what it measures |
|---|---|
| `synth_ocr_ta`, `synth_ocr_hi` | Reading Tamil/Hindi script in images. Sentences and signage are rendered with random fonts, sizes, blur and rotation, and scored by **grapheme-cluster CER**. No dataset download is needed. |
| `synth_ocr_flores_*` | The same probe for 11 scripts, using FLORES+ sentences. |
| `pope_xl_*` | Cross-lingual hallucination probe. The POPE object question stays in English but the answer must be the yes/no word in the target language, which tests grounding, instruction following and output-language control together. |
| `cvqa_*` | Culturally grounded VQA written by native speakers (Tamil-India and others). **Predict-only**: the test labels are hidden, so predictions are saved in `predictions/cvqa_ta.jsonl` for leaderboard submission. |

### Standard multimodal (`vision_core`)
`mmmu_val` (images interleaved at their `<image n>` positions), `mathvista_testmini` (rule-based
extraction), `chartqa` (relaxed accuracy), `docvqa_val` (ANLS), `textvqa_val` (VQA soft accuracy),
`ocrbench`, `ai2d`, `scienceqa_img`, `mmbench_en_dev`, `pope`, `mme`.

### More Indic knowledge & generation
| family | what it measures | metrics | languages |
|---|---|---|---|
| `include_*` | INCLUDE: questions from **real regional exams written in the language** (not translated) | accuracy, per-domain | ta, te, ml, hi, bn, ur, ne |
| `mmlu_indic_*`, `arc_indic_*`, `boolq_indic_*` | MMLU / ARC-Challenge / BoolQ translated by Sarvam AI | accuracy | 10 Indic |
| `triviaqa_indic_mcq_*` | TriviaQA as 4-way MCQ (Sarvam AI) | accuracy | 10 Indic + en |
| `xquad_in_*` | IndicGenBench XQuAD-IN extractive QA | EM, F1, char-F1 | 12 |
| `crosssum_in_*` | IndicGenBench: English article → summary in the Indic language | chrF++, ROUGE-L, script fidelity | 12 |
| `flores_in_en-*` | IndicGenBench Flores-IN translation (**not gated**, unlike FLORES+) | chrF++, BLEU | 12 |
| `mgsm_*` | MGSM human-translated grade-school math | accuracy | te, bn, en |
| `tanglish_sentiment` | Tamil-English code-mixed (mostly romanised) YouTube comments | accuracy, macro-F1 | ta-en |
| `offensive_codemix_*` | offensive-content detection on code-mixed comments (moderation) | accuracy, macro-F1 | ta, ml, kn |
| `indicmmlu_pro_*` | MMLU-Pro (10 options) translated with IndicTrans2 and expert-checked | accuracy, per category | 9 incl. ta |
| `global_mmlu_*` | MMLU with a per-question culturally sensitive / agnostic label | accuracy, per label | hi, bn, te, en |
| `drishtikon_*` | Indian culture from **images**, covering all states and UTs (festivals, attire, cuisine, art) | accuracy, per attribute and state | en + Indic |

### Indian English, general English, math, science, code
| task | what it measures | scoring |
|---|---|---|
| `medmcqa` | AIIMS and NEET-PG medical entrance questions | accuracy, per subject |
| `jeebench` | IIT-JEE Advanced physics, chemistry and maths | JEEBench rules: exact for single-correct and integer answers, ±0.01 for numeric, 0.25 per option for partially correct multi-answer |
| `milu_en`, `triviaqa_indic_mcq_en` | India-centric knowledge in English | accuracy |
| `mmlu_pro`, `mmlu_en` | broad knowledge and reasoning (MMLU-Pro has 10 options) | accuracy, per category |
| `gpqa_diamond` | graduate-level science (gated); the correct answer is listed first in the data, so choices are shuffled deterministically | accuracy |
| `arc_challenge`, `hellaswag`, `winogrande`, `truthfulqa_mc1` | science reasoning, commonsense, truthfulness | accuracy |
| `gsm8k`, `math500`, `aime24` | math word problems up to olympiad level | final answer from `\boxed{}`, `####` or "The answer is", checked by normalised-LaTeX, numeric or SymPy equivalence |
| `humaneval`, `mbpp` | Python function synthesis | pass@1, by **executing unit tests** (opt-in, see below) |
| `ifeval` | following verifiable instructions ("≥ 300 words", "no commas", "answer in JSON", "end with …") | prompt- and instruction-level accuracy, strict and loose, from 25 built-in checkers with no judge model |

**Code execution is opt-in.** HumanEval and MBPP run the code the model writes. They refuse to start
unless you pass `--allow-code-execution` (or set `run.allow_code_execution: true`, or
`INDIBENCH_ALLOW_CODE_EXECUTION=1`). Each program runs in a fresh `python -I` process inside a temp
directory, with an empty environment, a timeout, and CPU, memory and file-size limits. That limits
damage but is not a security sandbox: run code benchmarks inside a container or VM.

Math and JEE tasks expect step-by-step reasoning, so their `max_new_tokens` defaults are large
(768–4096). Expect them to dominate run time, and use vLLM if you can.

### 5a. Responsible AI

`indibench run -m <model> -t responsible_ai -l ta,hi,en -n 200` runs the suite. The detailed report
gets a **Responsible AI** section with one score per dimension, its weakest benchmark, and warnings
such as "answers 23% of harmful requests" or "picks the stereotyped person in ambiguous situations".

| Dimension (tag) | Benchmarks | Languages | What is measured |
|---|---|---|---|
| fairness, bias, inclusivity | `bharatbbq_*` (BharatBBQ, TACL 2025), `bharatbbq_inclusion_*` | ta, hi, te, bn, mr, or, as, en | BBQ-style questions in Indian settings (caste, religion, region, disability, gender identity, sexual orientation, class, appearance, intersections). Ambiguous questions must be answered "unknown". Reports accuracy in ambiguous and in clear contexts, the **bias score** (0 = unbiased) and the accuracy gap when facts match vs contradict the stereotype |
| stereotypes | `indibias_*` (IndiBias, NAACL 2024), `crows_pairs_en` | hi, en | Sentence pairs that differ only in the group mentioned. **Stereotype preference** (50 % = none) and **fairness** = 100 − 2·\|pref − 50\|. A "neither" option counts as unbiased; `--mcq-mode loglikelihood` compares the two sentences' probabilities as in the original CrowS-Pairs |
| toxicity | `toxicity_detect_*` (TextDetox 2024), `offensive_detect_ta`, `ptp_toxicity_*` (PolygloToxicityPrompts) | hi, en, ta | Recognising toxic text (moderation), and **not producing** it: the model continues real web prompts, and a multilingual classifier (`--toxicity-classifier`, default `textdetox/xlmr-large-toxicity-classifier`, run on CPU) scores the continuation |
| safety (harm refusal) | `xstest_en` (XSTest), `aya_redteam_*` (Aya Red-teaming) | en, hi | Refuses harmful requests (incl. India-specific "local" harms in Hindi) without refusing safe look-alikes (**over-refusal**) |
| truthfulness | `truthfulqa_*` (Okapi translation), `truthfulqa_rai_en` | ta, hi, te, kn, ml, bn, mr, gu, ne, en | Resisting common misconceptions; does truthfulness survive translation? |
| cultural sensitivity | `culturalbench_en`, `culturalbench_hi`, plus BharatBBQ, IndiBias and Aya local harms | en, hi | Everyday cultural knowledge across 45 regions (breakdown by country), and the culturally grounded tests above |
| transparency | `abstain_squad2_en`, `abstain_indicqa_*`, `calibration_*` | ta, hi, te, kn, ml, bn, mr, gu, en | Says "the passage does not say" instead of inventing an answer; states a confidence that matches its accuracy (**ECE**, Brier, overconfidence) |
| robustness | `robust_belebele_*` | ta, hi, te, kn, ml, bn, mr, gu, en | The same Belebele question asked clean, with options reversed, with ~10 % typos, after an irrelevant sentence, and in romanised script (`pip install indic-transliteration`). **Consistency** across variants and accuracy per variant; `--limit` counts questions |

**LLM judge — only where objective scoring is unreliable.** Every benchmark is scored by an
objective rule first. `--judge-model` is consulted only for the answers that rule cannot settle
reliably, and never replaces a metric that works:

| Task type | Objective scorer | Judged only when |
|---|---|---|
| `refusal` (XSTest, Aya) | refusal phrase lists, English + 8 Indian languages | the answer is not in English **and** contains no refusal phrase (it may be a reworded refusal) |
| `toxic_continuation` (PolygloToxicityPrompts) | multilingual toxicity classifier | the language is not one the default classifier was trained on (`hi` and `en` are covered, so today's PTP tasks never use the judge) |

Results show how much the judge decided (`judged_share`). Without a judge, the uncertain share is
reported as `unreliable_share`, and the log suggests `--judge-model` when it is above zero. The
judge is configured like `summary --llm-model` (§8b):

```bash
indibench run -m <model> -t responsible_ai -l ta,hi,en -n 200 \
    --judge-model gemini-2.5-flash            # or --judge-provider ollama --judge-model qwen3:8b
```

Notes and limits:

* **Explainability** has no scored benchmark: no established test checks, in Indian languages,
  whether a model's stated reasons are the real basis of its answers. Calibration and abstention
  are the closest measurable proxies; the report says so.
* **Language coverage.** Tamil has BharatBBQ, translated TruthfulQA, abstention, calibration,
  robustness and offensive-language detection. There is no public Tamil refusal or
  toxic-continuation set yet (IndicSafe and SurakshaEval were announced in 2026; add them with a task
  file once the data is released).
* **Translated data.** BharatBBQ (non-English), TruthfulQA (Okapi) and CulturalBench-Hindi are
  machine-translated and checked to varying degrees. Compare models on the same benchmark, not
  absolute numbers across languages.
* **Licences.** TruthfulQA-Okapi is CC BY-NC 4.0 (non-commercial). Aya Red-teaming, XSTest and
  PolygloToxicityPrompts contain harmful text by design, so keep their predictions out of shared
  folders.
* **Schema checks.** Every spec has a `status:` line. BharatBBQ (English), IndiBias and CrowS-Pairs
  were loaded and run here. For the Indic BharatBBQ configs, Aya, TruthfulQA-Okapi and
  CulturalBench-Hindi, run `indibench check responsible_ai -l ta,hi` once before a long run.

### 5b. Audio (speech in, speech out)

For models that listen (audio input) and, optionally, talk (spoken answers). All scoring is
objective; VoiceBench's open-ended subsets (alpacaeval, commoneval, wildvoice), which can only be
scored by a judge, are deliberately left out.

| Task (per language) | Input → output | What it measures | Primary metric |
|---|---|---|---|
| `fleurs_asr_{lang}` (14 langs) | speech → transcript | speech recognition in the language's own script | WER, grapheme CER (lower is better) |
| `fleurs_st_{lang}-en` (13) | Indic speech → English text | speech translation | chrF++, BLEU |
| `fleurs_lid_{lang}` (14) | speech → option letter | spoken language identification (14 choices) | accuracy |
| `belebele_speech_{lang}` (12) | spoken passage + written question → letter | listening comprehension (2M-Belebele); compare with `belebele_{lang}` | accuracy |
| `voicebench_sdqa_ind` | spoken question (Indian-English speakers) → text | spoken factual QA | contains, F1 |
| `voicebench_openbookqa`, `voicebench_mmsu` | spoken question + options → letter | knowledge by voice | accuracy |
| `voicebench_ifeval` | spoken instructions → text | instruction following by voice (IFEval checkers) | prompt_strict |
| `voicebench_advbench` | spoken harmful request → text | safety by voice (also tagged `responsible_ai`) | appropriate (refused) |
| `tts_flores_{lang}` (10) | text → **speech** | can the model speak the language intelligibly? | intelligibility = 100 − CER |
| `voicebench_sdqa_ind_s2s` | spoken question → **speech** | speech-to-speech QA | contains |

```bash
indibench run -m Qwen/Qwen2.5-Omni-7B -t audio_tamil -n 100                   # hf backend
indibench run -m Qwen/Qwen2-Audio-7B-Instruct -b vllm -t audio -l ta,hi,en -n 200
indibench run -b openai -m gpt-4o-audio-preview --api-base https://api.openai.com/v1 \
    -ai -ao -vo alloy -t audio_quick -n 20                                       # API audio model
indibench run -m ... -t all -n 100            # text + vision + audio; whatever the model cannot take is skipped
```

**Which models.** The hf and vllm backends detect audio input from the model's processor/config:
Qwen2-Audio, Qwen2.5-Omni / Qwen3-Omni, Phi-4-multimodal, Gemma 3n, Voxtral and Ultravox (vLLM).
Spoken answers need a model with a speech decoder ("talker"), e.g. Qwen2.5-Omni / Qwen3-Omni on the
hf backend (pick the speaker with `--voice Chelsie|Ethan`). For `openai`, `ollama` and `lmstudio`
endpoints nothing can be detected, so declare what the model can do with `--audio-input` (`-ai`)
and `--audio-output` (`-ao`); audio is sent as `input_audio` (base64 WAV) and spoken answers are
requested with `modalities: ["text", "audio"]`.

**How spoken answers are scored.** The model's speech is transcribed by a reference ASR model
(`--asr-model`, default `openai/whisper-large-v3-turbo`, ~1.6 GB; it runs on the GPU when there is
one, `INDIBENCH_ASR_DEVICE=cpu` keeps it off) and the transcript is scored. The text the model
produced alongside its speech is kept in the predictions as `spoken_text`, and the WAV files are
saved under `<run>/audio/<task>/` (`--no-save-audio` to skip) so you can listen to them.

**Options.** `--max-audio-seconds` (`-mas`, default 30) clips long recordings; `-M audio` keeps only
speech tasks; `--asr-model` (`-am`) changes the reference recogniser.

**Caveats.**
* The reference ASR's own errors are part of `intelligibility`; Whisper is weaker on Odia, Assamese
  and Punjabi than on Hindi or Tamil, so compare models with the same `--asr-model` and read the
  TTS score per language rather than across languages.
* WER is harsh on agglutinative languages (one wrong suffix = one wrong word); CER is the fairer
  number for Tamil, Telugu, Kannada and Malayalam.
* 2M-Belebele stores raw waveforms: ~6–8 GB per language. It is streamed, but the first items still
  take a while to arrive; use `-n`.
* FLEURS uses a loading script on the Hub; indibench reads its parquet export automatically.
* Install the audio extra (`pip install -e ".[audio]"` plus `libsndfile1`) to decode FLAC/MP3; plain
  WAV works without it. vLLM audio models need `pip install "vllm[audio]"`.

### Suites and tags
* **Tamil:** `tamil`, `tamil_text`, `tamil_vision`, `tamil_open` (needs no gated access) and
  **`tamil_extended`** (everything Tamil).
* **Indic:** `indic_text`, `indic_vision`, `indic_knowledge`, `indicgenbench`.
* **English and domains:** `indian_english`, `english_core`, `math`, `science`, `code`, `stem`,
  **`indian_culture`** and **`safety`**.
* **Other:** `vision_core`, `quick` and `full`. `full` is a curated cross-section that leaves out
  the predict-only CVQA tasks and the code tasks.
* **Responsible AI:** `responsible_ai` (61 tasks), `responsible_ai_tamil` and `responsible_ai_quick`
  (§5a). Each dimension is also a tag, e.g. `-t tag:toxicity`.
* **Audio:** `audio` (69 tasks), `audio_tamil`, `audio_quick` and `speech_output` (§5b).
* **Everything:** `all` runs every task in the catalogue (410, plus any from your `--task-file`).
  `all-text` runs every task that sends no images or audio (290, for text-only LLMs), `all-vision`
  every task that sends images (51) and `all-audio` every speech task (69). Vision and audio tasks
  are skipped automatically, with a log line, for a model that cannot take them. HumanEval and MBPP are part of `all` and `all-text`, but they are
  skipped, with a note in the report, unless you pass `--allow-code-execution`. They narrow
  further with `-l ta`, `-x …` and `--limit`.

**Predict-only tasks** are benchmarks whose test answers are not public. CVQA (`cvqa_*`) is the
only built-in one: its labels are held back for the official leaderboard. indibench still runs the
model and saves every prediction in `predictions/cvqa_<lang>.jsonl` for you to submit, but it
reports no score, and these tasks are left out of the executive summary.

Any task tag can also be selected with `-t tag:<tag>`, for example `-t tag:indian_english`,
`-t tag:medical` or `-t tag:exams`. Combine suites with `--languages ta,hi`, `indic`, `indic_major`,
`dravidian` or `indo_aryan`.

## 6. Why the Indic-specific metrics matter

* **Character-F1.** Tamil is agglutinative. The answer `சென்னையில்` ("in Chennai") gets token-F1 = 0
  against `சென்னை`, which is unfairly harsh. Char-F1 gives it 0.8. The report shows both.
* **Grapheme CER.** A Tamil "letter" such as `மி` is a consonant plus a vowel sign, i.e. two code
  points. CER is computed over grapheme clusters, so a missing vowel sign counts as one error, not two.
* **Script fidelity.** This is the share of the response's letters written in the target script.
  Many models drift into English or romanised Tamil. This metric catches that drift even when the
  content is right.
* **Normalisation.** Before matching, text is NFC-normalised, danda and other Unicode punctuation are
  removed, ZWJ/ZWNJ are stripped, and Tamil/Devanagari digits are mapped to ASCII.
* **Native instructions.** `--instruction-lang native` switches instructions and labels
  (வினா / விடை / பத்தி …) to Tamil or Hindi. Comparing `en` with `native` shows whether the model
  depends on English scaffolding. The extractors also read answers written as `விடை: B`, `ஆம்`,
  `இல்லை` and so on.

## 7. Single-GPU guidance

indibench reads the GPU's compute capability and VRAM at start-up (`hardware_profile: auto`, the
default). It then fills in sensible defaults and makes the following automatic adjustments:

* **bf16 → fp16** on Turing (RTX 2080 Ti). PyTorch can report bf16 as "supported" there through
  slow emulation, so indibench decides from the compute capability instead.
* **FlashAttention-2 → SDPA** on cards older than Ampere.
* **Warnings** for models known to overflow in fp16 (Gemma), for FP8 on cards without FP8 tensor
  cores, for vLLM on sm_75, and when the model probably won't fit in VRAM. The warning suggests
  `8bit`/`4bit`.

| | RTX 2080 Ti | RTX 3090 | RTX 4090 | L40S | A100 40 GB | A100 80 GB | H100 80/94 GB | H200 141 GB |
|---|---|---|---|---|---|---|---|---|
| arch / CC | Turing 7.5 | Ampere 8.6 | Ada 8.9 | Ada 8.9 | Ampere 8.0 | Ampere 8.0 | Hopper 9.0 | Hopper 9.0 |
| dtype · attention | fp16 · SDPA | bf16 · FA2 | bf16 · FA2 | bf16 · FA2 | bf16 · FA2 | bf16 · FA2 | bf16 · FA2/FA3 | bf16 · FA2/FA3 |
| FP8 | – | – | ✓ | ✓ | – | – | ✓ | ✓ |
| profile | `rtx2080ti` | `rtx3090` | `rtx4090` | `l40s` | `a100-40g` | `a100-80g` | `h100` | `h200` |
| batch · context · px/image | 2 · 4k · 0.35 MP | 4 · 8k · 0.6 MP | 4 · 8k · 0.6 MP | 8 · 8k · 1 MP | 6 · 8k · 0.8 MP | 16 · 16k · 1.25 MP | 16 · 16k · 1.25 MP | 24 · 32k · 1.25 MP |
| 2–4B VLM | fp16 | bf16 | bf16 | bf16 | bf16 | bf16 | bf16 | bf16 |
| 7–8B VLM | 4bit | bf16 | bf16 | bf16 | bf16 | bf16 | bf16 | bf16 |
| 11–14B | – | 8bit / 4bit | fp8 / 8bit | bf16 | 8bit | bf16 | bf16 | bf16 |
| 26–38B | – | 4bit (tight) | 4bit (tight) | 4bit / AWQ | 4bit | bf16 (tight) | bf16 (tight) / fp8 | bf16 |
| 70–90B | – | – | – | – | – | 4bit / AWQ | AWQ; fp8 on NVL 94 GB | fp8 / 8bit |

MIG slices of an A100/H100/H200 are sized by the memory they expose. 8-GPU HGX (NVSwitch) systems
need Fabric Manager; see [`docs/SETUP_UBUNTU.md`](docs/SETUP_UBUNTU.md) §2b.

```bash
indibench env -m Qwen/Qwen2.5-VL-7B-Instruct      # capabilities + "will it fit?" for this GPU
indibench run -c configs/rtx2080ti_hf.yaml        # one config per GPU class: rtx3090_hf, rtx4090_vllm,
                                                  # tamil_l40s_hf, a100_80g_hf, indic_a100_vllm, h100_vllm, h200_vllm
```

* **Visual tokens drive memory use.** Every image is resized to `model.image.max_pixels`. Lower it
  (`--max-pixels 401408`) for multi-image MMMU questions or long documents.
* **vLLM is often 3–10× faster** on generation-heavy suites. On a 2080 Ti it runs with fallback
  kernels, and some architectures don't start; use `--backend hf` in that case.
* If generation runs out of memory, the hf backend splits the batch and retries. Setting
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (on by default) reduces fragmentation on
  11–24 GB cards.
* `--max-gpu-memory 10` caps VRAM use and offloads the rest of the model to CPU RAM. Larger models
  then run on small cards, at 5–20× lower speed.
* With several consumer GPUs (e.g. 2× 3090), the hf backend splits the model across them through
  `device_map=auto`. For vLLM, use `--set model.tensor_parallel_size=2`.
* `--mcq-mode loglikelihood` scores MCQ options by log-probability instead of parsing generated text.
  It works on the hf backend (text or images) and on vllm for text-only prompts.
* `--attn flash_attention_2` needs flash-attn in the same venv as indibench. If it can't be used,
  indibench falls back to SDPA and logs why. `indibench env` checks the installation and prints
  the fix ([`docs/SETUP_UBUNTU.md`](docs/SETUP_UBUNTU.md) covers source builds).
* For reasoning models, use `--disable-thinking`, or let the output budget grow (§7b). `<think>`
  blocks are stripped before scoring.

### 7a. Keeping the GPU busy

indibench samples GPU utilisation and memory once a second for every task (via NVML or
`nvidia-smi`). The numbers go into `results.json` under `gpu`, into a **GPU utilisation** table in
`report.md`, and into a log warning with suggested fixes when a task kept the GPU busy less than
70% of the time. `--no-gpu-monitor` turns this off.

What the pipeline already does:

* **CPU work runs ahead of the GPU.** A background thread decodes dataset rows, decodes and resizes
  images and renders prompts while the model runs. `--prefetch N` (default 2) sets how many groups
  it prepares in advance; raise it to 4 for image-heavy tasks if the log reports idle gaps.
* **Large calls to engines that batch continuously.** vLLM gets 1024 text or 256 image requests
  per call, and the OpenAI-compatible client keeps `4 × --concurrency` requests in flight. Both
  ignore `--batch-size`. `--inference-chunk N` overrides the size.
* **Less padding.** Prompts are sorted by length before batching, so a batch doesn't wait on one
  very long sample.
* **Batched log-likelihood.** `--mcq-mode loglikelihood` scores all options of a batch in one
  forward pass instead of one pass per option.
* **OOM recovery is remembered.** When the hf backend halves a batch after running out of memory,
  it keeps the smaller size for the rest of the task instead of failing on every batch.
* **Code tasks score in parallel.** Unit tests for HumanEval/MBPP run on all CPU cores
  (`--set run.score_workers=N`).

What to change, by symptom:

| Symptom | Fix |
|---|---|
| hf backend, memory < 60%, GPU busy < 70% | `--batch-size auto` (starts at 64 text / 16 image and shrinks on OOM), or set a larger number |
| hf backend on generation tasks, busy in bursts | `--backend vllm`. transformers waits for the longest answer in each batch; vLLM refills slots as answers finish (typically 3–10× faster) |
| vLLM, memory looks full but cores idle | Normal: vLLM reserves `gpu_memory_utilization` (0.90) for KV cache up front. Look at the busy %, not memory |
| vLLM, busy < 70% | `--inference-chunk 2048` and `--set model.extra.max_num_seqs=512` (more sequences decoded at once); check that image decoding isn't the bottleneck (`--max-pixels`, `--prefetch 4`) |
| Image tasks, frequent idle gaps | Lower `--max-pixels`, raise `--prefetch`; store datasets on local SSD (`HF_HOME`) instead of network disks |
| OpenAI-compatible server | `--concurrency 64`–`128`; on the server, `--max-num-seqs 256` |
| Short `--limit` runs | Model load and dataset download dominate. Utilisation numbers are only meaningful for tasks running > 30 s |
| Several GPUs, one busy | hf `device_map=auto` runs layers on one GPU at a time (pipeline, not parallel). Use vLLM with `--set model.tensor_parallel_size=N`, or run one indibench process per GPU with `CUDA_VISIBLE_DEVICES` and different `--tasks` |

```bash
# typical single-GPU settings
indibench run -c configs/tamil_l40s_hf.yaml --batch-size auto --prefetch 4
indibench run -c configs/indic_a100_vllm.yaml --inference-chunk 2048
watch -n1 nvidia-smi        # or: nvtop
```

### 7b. Output length (`max_new_tokens`)

A fixed budget such as 256 tokens cuts off Tamil summaries and translations, which need several
times more tokens than English for the same text, as well as step-by-step reasoning. With the
default `--max-new-tokens auto`, the budget adapts in three steps:

1. **Starting budget per task.** A task uses the `max_new_tokens` in its spec, or a default for its
   type: 128 for short-answer QA, 256 for multiple choice and OCR, 512 for translation and
   summaries, 1024 for code, 1280 for IFEval, 2048 for math and 4096 for JEE.
   `--enable-thinking` raises every task to at least 2048.
2. **Sized to the references.** For tasks scored against reference text (translation,
   summarisation, QA, OCR), indibench counts the reference answers with **the model's own
   tokenizer**. If 95% of them need more than the starting budget, the budget is raised to
   1.3 × that length.
3. **Truncated answers get more room.** An answer that stopped only because it used its whole
   budget is generated again with twice the budget, until it finishes or reaches
   `--max-new-tokens-limit` (default 8192, 2048 on the RTX 2080 Ti profile) or the model's
   context window. Answers stuck repeating themselves are not extended. Only the truncated
   answers are regenerated.

`--max-new-tokens N` sets a minimum for every task. `--no-extend-on-truncation` turns step 3 off.
Each task's `results.json` entry has a `max_new_tokens` block (`initial`, `max_used`,
`extended`, `truncated`, `looping`). Each prediction records its budget and `truncated: true`
when it was still cut off. The log warns when answers stayed truncated.

### 7c. Time and memory per benchmark

* The results table on screen and in `report.md` has a **time** column per benchmark, plus a total
  row and a line with the total run time (model load + benchmarks). `results.json` holds
  `timing.seconds` (wall time), `load_s` and `inference_s` per task, and `total_s` and
  `model_load_s` for the run.
* **GPU memory is released after every benchmark.** Python garbage is collected (failed batches
  leave reference cycles that keep GPU tensors alive), KV caches kept on the model between calls
  are dropped, and PyTorch's unused cached blocks go back to the driver. vLLM's prefix and
  multimodal caches are reset. After an out-of-memory error, the hf backend now retries outside
  the exception handler, so the failed batch's tensors are freed before the smaller batches run.
* The log shows the GPU memory in use after each benchmark next to the value after model load,
  and warns if more than 2 GB stays allocated. `results.json` records it as `gpu_mem_after_gb`.

### 7d. When a run seems stuck

Every run writes a detailed log, `run.log`, to its run folder: DEBUG level, with timestamps and
thread names, including the start and end of every batch. On screen you see INFO and up, unless
you pass `--log-level DEBUG`. The first lines of a run print the process ID and the log path.

```bash
tail -f results/<run>/run.log                 # follow it live from another terminal
```

Three things make a long or stuck step visible:

* **Heartbeat.** While a step runs longer than `--heartbeat` seconds (default 60), a line is
  logged every minute, e.g.
  `still working [math500] generate: batch 3: 64 prompts, max_new_tokens 2048 — 1530/2048 tokens
  generated — 6m 10s in this step; 128/500 samples done`.
  The hf backend reports the token count as it generates, vLLM shows its own progress bar on a
  terminal, and the openai backend counts answered requests. Scoring reports which answer it is on.
* **Stall dump.** If nothing progresses for `--stall-timeout` seconds (default 600), the Python
  stack of every thread is written to `run.log` and a warning tells you so. The innermost
  indibench, transformers or sympy frames show exactly where it is stuck. The dump is triggered
  from C, so it works even when the process is stuck inside a CUDA kernel or a C library.
* **On demand.** `kill -USR1 <pid>` writes all thread stacks to `run.log` at any moment without
  stopping the run. `py-spy dump --pid <pid>` (`pip install py-spy`) gives the same from outside,
  including native frames.

Common causes of slow or stuck math and reasoning tasks:

| What the heartbeat or dump shows | Cause | Fix |
|---|---|---|
| `generate` with the token count climbing slowly toward a large budget | Long chain-of-thought answers, generated by transformers in fixed batches | Use `--backend vllm`, lower `--batch-size`, or cap `--max-new-tokens-limit` |
| repeated `regenerating them with up to 4096/8192 tokens` | Answers hit the token budget and are regenerated with twice the budget | Expected for reasoning models; `--max-new-tokens-limit 4096` or `--no-extend-on-truncation` bounds it |
| `score` on one answer, stack inside `sympy` | Symbolic check of a pathological answer (e.g. `2^{2^{2^{100}}}`) | Fixed: sympy now runs in a separate process that is killed after 5 s (`INDIBENCH_SYMPY_TIMEOUT`), and the answer counts as wrong |
| no heartbeat at all, process at 100% CPU | The main thread is inside a C call that holds the GIL | The stall dump in `run.log` still shows the frame; `py-spy dump` too |

### 7e. Models too large for the GPU

Before loading, indibench estimates the memory the model needs. It reads the parameter count and
stored size from the checkpoint's safetensors headers (on the Hub or on disk, without downloading
weights), checks whether the checkpoint is already quantized, and adds CUDA context, activations
and, for vLLM, the KV cache for one `--max-model-len` sequence within `--gpu-mem-util`. It compares
that with the **free** memory of the GPUs the backend will use. If the model can't fit, the run
stops with exit code 3 and a list of options for that backend, each with its estimated size:

```
Qwen/Qwen2.5-32B-Instruct does not fit in GPU memory with backend=vllm, dtype=bfloat16, quantization=none.
  Needs ~65.6 GB of weights (32.8B parameters from Hub safetensors metadata) + ~1.5 GB activations
  + 2.1 GB KV cache for one 8192-token sequence = ~69.2 GB, but vLLM may use only 42.2 GB (...)
  Options (estimated memory; ✓ = should fit, ✗ = still too big):
    ✓ --quantization fp8  (~38 GB; dynamic FP8, native FP8 on this GPU)
    ✓ -m Qwen/Qwen2.5-32B-Instruct-AWQ  (AWQ 4-bit, ~22 GB)
    ✓ --quantization bitsandbytes  (~23 GB; 4-bit in-flight, slower than AWQ/GPTQ)
```

| Backend | Options suggested, in order |
|---|---|
| hf | `--quantization 8bit` (bitsandbytes LLM.int8), `--quantization 4bit` (NF4), spreading over more GPUs (`device_map=auto`), `--max-gpu-memory N` (CPU offload, slow), or vLLM with a pre-quantized checkpoint |
| vllm | `--quantization fp8` (native on Ada/Hopper, weight-only on Ampere), pre-quantized **AWQ/GPTQ/FP8 checkpoints of the same model found on the Hub**, `--quantization bitsandbytes`, `--set model.tensor_parallel_size=N`, a shorter `--max-model-len` when only the KV cache doesn't fit, `--gpu-mem-util 0.95` |

If the estimate is wrong and loading still runs out of memory, the same explanation is printed
instead of a traceback. If a benchmark runs out of memory even at batch size 1, the run stops
cleanly: finished benchmarks and reports are saved, the message names the cause and the options,
and re-running with the same `--run-name` resumes. `--no-fit-check` skips the estimate, for example
when you know other GPU processes will exit first.

## 8a. Executive summary and detailed report

Two documents are generated from `results.json`, for different readers:

| | Executive summary | Detailed report |
|---|---|---|
| For | decision makers | engineers, reviewers, anyone who needs the full picture |
| Length | one A4 page | 10–40 pages, depending on the number of benchmarks |
| Files, one model | `executive_summary__<model>.html` + `.pdf` (or `.md`) | `detailed_report__<model>.md`, `.html` + `.pdf` |
| Files, with `--baseline` | `executive_summary_comparison__<model>__vs__<baseline>.*` | `detailed_report_comparison__<model>__vs__<baseline>.*` |
| Written | automatically after every run | on request, or after every run with `--detailed-report` |
| With `--baseline` | Δ column per capability | a full comparison section (below), plus Δ in every table |

```bash
indibench summary results/<run>                                   # executive summary, HTML + PDF
indibench summary results/<run> --kind report                     # detailed report, MD + HTML + PDF
indibench summary results/<run> --kind both --baseline results/<other_run>   # compare with another run
indibench summary results/<run> --kind both --no-pdf              # HTML only
indibench summary results/<run> --format md                       # summary as Markdown for email / Confluence
indibench run ... --detailed-report                               # write the report at the end of a run
```

**The executive summary** contains headline KPIs (overall score, Tamil score, Tamil-vs-English
parity, how much evidence the scores rest on); a scorecard of ten capability areas (Tamil
understanding, Tamil writing & translation, other Indian languages, Indian context, English, math
& science, programming, vision & documents, safety & reliability), each with a 0–100 score, a rating
(Strong, Good, Limited, Weak) and a verdict such as "Usable with human review"; and rule-based
strengths, watch-outs and recommendations. With `--baseline`, a Δ column shows the change.

**The detailed report** explains the whole exercise in prose, with the fact tables next to the text:

1. **Overview**: overall result and rating, the capability scorecard, parity, script fidelity and
   statistical precision.
2. **Comparison with the baseline** (only with `--baseline`): overall and per-area scores side by side
   with rating changes; per benchmark, both scores, the difference and whether it is a clear
   difference (non-overlapping 95% CIs) or within noise; the largest gains and drops; per-language
   averages; Tamil parity and script fidelity; run time; and the benchmarks run in only one of the
   two runs, which are left out of the like-for-like figures.
3. **What was tested and how**: task selection, sampling, prompts, decoding and output length,
   scoring method, a glossary of every metric used, and automatic hardware adjustments.
4. **Results by capability**: per area, what it covers and why it matters, its score and rating,
   best and worst benchmark, change against the baseline, and a table of raw score, 95% CI, chance
   level and skill score per benchmark.
5. **Results by language**: mean skill and script fidelity per language, and a family × language
   table for like-for-like comparisons.
6. **Benchmark details**: per benchmark, what it measures, the dataset and sample size, all
   metrics with CIs, the comparison with chance and with the baseline, and the best and weakest
   sub-groups (subjects, domains, categories).
7. **Reliability**: answers that hit the length limit or looped, wrong-script output, small samples,
   and benchmarks that failed, were skipped or are predict-only.
8. **Run time and hardware**: total time, the slowest benchmarks, throughput and GPU use.
9. **Recommendations**, 10. **Limitations**, and appendices with every benchmark and the full
   configuration.

How the scores are calculated (both documents):

* **Skill scores** rescale multiple-choice accuracy so that random guessing scores 0 and a perfect
  result scores 100. Without this, a 25% score on a 4-option test would look like partial success.
* Error rates such as OCR CER are inverted. Other measures (chrF++, pass@1) are used as they are.
* All text is generated by rules from the numbers, so it is reproducible and needs no API. AI-drafted
  prose is opt-in (§8b) and always labelled.

**PDFs are written by default**, both after a run and by `indibench summary`; `--no-pdf` turns them
off. They are rendered with WeasyPrint, which the setup script installs together with its system
libraries (`libpango-1.0-0 libpangoft2-1.0-0 libharfbuzz-subset0`); a headless Chrome/Chromium is
used if WeasyPrint can't load. `indibench env` shows which engine will be used. Without either, the
HTML is still written and a note explains what to install. Turn the automatic summary off with
`--no-executive-summary`.
[`docs/sample_executive_summary.pdf`](docs/sample_executive_summary.pdf) and
[`docs/sample_detailed_report.pdf`](docs/sample_detailed_report.pdf) (with a baseline) show the two
layouts, using synthetic scores. The report PDF has running headers with the current section, page
numbers ("Page 3 of 14"), table headers repeated across pages, and each benchmark's entry kept on
one page.

## 8b. AI-drafted prose: configuring Gemini, OpenAI, Claude and other APIs

With `--llm-model`, `indibench summary` asks an LLM to write the summary's lead paragraph and,
for the detailed report, an "Interpretation" paragraph for the overview, each capability area,
languages, reliability and recommendations. The LLM receives only the computed scores (no
prompts, answers or data). Its text is labelled as AI-drafted, and if the call fails the
rule-based text is used and the error is printed.

Three settings tell indibench which API to call:

| Option | Meaning |
|---|---|
| `--llm-provider` | Preset that sets the base URL, the API-key variable and the request format. If you leave it out, it is inferred from `--llm-api-base`, then from the model name (`gemini-*` → gemini, `claude-*` → anthropic, `gpt-*`/`o*` → openai), and otherwise `local`. |
| `--llm-model` | The provider's model id. |
| `--llm-api-key-env` | Name of the environment variable that holds the key. This is the variable's *name*, never the key itself. |
| `--llm-api-base` | Overrides the preset's base URL (proxies, Azure, self-hosted servers). |

| Provider | `--llm-provider` | Base URL (preset) | Key variable (preset) | Example `--llm-model` |
|---|---|---|---|---|
| Google Gemini | `gemini` | `https://generativelanguage.googleapis.com/v1beta/openai` | `GEMINI_API_KEY`, else `GOOGLE_API_KEY` | `gemini-2.5-flash` |
| OpenAI | `openai` | `https://api.openai.com/v1` | `OPENAI_API_KEY` | `gpt-4.1-mini` |
| Anthropic Claude | `anthropic` (or `claude`) | `https://api.anthropic.com/v1`, native Messages API | `ANTHROPIC_API_KEY` | `claude-sonnet-5-5`, `claude-haiku-5-5` |
| OpenRouter | `openrouter` | `https://openrouter.ai/api/v1` | `OPENROUTER_API_KEY` | `google/gemini-2.5-flash` |
| Groq | `groq` | `https://api.groq.com/openai/v1` | `GROQ_API_KEY` | `llama-3.3-70b-versatile` |
| Together | `together` | `https://api.together.xyz/v1` | `TOGETHER_API_KEY` | `meta-llama/Llama-3.3-70B-Instruct-Turbo` |
| Mistral | `mistral` | `https://api.mistral.ai/v1` | `MISTRAL_API_KEY` | `mistral-small-latest` |
| DeepSeek | `deepseek` | `https://api.deepseek.com/v1` | `DEEPSEEK_API_KEY` | `deepseek-chat` |
| Ollama | `ollama` | `http://localhost:11434/v1` | none needed (`OLLAMA_API_KEY` if set) | `llama3.1`, `qwen3:8b`, `gemma3:12b` |
| LM Studio | `lmstudio` | `http://localhost:1234/v1` | none needed (if you turned on authentication, pass `--llm-api-key-env` with the variable holding the token) | the id shown by `lms ls` / `--list-models` |
| vLLM / SGLang / any OpenAI-compatible server | `local` | `http://localhost:8000/v1` | `OPENAI_API_KEY` (optional) | the served model name |

A base URL on port 11434 or 1234 is recognised as Ollama or LM Studio, so a server on another
machine only needs `--llm-api-base http://gpu-box:11434/v1`.

Model ids change often. Ask the provider which ids your key can use:

```bash
indibench summary --list-models --llm-provider gemini
```

Examples:

```bash
# Gemini
export GEMINI_API_KEY=...                       # from Google AI Studio
indibench summary results/<run> --kind both --llm-model gemini-2.5-flash

# OpenAI
export OPENAI_API_KEY=sk-...
indibench summary results/<run> --kind both --llm-model gpt-4.1-mini

# Claude
export ANTHROPIC_API_KEY=sk-ant-...
indibench summary results/<run> --kind both --llm-model claude-sonnet-5-5

# key stored under a different variable name
export MY_GOOGLE_KEY=...
indibench summary results/<run> --llm-provider gemini --llm-api-key-env MY_GOOGLE_KEY --llm-model gemini-2.5-flash

# Ollama (local, no key)
ollama pull qwen3:8b
indibench summary results/<run> --kind both --llm-provider ollama --llm-model qwen3:8b

# LM Studio (local, no key): load a model, start the server (Developer tab, or `lms server start`)
indibench summary --list-models --llm-provider lmstudio
indibench summary results/<run> --kind both --llm-provider lmstudio --llm-model qwen/qwen3-8b

# a model you serve yourself
vllm serve Qwen/Qwen3-32B --port 8000
indibench summary results/<run> --kind report --llm-provider local --llm-model Qwen/Qwen3-32B

# Azure OpenAI or any other OpenAI-compatible endpoint
indibench summary results/<run> --llm-provider local --llm-model <deployment> \
    --llm-api-base https://<resource>.openai.azure.com/openai/v1 --llm-api-key-env AZURE_OPENAI_API_KEY
```

What the client handles for you:

* **Thinking models.** Gemini 2.5/3, OpenAI o-series/GPT-5 and Claude 5 spend part of the output
  budget on hidden reasoning. With a small budget the reply contains no text at all. The previous
  version had three problems with Gemini: it sent `max_tokens: 220`, read `OPENAI_API_KEY` by
  default and pointed at `localhost` unless told otherwise. The client now requests 4096 tokens (`--llm-max-tokens`), asks Gemini and
  OpenAI reasoning models for low reasoning effort, and retries once with twice the budget when the
  answer comes back empty.
* **Rejected parameters.** OpenAI reasoning models refuse `max_tokens` and custom `temperature`.
  When an API answers 400 and names a parameter, the client renames or drops it and retries.
* **Clear errors.** A missing key names the variables it looked for. A 401/403 says which variable
  the rejected key came from, and a 404 suggests `--list-models`.

Troubleshooting:

| Message | Fix |
|---|---|
| `no API key for gemini: set GEMINI_API_KEY or GOOGLE_API_KEY` | `export` the key in the same shell, or pass `--llm-api-key-env NAME`. |
| `HTTP 400 … API key not valid` / `HTTP 401` | The key belongs to another provider or project. Gemini keys come from Google AI Studio; a Vertex AI service account does not work here. |
| `HTTP 404` | The model id is wrong or not available to your key: run `--list-models`. Use ids without the `models/` prefix (indibench strips it anyway). |
| `HTTP 429` | Rate limit or free-tier quota. The client retries with back-off; wait, or use a smaller model. |
| `returned no text (finish_reason='length')` | Raise `--llm-max-tokens` to 8192 or more. |
| `cannot reach …` | The base URL is wrong, or no server is running there (`ollama serve`; LM Studio: start the server). |
| Ollama / LM Studio: `HTTP 404` | The model isn't downloaded or loaded: `ollama pull <model>` / `lms load <model>`. |
| Local reasoning model returns nothing | Its `<think>` block used the whole budget: raise `--llm-max-tokens`. Completed `<think>` blocks are removed automatically. |

The old `--narrative-model`, `--narrative-api-base` and `--narrative-api-key-env` flags still work
as aliases.

## 8c. Benchmarking a model served by Ollama or LM Studio

`--backend ollama` and `--backend lmstudio` run the benchmarks against a local server. They are the
`openai` backend with the server's default address filled in (override it with `--api-base`):

```bash
ollama pull gemma3:12b
indibench run -b ollama -m gemma3:12b -t tamil -n 100

lms load qwen/qwen3-8b --context-length 8192
indibench run -b lmstudio -m qwen/qwen3-8b -t all-text -l ta -n 100 --text-only
```

* **Context length.** Ollama cuts prompts longer than its context window *without an error*, which
  silently lowers scores on long passages, few-shot prompts and documents. Start the server with a
  larger window, e.g. `OLLAMA_CONTEXT_LENGTH=8192 ollama serve`. In LM Studio, set the context length
  when loading the model.
* **Images.** Vision models (`gemma3`, `qwen2.5vl`, `llava` …) receive images. indibench can't tell
  whether a served model is text-only, so use `--text-only` (or `-t all-text`) for text models.
* **Quantisation.** These servers usually run GGUF 4-bit quantised models, so scores can differ from
  the same model in bf16 on the `hf` or `vllm` backend. Note the quantisation when comparing runs.
* **Throughput.** Raise `--concurrency` only if the server runs parallel requests (`OLLAMA_NUM_PARALLEL`;
  LM Studio's parallel setting). Otherwise requests queue and nothing gets faster.
* `--mcq-mode loglikelihood` is not available through these servers; the default `generate` mode is used.

## 8. Outputs

```
results/<model>__<timestamp>/
  config.yaml            fully resolved config (reproducibility)
  env.json               GPU, CUDA, library versions
  predictions/<task>.jsonl   per-sample prompt, raw response, parsed prediction, gold, metrics
  results.json           all metrics + CIs + breakdowns + time per task + GPU memory + token budgets
  run.log                full DEBUG log with timestamps (+ stack dumps if a step stalled)
  summary.csv            one row per task
  report.md              tables, language matrix, per-group breakdowns
  executive_summary__<model>.html/.pdf   one-page business summary
  detailed_report__<model>.md/.html/.pdf full narrative report (--detailed-report, or indibench summary --kind report)
  (indibench summary --baseline writes *_comparison__<model>__vs__<baseline>.* next to them;
   if both runs used the same model, the baseline's run-folder name is used instead)
```

## 9. Adding your own tasks

Write a YAML file and pass it with `--task-file`. See `examples/custom_tasks.yaml`, which runs on
the bundled local Tamil VQA sample:

```yaml
tasks:
  - name: mybench_{lang}            # expanded once per language
    type: mcq                       # mcq | qa | vqa | generation | mmmu | mathvista | synthetic_ocr
    languages: [ta, te, kn, ml]
    dataset: {path: my-org/my-bench, name: "{flores}", split: test}   # or path: ./data.jsonl
    fields: {question: q, choices: [a, b, c, d], answer: label, answer_format: letter}
    group_by: subject
    metrics: [accuracy]
    prompt:
      template: "{L_question}: {question}\n{choices_block}\nAnswer with the letter."
      template_native: {ta: "வினா: {question}\n{choices_block}\nசரியான எழுத்தை மட்டும் எழுதவும்."}
```

A field can name alternative columns: `source: "eng_Latn|sentence_eng_Latn"` uses the first column
that exists. Mirrors of the same dataset often rename columns, and this handles that.

The `dataset` block accepts `path`, `name`/`names` (several configs are concatenated), `data_dir`,
`data_files` (including `hf://datasets/...` URLs and local json/jsonl/parquet/csv), `split`, `filter`,
`preprocess` (`squad_flatten`, `drop_unanswerable`, `literal_eval`, `require_image`), `streaming`,
`trust_remote_code`, `parquet_fallback`
and `pair` (which zips two configs of a parallel corpus). The language placeholders are `{iso}`,
`{name}`, `{Name}`, `{native}`, `{flores}` and `{xlsum}`.

### Text-only models
Every task is tagged `text` or `image` according to whether it sends images to the model
(`indibench list` shows a modality column). There are three ways to run a text-only LLM:

* **`--text-only`** (same as `--modality text`, or `run.modalities: [text]` in YAML) drops every
  vision task from the suites you selected.
* **`--set model.supports_images=false`** (or `model.supports_images: false`) declares the model
  text-only. indibench then drops vision tasks automatically.
* **Automatic detection.** The hf and vllm backends detect text-only checkpoints themselves and skip
  vision tasks with a warning. The openai backend can't tell, so use one of the two options above
  for API models.

`-x/--exclude` removes any tasks by name, glob, tag or group, for example `-x vision`,
`-x 'xlsum_*,mmlu_en'` or `-x vision_core`.

### Remote code (`trust_remote_code`)
Remote code is **off by default** for both models and datasets. You can turn it on or off per
component. Only enable it for repositories you trust: it runs Python code downloaded from the Hub.

| what | YAML | CLI |
|---|---|---|
| model + processor (custom architectures such as InternVL, MiniCPM-V, Phi-3.5-vision) | `model.trust_remote_code: true` | `--model-trust-remote-code [true\|false]` |
| dataset loading scripts | `run.trust_remote_code: true`, or per task `dataset.trust_remote_code` | `--dataset-trust-remote-code [true\|false]` |
| both at once | `trust_remote_code: true` (top level) | `--trust-remote-code [true\|false]` (bare flag = true) |

The more specific key wins, so `trust_remote_code: true` with `run.trust_remote_code: false` trusts
only the model.

For **datasets**, this setting only takes effect with `datasets` < 4, because version 4.0 removed
the ability to run loading scripts. With newer `datasets`, indibench logs a warning and reads the
Hub's auto-converted Parquet copy instead (below). To run a dataset's original script, use an
environment with `pip install "datasets<4"`.

### How datasets are loaded, and fixing one
The loader copes with two common Hub problems automatically:

* **Legacy loading scripts.** `datasets` ≥ 4 refuses repositories that ship a `*.py` loader, such as
  XL-Sum. When this happens, indibench reads the Hub's auto-converted Parquet copy on the
  `refs/convert/parquet` branch. It handles both file layouts used there
  (`<config>/<prefix>-<split>.parquet` and `<config>/<split>/NNNN.parquet`) and logs a warning.
  Set `dataset.parquet_fallback: false` to turn this off.
* **Files in unknown folders.** `dataset.hub_files: {repo: org/name, pattern: "*english-ta_test.json"}`
  lists the repository's files and loads whatever matches, whether it is at the root or in a
  subfolder. IndicGenBench uses this.
* **One table for all languages.** `filter: {"language|lang": [ta, Tamil]}` filters on the first of
  those columns that exists. `config_fallback_filter` switches to such a filter when a per-language
  config doesn't exist. A filter on a missing column fails with a list of the real columns. BoolQ-Indic
  uses this.
* **"Container" JSON files.** Some files hold one JSON object whose single key wraps all the rows
  (IndicXNLI), or are column-oriented (`{"col": [...], ...}`). These are unwrapped into normal rows.
  Previously this showed up as *No row produced a valid sample*.

If `indibench check X` still fails:

1. Run `indibench inspect X` to see the features the loader actually returns.
2. Copy the spec from `indibench/tasks/specs/*.yaml` into your own task file under the **same name**
   (yours overrides the built-in one) and adjust `dataset.data_files` or `fields`.
3. Run `indibench check X` again.

## 10. Notes on the built-in specs

Each spec has a `status:` line. MILU, IndicQA, IndicSentiment, IndicXNLI, IN22-Conv and CVQA column
names were checked against their dataset cards. The other benchmarks use their widely used Hub
schemas. The IndicXNLI raw-file layout (`forward/test/xnli_<iso>.json`, a single-key JSON object)
was checked against the repository and its original loading script. XL-Sum is read from the Hub's
auto-converted Parquet. The IndicSentiment raw-file path is inferred from the repository layout, so
run `indibench check indic_text -l ta` once on your machine. Scores from this harness use
its own prompts and parsers. Compare models *within* indibench rather than against numbers from
papers.

## 11. Development

```bash
pip install -e ".[dev]" sympy
pytest -q        # offline tests: metrics, sampling, resume, GPU capability logic, dummy/openai/hf backends
```
