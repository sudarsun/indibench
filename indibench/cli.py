"""indibench command-line interface.

    indibench run      --model Qwen/Qwen2.5-VL-7B-Instruct --tasks tamil --limit 200
    indibench run      --config configs/tamil_l40s.yaml --set run.limit=50
    indibench list     [--lang ta] [--tag vision] [--groups]
    indibench inspect  belebele_ta            # schema + rendered prompts, no model needed
    indibench check    tamil                   # can every task load & parse? (fast)
    indibench report   results/<run>
    indibench compare  results/run_a results/run_b
    indibench summary  results/<run> [--kind summary|report|both] [--baseline results/<other>]   # HTML + PDF
    indibench env                              # GPU info + recommended settings
    indibench init-config my.yaml
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
from typing import Any, Dict, List, Optional

from indibench import __version__

log = logging.getLogger("indibench")


def _limit(v: str):
    if v.lower() in ("all", "none", "0"):
        return "all"
    try:
        return int(v)
    except ValueError:
        f = float(v)
        if not 0 < f <= 1:
            raise argparse.ArgumentTypeError("--limit float must be a fraction in (0, 1]")
        return f


def _bool(v: str) -> bool:
    t = str(v).strip().lower()
    if t in ("true", "1", "yes", "on"):
        return True
    if t in ("false", "0", "no", "off"):
        return False
    raise argparse.ArgumentTypeError("expected true or false")


def _csv(v: str) -> List[str]:
    return [x.strip() for x in v.split(",") if x.strip()]


def _config_default(dest: str) -> Any:
    """Built-in default of a config key such as 'generation.max_new_tokens'."""
    from indibench.config import BenchConfig

    obj: Any = BenchConfig()
    for part in dest.split("."):
        if not hasattr(obj, part):
            return argparse.SUPPRESS
        obj = getattr(obj, part)
    return obj


def _show(v: Any) -> str:
    if v is None:
        return "unset"
    if isinstance(v, bool):
        return str(v).lower()
    if isinstance(v, (list, tuple)):
        return ",".join(map(str, v)) if v else "none"
    if isinstance(v, dict):
        return "{}" if not v else json.dumps(v)
    return str(v)


# How an unset (None) built-in default behaves, in words.
_DEFAULT_TEXT = {
    "run.limit": "all rows", "run.languages": "all", "run.modalities": "all",
    "run.tasks": "required", "model.name_or_path": "required (except backend=dummy)",
    "model.quantization": "none", "trust_remote_code": "false", "run.trust_remote_code": "false",
    "model.max_model_len": "model's own", "model.max_gpu_memory_gb": "no cap",
    "run.run_name": "<model>__<timestamp>", "run.num_fewshot": "per task", "run.mcq_mode": "per task",
    "run.stratify_by": "task's group_by", "model.system_prompt": "none",
    "generation.enable_thinking": "chat template decides", "model.api_base": None,
}

# Help for options that were defined without one (so that their default is shown too).
_HELP = {
    "--backend": "hf | vllm | openai | ollama | lmstudio | dummy (ollama/lmstudio = openai backend pointed at "
                 "the local server)", "--dtype": "bfloat16 | float16 | float32 | auto",
    "--max-model-len": "context window (prompt + answer) in tokens",
    "--max-images": "images per prompt; extra images are dropped",
    "--concurrency": "openai backend: requests in flight", "--system-prompt": "system message for every prompt",
    "--temperature": "0 = greedy decoding", "--enable-thinking": "turn on reasoning mode (Qwen3 etc.)",
    "--disable-thinking": "turn off reasoning mode", "--sampling": "random | first | stratified",
    "--stratify-by": "column to stratify on", "--seed": "sampling seed",
    "--num-fewshot": "few-shot examples (tasks that support it)",
    "--mcq-mode": "generate (parse the answer) | loglikelihood (score each option)",
    "--instruction-lang": "en | native (Tamil/Hindi instructions)", "--output-dir": "where run folders go",
    "--no-resume": "start over instead of reusing saved predictions", "--streaming": "stream datasets",
    "--bootstrap": "bootstrap resamples for 95%% CIs (0 = off)",
    "--log-level": "console level: DEBUG | INFO | WARNING (run.log always records DEBUG)",
    "--lang": "filter by language", "--tag": "filter by tag", "--task-file": "extra task-spec YAML (repeatable)",
    "--json": "print JSON", "-n": "number of samples", "--rows": "rows to load per task",
    "--languages": "filter by language", "--text-only": "skip vision tasks", "--exclude": "drop tasks",
    "--format": "executive summary format: html | md (the detailed report always writes both)",
}


# Short forms. The most used options get one letter, the same letter in every command
# (-l = languages everywhere, -f = task file, -n = how many). Every other option's short form is
# the initials of its long name (--max-new-tokens -> -mnt, --judge-model -> -jm); the few
# initials that would clash are listed here explicitly.
_SHORT = {
    "--quantization": "-q", "--dtype": "-d", "--seed": "-s", "--temperature": "-T", "--task-file": "-f",
    "--set": "-e", "--run-name": "-r", "--num-fewshot": "-k", "--dry-run": "-D", "--batch-size": "-B",
    "--modality": "-M", "--lang": "-l", "--languages": "-l", "--rows": "-n", "--tag": "-g", "--groups": "-G",
    "--json": "-j", "--kind": "-k", "--pdf": "-p",
    # initials that would collide
    "--enable-thinking": "-eth", "--disable-thinking": "-dth", "--stall-timeout": "-sto",
    "--streaming": "-str", "--detailed-report": "-dr", "--llm-model": "-lm", "--list-models": "-lsm",
    "--title": "-ti", "--format": "-fo", "--attn": "-at", "--concurrency": "-co",
}
_NO_SHORT = {"--help", "--narrative-model", "--narrative-api-base", "--narrative-api-key-env"}   # aliases


def _initials(long_opt: str) -> str:
    words = long_opt[2:].split("-")
    return "-" + ("".join(w[0] for w in words) if len(words) > 1 else words[0][:2])


def _add_short_forms(parser: argparse.ArgumentParser) -> None:
    """Give every long option a short form (see _SHORT); fails loudly on a clash."""
    for a in parser._actions:
        if isinstance(a, argparse._SubParsersAction):
            for sp in a.choices.values():
                _add_short_forms(sp)
            continue
        if not a.option_strings or any(not o.startswith("--") for o in a.option_strings):
            continue
        for long_opt in list(a.option_strings):
            if long_opt in _NO_SHORT:
                continue
            short = _SHORT.get(long_opt) or _initials(long_opt)
            if short in parser._option_string_actions:
                raise RuntimeError(f"{parser.prog}: short option {short} for {long_opt} is already used by "
                                   f"{parser._option_string_actions[short].option_strings}")
            parser._option_string_actions[short] = a
            a.option_strings.insert(a.option_strings.index(long_opt), short)


def _fill_help(parser: argparse.ArgumentParser) -> None:
    for a in parser._actions:
        if isinstance(a, argparse._SubParsersAction):
            for sp in a.choices.values():
                _fill_help(sp)
        elif a.help is None and a.option_strings:
            for o in a.option_strings:
                if o in _HELP:
                    a.help = _HELP[o]
                    break
            else:
                a.help = a.dest.replace("_", " ")


class _HelpFormatter(argparse.RawDescriptionHelpFormatter):
    """Appends '[default: X]' to every option. Options that map to a config key (dest contains a
    dot) show the built-in config default, since their argparse default is None so that YAML values
    are not overwritten."""

    def __init__(self, prog):
        super().__init__(prog, max_help_position=34, width=min(110, shutil.get_terminal_size().columns))

    def _get_help_string(self, action):
        h = action.help or ""
        if action.help is argparse.SUPPRESS or "default:" in h or action.dest in ("help", "version", "overrides"):
            return h
        if action.option_strings == []:          # positionals
            return h
        dotted = "." in action.dest or action.dest in ("hardware_profile", "trust_remote_code")
        d = _config_default(action.dest) if dotted else action.default
        if d is argparse.SUPPRESS:
            return h
        if d in (None, "") and _DEFAULT_TEXT.get(action.dest):
            return f"{h} [default: {_DEFAULT_TEXT[action.dest]}]".strip()
        if isinstance(action, argparse.BooleanOptionalAction):
            return f"{h} [default: {'on' if d else 'off'}]".strip()
        if action.nargs == 0:                     # flags: is this behaviour on by default?
            const = getattr(action, "const", True)
            if action.__class__.__name__ in ("_StoreTrueAction",):
                const = True
            on = (d == const) if dotted else bool(d) == bool(const) and d is not None and d is not False
            return f"{h} [default: {'on' if on else 'off'}]".strip()
        if d is None and not dotted:
            return h
        return f"{h} [default: {_show(d)}]".strip()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="indibench", formatter_class=_HelpFormatter,
                                description="Benchmark (multimodal) LLMs on Tamil, Indic and vision tasks.")
    p.add_argument("--version", action="version", version=f"indibench {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run benchmarks", formatter_class=_HelpFormatter,
                       description="Run benchmarks.\n\nDefaults shown are the built-in values. A YAML file (-c), the\n"
                                   "hardware profile (auto-detected GPU) and --set can change them; print the\n"
                                   "resolved configuration with --dry-run.")
    r.add_argument("-c", "--config", help="YAML config file (CLI flags override it)")
    g = r.add_argument_group("model")
    g.add_argument("-m", "--model", dest="model.name_or_path", help="HF model id / local path / API model name")
    g.add_argument("-b", "--backend", dest="model.backend", choices=["hf", "vllm", "openai", "ollama", "lmstudio", "dummy"],
                   metavar="BACKEND")
    g.add_argument("--dtype", dest="model.dtype")
    g.add_argument("--quantization", dest="model.quantization", help="4bit|8bit (hf, bitsandbytes) or awq|gptq|fp8 (vllm)")
    g.add_argument("--attn", dest="model.attn_implementation", help="sdpa|flash_attention_2|eager")
    g.add_argument("--trust-remote-code", dest="trust_remote_code", type=_bool, nargs="?", const=True,
                   metavar="true|false", help="allow Hub remote code for the model AND datasets (bare flag = true)")
    g.add_argument("--model-trust-remote-code", dest="model.trust_remote_code", type=_bool, nargs="?", const=True,
                   metavar="true|false", help="custom modeling/processor code for the model only")
    g.add_argument("--dataset-trust-remote-code", dest="run.trust_remote_code", type=_bool, nargs="?", const=True,
                   metavar="true|false", help="run dataset loading scripts (requires datasets<4)")
    g.add_argument("--max-model-len", dest="model.max_model_len", type=int)
    g.add_argument("--gpu-mem-util", dest="model.gpu_memory_utilization", type=float, help="vLLM memory fraction")
    g.add_argument("--max-pixels", dest="model.image.max_pixels", type=int, help="per-image pixel budget")
    g.add_argument("--max-images", dest="model.image.max_images", type=int)
    g.add_argument("--audio-input", dest="model.supports_audio", type=_bool, nargs="?", const=True,
                   metavar="true|false", help="declare that the model accepts audio input (needed for openai/ollama/"
                                              "lmstudio endpoints; hf/vllm detect it) [default: auto-detect]")
    g.add_argument("--audio-output", dest="model.supports_audio_output", type=_bool, nargs="?", const=True,
                   metavar="true|false", help="declare that the model can answer with speech [default: auto-detect]")
    g.add_argument("--voice", dest="model.voice", help="speaker/voice for spoken answers (e.g. Chelsie, Ethan, alloy)")
    g.add_argument("--max-audio-seconds", dest="model.max_audio_seconds", type=float,
                   help="clip input recordings to this length")
    g.add_argument("--api-base", dest="model.api_base", help="OpenAI-compatible endpoint (backend=openai)")
    g.add_argument("--concurrency", dest="model.concurrency", type=int)
    g.add_argument("--system-prompt", dest="model.system_prompt")
    g.add_argument("--hardware-profile", dest="hardware_profile",
                   help="auto | none | rtx2080ti | rtx3090 | rtx4090 | l40s | a100-40g | a100-80g | h100 | h200")
    g.add_argument("--max-gpu-memory", dest="model.max_gpu_memory_gb", type=float,
                   help="hf: cap GiB per GPU and offload the rest to CPU RAM")
    g = r.add_argument_group("generation")
    g.add_argument("--max-new-tokens", dest="generation.max_new_tokens", metavar="auto|N",
                   type=lambda v: v if v == "auto" else int(v),
                   help="output budget. auto: per task (its own value or a per-type default), raised to fit "
                        "the reference answers; N: at least N tokens for every task")
    g.add_argument("--max-new-tokens-limit", dest="generation.max_new_tokens_limit", type=int, metavar="N",
                   help="ceiling for any answer, including regenerations of truncated answers")
    g.add_argument("--no-extend-on-truncation", dest="generation.extend_on_truncation", action="store_const",
                   const=False, help="do not regenerate answers that hit the budget with a doubled budget")
    g.add_argument("--temperature", dest="generation.temperature", type=float)
    g.add_argument("--enable-thinking", dest="generation.enable_thinking", action="store_const", const=True)
    g.add_argument("--disable-thinking", dest="generation.enable_thinking", action="store_const", const=False)
    g = r.add_argument_group("run")
    g.add_argument("-t", "--tasks", dest="run.tasks", type=_csv, help="comma list of tasks, globs or groups")
    g.add_argument("-l", "--languages", dest="run.languages", type=_csv, help="e.g. ta,hi or indic / dravidian")
    g.add_argument("--modality", dest="run.modalities", type=_csv,
                   help="keep only tasks of these modalities: text, image, audio or all")
    g.add_argument("--text-only", dest="run.modalities", action="store_const", const=["text"],
                   help="skip every vision task (same as --modality text); use for text-only LLMs")
    g.add_argument("-x", "--exclude", dest="run.exclude", type=_csv,
                   help="drop tasks by name, glob, tag or group, e.g. 'vision,xlsum_*,mmlu_en'")
    g.add_argument("--allow-code-execution", dest="run.allow_code_execution", action="store_const", const=True,
                   help="enable code benchmarks (HumanEval/MBPP); they EXECUTE model output — use a container/VM")
    g.add_argument("-n", "--limit", dest="run.limit", type=_limit,
                   help="samples per task: N, a fraction like 0.1, or 'all'")
    g.add_argument("--sampling", dest="run.sampling", choices=["random", "first", "stratified"])
    g.add_argument("--stratify-by", dest="run.stratify_by")
    g.add_argument("--seed", dest="run.seed", type=int)
    g.add_argument("--batch-size", dest="run.batch_size", type=lambda v: v if v == "auto" else int(v),
                   help="prompts per forward pass (hf); 'auto' = start large and shrink on OOM")
    g.add_argument("--inference-chunk", dest="run.inference_chunk", type=int,
                   help="requests per backend call [default: hf = batch size, vllm = 1024 text / 256 image, "
                        "openai = 4 x concurrency]")
    g.add_argument("--prefetch", dest="run.prefetch", type=int,
                   help="batches prepared ahead on a CPU thread while the GPU works")
    g.add_argument("--no-gpu-monitor", dest="run.gpu_monitor", action="store_const", const=False,
                   help="do not sample GPU utilisation during the run")
    g.add_argument("--detailed-report", dest="run.detailed_report", action="store_const", const=True,
                   help="also write the detailed report (detailed_report__<model>.md/.html/.pdf) at the end of the run (rule-based text; for AI-drafted "
                        "prose run `indibench summary RUN --kind report --llm-model ...` afterwards)")
    g.add_argument("--no-executive-summary", dest="run.executive_summary", action="store_const", const=False,
                   help="do not write the executive summary at the end of the run")
    g.add_argument("--judge-model", dest="run.judge_model", metavar="MODEL",
                   help="LLM judge, consulted only for answers the objective scorer cannot settle reliably "
                        "(non-English answers without a refusal phrase; toxicity in languages the classifier "
                        "lacks). Same providers as `summary --llm-model`")
    g.add_argument("--judge-provider", dest="run.judge_provider", metavar="PROVIDER",
                   help="openai | gemini | anthropic | ollama | lmstudio | local ... [default: from the model name]")
    g.add_argument("--judge-api-base", dest="run.judge_api_base", metavar="URL")
    g.add_argument("--judge-api-key-env", dest="run.judge_api_key_env", metavar="VAR")
    g.add_argument("--toxicity-classifier", dest="run.toxicity_classifier", metavar="MODEL",
                   help="Hugging Face classifier that scores generated continuations for toxicity")
    g.add_argument("--asr-model", dest="run.asr_model", metavar="MODEL",
                   help="reference speech recogniser that transcribes the model's spoken answers for scoring")
    g.add_argument("--no-save-audio", dest="run.save_audio", action="store_const", const=False,
                   help="do not keep the model's spoken answers as WAV files under <run>/audio/")
    g.add_argument("--no-fit-check", dest="run.fit_check", action="store_const", const=False,
                   help="skip the GPU-memory estimate that stops a run whose model cannot fit")
    g.add_argument("--no-pdf", dest="run.pdf", action="store_const", const=False,
                   help="write the end-of-run summary/report as HTML only (no PDF)")
    g.add_argument("--num-fewshot", dest="run.num_fewshot", type=int)
    g.add_argument("--mcq-mode", dest="run.mcq_mode", choices=["generate", "loglikelihood"])
    g.add_argument("--instruction-lang", dest="run.instruction_lang", choices=["en", "native"])
    g.add_argument("-o", "--output-dir", dest="run.output_dir")
    g.add_argument("--run-name", dest="run.run_name", help="reuse a name to resume an interrupted run")
    g.add_argument("--no-resume", dest="run.resume", action="store_const", const=False)
    g.add_argument("--streaming", dest="run.streaming", action="store_const", const=True)
    g.add_argument("--bootstrap", dest="run.bootstrap", type=int)
    g.add_argument("--task-file", dest="run.task_files", action="append", help="extra task-spec YAML (repeatable)")
    g.add_argument("--log-level", dest="run.log_level")
    g.add_argument("--heartbeat", dest="run.heartbeat", type=float, metavar="SECONDS",
                   help="during long steps, log what is running every N seconds (0 = off)")
    g.add_argument("--stall-timeout", dest="run.stall_timeout", type=float, metavar="SECONDS",
                   help="after N seconds without progress, write the stack of every thread to run.log (0 = off)")
    r.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                   help="override any config key, e.g. --set model.extra.mode=oracle")
    r.add_argument("--dry-run", action="store_true", help="resolve config + tasks, print, and exit")

    ls = sub.add_parser("list", formatter_class=_HelpFormatter, help="list tasks and groups")
    ls.add_argument("--lang", type=_csv)
    ls.add_argument("--tag", type=_csv)
    ls.add_argument("--modality", type=_csv, help="text, image and/or audio")
    ls.add_argument("--groups", action="store_true", help="show groups only")
    ls.add_argument("--task-file", action="append", default=[])
    ls.add_argument("--json", action="store_true")

    ins = sub.add_parser("inspect", formatter_class=_HelpFormatter, help="show dataset schema and rendered prompts for a task (no model)")
    ins.add_argument("task")
    ins.add_argument("-n", type=int, default=2)
    ins.add_argument("--instruction-lang", choices=["en", "native"], default="en")
    ins.add_argument("--num-fewshot", type=int)
    ins.add_argument("--task-file", action="append", default=[])
    ins.add_argument("--save-images", help="directory to dump the images of the shown samples")
    ins.add_argument("--trust-remote-code", type=_bool, nargs="?", const=True, metavar="true|false",
                     help="run dataset loading scripts (requires datasets<4)")

    ck = sub.add_parser("check", formatter_class=_HelpFormatter, help="verify that tasks load and parse (downloads data, no model)")
    ck.add_argument("tasks", type=_csv)
    ck.add_argument("--languages", type=_csv)
    ck.add_argument("--modality", type=_csv, help="text, image and/or audio")
    ck.add_argument("--text-only", dest="modality", action="store_const", const=["text"])
    ck.add_argument("-x", "--exclude", type=_csv)
    ck.add_argument("--task-file", action="append", default=[])
    ck.add_argument("--rows", type=int, default=5)
    ck.add_argument("--trust-remote-code", type=_bool, nargs="?", const=True, metavar="true|false",
                    help="run dataset loading scripts (requires datasets<4)")

    rp = sub.add_parser("report", formatter_class=_HelpFormatter, help="re-render reports for a finished run")
    rp.add_argument("run_dir")

    cp = sub.add_parser("compare", formatter_class=_HelpFormatter, help="compare several runs")
    cp.add_argument("runs", nargs="+")
    cp.add_argument("-o", "--output", help="write markdown to file")

    for a in r._actions:
        if a.dest and "." in a.dest and a.metavar is None and a.nargs != 0 and a.const is None:
            a.metavar = a.dest.split(".")[-1].upper()

    sm = sub.add_parser("summary", formatter_class=_HelpFormatter,
                        help="executive summary (one page) and/or detailed report for a finished run",
                        description="Write the one-page executive summary, the detailed report, or both, for a "
                                    "finished run.\n\nOptional AI-drafted prose: pass --llm-model (and "
                                    "--llm-provider unless the model name gives it away). Examples:\n"
                                    "  indibench summary RUN --kind both --llm-provider gemini --llm-model gemini-2.5-flash\n"
                                    "  indibench summary RUN --kind report --llm-model claude-sonnet-5-5\n"
                                    "  indibench summary --list-models --llm-provider gemini\n"
                                    "See README §8b for every provider.")
    sm.add_argument("run_dir", nargs="?", help="run folder or results.json")
    sm.add_argument("--kind", choices=["summary", "report", "both"], default="summary",
                    help="summary = one-page executive summary; report = detailed report with descriptive text "
                         "and tables; both")
    sm.add_argument("-b", "--baseline", help="another run to compare against (shows deltas per capability)")
    sm.add_argument("-o", "--output-dir", help="where to write [default: the run folder]")
    sm.add_argument("--title", help="page title")
    sm.add_argument("--format", choices=["html", "md"], default="html")
    sm.add_argument("--pdf", action=argparse.BooleanOptionalAction, default=True,
                    help="also render PDFs (WeasyPrint, else headless Chrome/Chromium); --no-pdf to skip")
    lg = sm.add_argument_group("AI-drafted prose (optional)")
    lg.add_argument("--llm-model", "--narrative-model", dest="llm_model", metavar="MODEL",
                    help="model id, e.g. gemini-2.5-flash, gpt-4.1-mini, claude-sonnet-5-5, or a local model name")
    lg.add_argument("--llm-provider", choices=sorted(["openai", "gemini", "anthropic", "claude", "openrouter", "groq",
                                                      "together", "mistral", "deepseek", "ollama", "lmstudio", "local"]),
                    metavar="PROVIDER",
                    help="openai | gemini | anthropic (claude) | openrouter | groq | together | mistral | deepseek | "
                         "ollama | lmstudio | local. Sets the base URL and key variable. Default: inferred from --llm-api-base or the model "
                         "name (gemini-* -> gemini, claude-* -> anthropic, gpt-*/o* -> openai), else local")
    lg.add_argument("--llm-api-base", "--narrative-api-base", dest="llm_api_base", metavar="URL",
                    help="override the base URL, e.g. http://localhost:8000/v1 [default: the provider's]")
    lg.add_argument("--llm-api-key-env", "--narrative-api-key-env", dest="llm_api_key_env", metavar="VAR",
                    help="environment variable holding the key [default: the provider's, e.g. GEMINI_API_KEY]")
    lg.add_argument("--llm-max-tokens", type=int, default=4096, metavar="N",
                    help="output budget per call; thinking models need room for hidden reasoning")
    lg.add_argument("--list-models", action="store_true", help="print the model ids the provider offers and exit")

    ev = sub.add_parser("env", formatter_class=_HelpFormatter, help="show GPU / library info, capability checks and model-fit advice")
    ev.add_argument("-m", "--model", help="model id to check memory fit for, e.g. Qwen/Qwen2.5-VL-7B-Instruct")
    ev.add_argument("--quantization", help="4bit | 8bit | awq | gptq | fp8")
    ev.add_argument("--dtype", default="bfloat16")

    ic = sub.add_parser("init-config", formatter_class=_HelpFormatter, help="write an annotated example config")
    ic.add_argument("path")
    _fill_help(p)
    _add_short_forms(p)
    return p


# --------------------------------------------------------------------------- commands
def cmd_run(args) -> int:
    from indibench.config import load_config
    from indibench.report import print_summary
    from indibench.runner import Evaluator
    from indibench.utils import setup_logging

    cli_values: Dict[str, Any] = {k: v for k, v in vars(args).items()
                                  if "." in k or k in ("hardware_profile", "trust_remote_code")}
    if cli_values.get("run.limit") == "all":
        cli_values["run.limit"] = None
        args.overrides = list(args.overrides) + ["run.limit=null"]
    cfg = load_config(args.config, cli_values, args.overrides)
    setup_logging(cfg.run.log_level)
    if not cfg.run.tasks:
        log.error("No tasks given (use --tasks or run.tasks in the YAML). See `indibench list`.")
        return 2
    if args.dry_run:
        from indibench.tasks.registry import TaskRegistry
        from indibench.languages import expand_language_filter
        import yaml

        reg = TaskRegistry(cfg.run.task_files)
        names = reg.resolve(cfg.run.tasks, expand_language_filter(cfg.run.languages),
                            modalities=cfg.run.modalities, exclude=cfg.run.exclude)
        print(yaml.safe_dump(cfg.to_dict(), sort_keys=False, allow_unicode=True))
        print(f"# {len(names)} tasks: {', '.join(names)}")
        return 0
    from indibench.memory_fit import ModelDoesNotFit
    from indibench.runner import RunConflict

    ev = Evaluator(cfg)
    try:
        payload = ev.run()
    except ModelDoesNotFit as e:
        log.error("%s", e)
        return 3
    except RunConflict as e:
        log.error("%s", e)
        return 4
    print_summary(payload)
    if payload.get("aborted"):
        print(f"\nThe run stopped early:\n{payload['aborted']}", file=sys.stderr)
        return 3
    print(f"\nResults written to {ev.run_dir}/ (executive_summary__*.html/.pdf, report.md, summary.csv, results.json, run.log, predictions/)")
    errors = [k for k, v in payload["results"].items() if "error" in v]
    return 1 if errors and len(errors) == len(payload["results"]) else 0


def cmd_list(args) -> int:
    from indibench.languages import expand_language_filter
    from indibench.tasks.registry import TaskRegistry

    reg = TaskRegistry(args.task_file)
    if args.groups:
        for g, members in reg.groups.items():
            desc = reg.group_desc.get(g, "")
            try:
                n = len(reg.resolve([g]))
            except KeyError:
                n = "?"
            print(f"{g:16s} {str(n):>4s} tasks  {desc}")
        return 0
    langs = expand_language_filter(args.lang) if args.lang else None
    rows = []
    for name, s in sorted(reg.specs.items()):
        if langs and s.get("lang") not in langs:
            continue
        if args.tag and not set(args.tag) & set(s.get("tags") or []):
            continue
        if args.modality and s.get("modality", "text") not in args.modality:
            continue
        rows.append((name, s.get("type"), s.get("lang") or "-", ",".join(s.get("tags") or []),
                     (s.get("description") or "").strip()))
    if args.json:
        print(json.dumps([dict(zip(["name", "type", "lang", "tags", "description"], r),
                               modality=reg.specs[r[0]].get("modality")) for r in rows],
                         ensure_ascii=False, indent=2))
        return 0
    try:
        from rich.console import Console
        from rich.table import Table

        t = Table(show_lines=False)
        for c in ("task", "type", "modality", "lang", "tags", "description"):
            t.add_column(c, overflow="fold")
        for r in rows:
            t.add_row(r[0], r[1], reg.specs[r[0]].get("modality", "text"), r[2], r[3], r[4][:90])
        Console().print(t)
    except ImportError:
        for r in rows:
            print("\t".join(r))
    print(f"{len(rows)} tasks. Groups: {', '.join(reg.groups)}")
    return 0


def _make_task(name: str, task_files, instruction_lang="en", num_fewshot=None, trust_remote_code=None):
    from indibench.config import ImageConfig, RunConfig
    from indibench.tasks.base import build_task
    from indibench.tasks.registry import TaskRegistry

    reg = TaskRegistry(task_files)
    run = RunConfig(instruction_lang=instruction_lang, num_fewshot=num_fewshot, trust_remote_code=trust_remote_code)
    return build_task(reg.get(name), run, ImageConfig())


def cmd_inspect(args) -> int:
    from indibench.utils import setup_logging

    setup_logging("WARNING")
    task = _make_task(args.task, args.task_file, args.instruction_lang, args.num_fewshot, args.trust_remote_code)
    print(f"== {task.name}  (type={task.type_name}, lang={task.lang}, modality={task.modality})")
    print(f"   dataset: {json.dumps(task.dataset_spec(), ensure_ascii=False)}")
    src = task.load_source(max_rows=args.n + 20)
    print(f"   rows: {len(src)}")
    print("   features:")
    for k, v in src.features().items():
        print(f"     - {k}: {v[:110]}")
    shown = 0
    for i, row in enumerate(src.rows(range(min(len(src), args.n * 5)))):
        doc = task.make_doc(row, i)
        if doc is None:
            continue
        req = task.build_request(doc)
        print(f"\n--- sample id={doc.id} images={len(req.images)} gold={task.gold_repr(doc)!r}")
        for m in req.messages:
            text = "\n".join(p["text"] for p in m["content"] if p["type"] == "text")
            nimg = sum(1 for p in m["content"] if p["type"] == "image")
            print(f"[{m['role']}{' +' + str(nimg) + ' img' if nimg else ''}]\n{text}")
        if args.save_images:
            os.makedirs(args.save_images, exist_ok=True)
            for j, im in enumerate(req.images):
                path = os.path.join(args.save_images, f"{task.name}_{doc.id.replace('/', '_')}_{j}.png")
                im.save(path)
                print(f"(saved {path})")
        shown += 1
        if shown >= args.n:
            break
    if shown == 0:
        if getattr(task, "parse_error", None):
            print(f"\n!! {task.parse_error}")
        print("\n!! No row produced a valid sample — fix the `fields` mapping for this task.")
        print(f"   dataset columns: {src.column_names}")
        print(f"   task mapping:    {task.fields}")
        return 1
    return 0


def cmd_check(args) -> int:
    from indibench.languages import expand_language_filter
    from indibench.tasks.registry import TaskRegistry
    from indibench.utils import setup_logging

    setup_logging("ERROR")
    reg = TaskRegistry(args.task_file)
    names = reg.resolve(args.tasks, expand_language_filter(args.languages),
                        modalities=args.modality, exclude=args.exclude)
    ok = 0
    for name in names:
        try:
            task = _make_task(name, args.task_file, trust_remote_code=args.trust_remote_code)
            src = task.load_source(max_rows=args.rows * 4)
            docs = [task.make_doc(r, i) for i, r in enumerate(src.rows(range(min(len(src), args.rows * 4))))]
            good = [d for d in docs if d is not None]
            if not good:
                why = getattr(task, "parse_error", None)
                if why:
                    raise RuntimeError(f"0/{len(docs)} rows parsed — {why}")
                raise RuntimeError(f"0/{len(docs)} rows parsed — field mapping mismatch. "
                                   f"Columns: {src.column_names}; mapping: {task.fields}")
            task.build_request(good[0])
            print(f"OK    {name:28s} rows={len(src):>7}  parsed={len(good)}/{len(docs)}")
            ok += 1
        except Exception as e:
            print(f"FAIL  {name:28s} {type(e).__name__}: {str(e)[:400]}")
    print(f"\n{ok}/{len(names)} tasks OK")
    return 0 if ok == len(names) else 1


def cmd_report(args) -> int:
    from indibench.report import print_summary, write_reports

    with open(os.path.join(args.run_dir, "results.json"), encoding="utf-8") as fh:
        payload = json.load(fh)
    write_reports(payload, args.run_dir)
    print_summary(payload)
    return 0


PDF_HINT = ("note: no PDF engine available, wrote HTML only. Install WeasyPrint and its libraries "
            "(sudo apt install libpango-1.0-0 libpangoft2-1.0-0 libharfbuzz-subset0 && pip install weasyprint), "
            "or Chrome/Chromium; or open the HTML and use Print > Save as PDF. --no-pdf silences this.")


def _run_label(path: Optional[str]) -> Optional[str]:
    """Baseline run folder name, used in file names when both runs used the same model."""
    if not path:
        return None
    p = path.rstrip("/")
    return os.path.basename(os.path.dirname(p) if p.endswith(".json") else p)


def _llm_client(args):
    from indibench.llm_client import LLMClient

    return LLMClient(model=args.llm_model or "", provider=args.llm_provider, api_base=args.llm_api_base,
                     api_key_env=args.llm_api_key_env, max_tokens=args.llm_max_tokens)


def cmd_summary(args) -> int:
    from indibench.llm_client import LLMError
    from indibench.summary import analyse, llm_narrative, load_payload, write_executive_summary

    if args.list_models:
        try:
            client = _llm_client(args)
            print(f"# {client.describe()}")
            print("\n".join(client.list_models()))
            return 0
        except (LLMError, ValueError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
    if not args.run_dir:
        print("error: give a run folder (or --list-models)", file=sys.stderr)
        return 2
    payload = load_payload(args.run_dir)
    baseline = load_payload(args.baseline) if args.baseline else None
    out_dir = args.output_dir or (args.run_dir if os.path.isdir(args.run_dir) else os.path.dirname(args.run_dir))

    client = None
    if args.llm_model:
        try:
            client = _llm_client(args)
            print(f"AI prose from {client.describe()}", file=sys.stderr)
        except (LLMError, ValueError) as e:
            print(f"warning: {e}; writing rule-based text only", file=sys.stderr)

    written = []
    if args.kind in ("summary", "both"):
        story = None
        if client:
            try:
                story = llm_narrative(analyse(payload, baseline), payload.get("model", {}).get("name", "model"), client)
                if story:
                    story += " <i style='color:#7b8293'>(AI-drafted from the scores below)</i>"
            except Exception as e:
                print(f"warning: AI summary failed: {e}\n         using the rule-based summary", file=sys.stderr)
        path = write_executive_summary(payload, out_dir, baseline, args.title, args.format, args.pdf, story,
                                       baseline_label=_run_label(args.baseline))
        written.append(path)
        if args.pdf and args.format == "html" and not path.endswith(".pdf"):
            print(PDF_HINT, file=sys.stderr)
    if args.kind in ("report", "both"):
        from indibench.detailed_report import write_detailed_report

        paths = write_detailed_report(payload, out_dir, baseline, args.title if args.kind == "report" else None,
                                      args.pdf, client, baseline_label=_run_label(args.baseline))
        written += paths
        if args.pdf and not paths[-1].endswith(".pdf") and args.kind == "report":
            print(PDF_HINT, file=sys.stderr)
    print("\n".join(written))
    return 0


def cmd_compare(args) -> int:
    from indibench.report import compare_runs

    md = compare_runs(args.runs)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            fh.write(md)
    print(md)
    return 0


def cmd_env(args) -> int:
    from indibench.config import HARDWARE_PROFILES
    from indibench.hardware import check_fit, detect_gpus, profile_for
    from indibench.runner import environment_info

    info = environment_info()
    print(json.dumps(info, indent=2))
    from indibench.summary import pdf_engine

    eng = pdf_engine()
    print(f"\nPDF reports: {eng}" if eng else
          "\nPDF reports: NO ENGINE -> HTML only. Fix: sudo apt install libpango-1.0-0 libpangoft2-1.0-0 "
          "libharfbuzz-subset0 && pip install weasyprint")
    gpus = detect_gpus()
    if not gpus:
        print("\nNo CUDA GPU visible to PyTorch. Check `nvidia-smi`, the driver (>= 580 for CUDA 13 wheels) "
              "and that torch was installed with CUDA (torch.version.cuda above should not be null).")
        return 1
    for i, g in enumerate(gpus):
        yes = lambda b: "yes" if b else "NO"  # noqa: E731
        print(f"\nGPU{i}: {g.name} | {g.arch} sm_{g.capability[0]}{g.capability[1]} | {g.memory_gb:.1f} GB | "
              f"bf16 {yes(g.bf16)} | FlashAttention-2 {yes(g.flash_attn2)} | FP8 {yes(g.fp8)}")
        if not g.supported_by_torch_cu13:
            print("  !! Pre-Turing GPU: current PyTorch CUDA-13 wheels have no kernels for it.")
    from indibench.hardware import flash_attn_status

    fa = flash_attn_status()
    if fa["ok"]:
        print(f"\nFlashAttention-2: usable (flash-attn {fa['version']}, torch {fa.get('torch')}, "
              f"CUDA {fa.get('torch_cuda')}) -> --attn flash_attention_2")
    else:
        print(f"\nFlashAttention-2: NOT usable{' (flash-attn ' + fa['version'] + ')' if fa['version'] else ''}\n"
              f"  why: {fa['reason']}\n  fix: {fa['fix']}\n  python: {fa['python']}")
    prof = profile_for(gpus[0])
    print(f"\nAuto hardware profile: {prof}")
    print("  fills unset keys:", json.dumps(HARDWARE_PROFILES[prof]))
    if args.model:
        dtype = args.dtype if gpus[0].bf16 or args.dtype == "float32" else "float16"
        fit = check_fit(args.model, dtype, args.quantization, gpus[0], len(gpus))
        print(f"\nModel fit for {args.model} ({dtype}, quantization={args.quantization or 'none'}):")
        if fit.verdict == "unknown":
            print("  could not infer the parameter count from the name")
        else:
            print(f"  ~{fit.params_b:g}B params -> ~{fit.weights_gb:.1f} GB weights on {fit.gpu_gb:.0f} GB "
                  f"total VRAM: {fit.verdict.upper()}{' - ' + fit.advice if fit.advice else ''}")
    print("""
Sizing guide (weights only; add 2-8 GB for activations, KV cache and visual tokens):
            2080Ti 11G  3090/4090 24G  L40S 48G   A100 40G   A100 80G / H100 80G  H200 141G
  2-4B VLM  fp16        bf16           bf16       bf16       bf16                 bf16
  7-8B VLM  4bit        bf16           bf16       bf16       bf16                 bf16
  11-14B    --          8bit/4bit/fp8* bf16       8bit       bf16                 bf16
  26-38B    --          4bit (tight)   4bit/AWQ   4bit       bf16 (tight)/8bit    bf16
  70-90B    --          --             --         --         4bit/AWQ (H100: fp8*) 8bit/fp8*
  * fp8 = vLLM --quantization fp8, Ada/Hopper only (RTX 4090, L40S, H100, H200).
Turing (2080 Ti): float16 only, no FlashAttention-2, no FP8. Use --backend hf if vLLM fails to start.""")
    return 0


EXAMPLE_CONFIG = """\
# indibench example configuration — every key can be overridden on the CLI with --set key=value
trust_remote_code: null         # true|false: shorthand for model.trust_remote_code + run.trust_remote_code
hardware_profile: auto          # auto | none | rtx2080ti | rtx3090 | rtx4090 | l40s | a100-40g | a100-80g | h100 | h200

model:
  backend: hf                   # hf | vllm | openai | dummy
  name_or_path: Qwen/Qwen2.5-VL-7B-Instruct
  dtype: bfloat16
  attn_implementation: sdpa     # flash_attention_2 if installed
  quantization: null            # 4bit | 8bit (hf) ; awq | gptq | fp8 (vllm)
  trust_remote_code: false      # custom model/processor code from the Hub (some VLMs need true)
  max_model_len: 8192
  gpu_memory_utilization: 0.90  # vllm
  system_prompt: null
  image:
    max_pixels: 1003520         # ~1 MP per image keeps visual tokens bounded
    max_images: 8
  # api_base: http://localhost:8000/v1   # for backend: openai (vllm serve / sglang / ollama)

generation:
  max_new_tokens: auto          # per-task budget, sized to the reference answers; an integer = minimum
  max_new_tokens_limit: 8192    # ceiling, incl. regenerating answers that hit the budget
  extend_on_truncation: true
  temperature: 0.0
  strip_thinking: true

run:
  tasks: [tamil]                # tasks, globs (belebele_*) or groups (tamil, indic_text, vision_core, quick,
                                #   all, all-text, all-vision)
  languages: null               # e.g. [ta, hi] or [indic] to filter language-expanded tasks
  modalities: null              # [text] for a text-only LLM (skips every vision task); [image]; null = all
  exclude: []                   # drop tasks by name, glob, tag or group, e.g. [vision, "xlsum_*"]
  limit: 200                    # per task: int count, fraction (0.1), or null for all
  sampling: stratified          # random | first | stratified (uses task group_by, e.g. MILU subject)
  seed: 1234
  batch_size: 8
  num_fewshot: null             # override per-task default (MILU/MMLU support few-shot)
  mcq_mode: null                # generate | loglikelihood (hf/vllm text) — null = per-task default
  instruction_lang: en          # en | native (Tamil/Hindi instructions where available)
  output_dir: results
  resume: true
  bootstrap: 1000
  task_files: []                # your own task YAMLs
  allow_code_execution: false   # HumanEval/MBPP execute model-written code: enable only in a container/VM
  trust_remote_code: null       # datasets: run Hub loading scripts (only possible with datasets<4)
"""


def cmd_init_config(args) -> int:
    if os.path.exists(args.path):
        print(f"{args.path} exists; not overwriting", file=sys.stderr)
        return 1
    with open(args.path, "w", encoding="utf-8") as fh:
        fh.write(EXAMPLE_CONFIG)
    print(f"Wrote {args.path}")
    return 0


def main(argv: Optional[List[str]] = None) -> None:
    # Reduce CUDA memory fragmentation — matters most on 11-24 GB cards. Must be set before torch init.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    args = build_parser().parse_args(argv)
    handlers = {"run": cmd_run, "list": cmd_list, "inspect": cmd_inspect, "check": cmd_check,
                "report": cmd_report, "compare": cmd_compare, "summary": cmd_summary, "env": cmd_env, "init-config": cmd_init_config}
    try:
        code = handlers[args.cmd](args)
    except (ValueError, KeyError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        code = 2
    sys.exit(code)


if __name__ == "__main__":
    main()
