"""Will the model fit on the GPU(s)? Checked before loading, with concrete quantization advice.

Loading a model that does not fit wastes minutes and ends in a CUDA OOM traceback. Before the
model is loaded, indibench now:

1. measures the checkpoint: parameter count and stored bytes from the safetensors headers (Hub
   metadata or local files), the architecture from ``config.json``, and whether it is already
   quantized (AWQ, GPTQ, FP8, bitsandbytes, compressed-tensors...);
2. estimates the memory the chosen backend needs: weights at the requested precision, CUDA
   context, activations, and for vLLM the KV cache for one ``max_model_len`` sequence inside
   ``gpu_memory_utilization`` of each GPU;
3. compares that with the *free* memory of the GPUs the backend will use (other processes count);
4. if it does not fit, stops with a message that lists the options for this backend with their
   estimated size and whether each would fit — 8-bit/4-bit bitsandbytes for hf; FP8, pre-quantized
   AWQ/GPTQ checkpoints found on the Hub, in-flight bitsandbytes or tensor parallelism for vLLM.

Errors that still happen while loading (an estimate is an estimate) are turned into the same
kind of message by :func:`explain_failure` instead of a traceback.
"""
from __future__ import annotations

import json
import logging
import os
import re
import struct
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

log = logging.getLogger(__name__)

_DTYPE_BYTES = {"F64": 8, "F32": 4, "BF16": 2, "F16": 2, "F8_E4M3": 1, "F8_E5M2": 1, "I64": 8, "I32": 4,
                "I16": 2, "I8": 1, "U8": 1, "BOOL": 1, "F4": 0.5, "U4": 0.5, "I4": 0.5}
_4BIT = ("awq", "gptq", "bitsandbytes", "4bit", "nf4", "mxfp4", "nvfp4", "int4", "w4a16", "marlin", "hqq", "aqlm")
_8BIT = ("fp8", "8bit", "int8", "w8a8", "w8a16", "fbgemm_fp8")


class ModelDoesNotFit(RuntimeError):
    """Raised before (or instead of) a CUDA OOM while loading; the message is user-facing."""


@dataclass
class Checkpoint:
    name: str
    params: Optional[float] = None           # parameter count
    stored_bytes: Optional[float] = None     # size of the weights as stored
    prequantized: Optional[str] = None       # quant_method from config.json
    config: Dict[str, Any] = field(default_factory=dict)
    source: str = "unknown"

    @property
    def params_b(self) -> Optional[float]:
        return None if self.params is None else self.params / 1e9


@dataclass
class FitResult:
    verdict: str                 # ok | tight | no | unknown
    need_gb: Optional[float]
    avail_gb: Optional[float]
    weights_gb: Optional[float]
    detail: str
    options: List[str]

    def message(self, cfg) -> str:
        mc = cfg.model
        lines = [f"{mc.name_or_path} does not fit in GPU memory with backend={mc.backend}, "
                 f"dtype={mc.dtype}, quantization={mc.quantization or 'none'}.", f"  {self.detail}"]
        if self.options:
            lines.append("  Options (estimated memory; ✓ = should fit, ✗ = still too big):")
            lines += [f"    {o}" for o in self.options]
        lines.append("  Skip this check with --no-fit-check if you know better (e.g. after freeing other GPU "
                     "processes).")
        return "\n".join(lines)


# ============================================================================ checkpoint facts
def _safetensors_header(path: str) -> Dict[str, Any]:
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        return json.loads(fh.read(n))


def _count_from_headers(headers: List[Dict[str, Any]]) -> tuple:
    params, nbytes = 0.0, 0.0
    for h in headers:
        for k, t in h.items():
            if k == "__metadata__" or not isinstance(t, dict):
                continue
            n = 1
            for d in t.get("shape", []):
                n *= d
            params += n
            a, b = t.get("data_offsets", [0, 0])
            nbytes += (b - a) if b else n * _DTYPE_BYTES.get(t.get("dtype", "BF16"), 2)
    return params, nbytes


def inspect_checkpoint(name: str, revision: Optional[str] = None) -> Checkpoint:
    """Parameter count, stored size and quantization of a local folder or Hub repo (no weights downloaded)."""
    ck = Checkpoint(name=name)
    try:
        if os.path.isdir(name):
            cfg_path = os.path.join(name, "config.json")
            if os.path.exists(cfg_path):
                ck.config = json.load(open(cfg_path, encoding="utf-8"))
            files = [os.path.join(name, f) for f in os.listdir(name) if f.endswith(".safetensors")]
            if files:
                ck.params, ck.stored_bytes = _count_from_headers([_safetensors_header(f) for f in files])
                ck.source = "local safetensors"
            else:
                bins = [os.path.join(name, f) for f in os.listdir(name) if f.endswith((".bin", ".pt"))]
                if bins:
                    ck.stored_bytes = float(sum(os.path.getsize(f) for f in bins))
                    ck.source = "local file sizes"
        else:
            from huggingface_hub import get_safetensors_metadata, hf_hub_download

            try:
                ck.config = json.load(open(hf_hub_download(name, "config.json", revision=revision), encoding="utf-8"))
            except Exception as e:
                log.debug("config.json for %s: %s", name, e)
            try:
                meta = get_safetensors_metadata(name, revision=revision)
                counts = meta.parameter_count  # {dtype: n}
                ck.params = float(sum(counts.values()))
                ck.stored_bytes = float(sum(n * _DTYPE_BYTES.get(dt, 2) for dt, n in counts.items()))
                ck.source = "Hub safetensors metadata"
            except Exception as e:
                log.debug("safetensors metadata for %s: %s", name, e)
    except Exception as e:  # never block a run because of the estimate itself
        log.debug("checkpoint inspection failed for %s: %s", name, e)
    q = (ck.config.get("quantization_config") or
         (ck.config.get("text_config") or {}).get("quantization_config") or {})
    if q:
        ck.prequantized = str(q.get("quant_method") or q.get("quant_type") or "quantized").lower()
        if q.get("load_in_4bit"):
            ck.prequantized = "bitsandbytes-4bit"
        elif q.get("load_in_8bit"):
            ck.prequantized = "bitsandbytes-8bit"
    if ck.params is None:
        from indibench.hardware import guess_params_b

        p = guess_params_b(name)
        if p:
            ck.params, ck.source = p * 1e9, "parameter count guessed from the model name"
    return ck


def kv_bytes_per_token(config: Dict[str, Any], kv_dtype_bytes: int = 2) -> Optional[float]:
    c = config.get("text_config") or config.get("llm_config") or config
    layers = c.get("num_hidden_layers") or c.get("n_layer") or c.get("num_layers")
    heads = c.get("num_attention_heads") or c.get("n_head")
    hidden = c.get("hidden_size") or c.get("n_embd")
    if not (layers and heads and hidden):
        return None
    if c.get("kv_lora_rank"):            # MLA (DeepSeek-V2/V3, Kimi): one compressed latent per token
        return float(layers * (c["kv_lora_rank"] + c.get("qk_rope_head_dim", 64)) * kv_dtype_bytes)
    kv = c.get("num_key_value_heads") or heads
    hd = c.get("head_dim") or hidden // heads
    full = layers
    if c.get("sliding_window") and c.get("layer_types"):
        full = sum(1 for t in c["layer_types"] if "sliding" not in str(t)) or layers
    return float(2 * full * kv * hd * kv_dtype_bytes)


# ============================================================================ estimates
def weights_gb(ck: Checkpoint, dtype: str, quantization: Optional[str], backend: str) -> Optional[float]:
    q = (quantization or "").lower()
    if ck.prequantized:
        if ck.stored_bytes:
            return ck.stored_bytes / 1e9
        if ck.params:
            return ck.params / 1e9 * (0.6 if any(k in ck.prequantized for k in _4BIT) else 1.1)
        return None
    if ck.params is None:
        return ck.stored_bytes / 1e9 if ck.stored_bytes else None
    p = ck.params / 1e9
    if q in ("4bit", "nf4", "bitsandbytes") or (backend == "vllm" and q in ("awq", "gptq")):
        return p * 0.6               # 4-bit weights + scales + unquantized embeddings / norms
    if q in ("8bit", "fp8", "int8"):
        return p * 1.1
    return p * (4.0 if str(dtype).lower() in ("float32", "fp32") else 2.0)


def _free_gb(n: int) -> List[tuple]:
    """(free, total) GB for the first n visible GPUs."""
    out = []
    try:
        import torch

        for i in range(min(n, torch.cuda.device_count())):
            f, t = torch.cuda.mem_get_info(i)
            out.append((f / 1e9, t / 1e9))
    except Exception:
        pass
    return out


def check(cfg, gpus=None) -> FitResult:
    """Estimate whether ``cfg.model`` fits on the GPUs the backend will use."""
    mc = cfg.model
    from indibench.hardware import detect_gpus

    gpus = gpus if gpus is not None else detect_gpus()
    if not gpus:
        return FitResult("unknown", None, None, None, "no CUDA GPU", [])
    visible = gpus[0].count if gpus else 1
    n_use = (max(1, int(mc.tensor_parallel_size or 1)) if mc.backend == "vllm"
             else (visible if mc.device_map == "auto" else 1))
    mem = _free_gb(n_use) or [(g.memory_gb, g.memory_gb) for g in gpus[:n_use]] or [(gpus[0].memory_gb,) * 2]
    free = sum(f for f, _ in mem)
    total = sum(t for _, t in mem)
    ck = inspect_checkpoint(mc.name_or_path, getattr(mc, "revision", None))
    w = weights_gb(ck, mc.dtype, mc.quantization, mc.backend)
    if w is None:
        return FitResult("unknown", None, free, None, "could not determine the model size", [])
    other_procs = max(0.0, total - free)
    if mc.backend == "vllm":
        budget = sum(t * float(mc.gpu_memory_utilization) for _, t in mem) - other_procs
        act = 1.5 * len(mem)
        kv_tok = kv_bytes_per_token(ck.config) or 0
        kv = kv_tok * int(mc.max_model_len or 8192) / 1e9
        need = w + act + kv
        avail = budget
        detail = (f"Needs ~{w:.1f} GB of weights ({_src(ck)}) + ~{act:.1f} GB activations"
                  + (f" + {kv:.1f} GB KV cache for one {mc.max_model_len}-token sequence" if kv else "")
                  + f" = ~{need:.1f} GB, but vLLM may use only {budget:.1f} GB "
                  f"({mc.gpu_memory_utilization:.0%} of {total:.0f} GB on {len(mem)} GPU(s)"
                  + (f", minus {other_procs:.1f} GB already used by other processes" if other_procs > 0.5 else "") + ").")
    else:
        if mc.max_gpu_memory_gb:      # explicit CPU offload: the user accepted a slow run
            return FitResult("ok", None, free, w, "CPU offload configured (--max-gpu-memory)", [])
        act = 1.0 * len(mem) + max(1.0, 0.08 * w)
        need = w + act
        avail = free
        detail = (f"Needs ~{w:.1f} GB of weights ({_src(ck)}) + ~{act:.1f} GB for CUDA context and activations "
                  f"= ~{need:.1f} GB, but only {free:.1f} GB is free on {len(mem)} GPU(s) ({total:.0f} GB total).")
    verdict = "ok" if need <= avail * 0.9 else "tight" if need <= avail else "no"
    opts = suggestions(ck, cfg, avail, n_use, visible, gpus[0], w, act, kv if mc.backend == "vllm" else 0.0) \
        if verdict == "no" else []
    return FitResult(verdict, need, avail, w, detail, opts)


def _src(ck: Checkpoint) -> str:
    pb = f"{ck.params_b:.1f}B parameters" if ck.params_b else "size"
    q = f", checkpoint already {ck.prequantized}" if ck.prequantized else ""
    return f"{pb} from {ck.source}{q}"


def _mark(size: float, avail: float) -> str:
    return "✓" if size <= avail * 0.95 else "✗"


def suggestions(ck: Checkpoint, cfg, avail: float, n_use: int, visible: int, gpu, w: float, act: float,
                kv: float) -> List[str]:
    mc = cfg.model
    p = ck.params_b
    out: List[str] = []
    if mc.backend == "hf":
        if p and not ck.prequantized:
            for flag, bpp, what in (("--quantization 8bit", 1.1, "bitsandbytes LLM.int8, near-lossless"),
                                    ("--quantization 4bit", 0.6, "bitsandbytes NF4, small quality loss")):
                q = (mc.quantization or "").lower()
                if q and q in flag:
                    continue
                size = p * bpp + act
                out.append(f"{_mark(size, avail)} {flag}  (~{size:.0f} GB; {what})")
        if visible > n_use:
            out.append(f"{_mark(w + act, avail * visible / max(1, n_use))} spread over all {visible} GPUs: "
                       "--set model.device_map=auto  (default; pipeline-style, one GPU active at a time)")
        out.append(f"✓ --max-gpu-memory {max(1, int(avail - act - 1))}  (offload the rest to CPU RAM; works, "
                   "but 5-20x slower)")
        out.append("✓ --backend vllm with a pre-quantized AWQ/GPTQ checkpoint (see below), usually much faster")
        out += _hub_quantized(ck, avail, act + kv, prefix="  ")
    else:
        if p and not ck.prequantized:
            if (mc.quantization or "").lower() != "fp8":
                size = p * 1.05 + act + kv
                arch_note = ("native FP8 on this GPU" if gpu.fp8 else
                             "weight-only FP8 (Marlin) on Ampere" if gpu.capability >= (8, 0) else
                             "not supported on Turing")
                out.append(f"{_mark(size, avail)} --quantization fp8  (~{size:.0f} GB; dynamic FP8, {arch_note})")
        out += _hub_quantized(ck, avail, act + kv)
        if p and not ck.prequantized:
            size = p * 0.6 + act + kv
            out.append(f"{_mark(size, avail)} --quantization bitsandbytes  (~{size:.0f} GB; 4-bit in-flight, "
                       "slower than AWQ/GPTQ)")
        if visible > n_use:
            out.append(f"{_mark(w + act + kv, avail * visible / max(1, n_use))} --set model.tensor_parallel_size="
                       f"{visible}  (split the model over {visible} GPUs)")
        if kv and w + act <= avail * 0.95:
            kv_tok = kv_bytes_per_token(ck.config) or 1
            fit_len = int(max(0.0, avail * 0.95 - w - act) * 1e9 / kv_tok) // 1024 * 1024
            if fit_len >= 2048:
                out.append(f"✓ --max-model-len {fit_len}  (the weights fit; only the KV cache for "
                           f"{mc.max_model_len} tokens does not)")
        if mc.gpu_memory_utilization < 0.95:
            out.append("? --gpu-mem-util 0.95  (if nothing else runs on the GPU)")
        out.append("? --backend hf --quantization 4bit  (bitsandbytes; slower generation)")
    return out


def _hub_quantized(ck: Checkpoint, avail: float, extra: float, prefix: str = "") -> List[str]:
    """Pre-quantized variants of this model on the Hub (AWQ / GPTQ / FP8), most downloaded first."""
    if os.path.isdir(ck.name) or ck.prequantized or os.environ.get("HF_HUB_OFFLINE") == "1":
        return []
    base = ck.name.rstrip("/").split("/")[-1]
    try:
        from huggingface_hub import HfApi

        found = list(HfApi().list_models(search=base, sort="downloads", limit=60))
    except Exception as e:
        log.debug("Hub search for quantized variants failed: %s", e)
        return []
    out = []
    for m in found:
        mid = m.id
        low = mid.lower()
        if mid == ck.name or "gguf" in low or "mlx" in low or "exl2" in low:
            continue
        kind = ("AWQ 4-bit" if "awq" in low else "GPTQ 4-bit" if "gptq" in low or "int4" in low or "w4a16" in low
                else "NVFP4" if "nvfp4" in low else "FP8" if "fp8" in low else None)
        if not kind:
            continue
        bpp = 1.05 if kind == "FP8" else 0.6
        size = (ck.params_b or 0) * bpp + extra
        out.append(f"{prefix}{_mark(size, avail) if ck.params_b else '?'} -m {mid}  ({kind}, ~{size:.0f} GB)")
        if len(out) >= 4:
            break
    return out


# ============================================================================ failures
_OOM_PAT = re.compile(r"out of memory|OutOfMemory|No available memory for the cache blocks|"
                      r"larger than the available KV cache memory|KV cache is needed|"
                      r"maximum number of tokens that can be stored in KV cache|Insufficient memory|"
                      r"not enough memory|CUBLAS_STATUS_ALLOC_FAILED", re.I)


def is_oom(err: BaseException) -> bool:
    try:
        import torch

        if isinstance(err, torch.cuda.OutOfMemoryError):
            return True
    except Exception:
        pass
    return bool(_OOM_PAT.search(f"{type(err).__name__}: {err}"))


def explain_failure(err: BaseException, cfg, during: str = "loading the model") -> str:
    """User-facing explanation of an out-of-memory error, with the options for this backend."""
    try:
        fit = check(cfg)
    except Exception:
        fit = None
    first = str(err).strip().splitlines()[0][:300] if str(err).strip() else type(err).__name__
    kv = re.search(r"KV cache|cache blocks", str(err), re.I)
    lines = [f"Ran out of GPU memory while {during} ({cfg.model.name_or_path}, backend={cfg.model.backend}).",
             f"  Error: {first}"]
    if fit and fit.detail:
        lines.append(f"  Estimate: {fit.detail}")
    if kv and cfg.model.backend == "vllm":
        lines.append("  The weights loaded but no room was left for the KV cache: lower --max-model-len, raise "
                     "--gpu-mem-util, or quantize.")
    opts: List[str] = []
    if fit and fit.options:
        opts = fit.options
    elif fit and fit.avail_gb and fit.weights_gb and _gpu() is not None:
        opts = suggestions(inspect_checkpoint(cfg.model.name_or_path), cfg, fit.avail_gb, 1, _gpu().count, _gpu(),
                           fit.weights_gb, 1.0, 0.0)
    if during != "loading the model":
        lines.append("  Already at batch size 1: lower --max-pixels / --max-images / --max-model-len, or use a "
                     "smaller precision as below.")
    if opts:
        lines.append("  Options (estimated memory; ✓ = should fit, ✗ = still too big):")
        lines += [f"    {o}" for o in opts]
    return "\n".join(lines)


def _gpu():
    from indibench.hardware import primary_gpu

    return primary_gpu()
