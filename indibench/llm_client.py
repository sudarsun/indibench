"""Small, dependency-free client for hosted and local LLM APIs.

Used to draft the AI-written prose in the executive summary and the detailed report
(``indibench summary --llm-model ...``). It is not used for benchmarking; that is
``indibench.models.openai_api``.

Providers
---------
Most providers expose an OpenAI-compatible ``/chat/completions`` endpoint, so one code path
serves OpenAI, Gemini, OpenRouter, Groq, Together, Mistral, DeepSeek, Ollama, LM Studio, vLLM...
Claude is called through Anthropic's native Messages API (``x-api-key`` header), which is the
recommended path and returns the text blocks separately from thinking blocks.

What makes hosted APIs fail with a plain OpenAI-style request, and what this client does:

* **Thinking models spend the token budget on reasoning** (Gemini 2.5/3, OpenAI o-series/GPT-5,
  Claude 5). With a small ``max_tokens`` the reply has *no text at all*. The client uses a large
  budget, asks for low reasoning effort where the provider supports it, and retries once with
  twice the budget when the answer is empty or cut off.
* **Parameters some models reject.** OpenAI reasoning models refuse ``max_tokens`` (they want
  ``max_completion_tokens``) and any ``temperature`` other than the default. On an HTTP 400 that
  names a parameter, the client drops or renames that parameter and retries.
* **Wrong endpoint / key variable.** Presets fill in the base URL and API-key variable per
  provider, and the provider is inferred from the model name (``gemini-*``, ``claude-*``,
  ``gpt-*``...) when not given.
"""
from __future__ import annotations

import json
import os
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

# name -> (base URL, API-key environment variables (first one set wins), API style)
PROVIDERS: Dict[str, Tuple[str, Tuple[str, ...], str]] = {
    "openai": ("https://api.openai.com/v1", ("OPENAI_API_KEY",), "openai"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
               "openai"),
    "anthropic": ("https://api.anthropic.com/v1", ("ANTHROPIC_API_KEY",), "anthropic"),
    "openrouter": ("https://openrouter.ai/api/v1", ("OPENROUTER_API_KEY",), "openai"),
    "groq": ("https://api.groq.com/openai/v1", ("GROQ_API_KEY",), "openai"),
    "together": ("https://api.together.xyz/v1", ("TOGETHER_API_KEY",), "openai"),
    "mistral": ("https://api.mistral.ai/v1", ("MISTRAL_API_KEY",), "openai"),
    "deepseek": ("https://api.deepseek.com/v1", ("DEEPSEEK_API_KEY",), "openai"),
    "ollama": ("http://localhost:11434/v1", ("OLLAMA_API_KEY",), "openai"),       # key optional (remote Ollama)
    "lmstudio": ("http://localhost:1234/v1", ("LM_API_TOKEN", "LMSTUDIO_API_KEY"), "openai"),  # key optional
    "local": ("http://localhost:8000/v1", ("OPENAI_API_KEY",), "openai"),   # vllm serve / SGLang / LM Studio
}
ALIASES = {"google": "gemini", "claude": "anthropic", "vllm": "local", "sglang": "local", "lm-studio": "lmstudio",
           "lm_studio": "lmstudio", "openai-compatible": "local", "custom": "local"}
KEYLESS = ("ollama", "lmstudio", "local")      # local servers: an API key is optional


def resolve_provider(provider: Optional[str], model: str, api_base: Optional[str]) -> str:
    """Pick a provider preset: explicit name > API host > model-name prefix > local server."""
    if provider:
        p = ALIASES.get(provider.lower(), provider.lower())
        if p not in PROVIDERS:
            raise ValueError(f"unknown provider {provider!r}; choose from {', '.join(sorted(PROVIDERS))} "
                             "(or 'local' with --llm-api-base for any other OpenAI-compatible server)")
        return p
    host = urllib.parse.urlparse(api_base).netloc.lower() if api_base else ""
    for name, (base, _, _) in PROVIDERS.items():
        if host and host == urllib.parse.urlparse(base).netloc:
            return name
    port = urllib.parse.urlparse(api_base).port if api_base else None
    if port == 11434:
        return "ollama"
    if port == 1234:
        return "lmstudio"
    if host:
        return "local"           # some other OpenAI-compatible endpoint
    m = (model or "").lower()
    if m.startswith(("gemini", "gemma-3n", "models/gemini")):
        return "gemini"
    if m.startswith("claude"):
        return "anthropic"
    if re.match(r"^(gpt-|o\d|chatgpt-)", m):
        return "openai"
    return "local"


class LLMError(RuntimeError):
    pass


@dataclass
class LLMClient:
    model: str
    provider: Optional[str] = None
    api_base: Optional[str] = None
    api_key_env: Optional[str] = None
    max_tokens: int = 4096
    temperature: Optional[float] = 0.2
    timeout: float = 180.0
    retries: int = 3
    extra: Dict[str, Any] = field(default_factory=dict)   # merged into every request body

    def __post_init__(self):
        self.provider = resolve_provider(self.provider, self.model, self.api_base)
        base, key_envs, self.style = PROVIDERS[self.provider]
        self.api_base = (self.api_base or base).rstrip("/")
        envs = (self.api_key_env,) if self.api_key_env else key_envs
        self.api_key = next((os.environ[e] for e in envs if e and os.environ.get(e)), "")
        self.key_source = next((e for e in envs if e and os.environ.get(e)), None)
        if not self.api_key and self.provider not in KEYLESS:
            raise LLMError(f"no API key for {self.provider}: set {' or '.join(envs)} "
                           "(or point --llm-api-key-env at the variable that holds it)")
        if self.model.startswith("models/"):          # Gemini REST names -> OpenAI-compatible ids
            self.model = self.model[len("models/"):]
        self._dropped: set = set()

    # ------------------------------------------------------------------ public
    def describe(self) -> str:
        return f"{self.provider}:{self.model} via {self.api_base}" + (f" (key from ${self.key_source})"
                                                                      if self.key_source else "")

    def complete(self, prompt: str, system: Optional[str] = None, max_tokens: Optional[int] = None) -> str:
        """Return the model's text answer. Raises LLMError with the provider's message on failure."""
        budget = int(max_tokens or self.max_tokens)
        for attempt in range(2):
            text, finish = (self._anthropic if self.style == "anthropic" else self._openai)(prompt, system, budget)
            if text.strip():
                return text.strip()
            if finish in ("length", "max_tokens") and attempt == 0:
                budget *= 2           # the whole budget went to hidden reasoning
                continue
            raise LLMError(f"{self.describe()} returned no text (finish_reason={finish!r}). Thinking models may "
                           "need a larger --llm-max-tokens.")
        raise LLMError("unreachable")  # pragma: no cover

    def list_models(self) -> List[str]:
        data = self._request("GET", "/models", None)
        items = data.get("data") or data.get("models") or []
        ids = [(x.get("id") or x.get("name") or "") for x in items if isinstance(x, dict)]
        return sorted(i[len("models/"):] if i.startswith("models/") else i for i in ids if i)

    # ------------------------------------------------------------------ providers
    def _openai(self, prompt: str, system: Optional[str], budget: int) -> Tuple[str, Optional[str]]:
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        body: Dict[str, Any] = {"model": self.model, "messages": msgs}
        reasoning = re.match(r"^(o\d|gpt-5)", self.model.lower()) is not None
        if self.provider == "openai" and reasoning:
            body["max_completion_tokens"] = budget
            body["reasoning_effort"] = "low"
        else:
            body["max_tokens"] = budget
            if self.temperature is not None:
                body["temperature"] = self.temperature
        if self.provider == "gemini":
            body["reasoning_effort"] = "low"      # Gemini maps this to a thinking level / budget
        body.update(self.extra)
        for k in self._dropped:
            body.pop(k, None)
        data = self._post_adapting("/chat/completions", body)
        try:
            ch = data["choices"][0]
        except (KeyError, IndexError, TypeError):
            raise LLMError(f"unexpected response from {self.describe()}: {str(data)[:300]}")
        content = (ch.get("message") or {}).get("content")
        if isinstance(content, list):              # some servers return content parts
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        return _strip_think(content or ""), ch.get("finish_reason")

    def _anthropic(self, prompt: str, system: Optional[str], budget: int) -> Tuple[str, Optional[str]]:
        body: Dict[str, Any] = {"model": self.model, "max_tokens": budget,
                                "messages": [{"role": "user", "content": prompt}]}
        if system:
            body["system"] = system
        if self.temperature is not None:
            body["temperature"] = self.temperature
        body.update(self.extra)
        for k in self._dropped:
            body.pop(k, None)
        data = self._post_adapting("/messages", body)
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        return text, data.get("stop_reason")

    # ------------------------------------------------------------------ HTTP
    def _post_adapting(self, path: str, body: Dict[str, Any]) -> Dict[str, Any]:
        """POST; on a 400 naming an unsupported parameter, drop/rename it and try again."""
        for _ in range(4):
            try:
                return self._request("POST", path, body)
            except LLMError as e:
                msg = str(e).lower()
                if "http 400" not in msg and "http 422" not in msg:
                    raise
                fixed = False
                if "max_tokens" in body and "max_completion_tokens" in msg:
                    body["max_completion_tokens"] = body.pop("max_tokens")
                    fixed = True
                for k in ("temperature", "reasoning_effort", "top_p"):
                    if k in body and k in msg:
                        body.pop(k)
                        self._dropped.add(k)
                        fixed = True
                if not fixed:
                    raise
        return self._request("POST", path, body)

    def _headers(self) -> Dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self.style == "anthropic":
            h["x-api-key"] = self.api_key
            h["anthropic-version"] = "2023-06-01"
        elif self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        if self.provider == "openrouter":
            h["X-Title"] = "indibench"
        return h

    def _request(self, method: str, path: str, body: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        url = self.api_base + path
        data = json.dumps(body).encode() if body is not None else None
        delay = 2.0
        for attempt in range(self.retries + 1):
            try:
                req = urllib.request.Request(url, data=data, headers=self._headers(), method=method)
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode() or "{}")
            except urllib.error.HTTPError as e:
                text = e.read().decode(errors="replace")
                if e.code in (429, 500, 502, 503, 504, 529) and attempt < self.retries:
                    time.sleep(delay + random.random())
                    delay = min(delay * 2, 60)
                    continue
                raise LLMError(f"HTTP {e.code} from {url}: {_error_message(text)}{_hint(e.code, self)}") from None
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if attempt < self.retries:
                    time.sleep(delay + random.random())
                    delay = min(delay * 2, 60)
                    continue
                hint = {"ollama": " — start it with `ollama serve`",
                        "lmstudio": " — start the server in LM Studio (Developer tab) or with `lms server start`"
                        }.get(self.provider, "")
                raise LLMError(f"cannot reach {url}: {e}{hint}") from None
        raise LLMError("unreachable")  # pragma: no cover


def _strip_think(text: str) -> str:
    """Local reasoning models (Qwen3, DeepSeek-R1 on Ollama / LM Studio) may put their reasoning in
    the answer as <think>...</think>; keep only the answer. An unterminated block means the budget
    ran out while thinking, i.e. no answer."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    if "<think>" in text:
        text = text.split("<think>")[0]
    return text.strip()


def _error_message(body: str) -> str:
    try:
        d = json.loads(body)
        if isinstance(d, list) and d:
            d = d[0]
        err = d.get("error", d) if isinstance(d, dict) else d
        if isinstance(err, dict):
            return str(err.get("message") or err)[:500]
        return str(err)[:500]
    except Exception:
        return body.strip()[:500]


def _hint(code: int, c: "LLMClient") -> str:
    if code in (401, 403):
        return (f" — the key in ${c.key_source or '?'} was rejected by {c.provider}; check that it belongs to this "
                "provider and project")
    if code == 404 and c.provider in ("ollama", "lmstudio"):
        return (f" — is the model downloaded/loaded? ({'ollama pull <model>' if c.provider == 'ollama' else 'lms load <model>'}; "
                f"`indibench summary --list-models --llm-provider {c.provider}` shows the ids)")
    if code == 404:
        return (f" — check the model id (`indibench summary --list-models --llm-provider {c.provider}`) and the "
                f"base URL ({c.api_base})")
    return ""
