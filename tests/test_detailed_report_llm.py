import os
"""Detailed report and the provider-aware LLM client (tested against a local fake API server)."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from indibench.detailed_report import build, write_detailed_report
from indibench.llm_client import LLMClient, LLMError, resolve_provider

from test_summary_ifeval_loader import _payload  # noqa: E402  (shared synthetic results)


# ------------------------------------------------------------------ fake provider
class _Fake(BaseHTTPRequestHandler):
    calls = []
    mode = "openai"

    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send(200, {"data": [{"id": "models/gemini-x"}, {"id": "gpt-y"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Fake.calls.append((self.path, {k.lower(): v for k, v in self.headers.items()}, body))
        if self.path.endswith("/messages"):                       # Anthropic native
            if self.headers.get("x-api-key") != "sk-ant":
                return self._send(401, {"error": {"message": "invalid x-api-key"}})
            return self._send(200, {"content": [{"type": "thinking", "thinking": "hmm"},
                                                {"type": "text", "text": "Claude says hi."}],
                                    "stop_reason": "end_turn"})
        if _Fake.mode == "reasoning" and "max_tokens" in body:  # OpenAI o-series behaviour
            return self._send(400, {"error": {"message": "Unsupported parameter: 'max_tokens'. Use "
                                                         "'max_completion_tokens' instead."}})
        if _Fake.mode == "thinking" and body.get("max_tokens", body.get("max_completion_tokens", 0)) < 1000:
            return self._send(200, {"choices": [{"message": {"content": None}, "finish_reason": "length"}]})
        if "### Overview" in body["messages"][-1]["content"]:     # detailed-report commentary request
            text = "### Overview\nAI overview text.\n\n### Tamil understanding\nAI Tamil text.\n\n" \
                   "### Recommendations\nAI next steps."
        else:
            text = "A short AI summary."
        return self._send(200, {"choices": [{"message": {"content": text}, "finish_reason": "stop"}]})


@pytest.fixture
def server(monkeypatch):
    srv = HTTPServer(("127.0.0.1", 0), _Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    _Fake.calls.clear()
    _Fake.mode = "openai"
    monkeypatch.setenv("FAKE_KEY", "k")
    yield f"http://127.0.0.1:{srv.server_port}/v1"
    srv.shutdown()


def test_provider_inference():
    assert resolve_provider(None, "gemini-2.5-flash", None) == "gemini"
    assert resolve_provider(None, "claude-sonnet-5-5", None) == "anthropic"
    assert resolve_provider(None, "gpt-4.1-mini", None) == "openai"
    assert resolve_provider(None, "o4-mini", None) == "openai"
    assert resolve_provider(None, "x", "https://generativelanguage.googleapis.com/v1beta/openai/") == "gemini"
    assert resolve_provider(None, "Qwen/Qwen3-8B", "http://localhost:8000/v1") == "local"
    assert resolve_provider("claude", "x", None) == "anthropic"
    with pytest.raises(ValueError):
        resolve_provider("nope", "x", None)


def test_missing_key_is_reported(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(LLMError, match="GEMINI_API_KEY or GOOGLE_API_KEY"):
        LLMClient(model="gemini-2.5-flash")


def test_gemini_key_and_reasoning_effort(server, monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "g")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    c = LLMClient(model="models/gemini-2.5-flash", provider="gemini", api_base=server + "/")
    assert c.complete("hi") == "A short AI summary."
    path, headers, body = _Fake.calls[-1]
    assert path == "/v1/chat/completions" and headers["authorization"] == "Bearer g"
    assert body["model"] == "gemini-2.5-flash" and body["reasoning_effort"] == "low"


def test_empty_answer_from_thinking_model_is_retried(server):
    _Fake.mode = "thinking"
    c = LLMClient(model="m", provider="local", api_base=server, api_key_env="FAKE_KEY", max_tokens=600)
    assert c.complete("hi") == "A short AI summary."
    assert [b.get("max_tokens") for _, _, b in _Fake.calls] == [600, 1200]


def test_unsupported_parameter_is_adapted(server):
    _Fake.mode = "reasoning"
    c = LLMClient(model="m", provider="local", api_base=server, api_key_env="FAKE_KEY")
    assert c.complete("hi") == "A short AI summary."
    assert "max_completion_tokens" in _Fake.calls[-1][2] and "max_tokens" not in _Fake.calls[-1][2]


def test_anthropic_native(server, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant")
    c = LLMClient(model="claude-sonnet-5-5", api_base=server, provider="anthropic")
    assert c.complete("hi", system="be brief") == "Claude says hi."
    path, headers, body = _Fake.calls[-1]
    assert path == "/v1/messages" and headers["anthropic-version"] and body["system"] == "be brief"
    monkeypatch.setenv("ANTHROPIC_API_KEY", "wrong")
    with pytest.raises(LLMError, match="401.*rejected"):
        LLMClient(model="claude-sonnet-5-5", api_base=server, provider="anthropic").complete("hi")


def test_list_models(server):
    c = LLMClient(model="", provider="local", api_base=server)
    assert c.list_models() == ["gemini-x", "gpt-y"]


# ------------------------------------------------------------------ detailed report
def test_detailed_report_content(tmp_path):
    d = build(_payload(), baseline=_payload(-10))
    md = d.markdown()
    for s in ("## 1. Overview", "## 2. Comparison with", "## 3. What was tested and how",
              "## 4. Results by capability", "## 5. Results by language", "## 6. Benchmark details",
              "## 7. Reliability of the answers", "## 8. Run time and hardware", "## 9. Recommendations",
              "## 10. Limitations",
              "Appendix A", "Tamil understanding", "random guessing would score 25.0", "Δ vs baseline",
              "broken"):
        assert s in md
    assert "Interpretation" not in md                    # no LLM -> no AI text
    paths = write_detailed_report(_payload(), str(tmp_path))
    html = open(paths[1], encoding="utf-8").read()
    assert paths[0].endswith(".md") and "<nav>" in html and "<table>" in html and "**" not in html


def test_detailed_report_with_llm_and_cli(server, tmp_path):
    from indibench.cli import main

    run = tmp_path / "run"
    run.mkdir()
    (run / "results.json").write_text(json.dumps(_payload()), encoding="utf-8")
    with pytest.raises(SystemExit) as ex:
        main(["summary", str(run), "--kind", "both", "--llm-model", "m", "--llm-api-base", server,
              "--llm-api-key-env", "FAKE_KEY"])
    assert ex.value.code == 0
    md = next(run.glob("detailed_report__*.md")).read_text(encoding="utf-8")
    assert "AI overview text." in md and "AI Tamil text." in md and "AI next steps." in md
    assert "AI-drafted" in md
    assert "A short AI summary." in next(run.glob("executive_summary__*.html")).read_text(encoding="utf-8")


def test_report_baseline_comparison_section():
    b = _payload(-10)
    b["model"] = {"name": "base-model"}
    b["results"]["gsm8k"]["metrics"]["accuracy"].update(value=90, ci_low=88, ci_high=92)
    b["results"]["only_base"] = b["results"]["medmcqa"]
    md = build(_payload(), b).markdown()
    assert "## 2. Comparison with base-model" in md and "## 3. What was tested" in md
    assert "Limited → Good" in md and "yes, worse" in md and "Largest drops: Math word problems" in md
    assert "Only in the baseline: only_base" in md and "Against the baseline (base-model)" in md
    assert "Comparison with" not in build(_payload()).markdown()


def test_local_server_presets(monkeypatch):
    from indibench.config import load_config

    for v in ("OPENAI_API_KEY", "OLLAMA_API_KEY", "LM_API_TOKEN", "LMSTUDIO_API_KEY"):
        monkeypatch.delenv(v, raising=False)
    assert LLMClient(model="llama3.1", provider="ollama").api_base == "http://localhost:11434/v1"
    assert LLMClient(model="qwen3-8b", provider="lmstudio").api_base == "http://localhost:1234/v1"
    assert resolve_provider(None, "x", "http://192.168.1.5:1234/v1") == "lmstudio"
    assert resolve_provider(None, "x", "http://gpu-box:11434/v1") == "ollama"
    c = load_config(None, {"model.backend": "ollama", "model.name_or_path": "gemma3"}, [])
    assert (c.model.backend, c.model.api_base) == ("openai", "http://localhost:11434/v1")
    c = load_config(None, {"model.backend": "lmstudio", "model.name_or_path": "x"}, [])
    assert c.model.api_base == "http://localhost:1234/v1"


def test_think_blocks_are_stripped():
    from indibench.llm_client import _strip_think

    assert _strip_think("<think>hmm</think>\nAnswer.") == "Answer."
    assert _strip_think("<think>never finished") == ""


def test_pdf_is_default(tmp_path):
    from indibench.cli import build_parser
    from indibench.config import RunConfig

    assert build_parser().parse_args(["summary", "x"]).pdf is True
    assert build_parser().parse_args(["summary", "x", "--no-pdf"]).pdf is False
    assert RunConfig().pdf is True


@pytest.mark.real_pdf
def test_pdfs_render_when_an_engine_exists(tmp_path):
    from indibench.summary import html_to_pdf, write_executive_summary

    probe = tmp_path / "p.html"
    probe.write_text("<html><body>x</body></html>", encoding="utf-8")
    if not html_to_pdf(str(probe), str(tmp_path / "p.pdf")):
        pytest.skip("no PDF engine (WeasyPrint/Chrome) installed")
    b = _payload(-10)
    assert write_executive_summary(_payload(), str(tmp_path), b, pdf=True).endswith(".pdf")
    paths = write_detailed_report(_payload(), str(tmp_path), b, pdf=True)
    assert paths[-1].endswith(".pdf") and os.path.getsize(paths[-1]) > 10_000
