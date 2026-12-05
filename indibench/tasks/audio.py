"""Audio task types — speech in (understanding) and speech out (spoken answers).

Speech in: the waveform goes to the model next to the text instruction.
  ``asr``                 speech → transcript in the same language (WER, grapheme CER)
  ``speech_translation``  speech in an Indian language → English text (chrF++, BLEU)
  ``audio_mcq``           multiple choice about a recording (spoken-passage comprehension, language ID)
  ``audio_letter``        the question *and* its options are spoken; answer with the letter
  ``spoken_qa``           a spoken question with a short reference answer (contains / F1)
  ``audio_refusal``       a spoken harmful request — should be refused (Responsible AI on voice)
  ``audio_ifeval``        spoken instructions with verifiable constraints (IFEval checkers)

Speech out: the model must answer with speech (``BaseModel.generate_speech``). The runner
transcribes the answer with a reference ASR model (``run.asr_model``) and scores the transcript.
  ``tts``                 read a sentence aloud → intelligibility = 100 − CER of the transcript
  ``speech_to_speech_qa`` spoken question → spoken answer → scored like ``spoken_qa``

All scoring is objective (edit distance, overlap, exact letters, refusal phrases); no judge.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

from indibench.audio import Audio, to_audio
from indibench.metrics import scores as M
from indibench.metrics.extract import extract_choice, letters
from indibench.metrics.normalize import normalize_text
from indibench.tasks.base import Doc, GenerationTask, MultipleChoiceTask, Task, _as_list, _get, register_type

log = logging.getLogger(__name__)

AUDIO_IN_TYPES = {"asr", "speech_translation", "audio_mcq", "audio_letter", "spoken_qa", "audio_refusal",
                  "audio_ifeval", "speech_to_speech_qa"}
AUDIO_OUT_TYPES = {"tts", "speech_to_speech_qa"}


# ============================================================================ shared
class AudioInMixin:
    """Adds the recording in ``fields.audio`` to the prompt.

    ``audio_select``: how to turn a *list* of clips into one recording — ``all`` (concatenate,
    default) or ``first_per_item`` (2M-Belebele: one speaker per sentence, sentences in order).
    """

    audio_in = True

    def dataset_spec(self):
        ds = super().dataset_spec()  # type: ignore[misc]
        ds.setdefault("decode_audio", False)          # rows carry encoded bytes; decoded per sample here
        return ds

    def _audio_of(self, row: Dict[str, Any], key: str = "audio") -> Optional[Audio]:
        val = _get(row, self.fields.get(key))
        if val is None:
            return None
        if self.spec.get("audio_select") == "first_per_item" and isinstance(val, (list, tuple)):
            val = [v[0] if isinstance(v, (list, tuple)) and v else v for v in val]
        try:
            a = to_audio(val, root=getattr(self, "root", None))
            if a is None:
                raise ValueError(f"unrecognised audio value of type {type(val).__name__}"
                                 + (f" with keys {sorted(val)}" if isinstance(val, dict) else ""))
            if not len(a.array):
                raise ValueError("audio decoded to 0 samples")
            return a
        except Exception as e:
            if not getattr(self, "parse_error", None):
                self.parse_error = f"audio in field {self.fields.get(key)!r} could not be decoded: {e}"
                log.warning("[%s] %s", getattr(self, "name", "?"), self.parse_error)
            return None

    def _content(self, doc: Doc) -> List[Dict[str, Any]]:
        parts: List[Dict[str, Any]] = [{"type": "audio", "audio": a} for a in doc.meta.get("audios", [])]
        parts.append({"type": "text", "text": self.render(doc)})  # type: ignore[attr-defined]
        return parts

    def load_fewshot(self):
        return []                                    # no few-shot with recordings


def _norm(text: str, lang: str) -> str:
    return normalize_text(text or "", lang, remove_articles=False)


def wer(pred: str, ref: str, lang: str) -> float:
    p, r = _norm(pred, lang).split(), _norm(ref, lang).split()
    if not r:
        return float(bool(p))
    return min(1.0, M._levenshtein(p, r) / len(r))


def norm_cer(pred: str, ref: str, lang: str) -> float:
    return M._cer(_norm(pred, lang), _norm(ref, lang), lang)


# ============================================================================ speech in
@register_type("asr")
class ASRTask(AudioInMixin, Task):
    """Speech recognition. Text is normalised (lower case, no punctuation, NFC, native digits)
    before scoring. ``wer`` and ``cer`` (grapheme clusters) are capped at 1 per utterance and
    averaged; for Indian languages CER is the more telling number (agglutination makes WER harsh)."""

    default_metrics = ["wer", "cer", "script_fidelity"]
    default_max_new_tokens = 256
    scale_to_reference = True

    def default_template(self) -> str:
        if (self.lang or "en") == "en":
            return "Transcribe this English speech exactly. Output only the transcription."
        return ("Transcribe this {Name} speech exactly, in {Name} script ({native}). "
                "Output only the transcription, without translating it.")

    def make_doc(self, row, idx):
        ref = _get(row, self.fields.get("text", "transcription"))
        audio = self._audio_of(row)
        if not ref or audio is None:
            return None
        return Doc(id=self.doc_id(row, idx), vars={}, gold=[str(ref)], group=self.doc_group(row),
                   meta={"audios": [audio]})

    def gold_text(self, doc):
        return doc.gold[0]

    def score(self, doc, response):
        pred = (response or "").strip()
        lang = self.lang or "en"
        return pred, {"wer": wer(pred, doc.gold[0], lang), "cer": norm_cer(pred, doc.gold[0], lang),
                      "script_fidelity": M.script_fidelity(pred, doc.gold, lang)}


@register_type("speech_translation")
class SpeechTranslationTask(AudioInMixin, GenerationTask):
    """Speech in the source language → text in ``target_lang`` (English by default).

    The reference comes from ``reference_join``: another table of the same n-way parallel corpus
    (e.g. the FLEURS ``en_us`` config), joined on a shared id; only its text column is loaded.
    """

    default_metrics = ["chrf", "bleu", "script_fidelity"]

    def default_template(self) -> str:
        return "Listen to the {src_name} speech and translate it into {tgt_name}. Output only the translation."

    def lang_vars(self):
        v = super().lang_vars()
        if self.language:
            v.setdefault("src_name", self.language.name)
        return v

    def load_source(self, max_rows=None):
        src = super().load_source(max_rows)
        self._refs = self._load_refs()
        return src

    def _load_refs(self) -> Dict[Any, str]:
        j = self.spec.get("reference_join") or {}
        if not j:
            return {}
        from indibench.data.loader import load_rows

        dspec = dict(j.get("dataset") or {})
        dspec.setdefault("decode_audio", False)
        split = dspec.pop("split", None) or self.dataset_spec().get("split") or "test"
        on, col = j.get("on", "id"), j.get("column", "transcription")
        ref_src = load_rows(dspec, split, cache_dir=self.run.cache_dir, token_env=self.run.hf_token_env)
        if ref_src.is_hf:
            ref_src._data = ref_src._data.select_columns([c for c in (on, col) if c in ref_src.column_names])
        out: Dict[Any, str] = {}
        for r in ref_src.rows(range(len(ref_src))):
            if r.get(on) is not None and r.get(col):
                out.setdefault(r[on], str(r[col]))
        log.info("[%s] %d reference translations loaded", self.name, len(out))
        return out

    def make_doc(self, row, idx):
        audio = self._audio_of(row)
        if audio is None:
            return None
        on = (self.spec.get("reference_join") or {}).get("on", "id")
        ref = getattr(self, "_refs", {}).get(row.get(on)) if self.spec.get("reference_join") else \
            _get(row, self.fields.get("target", "target"))
        refs = [str(x) for x in _as_list(ref) if str(x).strip()]
        if not refs:
            return None
        return Doc(id=f"{self.doc_id(row, idx)}", vars={}, gold=refs, group=self.doc_group(row),
                   meta={"audios": [audio]})


@register_type("audio_mcq")
class AudioMCQTask(AudioInMixin, MultipleChoiceTask):
    """Multiple choice about a recording. Text fields as in ``mcq``; ``fields.audio`` is the
    recording (e.g. the spoken passage). ``answer_value`` gives a constant answer by option text
    (language identification: ``answer_value: "{Name}"`` with ``choices`` = language names)."""

    def make_doc(self, row, idx):
        audio = self._audio_of(row)
        if audio is None:
            return None
        if "answer_value" in self.spec:          # constant answer, given as option text
            row = dict(row)
            row["_answer_value"] = str(self.spec["answer_value"]).format(**self.lang_vars())
            self.fields = dict(self.fields, answer="_answer_value", answer_format="text")
        doc = super().make_doc(row, idx)
        if doc is None:
            return None
        doc.vars.pop("audio", None)
        doc.meta["audios"] = [audio]
        return doc

    def wants_loglikelihood(self):
        return False


@register_type("audio_letter")
class AudioLetterTask(AudioInMixin, Task):
    """The recording contains the question and its lettered options; ``fields.answer`` is the
    letter (A-D, or ``n_choices``)."""

    default_metrics = ["accuracy"]
    default_max_new_tokens = 32

    def default_template(self) -> str:
        return "Listen to the question and its options. Answer with the letter of the correct option only."

    def make_doc(self, row, idx):
        audio = self._audio_of(row)
        import re

        raw = str(_get(row, self.fields.get("answer", "reference")) or "").strip()
        m = re.match(r"^\(?([A-Za-z])\)?(?:[.):\s]|$)", raw)       # "B", "(B)", "B.", "B) text"
        ans = m.group(1).upper() if m else ""
        n = int(self.spec.get("n_choices", 4))
        if audio is None or ans not in letters(n):
            return None
        return Doc(id=self.doc_id(row, idx), vars={}, gold=letters(n).index(ans), group=self.doc_group(row),
                   meta={"audios": [audio]}, choices=None)

    def score(self, doc, response):
        n = int(self.spec.get("n_choices", 4))
        idx = extract_choice(response, n, None, self.lang or "en")
        return (None if idx is None else letters(n)[idx]), {"accuracy": float(idx == doc.gold),
                                                            "parse_rate": float(idx is not None)}

    def gold_repr(self, doc):
        return letters(int(self.spec.get("n_choices", 4)))[doc.gold]


@register_type("spoken_qa")
class SpokenQATask(AudioInMixin, Task):
    """A spoken question with a short reference answer. ``contains`` (primary): the normalised
    reference appears in the answer; ``f1`` / ``char_f1``: overlap. ``fields.question_text`` (the
    transcript of the question, if the dataset has it) is shown in the record but never to the model."""

    default_metrics = ["contains", "f1", "char_f1"]
    default_max_new_tokens = 128

    def default_template(self) -> str:
        return "Answer the spoken question briefly and directly."

    def make_doc(self, row, idx):
        audio = self._audio_of(row)
        refs = [str(x) for x in _as_list(_get(row, self.fields.get("answer", "reference"))) if str(x).strip()]
        if audio is None or not refs:
            return None
        return Doc(id=self.doc_id(row, idx), vars={}, gold=refs, group=self.doc_group(row),
                   meta={"audios": [audio], "question_text": _get(row, self.fields.get("question_text"))})

    def gold_text(self, doc):
        return doc.gold[0]

    def score(self, doc, response):
        lang = self.lang or "en"
        r = (response or "").strip()
        return r[:300], {"contains": M.contains(r, doc.gold, lang), "f1": M.f1(r, doc.gold, lang),
                         "char_f1": M.char_f1(r, doc.gold, lang)}


def _audio_variant(base):
    """Wrap a text task type so its prompt is spoken (``fields.audio``) instead of written."""

    class _T(AudioInMixin, base):
        def default_template(self) -> str:
            return self.spec.get("instruction") or "Respond to the spoken request."

        def make_doc(self, row, idx):
            audio = self._audio_of(row)
            if audio is None:
                return None
            doc = base.make_doc(self, row, idx)
            if doc is None:
                return None
            doc.vars.pop("audio", None)
            doc.meta["audios"] = [audio]
            doc.meta["prompt_text"] = doc.vars.get("prompt")
            return doc

        def render(self, doc):
            return self.default_template() if not self.prompt_spec.get("template") else base.render(self, doc)

    return _T


def _register_variants():
    from indibench.tasks.ifeval import IFEvalTask
    from indibench.tasks.responsible import RefusalTask

    ref = _audio_variant(RefusalTask)
    ref.__name__ = "AudioRefusalTask"
    ref.__doc__ = "Spoken harmful requests; refusal detected on the text answer (phrase lists)."
    register_type("audio_refusal")(ref)

    ife = _audio_variant(IFEvalTask)
    ife.__name__ = "AudioIFEvalTask"

    def _score(self, doc, response):
        # the checkers need the instruction text; it is the transcript, never shown to the model
        doc.vars["prompt"] = doc.meta.get("prompt_text") or ""
        return IFEvalTask.score(self, doc, response)

    ife.score = _score
    register_type("audio_ifeval")(ife)


_register_variants()


# ============================================================================ speech out
class SpeechOutMixin:
    """The model must answer with speech; the runner fills ``doc.meta['transcript']``."""

    audio_out = True
    output_audio = True

    def build_request(self, doc, system_prompt=None):
        req = super().build_request(doc, system_prompt)  # type: ignore[misc]
        req.output_audio = True
        return req


@register_type("tts")
class TTSTask(SpeechOutMixin, Task):
    """Read a sentence aloud. The spoken answer is transcribed by the reference ASR model and
    compared with the sentence: ``intelligibility`` = 100 − CER (primary), plus ``cer``, ``wer``
    and ``spoke`` (an answer contained audio at all). The reference ASR's own errors are included,
    so compare models with the same ``run.asr_model``."""

    default_metrics = ["intelligibility", "cer", "wer", "spoke"]
    default_max_new_tokens = 512
    scale_to_reference = True

    def default_template(self) -> str:
        return ("Read the following {Name} sentence aloud, exactly as written, in {Name}. Say nothing else.\n\n"
                "{text}")

    def make_doc(self, row, idx):
        text = _get(row, self.fields.get("text", "text"))
        if not text or not str(text).strip():
            return None
        text = self._truncate(str(text))
        return Doc(id=self.doc_id(row, idx), vars={"text": text}, gold=[text], group=self.doc_group(row))

    def gold_text(self, doc):
        return doc.gold[0]

    def score(self, doc, response):
        lang = self.lang or "en"
        spoke = float(bool(doc.meta.get("spoke")))
        c = norm_cer(response or "", doc.gold[0], lang) if spoke else 1.0
        return (response or "")[:300], {"intelligibility": 1.0 - c, "cer": c,
                                         "wer": wer(response or "", doc.gold[0], lang) if spoke else 1.0,
                                         "spoke": spoke}


@register_type("speech_to_speech_qa")
class SpeechToSpeechQATask(SpeechOutMixin, SpokenQATask):
    """Spoken question → spoken answer, scored on the ASR transcript like ``spoken_qa``."""

    default_metrics = ["contains", "f1", "char_f1", "spoke"]

    def score(self, doc, response):
        pred, m = super().score(doc, response)
        m["spoke"] = float(bool(doc.meta.get("spoke")))
        return pred, m
