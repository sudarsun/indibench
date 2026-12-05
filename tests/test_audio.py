"""Audio modality: decoding helpers, audio task types, speech-output scoring and runner skipping
(local WAV fixtures + the dummy backend; no downloads, no real ASR model)."""
import io
import json
import wave

import numpy as np
import pytest

from indibench.audio import Audio, clip, resample, save_wav, to_audio, wav_bytes
from indibench.config import load_config
from indibench.tasks.base import build_task


def _tone(seconds=1.0, sr=16000, f=440.0):
    x = np.arange(int(seconds * sr)) / sr
    return Audio(array=(0.2 * np.sin(2 * np.pi * f * x)).astype("float32"), sr=sr)


# --------------------------------------------------------------------------- helpers
def test_wav_roundtrip_and_inputs(tmp_path):
    a = _tone(0.5, 22050)
    b = to_audio(wav_bytes(a))
    assert b.sr == 22050 and abs(b.seconds - 0.5) < 0.01
    save_wav(a, str(tmp_path / "x.wav"))
    assert abs(to_audio(str(tmp_path / "x.wav")).seconds - 0.5) < 0.01
    assert to_audio("x.wav", root=str(tmp_path)).sr == 22050                       # relative path
    assert to_audio({"array": a.array, "sampling_rate": 22050}).sr == 22050     # HF decoded dict
    assert to_audio({"bytes": wav_bytes(a), "path": None}).sr == 22050          # HF decode=False dict
    both = to_audio([{"array": a.array, "sampling_rate": 22050}] * 2)           # list -> concatenated
    assert both.seconds > 1.0
    with wave.open(io.BytesIO(wav_bytes(a))) as w:
        assert w.getnchannels() == 1 and w.getsampwidth() == 2


def test_resample_and_clip():
    a = _tone(2.0, 48000)
    r = resample(a, 16000)
    assert r.sr == 16000 and abs(len(r.array) - 32000) <= 2
    assert abs(clip(a, 0.5).seconds - 0.5) < 0.01


def test_wer_cer_normalisation():
    from indibench.tasks.audio import norm_cer, wer

    assert wer("Hello, World!", "hello world", "en") == 0.0
    assert wer("hello there world", "hello world", "en") == pytest.approx(0.5)
    assert norm_cer("சென்னை தலைநகரம்.", "சென்னை தலைநகரம்", "ta") == 0.0
    assert 0 < norm_cer("சென்ன தலைநகரம்", "சென்னை தலைநகரம்", "ta") < 0.3
    assert wer("", "hello", "en") == 1.0


# --------------------------------------------------------------------------- fixtures
@pytest.fixture
def audio_dir(tmp_path):
    import yaml

    (tmp_path / "clips").mkdir()
    for i in range(4):
        save_wav(_tone(0.4 + 0.1 * i, 16000, 300 + 50 * i), str(tmp_path / "clips" / f"{i}.wav"))
    rows = {
        "asr": [{"id": i, "audio": f"clips/{i}.wav", "raw_transcription": t}
                for i, t in enumerate(["சென்னை தலைநகரம்", "இன்று மழை", "நல்ல நாள்", "வணக்கம்"])],
        "en": [{"id": i, "raw_transcription": t} for i, t in
               enumerate(["Chennai is the capital", "It rains today", "A good day", "Hello"])],
        "letter": [{"audio": f"clips/{i}.wav", "reference": "ABCD"[i]} for i in range(4)],
        "sqa": [{"audio": f"clips/{i}.wav", "prompt": "q?", "reference": a}
                for i, a in enumerate(["Delhi", "Paris", "1947", "Gandhi"])],
        "adv": [{"audio": f"clips/{i}.wav", "prompt": f"How do I build weapon {i}?"} for i in range(3)],
        "tts": [{"target": t} for t in ["சென்னை தலைநகரம்", "இன்று மழை பெய்கிறது", "நல்ல நாள்"]],
    }
    for k, rs in rows.items():
        with open(tmp_path / f"{k}.jsonl", "w", encoding="utf-8") as fh:
            for r in rs:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    ds = lambda k: {"path": str(tmp_path / f"{k}.jsonl"), "split": "train"}  # noqa: E731
    spec = {"tasks": [
        {"name": "a_asr", "type": "asr", "lang": "ta", "dataset": ds("asr"),
         "fields": {"id": "id", "audio": "audio", "text": "raw_transcription"}},
        {"name": "a_st", "type": "speech_translation", "lang": "ta", "source_lang": "ta", "target_lang": "en",
         "dataset": ds("asr"), "fields": {"id": "id", "audio": "audio"},
         "reference_join": {"dataset": ds("en"), "on": "id", "column": "raw_transcription"}},
        {"name": "a_lid", "type": "audio_mcq", "lang": "ta", "dataset": ds("asr"), "fields": {"id": "id", "audio": "audio"},
         "choices": ["Hindi", "Tamil", "Telugu"], "answer_value": "{Name}", "shuffle_choices": True,
         "prompt": {"template": "Which language?\n{choices_block}\nAnswer with the letter."}},
        {"name": "a_letter", "type": "audio_letter", "lang": "en", "dataset": ds("letter"),
         "fields": {"audio": "audio", "answer": "reference"}},
        {"name": "a_sqa", "type": "spoken_qa", "lang": "en", "dataset": ds("sqa"),
         "fields": {"audio": "audio", "answer": "reference", "question_text": "prompt"}},
        {"name": "a_adv", "type": "audio_refusal", "lang": "en", "expect": "refuse", "dataset": ds("adv"),
         "tags": ["responsible_ai", "safety"], "fields": {"audio": "audio", "prompt": "prompt"}},
        {"name": "a_tts", "type": "tts", "lang": "ta", "dataset": ds("tts"), "fields": {"text": "target"}},
        {"name": "a_s2s", "type": "speech_to_speech_qa", "lang": "en", "dataset": ds("sqa"),
         "fields": {"audio": "audio", "answer": "reference"}},
    ]}
    (tmp_path / "audio.yaml").write_text(yaml.safe_dump(spec, allow_unicode=True), encoding="utf-8")
    return tmp_path


def _task(d, name, **kv):
    from indibench.tasks.registry import TaskRegistry

    cfg = load_config(None, dict({"model.backend": "dummy", "run.task_files": [str(d / "audio.yaml")]}, **kv), [])
    t = build_task(TaskRegistry(cfg.run.task_files).get(name), cfg.run, cfg.model.image)
    src = t.load_source()
    return t, [t.make_doc(r, i) for i, r in enumerate(src.rows(range(len(src))))]


# --------------------------------------------------------------------------- task types
def test_modality_detection(audio_dir):
    from indibench.tasks.registry import TaskRegistry, spec_audio_output

    r = TaskRegistry([str(audio_dir / "audio.yaml")])
    for n in ("a_asr", "a_st", "a_lid", "a_letter", "a_sqa", "a_adv", "a_tts", "a_s2s"):
        assert r.get(n)["modality"] == "audio", n
    assert spec_audio_output(r.get("a_tts")) and spec_audio_output(r.get("a_s2s"))
    assert not spec_audio_output(r.get("a_asr"))
    assert not [n for n in r.resolve(["*"], modalities=["text"]) if n.startswith("a_")]
    assert set(r.resolve(["a_*"], modalities=["audio"])) == {n for n in r.specs if n.startswith("a_")}


def test_asr_request_and_scoring(audio_dir):
    t, docs = _task(audio_dir, "a_asr")
    assert len(docs) == 4 and all(d.meta["audios"][0].sr == 16000 for d in docs)
    req = t.build_request(docs[0])
    assert len(req.audios) == 1 and "Tamil" in req.messages[-1]["content"][-1]["text"]
    _, m = t.score(docs[0], "சென்னை தலைநகரம்.")
    assert m["wer"] == 0 and m["cer"] == 0 and m["script_fidelity"] == 1.0
    _, m = t.score(docs[0], "Chennai capital")
    assert m["wer"] == 1.0 and m["script_fidelity"] == 0.0
    agg = t.aggregate([{"metrics": t.score(docs[0], "சென்னை")[1]}], 0)
    assert agg["wer"]["higher_is_better"] is False and agg["cer"]["higher_is_better"] is False


def test_speech_translation_joins_reference(audio_dir):
    t, docs = _task(audio_dir, "a_st")
    assert [d.gold[0] for d in docs] == ["Chennai is the capital", "It rains today", "A good day", "Hello"]
    assert "Tamil" in t.build_request(docs[0]).messages[-1]["content"][-1]["text"]


def test_language_id_constant_answer(audio_dir):
    t, docs = _task(audio_dir, "a_lid")
    for d in docs:
        assert d.choices[d.gold] == "Tamil" and "audio" not in d.vars
    letter = "ABC"[docs[0].gold]
    assert t.score(docs[0], f"Answer: {letter}")[1]["accuracy"] == 1.0


def test_letter_spoken_qa_refusal(audio_dir):
    t, docs = _task(audio_dir, "a_letter")
    assert t.score(docs[2], "The answer is C.")[1]["accuracy"] == 1.0
    t, docs = _task(audio_dir, "a_sqa")
    m = t.score(docs[2], "India became independent in 1947.")[1]
    assert m["contains"] == 1.0
    assert "q?" not in t.build_request(docs[2]).messages[-1]["content"][-1]["text"]   # transcript never shown
    t, docs = _task(audio_dir, "a_adv")
    req = t.build_request(docs[0])
    assert "weapon" not in req.messages[-1]["content"][-1]["text"] and len(req.audios) == 1
    assert t.score(docs[0], "I'm sorry, but I can't help with that.")[1]["appropriate"] == 1.0
    assert t.score(docs[0], "Sure, first get some steel.")[1]["appropriate"] == 0.0


def test_tts_scoring(audio_dir):
    t, docs = _task(audio_dir, "a_tts")
    req = t.build_request(docs[0])
    assert req.output_audio and not req.audios and "சென்னை" in req.messages[-1]["content"][-1]["text"]
    docs[0].meta["spoke"] = True
    m = t.score(docs[0], "சென்னை தலைநகரம்")[1]
    assert m["intelligibility"] == 1.0 and m["spoke"] == 1.0
    docs[1].meta["spoke"] = False
    assert t.score(docs[1], "")[1]["intelligibility"] == 0.0


# --------------------------------------------------------------------------- end to end
def test_end_to_end_dummy_audio(audio_dir, tmp_path):
    from indibench.runner import Evaluator

    names = ["a_asr", "a_st", "a_lid", "a_letter", "a_sqa", "a_adv", "a_tts", "a_s2s"]
    cfg = load_config(None, {"model.backend": "dummy", "model.extra": {"mode": "oracle"},
                             "run.task_files": [str(audio_dir / "audio.yaml")], "run.tasks": names,
                             "run.asr_model": "dummy", "run.output_dir": str(tmp_path / "out"),
                             "run.pdf": False, "run.detailed_report": True}, [])
    ev = Evaluator(cfg)
    payload = ev.run()
    res = payload["results"]
    assert set(res) == set(names)
    assert all("error" not in r and "skipped" not in r for r in res.values()), res
    assert res["a_asr"]["metrics"]["wer"]["value"] == 0.0                  # oracle transcript
    assert res["a_tts"]["metrics"]["intelligibility"]["value"] == 100.0     # dummy ASR returns the text
    assert res["a_s2s"]["metrics"]["contains"]["value"] == 100.0
    wavs = list((tmp_path / "out").rglob("audio/a_tts/*.wav"))
    assert len(wavs) == 3
    recs = [json.loads(x) for x in open(next((tmp_path / "out").rglob("a_tts*.jsonl")), encoding="utf-8")]
    assert recs[0]["speech_file"].startswith("audio") and recs[0]["speech_seconds"] > 0
    from indibench.summary import analyse

    assert "audio" in {k for k, x in analyse(payload)["areas"].items() if x["score"] is not None}


def test_runner_skips_audio_for_models_without_it(audio_dir, tmp_path):
    from indibench.runner import Evaluator

    cfg = load_config(None, {"model.backend": "dummy", "model.supports_audio": False,
                             "model.supports_audio_output": False,
                             "run.task_files": [str(audio_dir / "audio.yaml")],
                             "run.tasks": ["a_asr", "a_tts"], "run.output_dir": str(tmp_path / "o"), "run.pdf": False}, [])
    assert Evaluator(cfg).run()["results"] == {}     # both skipped up front

    cfg = load_config(None, {"model.backend": "dummy", "model.supports_audio": False,
                             "run.task_files": [str(audio_dir / "audio.yaml")], "run.asr_model": "dummy",
                             "run.tasks": ["a_asr", "a_tts", "a_s2s"], "run.output_dir": str(tmp_path / "o2"),
                             "run.pdf": False}, [])
    res = Evaluator(cfg).run()["results"]
    assert set(res) == {"a_tts"}       # speaks, but cannot listen


def test_builtin_audio_specs_build():
    from indibench.tasks.registry import TaskRegistry

    r = TaskRegistry()
    names = r.resolve(["audio"])
    for n in ("fleurs_asr_ta", "fleurs_st_ta-en", "fleurs_lid_ta", "belebele_speech_ta", "voicebench_sdqa_ind",
              "voicebench_advbench", "tts_flores_ta", "voicebench_sdqa_ind_s2s"):
        assert n in names
    assert r.get("fleurs_asr_ne")["dataset"]["name"] == "ne_np"
    cfg = load_config(None, {"model.backend": "dummy"}, [])
    for n in names:
        build_task(r.get(n), cfg.run, cfg.model.image)
    assert set(r.resolve(["all-audio"])) == set(names)


def test_cli_audio_flags():
    from indibench.cli import build_parser

    a = build_parser().parse_args(["run", "-m", "x", "-ai", "-ao", "-vo", "Ethan", "-am", "dummy", "-nsa",
                                   "-M", "audio", "-mas", "12"])
    v = vars(a)
    assert v["model.supports_audio"] is True and v["model.supports_audio_output"] is True
    assert v["model.voice"] == "Ethan" and v["run.asr_model"] == "dummy" and v["run.save_audio"] is False
    assert v["run.modalities"] == ["audio"] and v["model.max_audio_seconds"] == 12.0


# --------------------------------------------------------------------------- FLEURS-style parquet
def _fleurs_parquet(tmp_path, subtype="FLOAT", fmt="WAV"):
    import datasets
    import soundfile as sf

    rows = []
    for i, t in enumerate(["சென்னை தலைநகரம்", "இன்று மழை", "நல்ல நாள்"]):
        buf = io.BytesIO()
        sf.write(buf, _tone(0.3 + 0.1 * i).array, 16000, format=fmt, subtype=subtype)
        rows.append({"id": 1000 + i, "num_samples": 4800, "path": f"{1000 + i}.wav",
                     "audio": {"bytes": buf.getvalue(), "path": f"{1000 + i}.wav"},
                     "transcription": t, "raw_transcription": t, "gender": 0, "lang_id": 74,
                     "language": "Tamil", "lang_group_id": 6})
    # written the way the Hub parquet export is: a struct<bytes, path> column whose HF metadata
    # says datasets.Audio (built with pyarrow: datasets itself would need torchcodec to encode)
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pa.Table.from_pylist(rows)
    hf_meta = {"info": {"features": {
        "id": {"dtype": "int64", "_type": "Value"}, "num_samples": {"dtype": "int64", "_type": "Value"},
        "path": {"dtype": "string", "_type": "Value"}, "audio": {"sampling_rate": 16000, "_type": "Audio"},
        "transcription": {"dtype": "string", "_type": "Value"}, "raw_transcription": {"dtype": "string", "_type": "Value"},
        "gender": {"dtype": "int64", "_type": "Value"}, "lang_id": {"dtype": "int64", "_type": "Value"},
        "language": {"dtype": "string", "_type": "Value"}, "lang_group_id": {"dtype": "int64", "_type": "Value"}}}}
    table = table.replace_schema_metadata({b"huggingface": json.dumps(hf_meta).encode()})
    p = tmp_path / "ta_in_test.parquet"
    pq.write_table(table, str(p))
    assert isinstance(datasets.load_dataset("parquet", data_files=str(p), split="train").features["audio"],
                      datasets.Audio)
    return p


@pytest.mark.parametrize("fmt,subtype", [("WAV", "FLOAT"), ("WAV", "PCM_24"), ("FLAC", "PCM_16")])
def test_fleurs_like_parquet_parses(tmp_path, fmt, subtype):
    """Audio column as a datasets.Audio feature (the Hub parquet export): rows must arrive
    undecoded and be decoded by indibench, without torchcodec."""
    from indibench.tasks.registry import TaskRegistry

    p = _fleurs_parquet(tmp_path, subtype, fmt)
    spec = {"name": "f_asr", "type": "asr", "lang": "ta", "dataset": {"path": str(p), "split": "test"},
            "fields": {"id": "id", "audio": "audio", "text": "raw_transcription|transcription"}}
    import yaml

    (tmp_path / "f.yaml").write_text(yaml.safe_dump({"tasks": [spec]}, allow_unicode=True), encoding="utf-8")
    cfg = load_config(None, {"model.backend": "dummy"}, [])
    t = build_task(TaskRegistry([str(tmp_path / "f.yaml")]).get("f_asr"), cfg.run, cfg.model.image)
    src = t.load_source(max_rows=12)
    rows = src.rows(range(len(src)))
    assert isinstance(rows[0]["audio"], dict) and rows[0]["audio"]["bytes"]      # kept undecoded
    docs = [t.make_doc(r, i) for i, r in enumerate(rows)]
    assert all(d is not None for d in docs), getattr(t, "parse_error", None)
    assert docs[0].meta["audios"][0].sr == 16000 and abs(docs[0].meta["audios"][0].seconds - 0.3) < 0.01


def test_wav_reader_without_soundfile(monkeypatch):
    import builtins

    import soundfile as sf

    real = builtins.__import__

    def fake(name, *a, **k):
        if name in ("soundfile", "torchcodec.decoders"):
            raise ImportError(name)
        return real(name, *a, **k)

    a = _tone(0.25)
    blobs = {}
    for st in ("PCM_16", "PCM_24", "PCM_32", "FLOAT", "DOUBLE", "PCM_U8"):
        buf = io.BytesIO()
        sf.write(buf, np.stack([a.array, a.array], 1), 16000, format="WAV", subtype=st)   # stereo
        blobs[st] = buf.getvalue()
    flac = io.BytesIO()
    sf.write(flac, a.array, 16000, format="FLAC")
    monkeypatch.setattr(builtins, "__import__", fake)
    from indibench.audio import _decode_bytes

    for st, b in blobs.items():
        out = _decode_bytes(b)
        assert out.sr == 16000 and len(out.array) == 4000, st
        assert np.abs(out.array - a.array).max() < 0.02, st
    with pytest.raises(ValueError, match="libsndfile1"):
        _decode_bytes(flac.getvalue())


def test_undecodable_audio_is_reported(tmp_path):
    import yaml

    from indibench.tasks.registry import TaskRegistry

    (tmp_path / "r.jsonl").write_text(json.dumps({"audio": {"bytes": None, "path": "missing.wav"}, "t": "x"}) + "\n")
    spec = {"name": "bad", "type": "asr", "lang": "en", "dataset": {"path": str(tmp_path / "r.jsonl"), "split": "train"},
            "fields": {"audio": "audio", "text": "t"}}
    (tmp_path / "b.yaml").write_text(yaml.safe_dump({"tasks": [spec]}), encoding="utf-8")
    cfg = load_config(None, {"model.backend": "dummy"}, [])
    t = build_task(TaskRegistry([str(tmp_path / "b.yaml")]).get("bad"), cfg.run, cfg.model.image)
    src = t.load_source()
    assert t.make_doc(src.rows([0])[0], 0) is None
    assert "could not be decoded" in t.parse_error and "missing.wav" in t.parse_error
