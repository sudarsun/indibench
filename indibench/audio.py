"""Audio helpers: decode whatever a dataset row holds into a mono float waveform, resample,
encode to WAV, and transcribe a model's spoken output with a reference ASR model.

Waveforms travel through indibench as :class:`Audio` (float32 mono numpy array + sample rate).
Decoding needs ``soundfile`` for FLAC/MP3/OGG (``pip install indibench[audio]``); plain WAV is read
with the standard library.
"""
from __future__ import annotations

import base64
import io
import logging
import os
import threading
import wave
from dataclasses import dataclass
from typing import Any, List, Optional

log = logging.getLogger(__name__)


@dataclass
class Audio:
    array: Any                # numpy float32, mono, range ~[-1, 1]
    sr: int

    @property
    def seconds(self) -> float:
        return len(self.array) / float(self.sr) if self.sr else 0.0


def _np():
    import numpy as np

    return np


def _mono(arr) -> "Any":
    np = _np()
    arr = np.asarray(arr, dtype="float32")
    if arr.ndim > 1:                                   # (frames, channels) or (channels, frames)
        arr = arr.mean(axis=1) if arr.shape[0] > arr.shape[1] else arr.mean(axis=0)
    return arr.astype("float32")


def _parse_wav(data: bytes) -> Audio:
    """Minimal RIFF/WAVE reader (no dependencies): PCM 8/16/24/32-bit, IEEE float 32/64 and
    WAVE_FORMAT_EXTENSIBLE. Python's ``wave`` module only reads integer PCM."""
    import struct

    np = _np()
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("not a WAV file")
    pos, fmt, payload = 12, None, None
    while pos + 8 <= len(data):
        cid, size = data[pos:pos + 4], struct.unpack("<I", data[pos + 4:pos + 8])[0]
        body = data[pos + 8:pos + 8 + size]
        if cid == b"fmt ":
            tag, ch, sr = struct.unpack("<HHI", body[:8])
            bits = struct.unpack("<H", body[14:16])[0]
            if tag == 0xFFFE and len(body) >= 26:      # extensible: real format in the sub-format GUID
                tag = struct.unpack("<H", body[24:26])[0]
            fmt = (tag, ch, sr, bits)
        elif cid == b"data":
            payload = body
            if size == 0xFFFFFFFF or size == 0:        # streamed WAV with unknown length
                payload = data[pos + 8:]
        pos += 8 + size + (size & 1)
    if fmt is None or payload is None:
        raise ValueError("WAV without fmt/data chunk")
    tag, ch, sr, bits = fmt
    w = bits // 8
    payload = payload[: len(payload) - len(payload) % max(1, w * ch)]
    if tag == 3:
        arr = np.frombuffer(payload, dtype="<f4" if bits == 32 else "<f8").astype("float32")
    elif tag == 1 and bits == 24:
        b = np.frombuffer(payload, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        arr = (np.where(v >= 1 << 23, v - (1 << 24), v) / float(1 << 23)).astype("float32")
    elif tag == 1 and bits in (8, 16, 32):
        if bits == 8:
            arr = (np.frombuffer(payload, dtype=np.uint8).astype("float32") - 128.0) / 128.0
        else:
            dt = "<i2" if bits == 16 else "<i4"
            arr = np.frombuffer(payload, dtype=dt).astype("float32") / float(2 ** (bits - 1))
    else:
        raise ValueError(f"unsupported WAV encoding (format tag {tag}, {bits}-bit)")
    if ch > 1:
        arr = arr.reshape(-1, ch)
    return Audio(_mono(arr), int(sr))


def _decode_bytes(data: bytes) -> Audio:
    """Encoded audio → Audio. Tries soundfile (WAV/FLAC/OGG/MP3), then torchcodec, then the
    built-in WAV reader; the error names what to install when none of them can read it."""
    if not data:
        raise ValueError("empty audio bytes")
    errors = []
    try:
        import soundfile as sf

        arr, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
        return Audio(_mono(arr), int(sr))
    except ImportError:
        errors.append("soundfile not installed")
    except Exception as e:
        errors.append(f"soundfile: {e}")
    try:
        from torchcodec.decoders import AudioDecoder

        smp = AudioDecoder(data).get_all_samples()
        return Audio(_mono(smp.data.numpy().T), int(smp.sample_rate))
    except ImportError:
        pass
    except Exception as e:
        errors.append(f"torchcodec: {e}")
    if data[:4] == b"RIFF":
        try:
            return _parse_wav(data)
        except Exception as e:
            errors.append(f"wav reader: {e}")
    kind = {b"fLaC": "FLAC", b"OggS": "OGG", b"ID3": "MP3"}.get(data[:4], None) or \
        ("MP3" if data[:3] == b"ID3" or data[:2] == b"\xff\xfb" else "unknown")
    raise ValueError(f"cannot decode {kind} audio ({'; '.join(errors)}). "
                     "Install the audio extra: sudo apt install libsndfile1 && pip install 'soundfile>=0.12'")


def to_audio(x: Any, default_sr: int = 16000, root: Optional[str] = None) -> Optional[Audio]:
    """Accepts HF ``{"array", "sampling_rate"}``, undecoded ``{"bytes", "path"}``, 2M-Belebele
    ``{"wav", "sampling_rate"}``, nested ``{"audio": {...}}``, a file path, raw numpy, a torchcodec
    ``AudioDecoder``, or a list of clips (concatenated with a short pause)."""
    np = _np()
    if x is None:
        return None
    if isinstance(x, Audio):
        return x
    if isinstance(x, (list, tuple)) and x and not isinstance(x[0], (int, float)):
        clips = [a for a in (to_audio(c, default_sr, root) for c in x) if a is not None]
        if not clips:
            return None
        sr = clips[0].sr
        gap = np.zeros(int(0.3 * sr), dtype="float32")
        parts = []
        for c in clips:
            parts += [resample(c, sr).array, gap]
        return Audio(np.concatenate(parts[:-1]), sr)
    if isinstance(x, dict):
        if "audio" in x and isinstance(x["audio"], (dict, list)):
            return to_audio(x["audio"], default_sr, root)
        sr = int(x.get("sampling_rate") or x.get("sr") or default_sr)
        for k in ("array", "wav", "waveform"):
            if x.get(k) is not None:
                arr = np.asarray(x[k], dtype="float32")
                return Audio(arr.mean(axis=0) if arr.ndim > 1 and arr.shape[0] < arr.shape[-1] else
                             (arr.mean(axis=1) if arr.ndim > 1 else arr), sr)
        if x.get("bytes"):
            try:
                return _decode_bytes(x["bytes"])
            except Exception:
                p = x.get("path")
                if not (p and os.path.exists(p if os.path.isabs(p) or not root else os.path.join(root, p))):
                    raise
        if x.get("path"):
            return to_audio(x["path"], default_sr, root)
        return None
    if isinstance(x, (bytes, bytearray)):
        return _decode_bytes(bytes(x))
    if isinstance(x, str):
        p = x if os.path.isabs(x) or not root else os.path.join(root, x)
        with open(p, "rb") as fh:
            return _decode_bytes(fh.read())
    if hasattr(x, "get_all_samples"):                      # torchcodec AudioDecoder (datasets >= 4)
        s = x.get_all_samples()
        return Audio(_mono(s.data.numpy().T), int(s.sample_rate))
    if hasattr(x, "shape"):
        return Audio(np.asarray(x, dtype="float32"), default_sr)
    return None


def resample(a: Audio, sr: int) -> Audio:
    if a is None or a.sr == sr or not len(a.array):
        return a
    np = _np()
    try:
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(int(a.sr), int(sr))
        return Audio(resample_poly(a.array, sr // g, a.sr // g).astype("float32"), sr)
    except ImportError:
        n = int(round(len(a.array) * sr / a.sr))
        return Audio(np.interp(np.linspace(0, len(a.array) - 1, n), np.arange(len(a.array)), a.array)
                     .astype("float32"), sr)


def clip(a: Audio, max_seconds: Optional[float]) -> Audio:
    if a is None or not max_seconds or a.seconds <= max_seconds:
        return a
    return Audio(a.array[: int(max_seconds * a.sr)], a.sr)


def wav_bytes(a: Audio) -> bytes:
    np = _np()
    pcm = (np.clip(a.array, -1, 1) * 32767).astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(a.sr))
        w.writeframes(pcm)
    return buf.getvalue()


def wav_b64(a: Audio) -> str:
    return base64.b64encode(wav_bytes(a)).decode()


def save_wav(a: Audio, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(wav_bytes(a))


# ============================================================================ reference ASR
WHISPER_LANG = {"ta": "tamil", "hi": "hindi", "te": "telugu", "kn": "kannada", "ml": "malayalam", "bn": "bengali",
                "mr": "marathi", "gu": "gujarati", "pa": "punjabi", "or": None, "as": "assamese", "ur": "urdu",
                "ne": "nepali", "en": "english", "sa": "sanskrit", "sd": "sindhi"}


class ReferenceASR:
    """Transcribes the model's speech so spoken answers can be scored like text.

    Default ``openai/whisper-large-v3-turbo`` (``run.asr_model``; ~1.6 GB in fp16), on the GPU when
    one is free (``INDIBENCH_ASR_DEVICE`` = cpu | cuda | cuda:1 overrides), with the language forced
    from the task. Its own errors add to the measured error rate, so compare models with the same
    ASR model. ``asr_model: dummy`` reads the text the dummy backend hides in its fake audio (CI).
    """

    _lock = threading.Lock()
    _pipe = None
    _name = None

    @classmethod
    def transcribe(cls, audios: List[Audio], model: str, lang: Optional[str]) -> List[str]:
        if model == "dummy":
            return [str(getattr(a, "text", "") or "") for a in audios]
        with cls._lock:
            if cls._pipe is None or cls._name != model:
                from transformers import pipeline

                dev = os.environ.get("INDIBENCH_ASR_DEVICE", "auto")
                kw = {}
                if dev == "auto":
                    try:
                        import torch

                        dev = "cuda" if torch.cuda.is_available() else "cpu"
                    except Exception:
                        dev = "cpu"
                if dev.startswith("cuda"):
                    import torch

                    kw["torch_dtype"] = torch.float16
                log.info("loading reference ASR %s on %s", model, dev)
                cls._pipe = pipeline("automatic-speech-recognition", model=model, device=dev, **kw)
                cls._name = model
            kw = {}
            wl = WHISPER_LANG.get(lang or "")
            if "whisper" in model.lower() and wl:
                kw["generate_kwargs"] = {"language": wl, "task": "transcribe"}
            inputs = [{"raw": resample(a, 16000).array, "sampling_rate": 16000} for a in audios]
            outs = cls._pipe(inputs, batch_size=4, **kw)
        return [(o.get("text") if isinstance(o, dict) else str(o)) or "" for o in outs]
