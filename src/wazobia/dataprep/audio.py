from typing import Any

import soundfile as sf

import io
import numpy as np


def decode_audio_sample(
    sample: dict[str, Any],
    sr: int = 16_000
):
    audio = sample.get("audio", sample)
    if not isinstance(audio, dict):
        raise TypeError(f"Expected dict audio payload got {type(audio).__name__}")

    if "array" in audio and audio["array"] is not None:
        wav = np.asarray(audio["array"], dtype=np.float32)
        sr = int(audio.get("sampling_rate", sr))
    else:
        raw_bytes = audio.get("bytes")
        source = io.BytesIO(raw_bytes) if raw_bytes is not None else audio.get("path")
        if source is None:
            raise KeyError("Audio entry must contain 'array', 'bytes' or 'path'.")
        wav, sr = sf.read(source, dtype="float32")
        wav = np.asarray(wav, dtype=np.float32)

    if wav.ndim > 1:
        wav = wav.mean(axis=1).astype(np.float32, copy=False)

    return wav, int(sr)