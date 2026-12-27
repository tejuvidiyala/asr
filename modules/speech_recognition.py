
import time
import numpy as np
from faster_whisper import WhisperModel

_MODEL = None
_MODEL_SIZE = None


def transcribe(
    samples,
    sample_rate=16000,
    language=None,
    model_size="base",
    beam_size=3
):
    """
    Transcribe audio using Faster-Whisper.

    Returns transcription text, timestamps, confidence,
    detected language and processing latency.
    """

    global _MODEL, _MODEL_SIZE

    started = time.perf_counter()

    # Validate sample rate
    if not isinstance(sample_rate, int) or sample_rate <= 0:
        raise ValueError("Sample rate must be a positive integer.")

    if sample_rate != 16000:
        raise ValueError("Audio must be resampled to 16000 Hz.")

    # Validate model size
    allowed_models = {"tiny", "base", "small", "medium", "large-v3"}

    if model_size not in allowed_models:
        raise ValueError(
            f"Unsupported model size. Choose from {allowed_models}."
        )

    if not isinstance(beam_size, int) or beam_size < 1:
        raise ValueError("Beam size must be a positive integer.")

    # Validate audio
    audio = np.asarray(samples, dtype=np.float32)

    if audio.ndim != 1:
        raise ValueError("Audio must be mono (1D).")

    if audio.size == 0:
        raise ValueError("Audio is empty.")

    if not np.isfinite(audio).all():
        raise ValueError("Audio contains invalid values.")

    if np.max(np.abs(audio)) < 1e-6:
        raise ValueError("Audio is silent.")

    # Load model only when necessary
    if _MODEL is None or _MODEL_SIZE != model_size:
        _MODEL = WhisperModel(
            model_size,
            device="cpu",
            compute_type="int8"
        )
        _MODEL_SIZE = model_size

    # Perform transcription
    segments, info = _MODEL.transcribe(
        audio,
        language=language,
        task="transcribe",
        beam_size=beam_size,
        vad_filter=True,
        word_timestamps=True
    )

    results = []

    for segment in segments:
        words = getattr(segment, "words", None) or []

        probabilities = [
            float(word.probability)
            for word in words
            if word.probability is not None
        ]

        confidence = (
            float(np.mean(probabilities))
            if probabilities else None
        )

        results.append({
            "start": float(segment.start),
            "end": float(segment.end),
            "text": segment.text.strip(),
            "confidence": confidence,
            "speaker": None
        })

    full_text = " ".join(
        item["text"] for item in results if item["text"]
    )

    return {
        "segments": results,
        "text": full_text,
        "language": info.language,
        "language_probability": float(info.language_probability),
        "latency_seconds": time.perf_counter() - started
    }
