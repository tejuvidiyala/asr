
import re
import unicodedata

import numpy as np
from jiwer import wer, cer


def normalize_english(text):
    """Normalize English text before calculating WER and CER."""

    if not isinstance(text, str):
        raise TypeError("Transcript must be a string.")

    text = unicodedata.normalize("NFKC", text).casefold()
    text = re.sub(r"[^\w'\s]", " ", text, flags=re.UNICODE)

    return " ".join(text.split())


def score(reference, hypothesis):
    """Calculate Word Error Rate and Character Error Rate."""

    reference = normalize_english(reference)
    hypothesis = normalize_english(hypothesis)

    if not reference:
        raise ValueError("Reference transcript is empty.")

    return {
        "wer": float(wer(reference, hypothesis)),
        "cer": float(cer(reference, hypothesis))
    }


def validate_audio(clean, noisy, enhanced, sample_rate):
    """Validate paired audio signals."""

    if not isinstance(sample_rate, int) or sample_rate <= 0:
        raise ValueError("Sample rate must be a positive integer.")

    signals = {}

    for name, audio in [
        ("clean", clean),
        ("noisy", noisy),
        ("enhanced", enhanced)
    ]:
        audio = np.asarray(audio, dtype=np.float64).squeeze()

        if audio.ndim != 1:
            raise ValueError(f"{name} audio must be mono.")

        if audio.size == 0:
            raise ValueError(f"{name} audio is empty.")

        if not np.isfinite(audio).all():
            raise ValueError(f"{name} audio contains invalid values.")

        signals[name] = audio

    lengths = [len(audio) for audio in signals.values()]

    if len(set(lengths)) != 1:
        raise ValueError(
            "Audio signals must have equal lengths and be aligned. "
            "Do not silently truncate them."
        )

    return signals


def calculate_snr(clean, processed):
    """Calculate reference-based SNR in decibels."""

    noise = clean - processed

    signal_power = np.mean(clean ** 2)
    noise_power = np.mean(noise ** 2)

    if signal_power <= 1e-12:
        raise ValueError("Clean reference contains no usable signal.")

    if noise_power <= 1e-12:
        return float("inf")

    return float(10 * np.log10(signal_power / noise_power))


def paired_audio_metrics(
    clean,
    noisy,
    enhanced,
    sample_rate=16000
):
    """
    Compare noisy and enhanced audio against clean reference.

    Audio must be mono, aligned and have the same sample rate.
    """

    signals = validate_audio(
        clean, noisy, enhanced, sample_rate
    )

    clean = signals["clean"]
    noisy = signals["noisy"]
    enhanced = signals["enhanced"]

    noisy_snr = calculate_snr(clean, noisy)
    enhanced_snr = calculate_snr(clean, enhanced)

    output = {
        "noisy_snr_db": noisy_snr,
        "enhanced_snr_db": enhanced_snr,
        "snr_improvement_db": enhanced_snr - noisy_snr
    }

    # STOI evaluation
    try:
        from pystoi import stoi

        output["noisy_stoi"] = float(
            stoi(clean, noisy, sample_rate, extended=False)
        )

        output["enhanced_stoi"] = float(
            stoi(clean, enhanced, sample_rate, extended=False)
        )

    except Exception as exc:
        output["stoi_status"] = (
            f"Not calculated: {type(exc).__name__}: {exc}"
        )

    # PESQ evaluation
    try:
        from pesq import pesq

        if sample_rate not in (8000, 16000):
            raise ValueError(
                "PESQ supports 8000 Hz narrowband or "
                "16000 Hz wideband evaluation."
            )

        mode = "wb" if sample_rate == 16000 else "nb"

        output["noisy_pesq"] = float(
            pesq(sample_rate, clean, noisy, mode)
        )

        output["enhanced_pesq"] = float(
            pesq(sample_rate, clean, enhanced, mode)
        )

    except Exception as exc:
        output["pesq_status"] = (
            f"Not calculated: {type(exc).__name__}: {exc}"
        )

    return output
