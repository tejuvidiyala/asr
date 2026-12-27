
import numpy as np

LANGUAGES = {
    "Auto-detect": None,
    "English": "en",
    "Hindi": "hi",
    "Telugu": "te"
}


def detect_language(samples, sample_rate=16000, model=None):
    """
    Detect spoken language using Faster-Whisper.

    Returns:
        language code, confidence score
    """

    if model is None:
        raise ValueError(
            "A loaded Faster-Whisper model is required."
        )

    samples = np.asarray(samples, dtype=np.float32).squeeze()

    if samples.ndim != 1 or samples.size == 0:
        raise ValueError("Invalid or empty audio.")

    if not np.isfinite(samples).all():
        raise ValueError("Audio contains invalid values.")

    if sample_rate != 16000:
        raise ValueError(
            "Audio must be resampled to 16000 Hz before detection."
        )

    if np.max(np.abs(samples)) <= 1e-5:
        raise ValueError("Cannot detect language from silent audio.")

    language, probability, all_probs = model.detect_language(
        audio=samples,
        language_detection_segments=2,
        language_detection_threshold=0.5
    )

    return {
        "language": language,
        "language_name": {
            "en": "English",
            "hi": "Hindi",
            "te": "Telugu"
        }.get(language, "Other"),
        "confidence": float(probability),
        "supported": language in ("en", "hi", "te")
    }
