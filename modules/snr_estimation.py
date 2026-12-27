
import numpy as np


def validate_audio(samples, name="audio"):
    """Validate and convert audio to a mono float64 array."""

    x = np.asarray(samples, dtype=np.float64).squeeze()

    if x.ndim != 1 or x.size == 0:
        raise ValueError(f"{name} must be non-empty mono audio.")

    if not np.isfinite(x).all():
        raise ValueError(f"{name} contains invalid values.")

    return x


def estimate_snr_db(samples, speech_regions=None, sample_rate=16000):
    """
    Estimate speech-to-non-speech power ratio.

    This is a heuristic estimate, not reference-based SNR.
    """

    if not isinstance(sample_rate, int) or sample_rate <= 0:
        raise ValueError("Sample rate must be positive.")

    x = validate_audio(samples)

    if speech_regions:
        mask = np.zeros(len(x), dtype=bool)

        for start, end in speech_regions:

            if start < 0 or end <= start:
                raise ValueError("Invalid speech region.")

            start_index = max(
                0, int(start * sample_rate)
            )

            end_index = min(
                len(x), int(end * sample_rate)
            )

            mask[start_index:end_index] = True

        speech = x[mask]
        noise = x[~mask]

        if len(speech) and len(noise):

            speech_power = np.mean(speech ** 2)
            noise_power = np.mean(noise ** 2)

            if speech_power <= 1e-12:
                raise ValueError("Speech region contains no usable signal.")

            if noise_power <= 1e-12:
                return {
                    "snr_db": float("inf"),
                    "method": "speech/non-speech power ratio"
                }

            snr = 10 * np.log10(
                speech_power / noise_power
            )

            return {
                "snr_db": float(snr),
                "method": "speech/non-speech power ratio"
            }

    # No suitable noise-only region
    rms = float(np.sqrt(np.mean(x ** 2)))

    return {
        "snr_db": None,
        "audio_rms_dbfs": float(
            20 * np.log10(max(rms, 1e-12))
        ),
        "method": "RMS level only; SNR unavailable"
    }


def snr_improvement(clean, noisy, enhanced):
    """
    Calculate reference-based SNR improvement.

    Clean, noisy and enhanced audio must be aligned
    and have identical lengths.
    """

    clean = validate_audio(clean, "clean audio")
    noisy = validate_audio(noisy, "noisy audio")
    enhanced = validate_audio(enhanced, "enhanced audio")

    if not (
        len(clean) == len(noisy) == len(enhanced)
    ):
        raise ValueError(
            "Clean, noisy and enhanced audio must have "
            "equal lengths and be time-aligned."
        )

    clean_power = np.mean(clean ** 2)

    if clean_power <= 1e-12:
        raise ValueError("Clean reference contains no usable signal.")

    noisy_error = np.mean((clean - noisy) ** 2)
    enhanced_error = np.mean((clean - enhanced) ** 2)

    before = 10 * np.log10(
        clean_power / max(noisy_error, 1e-12)
    )

    after = 10 * np.log10(
        clean_power / max(enhanced_error, 1e-12)
    )

    return {
        "noisy_snr_db": float(before),
        "enhanced_snr_db": float(after),
        "snr_improvement_db": float(after - before)
    }
