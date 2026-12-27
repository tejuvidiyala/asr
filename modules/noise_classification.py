
import numpy as np
from scipy.signal import welch


def classify_noise(samples, sample_rate=16000):
    """
    Extract acoustic features and classify background noise
    using spectral heuristics.

    Note: This is not a trained ML classifier.
    """

    x = np.asarray(samples, dtype=np.float32).squeeze()

    if sample_rate <= 0:
        raise ValueError("Invalid sample rate.")

    if x.ndim != 1 or x.size == 0:
        raise ValueError("Audio must be a non-empty mono signal.")

    if not np.isfinite(x).all():
        raise ValueError("Audio contains invalid values.")

    if len(x) < sample_rate // 4:
        return {
            "label": "insufficient audio",
            "confidence": None,
            "method": "spectral heuristic"
        }

    rms = float(np.sqrt(np.mean(x ** 2)))

    if rms <= 1e-5:
        return {
            "label": "silence",
            "confidence": None,
            "method": "spectral heuristic"
        }

    # Power spectral density
    f, p = welch(
        x,
        fs=sample_rate,
        nperseg=min(2048, len(x))
    )

    total_power = float(np.sum(p))

    if total_power <= 1e-12:
        return {
            "label": "silence",
            "confidence": None,
            "method": "spectral heuristic"
        }

    # Spectral features
    centroid = float(np.sum(f * p) / total_power)

    flatness = float(
        np.exp(np.mean(np.log(p + 1e-12))) /
        (np.mean(p) + 1e-12)
    )

    low_frequency_ratio = float(
        np.sum(p[f < 250]) / total_power
    )

    bandwidth = float(
        np.sqrt(
            np.sum(((f - centroid) ** 2) * p) /
            total_power
        )
    )

    cumulative_power = np.cumsum(p)

    rolloff_index = np.searchsorted(
        cumulative_power,
        0.85 * total_power
    )

    rolloff = float(f[min(rolloff_index, len(f) - 1)])

    # Zero Crossing Rate
    zero_crossing_rate = float(
        np.mean(np.signbit(x[1:]) != np.signbit(x[:-1]))
    )

    # Heuristic noise classification
    if flatness > 0.45:
        label = "broadband noise (wind/air-like)"

    elif low_frequency_ratio > 0.65:
        label = "low-frequency rumble (traffic/machinery-like)"

    elif centroid > 2500:
        label = "high-frequency noise"

    else:
        label = "mixed/other background noise"

    features = {
        "rms": rms,
        "zero_crossing_rate": zero_crossing_rate,
        "spectral_centroid_hz": centroid,
        "spectral_bandwidth_hz": bandwidth,
        "spectral_rolloff_85_hz": rolloff,
        "spectral_flatness": flatness,
        "low_frequency_ratio": low_frequency_ratio
    }

    # MFCC feature extraction
    try:
        import librosa

        mfcc = librosa.feature.mfcc(
            y=x,
            sr=sample_rate,
            n_mfcc=13
        )

        for i, value in enumerate(
            mfcc.mean(axis=1), start=1
        ):
            features[f"mfcc_{i}_mean"] = float(value)

    except Exception as exc:
        features["mfcc_status"] = (
            f"Unavailable: {type(exc).__name__}: {exc}"
        )

    return {
        "label": label,
        "confidence": None,
        "method": "spectral heuristic (rule-based)",
        "features": features
    }
