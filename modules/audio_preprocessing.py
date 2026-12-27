
from dataclasses import dataclass
from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


@dataclass
class Audio:
    samples: np.ndarray
    sample_rate: int
    source_sample_rate: int
    source_channels: int
    original_peak: float
    normalization_gain: float
    is_silent: bool


def load_audio(source, target_sr=16000, normalize=True):
    """
    Load audio, convert to mono, resample and optionally normalize.

    Returns:
        Audio object containing processed samples and metadata.
    """

    if not isinstance(target_sr, int) or target_sr <= 0:
        raise ValueError("Target sample rate must be a positive integer.")

    try:
        x, sr = sf.read(
            source,
            dtype="float32",
            always_2d=True
        )
    except Exception as exc:
        raise ValueError(f"Unable to read audio file: {exc}") from exc

    if x.size == 0:
        raise ValueError("Audio file is empty.")

    if sr <= 0:
        raise ValueError("Invalid source sample rate.")

    if not np.isfinite(x).all():
        raise ValueError("Audio contains invalid values.")

    # Store original audio information
    channels = x.shape[1]

    # Convert stereo or multichannel audio to mono
    x = np.mean(x, axis=1).astype(np.float32)

    # Measure original peak before resampling
    original_peak = float(np.max(np.abs(x)))

    # Resample to target sample rate
    if sr != target_sr:
        common = gcd(int(sr), int(target_sr))

        up = target_sr // common
        down = sr // common

        x = resample_poly(x, up, down).astype(np.float32)

    # Detect silence
    peak = float(np.max(np.abs(x)))

    is_silent = peak <= 1e-5

    # Normalize audio safely
    normalization_gain = 1.0

    if normalize and not is_silent and peak > 0.01:
        normalization_gain = 0.95 / peak
        x = x * normalization_gain

    # Prevent unexpected clipping
    x = np.clip(x, -1.0, 1.0)

    return Audio(
        samples=x.astype(np.float32),
        sample_rate=target_sr,
        source_sample_rate=int(sr),
        source_channels=int(channels),
        original_peak=original_peak,
        normalization_gain=float(normalization_gain),
        is_silent=is_silent
    )


def save_audio(path, samples, sample_rate=16000):
    """Save processed audio as a WAV file."""

    samples = np.asarray(samples, dtype=np.float32)

    if samples.size == 0:
        raise ValueError("Cannot save empty audio.")

    if not np.isfinite(samples).all():
        raise ValueError("Audio contains invalid values.")

    if sample_rate <= 0:
        raise ValueError("Invalid sample rate.")

    samples = np.clip(samples, -1.0, 1.0)

    sf.write(path, samples, sample_rate, subtype="PCM_16")
