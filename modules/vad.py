
import numpy as np


def speech_regions(
    samples,
    sample_rate=16000,
    frame_ms=30,
    threshold_db=-38,
    adaptive=True,
    noise_margin_db=10,
    min_speech_ms=120,
    min_silence_ms=180,
    padding_ms=50
):
    """
    Advanced lightweight energy-based Voice Activity Detection.

    Features:
        - Frame-level RMS energy analysis
        - Adaptive noise-floor threshold
        - Short silence merging
        - Minimum speech duration filtering
        - Speech boundary padding
        - Overlapping interval merging

    Returns:
        List of (start, end) speech intervals in seconds.

    Note:
        This is an energy-based VAD, not a trained speech detector.
    """

    # -----------------------------
    # 1. Validate parameters
    # -----------------------------

    if not isinstance(sample_rate, (int, np.integer)) or sample_rate <= 0:
        raise ValueError("sample_rate must be a positive integer.")

    if not np.isfinite(frame_ms) or frame_ms <= 0:
        raise ValueError("frame_ms must be positive.")

    if not np.isfinite(threshold_db):
        raise ValueError("threshold_db must be finite.")

    if not np.isfinite(noise_margin_db) or noise_margin_db < 0:
        raise ValueError("noise_margin_db must be non-negative.")

    if min_speech_ms < 0 or min_silence_ms < 0 or padding_ms < 0:
        raise ValueError("Duration parameters cannot be negative.")

    # -----------------------------
    # 2. Validate audio
    # -----------------------------

    x = np.asarray(samples, dtype=np.float32)

    if x.ndim != 1:
        raise ValueError("Input audio must be mono (1D).")

    if x.size == 0:
        return []

    if not np.isfinite(x).all():
        raise ValueError("Audio contains invalid values.")

    if np.max(np.abs(x)) < 1e-6:
        return []

    # -----------------------------
    # 3. Frame-level RMS calculation
    # -----------------------------

    frame_size = max(
        1,
        int(sample_rate * frame_ms / 1000)
    )

    starts = np.arange(0, len(x), frame_size)

    rms_values = []

    for start in starts:
        frame = x[start:start + frame_size].astype(np.float64)

        rms = np.sqrt(np.mean(frame ** 2))
        rms_values.append(rms)

    rms_values = np.asarray(rms_values)

    energy_db = 20 * np.log10(rms_values + 1e-10)

    # -----------------------------
    # 4. Adaptive threshold
    # -----------------------------

    effective_threshold = threshold_db

    if adaptive and len(energy_db) >= 5:

        # Estimate background energy using lower-energy frames.
        noise_floor = float(
            np.percentile(energy_db, 20)
        )

        effective_threshold = max(
            threshold_db,
            noise_floor + noise_margin_db
        )

        # Avoid an excessively high threshold.
        effective_threshold = min(
            effective_threshold,
            -10.0
        )

    # -----------------------------
    # 5. Detect active frames
    # -----------------------------

    active = energy_db > effective_threshold

    min_speech_samples = int(
        sample_rate * min_speech_ms / 1000
    )

    min_silence_samples = int(
        sample_rate * min_silence_ms / 1000
    )

    padding_samples = int(
        sample_rate * padding_ms / 1000
    )

    # -----------------------------
    # 6. Merge short silence gaps
    # -----------------------------

    regions = []

    start = None
    silence_start = None

    for i, is_active in enumerate(active):

        position = int(starts[i])

        if is_active:

            if start is None:
                start = position

            silence_start = None

        elif start is not None:

            if silence_start is None:
                silence_start = position

            silence_duration = position - silence_start

            if silence_duration >= min_silence_samples:

                end = silence_start

                if end - start >= min_speech_samples:
                    regions.append((start, end))

                start = None
                silence_start = None

    # -----------------------------
    # 7. Handle final speech region
    # -----------------------------

    if start is not None:

        end = (
            silence_start
            if silence_start is not None
            else len(x)
        )

        if end - start >= min_speech_samples:
            regions.append((start, end))

    # -----------------------------
    # 8. Add padding
    # -----------------------------

    padded = []

    for start, end in regions:

        start = max(0, start - padding_samples)
        end = min(len(x), end + padding_samples)

        padded.append((start, end))

    # -----------------------------
    # 9. Merge overlapping intervals
    # -----------------------------

    merged = []

    for start, end in padded:

        if merged and start <= merged[-1][1]:

            merged[-1] = (
                merged[-1][0],
                max(merged[-1][1], end)
            )

        else:
            merged.append((start, end))

    # -----------------------------
    # 10. Convert samples to seconds
    # -----------------------------

    return [
        (
            round(start / sample_rate, 3),
            round(end / sample_rate, 3)
        )
        for start, end in merged
    ]
