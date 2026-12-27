
import numpy as np
from scipy.signal import stft, istft


def spectral_gate(samples, sample_rate=16000):
    """CPU-based spectral gating noise reduction."""

    x = np.asarray(samples, dtype=np.float32).flatten()

    if x.size == 0:
        raise ValueError("Audio is empty.")

    if not np.isfinite(x).all():
        raise ValueError("Audio contains invalid values.")

    if np.max(np.abs(x)) < 1e-8:
        return x.copy()

    nperseg = min(512, len(x))
    if nperseg < 16:
        return x.copy()

    noverlap = min(384, nperseg - 1)

    f, t, z = stft(
        x,
        fs=sample_rate,
        nperseg=nperseg,
        noverlap=noverlap,
        boundary="zeros"
    )

    magnitude = np.abs(z)
    noise_floor = np.percentile(
        magnitude, 20, axis=1, keepdims=True
    )

    gain = np.clip(
        (magnitude - 1.8 * noise_floor) /
        (magnitude + 1e-8),
        0.12,
        1.0
    )

    _, enhanced = istft(
        z * gain,
        fs=sample_rate,
        nperseg=nperseg,
        noverlap=noverlap,
        input_onesided=True,
        boundary=True
    )

    enhanced = enhanced[:len(x)]

    if len(enhanced) < len(x):
        enhanced = np.pad(
            enhanced,
            (0, len(x) - len(enhanced))
        )

    peak = np.max(np.abs(enhanced))

    if peak > 1.0:
        enhanced = enhanced / peak

    return enhanced.astype(np.float32)


def deepfilter_enhance(samples, sample_rate=16000):
    """Try DeepFilterNet enhancement."""

    try:
        from df.enhance import enhance as df_enhance, init_df
        import torch

        model, df_state, _ = init_df()

        audio_tensor = torch.from_numpy(
            np.asarray(samples, dtype=np.float32)
        ).unsqueeze(0)

        with torch.inference_mode():
            result = df_enhance(
                model,
                df_state,
                audio_tensor
            )

        return result.squeeze().cpu().numpy().astype(np.float32)

    except ImportError:
        raise ImportError("DeepFilterNet is not installed.")

    except Exception as exc:
        raise RuntimeError(
            f"DeepFilterNet processing failed: {exc}"
        ) from exc


def enhance(samples, sample_rate=16000, method="spectral_gate"):
    """
    Enhance audio using DeepFilterNet or spectral gating.

    If DeepFilterNet is unavailable or fails,
    automatically use spectral gating.
    """

    x = np.asarray(samples, dtype=np.float32).flatten()

    if x.size == 0:
        raise ValueError("Audio is empty.")

    if not np.isfinite(x).all():
        raise ValueError("Audio contains invalid values.")

    if method == "deepfilternet":

        try:
            enhanced = deepfilter_enhance(x, sample_rate)

            if len(enhanced) == 0 or not np.isfinite(enhanced).all():
                raise ValueError("DeepFilterNet returned invalid audio.")

            return enhanced, "DeepFilterNet"

        except Exception as exc:
            enhanced = spectral_gate(x, sample_rate)

            return enhanced, (
                "spectral gate (automatic fallback; "
                f"DeepFilterNet unavailable: {exc})"
            )

    enhanced = spectral_gate(x, sample_rate)

    return enhanced, "spectral gate (CPU)"
