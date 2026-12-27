
import numpy as np


def diarize(
    samples,
    sample_rate=16000,
    token=None,
    model_id="pyannote/speaker-diarization-community-1"
):
    """
    Perform optional speaker diarization using pyannote.audio.

    Returns:
        List of dictionaries containing start, end and speaker.
    """

    if not token:
        raise RuntimeError(
            "Set HF_TOKEN or enter a Hugging Face token. "
            "Accept the model terms on Hugging Face before use."
        )

    if not isinstance(sample_rate, int) or sample_rate <= 0:
        raise ValueError("Sample rate must be a positive integer.")

    audio = np.asarray(samples, dtype=np.float32)

    if audio.ndim != 1:
        raise ValueError("Audio must be mono (1D).")

    if audio.size == 0:
        raise ValueError("Audio is empty.")

    if not np.isfinite(audio).all():
        raise ValueError("Audio contains invalid values.")

    if np.max(np.abs(audio)) < 1e-6:
        raise ValueError("Audio is silent.")

    try:
        import torch
        from pyannote.audio import Pipeline
    except ImportError as exc:
        raise RuntimeError(
            "Install pyannote.audio to enable speaker diarization."
        ) from exc

    try:
        pipeline = Pipeline.from_pretrained(
            model_id,
            token=token
        )

        waveform = torch.from_numpy(audio).unsqueeze(0)

        output = pipeline({
            "waveform": waveform,
            "sample_rate": sample_rate
        })

        annotation = getattr(
            output,
            "speaker_diarization",
            output
        )

        segments = []

        for turn, _, speaker in annotation.itertracks(
            yield_label=True
        ):
            segments.append({
                "start": float(turn.start),
                "end": float(turn.end),
                "speaker": str(speaker)
            })

        return sorted(segments, key=lambda item: item["start"])

    except Exception as exc:
        raise RuntimeError(
            f"Diarization model could not run: {exc}"
        ) from exc
