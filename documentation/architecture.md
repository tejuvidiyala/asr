# Architecture and paper traceability

The attached IEEE PDF describes a proposed, modular framework. Its concrete stages are audio input, normalization/resampling, noise detection and SNR, enhancement with DEMUCS/DeepFilterNet as candidate, Whisper/Faster-Whisper, VAD/diarization/timestamps, and evaluation. No numeric results are supplied. The modules in this project map to those stages without claiming a novel trained architecture.

| Paper requirement | Implementation | Status |
|---|---|---|
| Upload and microphone | Streamlit uploader + `audio_input` | recording submission, not streaming |
| Mono/resample/normalize | `audio_preprocessing.py` | implemented |
| Noise classification | `noise_classification.py` | spectral heuristic |
| SNR | `snr_estimation.py` | reference-free estimate is labeled proxy; paired clean SNR in evaluator |
| Speech enhancement | `noise_enhancement.py` | CPU spectral gate; optional DeepFilterNet |
| Transformer multilingual ASR | `speech_recognition.py` | Faster-Whisper CPU int8, lazy model download |
| VAD/timestamps | Faster-Whisper VAD + word timestamps; energy fallback module | implemented |
| Text output | `transliteration.py`, `translation.py` | G2P pronunciation rendering or configured LibreTranslate/Microsoft service |
| Diarization | `speaker_diarization.py` | actual optional pyannote pipeline; needs install, accepted model terms, and HF token |
| Evaluation | `evaluation.py`, script | WER/CER + optional PESQ/STOI, SNR, latency, RTF |

Confidence is surfaced only where Faster-Whisper returns word probabilities. It is not calibrated. The proposal's objective is preserved, with deployment fallbacks disclosed rather than misrepresented as trained systems.
