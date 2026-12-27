# Academic project description

## Abstract

This project implements a modular robust speech recognition workflow that compares English Transformer ASR on original noisy speech and on speech processed by a CPU spectral gate. It analyzes audio with energy-based VAD and signal features, uses Faster-Whisper for transcription, and reports reference-based enhancement/recognition metrics on paired Valentini test samples. After English recognition, the text can be shown in English, transliterated into Telugu or Devanagari script, or translated to Telugu/Hindi using a configured external service. The Valentini audio and references are English; no Telugu/Hindi speech recognition is trained or evaluated.

## Problem statement and objectives

Background noise can obscure phonetic cues and reduce ASR reliability. The objective is to build a CPU-accessible modular workflow that normalizes audio, detects speech, analyzes noise, enhances audio, compares English Transformer ASR before/after enhancement, and presents timestamped text plus reproducible evaluation. Additional goals are honest SNR reporting, optional diarization, and distinguishing transliteration from translation.

## Existing and proposed systems

Conventional ASR often decodes noisy recordings without separate acoustic analysis. The proposed project follows the supplied paper's sequence: audio input → preprocessing → noise/SNR analysis → enhancement → Transformer ASR → post-processing/output → evaluation. Both original and enhanced paths use the same Faster-Whisper model size and decoding settings. An efficient spectral gate is the default enhancement baseline; DeepFilterNet is optional when it can be installed and run.

## Dataset

Valentini VoiceBank + DEMAND test data is English paired noisy and clean speech with sentence references. This copy contains 824 paired files and 824 references, all mono 48 kHz WAV, with aligned stems. No other speech dataset is required or included. The manifest captures per-file provenance and audio characteristics. The test set is not for training or tuning.

## Algorithms and modules

1. Preprocessing: decode, mono downmix, polyphase resampling to 16 kHz, finite/nonempty checks, conservative peak limiting.
2. VAD: frame-level RMS thresholding with minimum-duration filtering.
3. Noise analysis: RMS, zero crossing, centroid, bandwidth, rolloff, flatness, and optional MFCC means. Category labels are broad heuristic descriptions only.
4. SNR: paired reference SNR uses `10 log10(Pclean / Perror)` for original and enhanced signals. Without clean/noise-only data, only an RMS level proxy is shown.
5. Enhancement: STFT magnitude spectral gate; optional DeepFilterNet integration.
6. ASR: Faster-Whisper multilingual Transformer checkpoint in CPU int8, fixed to English for this dataset; output includes timestamps and available word probabilities.
7. Text forms: exact English hypothesis; G2P-based English pronunciation converted to Indic scripts; or actual service-based translation.
8. Evaluation: WER/CER against each supplied reference, clean-reference SNR before/after, optional PESQ/STOI, wall time, and RTF.

## Full-set results and conclusion

The full 824-sample test set was run with the tiny CPU/int8 checkpoint. The per-sample and aggregate CSV/JSON reports are under `results/`. Mean input/output SNR was 8.450/12.897 dB, respectively (4.447 dB mean gain). Mean STOI was 0.921089 noisy and 0.921102 enhanced. Macro WER changed from 0.13605 to 0.13876 and macro CER from 0.07136 to 0.07353. Corpus WER changed from 0.12769 to 0.12496 and corpus CER from 0.06426 to 0.06242. Mean decode RTF was 5.559 noisy and 2.509 enhanced. PESQ was not calculated because its package failed to build without Microsoft Visual C++ 14.0+.

All 824 rows completed with no failed samples in 17,737.25 seconds. These results show a clear signal-to-error ratio increase, negligible STOI change, and mixed recognition outcomes depending on aggregation method. They do not support a broad claim that spectral gating improves ASR. Enhancement can help or harm individual utterances.
