# Limitations and future work

- Supplied audio is English only. Telugu/Hindi are transliteration or translation outputs from English text; neither is an ASR evaluation language here.
- Spectral gating and heuristic noise labels are not trained deep models. Spectral gating may introduce artifacts.
- The simple energy VAD can miss quiet speech or classify non-speech noise as speech.
- G2P is an English pronunciation estimate. Names, accents, and homographs can be rendered inconsistently in Telugu/Hindi scripts.
- Translation is service-dependent and can require keys, incur costs, or send text to a third party. Review the provider privacy terms before entering sensitive content.
- pyannote diarization is optional and requires package/model access setup; it has not run unless successfully configured.
- PESQ/STOI availability varies on Windows. Reports must state when metrics were skipped.
- On the completed 824-sample tiny-model run, mean RTF was 5.559 for noisy and 2.509 for enhanced audio, both above real time. Latency depends on CPU, power/thermal state, and checkpoint.
- Full-set WER/CER results were mixed: macro errors increased slightly while pooled corpus errors decreased slightly. STOI was effectively unchanged despite mean SNR improving 4.447 dB.
- PESQ was unavailable because the Windows extension needed Microsoft Visual C++ 14.0+ to build.
- This is a single English test set, one checkpoint, one heuristic enhancement method, and one laptop environment. Findings do not establish multilingual ASR or general noise robustness.
- Future work: evaluate a trained noise classifier on labeled sound data, compare DeepFilterNet under reproducible settings, use calibrated confidence, run diarization, add true streaming, and improve G2P for Indic pronunciation conventions.
