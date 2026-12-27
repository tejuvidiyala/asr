# Experimental protocol

1. Record package versions, CPU model, Windows version, model checkpoint, enhancement method and first-run/download conditions.
2. Use the official Valentini test split for English enhancement. Keep paired clean/noisy utterances intact and verify filename alignment and equal sample rates before comparison.
3. Use Common Voice validated/test subsets for Telugu and Hindi ASR. Keep speaker/clip splits fixed. For noisy conditions, mix clean clips with named noise recordings at controlled input SNRs (for example -5, 0, 5 and 10 dB), record random seed and noise source, and retain exact clean references.
4. For every utterance, run original noisy and enhanced audio through the same ASR checkpoint, language setting, decoding parameters, and text normalization. Preserve per-utterance predictions.
5. Compute WER/CER against the original transcript; report aggregate corpus metrics and per-language results. Report clean-reference SNR before/after, PESQ/STOI where supported, wall-clock latency and RTF. Do not compare unpaired enhancement scores.
6. Document failures and model downloads. Each row is checkpointed; use `--resume` to skip successful stems and retry failed stems.

## Completed full-set evaluation

The supplied test set was run end-to-end with Faster-Whisper tiny on CPU/int8, English task, beam size 3, VAD filtering, and word timestamps. Both noisy and spectral-gate-enhanced audio used the same configuration. All 824 pairs and transcripts completed, with 0 failed rows. Runtime was 17,737.25 s (4 h 55 min 37 s). See `results/README.md` and the per-sample/aggregate CSV and JSON reports for actual values. PESQ was unavailable because its Windows extension did not build without Microsoft Visual C++ 14.0+.

Observed corpus WER/CER changed slightly down after enhancement, while macro utterance WER/CER changed slightly up; mean STOI was effectively unchanged and mean paired SNR improved by 4.447 dB. Do not interpret this single checkpoint and single enhancement baseline as a general improvement claim.
