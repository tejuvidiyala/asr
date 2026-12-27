# Full Valentini test evaluation

## Setup and execution

- Test rows: all 824 validated clean/noisy/reference triplets; 824 successful, 0 failed.
- ASR: Faster-Whisper tiny, CPU int8, English transcription, beam size 3, VAD and word timestamps enabled. Identical settings for noisy and enhanced paths.
- Enhancement: CPU spectral gate. No neural enhancer was run.
- Audio was evaluated with clean/noisy gain preserved and aligned at 16 kHz.
- Processing time recorded by the uninterrupted evaluator process: 17,737.25 s (4 h 55 min 37 s). The process was resumable and skipped previously completed sample stems after an interruption.

## Aggregate metrics

WER/CER are shown as both arithmetic means over 824 utterances (macro) and corpus scores over concatenated normalized references/hypotheses. SNR and STOI are arithmetic per-utterance means.

| Metric | Noisy + Whisper | Enhanced + Whisper |
|---|---:|---:|
| Macro WER | 0.13605 | 0.13876 |
| Corpus WER | 0.12769 | 0.12496 |
| Macro CER | 0.07136 | 0.07353 |
| Corpus CER | 0.06426 | 0.06242 |
| Mean reference SNR (dB) | 8.44996 | 12.89730 |
| Mean STOI | 0.921089 | 0.921102 |
| Mean decode latency (s) | 17.57449 | 5.19786 |
| Mean RTF | 5.55920 | 2.50907 |

Mean reference SNR improvement was **4.44734 dB**. PESQ was unavailable for all samples because the `pesq` package could not be built without Microsoft Visual C++ 14.0+.

## Interpretation

For this model, decoding configuration, enhancement baseline, and test set, mean utterance-level WER and CER were slightly higher after enhancement. Pooled corpus WER/CER were slightly lower, and STOI changed by only about 0.000013. Thus the SNR increase did not consistently translate into better utterance-level ASR or intelligibility. The table reports measured outcomes without claiming general improvement. Both mean RTF values exceed 1, so these runs were slower than real time on the tested CPU.

## Files

- `valentini_test_tiny.csv` and `.json`: one result per utterance, including transcripts, per-sample metrics, latency, RTF, and metric status.
- `valentini_test_tiny.aggregate.csv` and `.aggregate.json`: aggregate metrics, sample counts, failed stems, unavailable metrics, and execution time.
- `smoke.csv` and `.json`: the earlier single-sample pipeline smoke report.
