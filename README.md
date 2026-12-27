# Robust Multilingual Text Output Speech Recognition

Final-year project implementation based on the supplied IEEE framework proposal. The audio experiments use **only the supplied Valentini VoiceBank + DEMAND English test set**. Hindi and Telugu are output transformations of English ASR text; this project does not claim Hindi or Telugu speech recognition or evaluation.

## Validated supplied dataset

The three archives were safely extracted to `dataset/official_test/` (ignored by Git). The script found **824 clean WAVs, 824 noisy WAVs, and 824 plain text references**. All 824 matched one-to-one by case-insensitive filename stem. No missing counterpart or transcript stems were found. All pairs match sample rate, channel count, and frame count, and all reference files are nonempty. Both audio sets are mono, 16-bit PCM WAV at 48 kHz; duration range is 1.238 to 9.769 seconds. The transcript files contain one English sentence each (example: `p232_001.txt` → “Please call Stella.”). `dataset/manifests/valentini_test_manifest.csv` contains paths, duration, rate, channels, frame count, transcript availability, alignment, and transcript text. Archive CRC checks passed.

To validate again after download, safely extract and rebuild the manifest:

```powershell
python scripts/validate_dataset.py --extract
```

The official test data is stored separately from code and is never used to train or tune a model. Audio files are ignored by Git; the manifest is retained.

## Install and run on Windows 11 CPU

Python 3.11 is recommended (the current environment used Python 3.13 for checks). From PowerShell in VS Code:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

The first ASR run downloads Faster-Whisper weights. CPU inference uses CTranslate2 `int8`; choose `tiny`, `base`, or `small`. The `base` default balances speed and quality. MP3 support depends on the SoundFile/libsndfile build; WAV and FLAC are recommended.

## Application

Tabs cover the overview, audio/recognition, Valentini sample explorer, and limitations. Inputs include upload, Streamlit microphone recording, or a validated noisy dataset sample. The pipeline displays original/processed audio metadata, waveform, spectrogram, energy VAD regions, spectral noise features/heuristic category, baseline and enhanced English ASR, word timestamps and probabilities when returned, selectable output text, paired WER/CER/SNR when a test pair is selected, and WAV/CSV/TXT downloads.

Enhancement defaults to a CPU spectral gate. It is conventional signal processing, **not a trained deep model**. DeepFilterNet is an optional choice requiring a compatible package/model installation. If it fails, the app shows the error; it does not silently claim a neural model ran.

## English, Telugu, and Hindi text output

- English: exact English text returned by Whisper.
- Telugu/Hindi transliteration: `g2p_en` estimates English pronunciation; ARPABET phonemes are mapped to ITRANS and rendered using `indic-transliteration`. This is phonetic script rendering, not translation. English pronunciation ambiguity means it is approximate.
- Telugu/Hindi translation: requests a configured external LibreTranslate or Microsoft Translator service. Microsoft requires an API key and sometimes region. LibreTranslate public/custom servers may require an API key. If unavailable, the app shows a service error and does not invent a translation.

Credentials are entered in the Streamlit sidebar and are not saved in the repository. To test translation quality, configure an authorized provider and record its name/date in the report.

## Evaluation scripts

Small-sample end-to-end experiment (first run downloads model weights):

```powershell
python scripts/evaluate_pairs.py dataset/manifests/valentini_test_manifest.csv --limit 3 --model tiny
```

Complete official test evaluation:

```powershell
python scripts/evaluate_pairs.py dataset/manifests/valentini_test_manifest.csv --model base --out results/valentini_test
```

Resume using the prior output:

```powershell
python scripts/evaluate_pairs.py dataset/manifests/valentini_test_manifest.csv --model base --out results/valentini_test --resume
```

CSV and JSON reports include both hypotheses, reference, per-path latency/RTF, WER/CER, reference-based input/output SNR, and STOI. PESQ is optional; in this environment its package build failed because Microsoft Visual C++ 14.0+ is missing. Never compare enhancement metrics without the paired clean reference. Full-set ASR can take a long time on a laptop CPU; run `--limit` first.

The full 824-sample run completed with 824 successful rows and no failed samples. Mean SNR improved by 4.447 dB, while macro WER/CER rose slightly and corpus WER/CER fell slightly; mean STOI was nearly unchanged. Both mean RTFs exceeded 1. Full figures, model configuration, elapsed time, interpretation, and report files are in `results/README.md`.

## Tests

```powershell
python -m compileall -q app.py modules scripts tests
python -m pytest -q
```

The repository includes tests for VAD, enhancement, noise features and SNR. Transliteration requires G2P resources available at runtime. Translation needs a reachable configured provider. A full model inference requires the initial Faster-Whisper model download.

## Architecture and project files

```text
app.py
modules/       preprocessing, VAD, noise features, SNR, enhancement, ASR,
               transliteration, translation, diarization, evaluation
scripts/       safe dataset validation/manifest generation and evaluation
dataset/       README, generated manifests, ignored official_test audio
tests/         core unit tests
documentation/ architecture, methodology, experimental protocol, limitations
results/       generated CSV/JSON experiment reports (ignored by Git)
```

## Important limitations

The noise category is a transparent spectral heuristic, not a learned environment sound model. The reference-free signal level is called a proxy, not SNR. The energy VAD is lightweight and can miss quiet speech. Speaker diarization uses pyannote only if installed, model terms accepted, and a Hugging Face token provided. Microphone recording is a clip submitted for processing, not continuous streaming. Translations rely on external service availability. No performance values are claimed until the supplied test set is actually run through the experiment script.

See `documentation/methodology.md`, `documentation/experimental_protocol.md`, and `documentation/limitations.md` for the academic write-up.
