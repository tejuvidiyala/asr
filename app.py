import io
import hashlib
import html
import json
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import soundfile as sf
from scipy.signal import spectrogram

from modules.audio_preprocessing import load_audio
from modules.vad import speech_regions
from modules.noise_classification import classify_noise
from modules.snr_estimation import estimate_snr_db
from modules.noise_enhancement import enhance


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="EchoGuard AI | Robust Speech Recognition",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# CUSTOM DESIGN
# =========================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

    :root {
        --bg: #080d1b;
        --panel: #111a2e;
        --panel-soft: #151f36;
        --line: rgba(148, 163, 184, .16);
        --muted: #9aa9c2;
        --text: #edf3ff;
        --purple: #8b5cf6;
        --cyan: #38bdf8;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background:
            radial-gradient(circle at 12% 0%, rgba(99, 102, 241, .18), transparent 30%),
            radial-gradient(circle at 90% 12%, rgba(14, 165, 233, .13), transparent 28%),
            var(--bg);
        color: var(--text);
    }

    [data-testid="stHeader"] {
        background: rgba(8, 13, 27, .78);
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #10182b 0%, #0b1222 100%);
        border-right: 1px solid var(--line);
    }

    [data-testid="stSidebar"] * {
        color: #e7edfa;
    }

    h1, h2, h3 {
        font-family: 'Manrope', sans-serif !important;
        color: #f4f7ff !important;
        letter-spacing: -.035em;
    }

    p, label, .stMarkdown, [data-testid="stCaptionContainer"] {
        color: #c5d0e3;
    }

    .hero {
        padding: 2.2rem 2.3rem;
        border: 1px solid rgba(148, 163, 184, .2);
        border-radius: 25px;
        background:
            linear-gradient(115deg, rgba(91, 67, 190, .28), rgba(18, 123, 171, .16)),
            linear-gradient(135deg, #141d35, #10192d);
        box-shadow: 0 18px 60px rgba(0, 0, 0, .22);
        margin: .4rem 0 1.6rem 0;
    }

    .hero-kicker {
        color: #a5b4fc;
        font-size: .78rem;
        font-weight: 700;
        letter-spacing: .16em;
        text-transform: uppercase;
        margin-bottom: .75rem;
    }

    .hero h1 {
        font-size: clamp(2rem, 4vw, 3.25rem);
        line-height: 1.12;
        margin: 0 0 .8rem 0;
    }

    .hero p {
        color: #bdc9df;
        max-width: 780px;
        font-size: 1.03rem;
        line-height: 1.7;
        margin-bottom: 1.1rem;
    }

    .pill {
        display: inline-block;
        padding: .42rem .75rem;
        margin: .2rem .35rem .2rem 0;
        border-radius: 999px;
        border: 1px solid rgba(165, 180, 252, .28);
        background: rgba(99, 102, 241, .12);
        color: #dbe4ff;
        font-size: .78rem;
    }

    .section-eyebrow {
        color: #8da4ca;
        font-size: .75rem;
        font-weight: 700;
        letter-spacing: .13em;
        text-transform: uppercase;
        margin: .2rem 0 .45rem 0;
    }

    .soft-card {
        background: linear-gradient(145deg, rgba(21, 31, 54, .96), rgba(14, 23, 41, .96));
        border: 1px solid var(--line);
        border-radius: 18px;
        padding: 1.1rem 1.2rem;
        min-height: 112px;
    }

    .soft-card .card-label {
        color: #9aabc6;
        font-size: .78rem;
        margin-bottom: .45rem;
    }

    .soft-card .card-value {
        color: #f3f6ff;
        font-family: 'Manrope', sans-serif;
        font-size: 1.25rem;
        font-weight: 800;
    }

    .soft-card .card-note {
        color: #8fa1bd;
        font-size: .76rem;
        margin-top: .35rem;
    }

    .result-panel {
        border: 1px solid rgba(139, 92, 246, .28);
        border-radius: 18px;
        padding: 1.15rem 1.25rem;
        background: linear-gradient(135deg, rgba(91, 67, 190, .16), rgba(14, 165, 233, .07));
        min-height: 150px;
    }

    .result-panel h4 {
        color: #c4b5fd;
        font-size: .85rem;
        text-transform: uppercase;
        letter-spacing: .08em;
        margin: 0 0 .75rem 0;
    }

    .result-panel p {
        color: #f3f6ff;
        font-size: 1.02rem;
        line-height: 1.65;
    }

    div[data-testid="stMetric"] {
        background: rgba(18, 28, 49, .88);
        border: 1px solid var(--line);
        border-radius: 16px;
        padding: .8rem 1rem;
    }

    div[data-testid="stMetric"] label {
        color: #9aabc6 !important;
    }

    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #f4f7ff !important;
        font-family: 'Manrope', sans-serif;
    }

    .stButton > button, .stDownloadButton > button {
        border-radius: 12px;
        border: 1px solid rgba(167, 139, 250, .45);
        background: linear-gradient(100deg, #7652df, #347fc4);
        color: white;
        font-weight: 700;
        min-height: 2.7rem;
        transition: .2s ease;
    }

    .stButton > button:hover, .stDownloadButton > button:hover {
        border-color: #c4b5fd;
        filter: brightness(1.12);
        color: white;
    }

    .stTextInput input, .stSelectbox [data-baseweb="select"] > div,
    .stTextArea textarea {
        background: #111b30;
        border-color: rgba(148, 163, 184, .24);
        color: #eef3ff;
        border-radius: 10px;
    }

    [data-testid="stFileUploader"] section {
        background: rgba(17, 27, 48, .75);
        border: 1px dashed rgba(139, 160, 200, .4);
        border-radius: 16px;
    }

    button[data-baseweb="tab"] {
        color: #aebbd1;
        font-weight: 700;
    }

    button[data-baseweb="tab"][aria-selected="true"] {
        color: #c4b5fd;
    }

    [data-testid="stDataFrame"], [data-testid="stTable"] {
        border: 1px solid var(--line);
        border-radius: 12px;
        overflow: hidden;
    }

    hr {
        border-color: var(--line);
    }

    footer { visibility: hidden; }
    #MainMenu { visibility: hidden; }

    @media (max-width: 700px) {
        .hero { padding: 1.4rem; border-radius: 18px; }
        .hero p { font-size: .93rem; }
    }
    </style>
    """,
    unsafe_allow_html=True
)


# =========================================================
# HELPERS
# =========================================================

def make_audio_key(samples, model_size, enhancement, output_mode):
    settings = f"{model_size}_{enhancement}_{output_mode}".encode("utf-8")
    return hashlib.sha1(samples.tobytes() + settings).hexdigest()


def get_matched_manifest(manifest):
    if "clean_noisy_match" not in manifest.columns:
        return manifest.iloc[0:0]

    return manifest[
        manifest["clean_noisy_match"]
        .astype(str)
        .str.lower()
        .isin(["true", "1"])
    ]


def get_snr_proxy_value(value):
    """Support both legacy float and newer dictionary SNR APIs."""
    if isinstance(value, dict):
        return value.get("snr_db")
    return value


def card(label, value, note=""):
    st.markdown(
        f"""
        <div class="soft-card">
            <div class="card-label">{label}</div>
            <div class="card-value">{value}</div>
            <div class="card-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def render_hero():
    st.markdown(
        """
        <div class="hero">
            <div class="hero-kicker">AI • Speech Enhancement • Transformer ASR</div>
            <h1>Hear beyond the noise.</h1>
            <p>
                A robust speech recognition workspace that enhances noisy audio,
                compares original and enhanced transcription, and presents
                multilingual text outputs with research-oriented evaluation.
            </p>
            <span class="pill">Whisper ASR</span>
            <span class="pill">Noise analysis</span>
            <span class="pill">Telugu · Hindi · Kannada</span>
            <span class="pill">Valentini dataset</span>
        </div>
        """,
        unsafe_allow_html=True
    )


def load_manifest():
    path = Path("dataset/manifests/valentini_test_manifest.csv")
    if not path.exists():
        return None
    try:
        return pd.read_csv(path).fillna("")
    except Exception as exc:
        st.error(f"Could not read dataset manifest: {exc}")
        return None


def language_for_output(output_mode):
    mapping = {
        "Telugu transliteration": "te",
        "Hindi transliteration": "hi",
        "Kannada transliteration": "kn",
        "Telugu translation": "te",
        "Hindi translation": "hi",
        "Kannada translation": "kn",
    }
    return mapping.get(output_mode)


# =========================================================
# HEADER
# =========================================================

render_hero()

st.markdown(
    '<div class="section-eyebrow">Workspace</div>',
    unsafe_allow_html=True
)


# =========================================================
# SIDEBAR SETTINGS
# =========================================================

with st.sidebar:
    st.markdown("## 🎛️ Pipeline controls")
    st.caption("Configure the audio processing and text output.")

    model_size = st.selectbox(
        "Whisper model (CPU)",
        ["tiny", "base", "small"],
        index=1
    )

    enhancement = st.selectbox(
        "Audio enhancement",
        ["spectral_gate", "deepfilternet"],
        format_func=lambda x: {
            "spectral_gate": "Spectral Gate",
            "deepfilternet": "DeepFilterNet (optional)"
        }[x]
    )

    output_mode = st.selectbox(
        "Text output",
        [
            "English transcription",
            "Telugu transliteration",
            "Hindi transliteration",
            "Kannada transliteration",
            "Telugu translation",
            "Hindi translation",
            "Kannada translation"
        ]
    )

    st.divider()
    st.markdown("#### Translation settings")

    provider = st.selectbox(
        "Translation provider",
        ["MyMemory", "LibreTranslate", "Microsoft Translator"],
        index=0
    )

    translation_url = "https://libretranslate.com"
    translation_key = ""
    microsoft_key = ""
    microsoft_region = ""
    translation_email = ""

    if provider == "LibreTranslate":
        translation_url = st.text_input(
            "LibreTranslate base URL",
            value="https://libretranslate.com"
        )
        translation_key = st.text_input(
            "LibreTranslate API key (if required)",
            type="password"
        )

    elif provider == "Microsoft Translator":
        microsoft_key = st.text_input(
            "Microsoft Translator key",
            type="password"
        )
        microsoft_region = st.text_input(
            "Microsoft resource region"
        )

    else:
        translation_email = st.text_input(
            "Email (optional; increases MyMemory daily limit)",
            help="Optional. You can leave this blank for anonymous use."
        )

    st.divider()
    st.markdown("#### Optional diarization")

    hf_token = st.text_input(
        "Hugging Face token",
        type="password"
    )

    st.caption(
        "The first ASR run may download a Whisper checkpoint. "
        "DeepFilterNet and speaker diarization require separate optional dependencies. "
        "MyMemory can be used without an API key; other providers may require credentials."
    )


# =========================================================
# MAIN TABS
# =========================================================

overview, process, dataset_tab, about = st.tabs(
    [
        "✦ Overview",
        "🎙️ Recognition studio",
        "▦ Dataset explorer",
        "ⓘ Project details"
    ]
)


# =========================================================
# OVERVIEW
# =========================================================

with overview:
    st.markdown("## Project overview")
    st.write(
        "This project compares English speech recognition on noisy audio "
        "before and after an enhancement stage. The selected output can be "
        "shown as English text, transliterated into an Indic script, or "
        "translated through an external translation service."
    )

    st.info(
        "Dataset scope: the Valentini test set contains English speech. "
        "Telugu, Hindi and Kannada are currently post-ASR text-output options; "
        "they are not separate speech-recognition evaluation languages."
    )

    a, b, c = st.columns(3)
    with a:
        card("ASR engine", "Faster-Whisper", "CPU-compatible inference")
    with b:
        card("Enhancement", "Spectral Gate", "DeepFilterNet is optional")
    with c:
        card("Text outputs", "4 modes", "English + 3 Indic scripts")

    st.markdown("### Processing pipeline")
    st.code(
        "Audio input → Preprocessing → VAD + Noise analysis → "
        "Enhancement → Whisper ASR → Text output → Evaluation",
        language="text"
    )

    st.markdown("### Quick start")
    st.write(
        "Open **Recognition studio**, upload an audio file or record a clip, "
        "choose an enhancement method and run the noisy-versus-enhanced comparison."
    )


# =========================================================
# DATASET EXPLORER
# =========================================================

with dataset_tab:
    st.markdown("## Valentini dataset explorer")
    manifest = load_manifest()

    if manifest is None:
        st.warning(
            "Dataset manifest not found. Run "
            "`python scripts\\validate_dataset.py` from the project folder."
        )
    else:
        matched = get_matched_manifest(manifest)

        m1, m2, m3 = st.columns(3)
        m1.metric("Manifest rows", len(manifest))
        m2.metric("Matched pairs", len(matched))
        m3.metric(
            "Transcript available",
            int(
                manifest["transcript_available"].astype(str).str.lower()
                .isin(["true", "1"]).sum()
            ) if "transcript_available" in manifest.columns else "N/A"
        )

        display_columns = [
            col for col in [
                "stem",
                "clean_sample_rate",
                "clean_channels",
                "clean_duration_seconds",
                "transcript_available",
                "clean_noisy_match"
            ]
            if col in manifest.columns
        ]

        with st.expander("View manifest records", expanded=False):
            st.dataframe(
                manifest[display_columns],
                use_container_width=True,
                hide_index=True
            )

        if not matched.empty and "stem" in matched.columns:
            selected = st.selectbox(
                "Select a paired sample",
                ["(none)"] + matched["stem"].astype(str).tolist(),
                key="dataset_sample"
            )

            if selected != "(none)":
                row = matched[
                    matched["stem"].astype(str) == selected
                ].iloc[0]

                st.markdown("### Selected sample")
                st.write("**Reference transcript:**", row.get("transcript", ""))

                noisy_path = Path(str(row.get("noisy_path", "")))
                clean_path = Path(str(row.get("clean_path", "")))

                left, right = st.columns(2)
                with left:
                    st.markdown("**Noisy audio**")
                    if noisy_path.exists():
                        st.audio(str(noisy_path))
                    else:
                        st.warning(f"File not found: {noisy_path}")

                with right:
                    st.markdown("**Clean reference audio**")
                    if clean_path.exists():
                        st.audio(str(clean_path))
                    else:
                        st.warning(f"File not found: {clean_path}")
        else:
            st.warning("No clean/noisy matched pairs were found in this manifest.")


# =========================================================
# RECOGNITION STUDIO
# =========================================================

with process:
    st.markdown("## Recognition studio")
    st.caption(
        "Upload audio, record a sample, or choose an official paired Valentini sample."
    )

    upload_col, mic_col = st.columns(2)

    with upload_col:
        source = st.file_uploader(
            "Upload audio",
            type=["wav", "flac", "mp3", "ogg", "m4a"],
            help="Supported formats depend on the installed audio decoder."
        )

    with mic_col:
        mic = st.audio_input("Record from microphone")

    manifest = load_manifest()
    chosen = None

    if manifest is not None:
        matched = get_matched_manifest(manifest)
        if not matched.empty and "stem" in matched.columns:
            sample = st.selectbox(
                "Or select an official noisy Valentini sample",
                ["(none)"] + matched["stem"].astype(str).tolist(),
                key="sample_for_run"
            )
            if sample != "(none)":
                rows = matched[matched["stem"].astype(str) == sample]
                if not rows.empty:
                    chosen = rows.iloc[0].to_dict()

    if mic is not None:
        uploaded = mic
    elif source is not None:
        uploaded = source
    elif chosen is not None:
        uploaded = str(chosen["noisy_path"])
    else:
        uploaded = None

    if uploaded is None:
        st.markdown(
            """
            <div class="soft-card">
                <div class="card-label">Ready when you are</div>
                <div class="card-value">Add an audio sample to begin</div>
                <div class="card-note">
                    Use an upload, microphone recording, or the paired dataset selector above.
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    else:
        try:
            st.divider()

            audio = load_audio(
                uploaded,
                normalize=(chosen is None)
            )
            x = np.asarray(audio.samples, dtype=np.float32).reshape(-1)
            sr = int(audio.sample_rate)

            if x.size == 0:
                raise ValueError("The selected audio contains no samples.")

            st.markdown("### Input audio")
            info1, info2, info3 = st.columns(3)
            info1.metric("Sample rate", f"{audio.source_sample_rate:,} Hz")
            info2.metric("Channels", audio.source_channels)
            info3.metric("Duration", f"{len(x) / sr:.2f} sec")
            st.audio(x, sample_rate=sr)

            # Audio analysis
            regions = speech_regions(x, sr)
            speech_duration = sum(end - start for start, end in regions)
            total_duration = len(x) / sr
            noise = classify_noise(x, sr)

            raw_proxy = estimate_snr_db(x, regions, sr)
            proxy_snr = get_snr_proxy_value(raw_proxy)

            st.markdown("### Audio diagnostics")
            d1, d2, d3, d4 = st.columns(4)
            d1.metric("Speech segments", len(regions))
            d2.metric("Speech duration", f"{speech_duration:.2f}s")
            d3.metric("Non-speech duration", f"{max(0, total_duration - speech_duration):.2f}s")
            d4.metric("Noise profile", noise.get("label", "Unknown"))

            if chosen is None:
                if proxy_snr is not None:
                    st.caption(
                        f"Estimated audio level proxy: {float(proxy_snr):.2f} dB. "
                        "This is not a reference-based SNR measurement."
                    )
                elif isinstance(raw_proxy, dict):
                    st.caption(raw_proxy.get("method", "SNR unavailable"))
            st.caption(
                f"Normalization gain: {audio.normalization_gain:.3f} · "
                f"Silent input: {audio.is_silent}"
            )

            clean_reference = None
            if chosen is not None:
                clean_path = Path(str(chosen["clean_path"]))
                if not clean_path.exists():
                    raise FileNotFoundError(f"Clean reference not found: {clean_path}")

                clean_audio = load_audio(str(clean_path), normalize=False)
                clean_reference = np.asarray(
                    clean_audio.samples, dtype=np.float32
                ).reshape(-1)

                if len(clean_reference) != len(x):
                    st.warning(
                        "Clean and noisy audio lengths differ. "
                        "Reference metrics will use their common aligned duration only."
                    )

                n = min(len(clean_reference), len(x))
                clean_reference = clean_reference[:n]
                noisy_aligned = x[:n]

                input_snr = 10 * np.log10(
                    (np.mean(clean_reference ** 2) + 1e-12) /
                    (np.mean((clean_reference - noisy_aligned) ** 2) + 1e-12)
                )
                st.caption(f"Reference-based input SNR: {input_snr:.2f} dB.")

            with st.expander("Noise analysis features", expanded=False):
                st.json(noise.get("features", {}))

            with st.expander("Waveform and spectrogram", expanded=False):
                fig, axes = plt.subplots(2, 1, figsize=(12, 5))
                times = np.arange(len(x)) / sr
                axes[0].plot(times, x, linewidth=0.55)
                for start, end in regions:
                    axes[0].axvspan(start, end, color="green", alpha=0.16)
                axes[0].set_title("Waveform with detected speech regions")
                axes[0].set_xlabel("Time (seconds)")
                axes[0].set_ylabel("Amplitude")

                frequencies, time_values, spectrum = spectrogram(x, sr)
                axes[1].pcolormesh(
                    time_values,
                    frequencies,
                    10 * np.log10(spectrum + 1e-12),
                    shading="auto"
                )
                axes[1].set_ylim(0, sr / 2)
                axes[1].set_title("Audio spectrogram")
                axes[1].set_xlabel("Time (seconds)")
                axes[1].set_ylabel("Frequency (Hz)")
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            audio_key = make_audio_key(
                x, model_size, enhancement, output_mode
            )

            run_col, hint_col = st.columns([1, 2])
            with run_col:
                run_clicked = st.button(
                    "▶ Run recognition",
                    type="primary",
                    use_container_width=True
                )
            with hint_col:
                st.caption(
                    f"Selected model: Whisper {model_size} · "
                    f"Enhancement: {enhancement}"
                )

            if run_clicked:
                st.session_state.pop("result", None)
                st.session_state.pop("speaker_turns", None)

                with st.spinner(
                    f"Enhancing audio and running Whisper {model_size}..."
                ):
                    enhanced, method = enhance(x, sr, enhancement)
                    enhanced = np.asarray(
                        enhanced, dtype=np.float32
                    ).reshape(-1)

                    if enhanced.size == 0 or not np.isfinite(enhanced).all():
                        raise ValueError("Enhancement returned empty or invalid audio.")

                    from modules.speech_recognition import transcribe

                    baseline = transcribe(x, sr, "en", model_size)
                    improved = transcribe(enhanced, sr, "en", model_size)

                    st.session_state.result = {
                        "audio_key": audio_key,
                        "baseline": baseline,
                        "improved": improved,
                        "enhanced": enhanced,
                        "method": method
                    }

            result = st.session_state.get("result")

            if result is not None and result.get("audio_key") == audio_key:
                baseline = result["baseline"]
                improved = result["improved"]
                enhanced = result["enhanced"]
                method = result["method"]

                st.success(f"Enhancement actually used: {method}")

                st.markdown("### Transcription comparison")
                left, right = st.columns(2)

                baseline_display = html.escape(
                    baseline["text"] or "No speech was transcribed."
                )
                improved_display = html.escape(
                    improved["text"] or "No speech was transcribed."
                )

                with left:
                    st.markdown(
                        f"""
                        <div class="result-panel">
                            <h4>Original noisy audio</h4>
                            <p>{baseline_display}</p>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                    st.caption(
                        f"Latency: {baseline['latency_seconds']:.2f} sec"
                    )

                with right:
                    st.markdown(
                        f"""
                        <div class="result-panel">
                            <h4>Enhanced audio</h4>
                            <p>{improved_display}</p>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                    st.caption(
                        f"Latency: {improved['latency_seconds']:.2f} sec · "
                        f"Detected language: {improved.get('language', 'unknown')} "
                        f"({improved.get('language_probability', 0):.2f})"
                    )

                st.markdown("### Enhanced audio playback")
                st.audio(enhanced, sample_rate=sr)

                # Text output transformations
                st.markdown("### Multilingual text output")
                output_text = improved["text"]

                try:
                    target_language = language_for_output(output_mode)

                    if output_mode.endswith("transliteration"):
                        from modules.transliteration import transliterate_english
                        output_text = transliterate_english(
                            improved["text"], target_language
                        )

                    elif output_mode.endswith("translation"):
                        from modules.translation import translate_text
                        output_text = translate_text(
                            improved["text"],
                            target_language,
                            provider=provider,
                            url=translation_url,
                            api_key=translation_key,
                            microsoft_key=microsoft_key,
                            region=microsoft_region,
                            email=translation_email
                        )

                    output_display = html.escape(
                        output_text or "No text output available."
                    )
                    st.markdown(
                        f"""
                        <div class="result-panel">
                            <h4>{html.escape(output_mode)}</h4>
                            <p>{output_display}</p>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                except Exception as exc:
                    st.warning(
                        f"{output_mode} is currently unavailable: {exc}"
                    )
                    st.caption(
                        "Check the required package, language support and translation-provider credentials."
                    )

                # Timestamped segments
                table = pd.DataFrame(improved.get("segments", []))
                st.markdown("### Timestamped English segments")
                if table.empty:
                    st.info("No timestamped segments were returned.")
                else:
                    st.dataframe(table, use_container_width=True, hide_index=True)

                # Paired metrics
                metrics = {}
                if chosen is not None and clean_reference is not None:
                    try:
                        n = min(
                            len(clean_reference), len(x), len(enhanced)
                        )
                        if n == 0:
                            raise ValueError("No aligned samples available for evaluation.")

                        clean_eval = clean_reference[:n]
                        noisy_eval = x[:n]
                        enhanced_eval = enhanced[:n]

                        input_snr = 10 * np.log10(
                            (np.mean(clean_eval ** 2) + 1e-12) /
                            (np.mean((clean_eval - noisy_eval) ** 2) + 1e-12)
                        )
                        output_snr = 10 * np.log10(
                            (np.mean(clean_eval ** 2) + 1e-12) /
                            (np.mean((clean_eval - enhanced_eval) ** 2) + 1e-12)
                        )

                        reference = str(chosen.get("transcript", ""))
                        from modules.evaluation import score

                        noisy_scores = score(reference, baseline["text"])
                        enhanced_scores = score(reference, improved["text"])

                        metrics = {
                            "input_snr_db": float(input_snr),
                            "output_snr_db": float(output_snr),
                            "snr_improvement_db": float(output_snr - input_snr),
                            "noisy_wer": float(noisy_scores["wer"]),
                            "enhanced_wer": float(enhanced_scores["wer"]),
                            "noisy_cer": float(noisy_scores["cer"]),
                            "enhanced_cer": float(enhanced_scores["cer"])
                        }

                        st.markdown("### Evaluation metrics")
                        q1, q2, q3, q4 = st.columns(4)
                        q1.metric("Input SNR", f"{input_snr:.2f} dB")
                        q2.metric("Enhanced SNR", f"{output_snr:.2f} dB")
                        q3.metric(
                            "SNR improvement",
                            f"{output_snr - input_snr:+.2f} dB"
                        )
                        q4.metric(
                            "Enhanced WER",
                            f"{enhanced_scores['wer']:.3f}"
                        )

                        with st.expander("Full evaluation metrics"):
                            st.json(metrics)

                    except Exception as exc:
                        st.warning(f"Paired evaluation unavailable: {exc}")

                # Optional diarization
                with st.expander("Optional speaker diarization", expanded=False):
                    st.caption(
                        "Requires pyannote.audio, model access approval and a Hugging Face token."
                    )
                    if st.button("Run speaker diarization", key="run_diarization"):
                        try:
                            from modules.speaker_diarization import diarize
                            turns = diarize(x, sr, hf_token or None)
                            st.session_state.speaker_turns = turns
                        except Exception as exc:
                            st.warning(f"Diarization unavailable: {exc}")

                    if "speaker_turns" in st.session_state:
                        st.dataframe(
                            pd.DataFrame(st.session_state.speaker_turns),
                            use_container_width=True,
                            hide_index=True
                        )

                # Downloads
                st.markdown("### Export results")
                txt = "\n".join(
                    f"[{seg['start']:.2f}-{seg['end']:.2f}] {seg['text']}"
                    for seg in improved.get("segments", [])
                )

                report = {
                    "model": model_size,
                    "language": "en",
                    "selected_enhancement": enhancement,
                    "actual_enhancement": method,
                    "original_transcript": baseline["text"],
                    "enhanced_transcript": improved["text"],
                    "selected_text_output": output_text,
                    "output_mode": output_mode,
                    "segments": improved.get("segments", []),
                    "metrics": metrics
                }

                comparison = pd.DataFrame([
                    {
                        "path": "noisy",
                        "text": baseline["text"],
                        "latency_seconds": baseline["latency_seconds"],
                        "rtf": baseline["latency_seconds"] / max(len(x) / sr, 1e-9)
                    },
                    {
                        "path": "enhanced",
                        "text": improved["text"],
                        "latency_seconds": improved["latency_seconds"],
                        "rtf": improved["latency_seconds"] / max(len(enhanced) / sr, 1e-9)
                    }
                ])

                dl1, dl2, dl3 = st.columns(3)
                with dl1:
                    st.download_button(
                        "⬇ Transcript TXT",
                        txt.encode("utf-8"),
                        "transcription.txt",
                        "text/plain",
                        use_container_width=True
                    )
                with dl2:
                    st.download_button(
                        "⬇ Segments CSV",
                        table.to_csv(index=False).encode("utf-8-sig"),
                        "transcription.csv",
                        "text/csv",
                        use_container_width=True
                    )
                with dl3:
                    st.download_button(
                        "⬇ Comparison CSV",
                        comparison.to_csv(index=False).encode("utf-8-sig"),
                        "comparison.csv",
                        "text/csv",
                        use_container_width=True
                    )

                st.download_button(
                    "⬇ Download complete result JSON",
                    json.dumps(report, ensure_ascii=False, indent=2).encode("utf-8"),
                    "result.json",
                    "application/json"
                )

                wav_buffer = io.BytesIO()
                sf.write(wav_buffer, enhanced, sr, format="WAV")
                st.download_button(
                    "⬇ Download enhanced WAV",
                    wav_buffer.getvalue(),
                    "enhanced.wav",
                    "audio/wav"
                )

        except Exception as exc:
            st.error(f"Audio processing failed: {exc}")
            with st.expander("Technical error details"):
                st.code(traceback.format_exc(), language="text")


# =========================================================
# ABOUT
# =========================================================

with about:
    st.markdown("## About this research project")
    st.write(
        "Robust Speech Recognition for Noisy Environments uses audio "
        "preprocessing, voice activity detection, noise analysis, audio "
        "enhancement and Faster-Whisper for English automatic speech recognition."
    )

    st.markdown("### Current implementation notes")
    st.markdown(
        """
        - **ASR:** Faster-Whisper performs English speech recognition.
        - **Enhancement:** Spectral gating is the available DSP fallback.
          DeepFilterNet is optional and should only be described as active
          when the application confirms it actually ran.
        - **Noise classification:** Current labels are heuristic acoustic
          descriptions, not outputs from a trained environmental sound model.
        - **Indic text:** Telugu, Hindi and Kannada transliteration convert
          English pronunciation into another script; this is not translation.
        - **Translation:** Telugu, Hindi and Kannada translation depend on
          the configured external provider and its supported language pairs.
        - **Diarization:** Optional and dependent on pyannote.audio, a valid
          Hugging Face token and accepted model access terms.
        """
    )

    st.markdown("### Evaluation measures")
    st.write(
        "The paired Valentini samples support reference-based SNR, WER and CER "
        "comparisons. For user-uploaded audio without a clean reference, the "
        "application does not claim reference-based recognition accuracy."
    )

    st.markdown("### Dataset")
    st.write(
        "The dataset explorer reads the validated manifest at "
        "`dataset/manifests/valentini_test_manifest.csv`."
    )

st.markdown("---")
st.caption(
    " Robust Speech Recognition "
)
