import numpy as np
from modules.vad import speech_regions
from modules.noise_classification import classify_noise
from modules.noise_enhancement import enhance
from modules.snr_estimation import estimate_snr_db
from modules.evaluation import score

def test_vad_finds_speech_energy():
    x=np.r_[np.zeros(4000),np.ones(8000,dtype=np.float32)*.1,np.zeros(4000)]
    assert speech_regions(x,16000)

def test_enhancement_preserves_length_and_finite_values():
    x=np.random.default_rng(1).normal(0,.03,16000).astype(np.float32)
    y,name=enhance(x,16000)
    assert len(y)==len(x) and np.isfinite(y).all() and name

def test_noise_classifier_returns_label():
    result=classify_noise(np.random.default_rng(2).normal(0,.1,16000).astype(np.float32))
    assert result["label"] and result["method"]

def test_snr_fallback_is_finite():
    assert np.isfinite(estimate_snr_db(np.ones(1000,dtype=np.float32)*.1))

def test_english_wer_cer_ignore_punctuation_and_case():
    assert score("Please call Stella.","please call Stella")=={"wer":0.0,"cer":0.0}

def test_telugu_hindi_transliteration_is_real_output():
    from modules.transliteration import transliterate_english
    te=transliterate_english("How are you?","te")
    hi=transliterate_english("How are you?","hi")
    assert "హౌ" in te and "ఆర్" in te and "యూ" in te
    assert "हौ" in hi and "आर" in hi and "यू" in hi

def test_evaluation_reports_save_per_sample_and_aggregate(tmp_path):
    import json
    from scripts.evaluate_pairs import save_reports
    rows=[{"stem":"ok","status":"success","reference":"one","baseline_text":"one","enhanced_text":"one","baseline_wer":0.0,"enhanced_wer":0.0,"baseline_cer":0.0,"enhanced_cer":0.0,"noisy_snr_db":1.0,"enhanced_snr_db":2.0,"snr_improvement_db":1.0,"noisy_stoi":0.5,"enhanced_stoi":0.6,"baseline_latency_s":1.0,"enhanced_latency_s":0.5,"baseline_rtf":0.5,"enhanced_rtf":0.25},{"stem":"bad","status":"failed","error":"sample failure"}]
    paths=save_reports(rows,tmp_path/"report",3.0)
    assert paths[0].exists() and paths[1].exists() and paths[2].exists() and paths[3].exists()
    report=json.loads(paths[3].read_text(encoding="utf-8"))
    assert report["successful_samples"]==1 and report["failed_samples"]==1
    assert report["metrics"]["enhanced_snr_db"]["mean"]==2.0
