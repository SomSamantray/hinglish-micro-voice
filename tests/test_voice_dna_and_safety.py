"""Tests for Stage 2 Voice-DNA cloner, consent/SNR safety gate, and provenance watermarking."""

import numpy as np
import pytest
import torch

from hmv.formats import MAX_CLONER_BYTES, MAX_VDNA_BYTES, ModuleKind, VoiceDNA
from hmv.models.voice_dna import SlimVoiceDNACloner
from hmv.quant import pack_module_to_hmv
from hmv.safety import (
    EnrollmentError,
    decode_mulaw_8k,
    embed_watermark,
    encode_mulaw_8k,
    enroll_voice_dna,
    verify_watermark,
)


def _make_clean_speech_like(duration_sec: float = 4.0, sr: int = 24_000) -> np.ndarray:
    """Synthesize a clean voiced speech-like test signal with natural silent pauses."""
    n = int(duration_sec * sr)
    t = np.arange(n, dtype=np.float32) / float(sr)
    # 3 voiced syllables separated by quiet pauses so SNR > 25 dB
    env = np.zeros(n, dtype=np.float32)
    env[int(0.2 * sr) : int(1.3 * sr)] = 1.0
    env[int(1.6 * sr) : int(2.7 * sr)] = 1.0
    env[int(3.0 * sr) : int(3.8 * sr)] = 1.0
    sig = env * (0.35 * np.sin(2 * np.pi * 165.0 * t) + 0.15 * np.sin(2 * np.pi * 330.0 * t))
    rng = np.random.default_rng(123)
    return (sig + rng.normal(0.0, 0.002, size=n)).astype(np.float32)


def test_voice_dna_enrollment_and_stage2_size_budget() -> None:
    torch.manual_seed(0)
    cloner = SlimVoiceDNACloner().eval()
    blob, report = pack_module_to_hmv(cloner, ModuleKind.VOICE_CLONER)
    assert len(blob) <= MAX_CLONER_BYTES, f"Cloner {len(blob)} exceeds {MAX_CLONER_BYTES}"

    clip = _make_clean_speech_like(4.0)
    res = enroll_voice_dna(clip, sample_rate=24_000, consent=True, name="donor_en", cloner=cloner)
    assert res.vdna.is_cloned
    assert res.vdna.watermark_required
    assert res.estimated_snr_db >= 10.0

    raw = res.vdna.to_bytes()
    assert len(raw) <= 2048 <= MAX_VDNA_BYTES
    restored = VoiceDNA.from_bytes(raw)
    assert restored.name == "donor_en"
    assert restored.watermark_key == res.vdna.watermark_key


def test_enrollment_rejects_unconsented_and_noisy_clips() -> None:
    clip = _make_clean_speech_like(4.0)
    with pytest.raises(EnrollmentError) as exc:
        enroll_voice_dna(clip, sample_rate=24_000, consent=False)
    assert exc.value.code == "CONSENT_REQUIRED"

    # Loud continuous traffic/horn noise with low speech SNR
    rng = np.random.default_rng(99)
    noisy = (rng.normal(0.0, 0.35, size=24_000 * 4) + 0.1 * clip).astype(np.float32)
    with pytest.raises(EnrollmentError) as exc2:
        enroll_voice_dna(noisy, sample_rate=24_000, consent=True)
    assert exc2.value.code in {"INSUFFICIENT_CLEAN_SPEECH", "LOW_SNR"}

    # Almost silent clip
    silent = np.zeros(24_000 * 4, dtype=np.float32)
    with pytest.raises(EnrollmentError) as exc3:
        enroll_voice_dna(silent, sample_rate=24_000, consent=True)
    assert exc3.value.code == "INSUFFICIENT_CLEAN_SPEECH"

    # Zero sample rate must raise structured EnrollmentError instead of ZeroDivisionError
    with pytest.raises(EnrollmentError) as exc4:
        enroll_voice_dna(clip, sample_rate=0, consent=True)
    assert exc4.value.code == "INVALID_INPUT"


def test_watermark_inaudible_and_survives_24k_and_8k_mulaw() -> None:
    clean = _make_clean_speech_like(2.0, sr=24_000)
    wm_key = 0x1234ABCD
    marked = embed_watermark(clean, wm_key, sample_rate=24_000, strength_db=-34.0)

    # Verify inaudible SNR >= 30 dB between marked and clean
    diff = marked - clean
    snr_db = 20.0 * np.log10((np.sqrt(np.mean(clean ** 2)) + 1e-9) / (np.sqrt(np.mean(diff ** 2)) + 1e-9))
    assert snr_db >= 30.0

    # Wideband 24 kHz positive verification
    res_24k = verify_watermark(marked, wm_key, sample_rate=24_000)
    assert res_24k.detected and res_24k.sufficient_duration

    # 8 kHz G.711 mu-law telephony round-trip positive verification
    mulaw = encode_mulaw_8k(marked, sample_rate=24_000)
    decoded_8k = decode_mulaw_8k(mulaw)
    res_8k = verify_watermark(decoded_8k, wm_key, sample_rate=8_000)
    assert res_8k.detected and res_8k.sufficient_duration

    # Unwatermarked built-in persona audio must test negative
    res_clean = verify_watermark(clean, wm_key, sample_rate=24_000)
    assert not res_clean.detected
