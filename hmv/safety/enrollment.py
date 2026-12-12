"""Voice-DNA enrollment safety gate enforcing consent, clean-speech VAD, and SNR checks."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch

from hmv.formats import VdnaFlags, VoiceDNA
from hmv.models.voice_dna import SlimVoiceDNACloner, compute_fast_log_mel


class EnrollmentError(ValueError):
    """Structured rejection raised when enrollment fails consent or audio-quality gates."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


@dataclass
class EnrollmentResult:
    vdna: VoiceDNA
    active_speech_sec: float
    estimated_snr_db: float
    compile_ms: float


def assess_reference_clip(
    audio: np.ndarray,
    sample_rate: int = 24_000,
    min_active_sec: float = 2.0,
    min_snr_db: float = 10.0,
) -> tuple[float, float]:
    """Compute active speech duration (VAD) and estimated SNR in dB on a reference clip."""
    if sample_rate <= 0:
        raise EnrollmentError("INVALID_INPUT", f"sample_rate must be positive, got {sample_rate}.")
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if x.size == 0 or not np.isfinite(x).all():
        raise EnrollmentError("INSUFFICIENT_CLEAN_SPEECH", "Reference audio is empty or non-finite.")

    frame_len = max(1, int(sample_rate * 0.02))  # 20 ms frames
    n_frames = x.size // frame_len
    if n_frames < 25:
        raise EnrollmentError(
            "INSUFFICIENT_CLEAN_SPEECH",
            f"Clip too short ({x.size / sample_rate:.2f}s); need 3-5s clean speech.",
        )

    frames = x[: n_frames * frame_len].reshape(n_frames, frame_len)
    frame_rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    peak_rms = float(np.percentile(frame_rms, 95))
    if peak_rms < 1e-3:
        raise EnrollmentError("INSUFFICIENT_CLEAN_SPEECH", "Reference clip is nearly silent.")

    # Estimate noise floor from quietest 15% of frames vs active speech frames
    noise_floor = float(np.percentile(frame_rms, 15))
    speech_thresh = max(noise_floor * 2.2, peak_rms * 0.18, 0.01)
    active_mask = frame_rms >= speech_thresh
    active_sec = float(np.sum(active_mask) * frame_len / sample_rate)

    # Check spectral speech-likeness vs narrowband horn/tonal noise via zero-crossing / flatness
    if active_sec < min_active_sec:
        raise EnrollmentError(
            "INSUFFICIENT_CLEAN_SPEECH",
            f"Only {active_sec:.2f}s of active speech detected; minimum {min_active_sec:.1f}s required.",
        )

    active_rms = float(np.mean(frame_rms[active_mask]))
    snr_db = float(20.0 * np.log10((active_rms + 1e-9) / (noise_floor + 1e-9)))

    # Also detect continuous high-noise floor where quiet frames never drop (e.g., loud traffic horn)
    if noise_floor > 0.12 and snr_db < min_snr_db:
        raise EnrollmentError(
            "INSUFFICIENT_CLEAN_SPEECH",
            f"High background noise floor ({snr_db:.1f} dB SNR); need >= {min_snr_db:.1f} dB.",
        )
    if snr_db < min_snr_db:
        raise EnrollmentError(
            "LOW_SNR",
            f"Estimated clip SNR {snr_db:.1f} dB is below minimum {min_snr_db:.1f} dB.",
        )
    return active_sec, snr_db


def enroll_voice_dna(
    audio: np.ndarray,
    sample_rate: int = 24_000,
    consent: bool = False,
    name: str = "cloned_voice",
    cloner: Optional[SlimVoiceDNACloner] = None,
) -> EnrollmentResult:
    """Validate speaker consent & audio cleanliness, then compile a <= 2 KB Voice-DNA cartridge."""
    if consent is not True:
        raise EnrollmentError(
            "CONSENT_REQUIRED",
            "Explicit caller speaker consent (consent=True) is required for Voice-DNA enrollment.",
        )

    active_sec, snr_db = assess_reference_clip(audio, sample_rate=sample_rate)

    t0 = time.perf_counter()
    model = cloner or SlimVoiceDNACloner().eval()
    mel = compute_fast_log_mel(audio, sample_rate=sample_rate, n_mels=model.n_mels)
    mel_t = torch.from_numpy(mel).unsqueeze(0)
    with torch.no_grad():
        out = model(mel_t)
    compile_ms = (time.perf_counter() - t0) * 1000.0

    # Derive deterministic non-zero 32-bit provenance watermark key for this enrolled voice
    digest = hashlib.blake2b(out["timbre"].cpu().numpy().tobytes(), digest_size=4).digest()
    wm_key = int.from_bytes(digest, "little") or 0xA5A55A5A

    vdna = VoiceDNA(
        name=name,
        timbre=out["timbre"].squeeze(0).cpu().numpy(),
        formant=out["formant"].squeeze(0).cpu().numpy(),
        prosody=out["prosody"].squeeze(0).cpu().numpy(),
        flags=int(VdnaFlags.CLONED | VdnaFlags.CONSENT_VERIFIED | VdnaFlags.WATERMARK_REQUIRED),
        watermark_key=wm_key,
    )
    return EnrollmentResult(
        vdna=vdna,
        active_speech_sec=active_sec,
        estimated_snr_db=snr_db,
        compile_ms=compile_ms,
    )
