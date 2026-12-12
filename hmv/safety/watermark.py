"""Inaudible dual-band spread-spectrum provenance watermarker for cloned Voice-DNA audio."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, filtfilt, resample_poly

WATERMARK_MAGIC_SEED = 0x56444E41  # "VDNA"
MIN_VERIFIABLE_SEC = 1.0


@dataclass(frozen=True)
class WatermarkResult:
    detected: bool
    correlation: float
    sufficient_duration: bool


def _telephony_bandpass(signal: np.ndarray, sample_rate: int) -> np.ndarray:
    """Filter into the telephony-surviving 900-3100 Hz midband."""
    nyq = sample_rate * 0.5
    low = min(900.0 / nyq, 0.45)
    high = min(3100.0 / nyq, 0.90)
    b, a = butter(3, [low, high], btype="bandpass")
    return filtfilt(b, a, signal).astype(np.float32)


def _generate_pn_carrier(num_samples: int, sample_rate: int, watermark_key: int) -> np.ndarray:
    """Generate deterministic bandpass spread-spectrum PN carrier synchronized to 24 kHz clock."""
    # Generate carrier at a fixed 8 kHz chip rate and upsample to sample_rate so
    # detection works identically at 24 kHz PCM, 16 kHz PCM, and 8 kHz mu-law.
    chip_rate = 8_000
    n_chips = max(64, int(round(num_samples * chip_rate / float(sample_rate))))
    seed = (WATERMARK_MAGIC_SEED ^ (watermark_key & 0xFFFFFFFF)) & 0xFFFFFFFF
    rng = np.random.default_rng(seed)
    chips = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=n_chips)
    chips_bp = _telephony_bandpass(chips, chip_rate)
    if sample_rate == chip_rate:
        carrier = chips_bp
    else:
        up = sample_rate // np.gcd(sample_rate, chip_rate)
        down = chip_rate // np.gcd(sample_rate, chip_rate)
        carrier = resample_poly(chips_bp, up, down).astype(np.float32)
    if carrier.size < num_samples:
        carrier = np.pad(carrier, (0, num_samples - carrier.size))
    carrier = carrier[:num_samples]
    carrier /= np.sqrt(np.mean(carrier ** 2) + 1e-12)
    return carrier


def embed_watermark(
    waveform: np.ndarray,
    watermark_key: int,
    sample_rate: int = 24_000,
    strength_db: float = -34.0,
) -> np.ndarray:
    """Embed an inaudible telephony-resilient spread-spectrum watermark into cloned speech."""
    x = np.asarray(waveform, dtype=np.float32).reshape(-1)
    if x.size < 64:
        return x.copy()
    carrier = _generate_pn_carrier(x.size, sample_rate, watermark_key)
    sig_rms = float(np.sqrt(np.mean(x ** 2) + 1e-9))
    # Adaptive scale ~34 dB below speech RMS (perceptually transparent)
    gain = max(sig_rms, 0.05) * (10.0 ** (strength_db / 20.0))
    return np.clip(x + gain * carrier, -1.0, 1.0).astype(np.float32)


def verify_watermark(
    waveform: np.ndarray,
    watermark_key: int,
    sample_rate: int = 24_000,
    threshold: float = 0.012,
) -> WatermarkResult:
    """Detect provenance watermark on wideband 24 kHz or 8 kHz mu-law decoded audio."""
    x = np.asarray(waveform, dtype=np.float32).reshape(-1)
    dur_sec = x.size / float(sample_rate)
    sufficient = dur_sec >= MIN_VERIFIABLE_SEC
    if x.size < 256:
        return WatermarkResult(detected=False, correlation=0.0, sufficient_duration=False)

    bp = _telephony_bandpass(x, sample_rate)
    carrier = _generate_pn_carrier(x.size, sample_rate, watermark_key)
    denom = float(np.sqrt(np.mean(bp ** 2) * np.mean(carrier ** 2)) + 1e-12)
    corr = float(np.mean(bp * carrier) / denom)
    return WatermarkResult(
        detected=(corr >= threshold),
        correlation=corr,
        sufficient_duration=sufficient,
    )


def encode_mulaw_8k(waveform_24k: np.ndarray, sample_rate: int = 24_000) -> bytes:
    """Downsample mono PCM to 8 kHz G.711 mu-law telephony framing."""
    x = np.asarray(waveform_24k, dtype=np.float32).reshape(-1)
    if sample_rate != 8_000:
        g = int(np.gcd(sample_rate, 8_000))
        x = resample_poly(x, 8_000 // g, sample_rate // g).astype(np.float32)
    x = np.clip(x, -1.0, 1.0)
    mu = 255.0
    companded = np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu)
    quantized = np.round((companded + 1.0) * 127.5).astype(np.uint8)
    return quantized.tobytes()


def decode_mulaw_8k(mulaw_bytes: bytes) -> np.ndarray:
    """Decode 8 kHz G.711 mu-law bytes back to float32 PCM."""
    q = np.frombuffer(mulaw_bytes, dtype=np.uint8).astype(np.float32)
    companded = (q / 127.5) - 1.0
    mu = 255.0
    pcm = np.sign(companded) * ((1.0 + mu) ** np.abs(companded) - 1.0) / mu
    return np.clip(pcm, -1.0, 1.0).astype(np.float32)
