"""Filtered Hinglish teacher supervision and studio-sliced mid-syllable barge-in builder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

from hmv.training.datasets import LicenseAuditError

ALLOWED_HINGLISH_TEACHERS: Dict[str, str] = {
    "ai4bharat/IndicF5": "MIT",
    "ai4bharat/indic-parler-tts": "Apache-2.0",
}

BLOCKED_TEACHERS = frozenset({"hexgrad/Kokoro-82M", "kokoro-82m", "kittentts-2"})


def validate_teacher_model(model_id: str) -> str:
    """Validate that a Colab distillation teacher is commercially licensed and Hinglish-capable."""
    norm = model_id.strip()
    if norm.lower() in BLOCKED_TEACHERS or "kokoro" in norm.lower():
        raise LicenseAuditError(
            f"Teacher '{model_id}' is blocked for Hinglish synthesis (lacks Indian English/cloning or uses restricted weights)."
        )
    if norm not in ALLOWED_HINGLISH_TEACHERS:
        raise LicenseAuditError(
            f"Teacher '{model_id}' is not in the approved commercial Hinglish teacher allowlist: {sorted(ALLOWED_HINGLISH_TEACHERS)}"
        )
    return ALLOWED_HINGLISH_TEACHERS[norm]


@dataclass(frozen=True)
class SyntheticFilterResult:
    accepted: bool
    reason: str


def filter_synthetic_utterance(
    asr_wer: float,
    speaker_cosine: float,
    max_wer: float = 0.08,
    min_speaker_cosine: float = 0.72,
) -> SyntheticFilterResult:
    """Gate synthetic phonetic-prompted teacher Hinglish audio against ASR and speaker continuity."""
    if asr_wer > max_wer:
        return SyntheticFilterResult(False, f"ASR WER {asr_wer:.3f} exceeds gate {max_wer:.3f}")
    if speaker_cosine < min_speaker_cosine:
        return SyntheticFilterResult(
            False, f"Speaker continuity cosine {speaker_cosine:.3f} below gate {min_speaker_cosine:.3f}"
        )
    return SyntheticFilterResult(True, "passed")


def build_studio_barge_in_pair(
    active_studio_speech: np.ndarray,
    breath_release_clip: np.ndarray,
    cut_sample: int,
    trail_ms: int = 90,
    sample_rate: int = 24_000,
) -> Tuple[np.ndarray, int]:
    """Construct a realistic 60-120 ms interruption trail by slicing active studio speech mid-syllable.

    Replaces utterance-level TTS teacher closure with natural glottal decay + real studio breath release.
    """
    speech = np.asarray(active_studio_speech, dtype=np.float32).reshape(-1)
    breath = np.asarray(breath_release_clip, dtype=np.float32).reshape(-1)
    if speech.size < 480:
        raise ValueError("Active studio speech clip too short for mid-syllable slicing")

    safe_cut = max(240, min(int(cut_sample), speech.size - 120))
    prefix = speech[:safe_cut]

    clamped_ms = max(60, min(120, int(trail_ms)))
    trail_len = int(sample_rate * clamped_ms / 1000)

    # Exponential glottal tail from the active syllable + real studio breath release overlay
    tail_src = speech[safe_cut : min(speech.size, safe_cut + trail_len)]
    if tail_src.size < trail_len:
        tail_src = np.pad(tail_src, (0, trail_len - tail_src.size))
    t_norm = np.linspace(0.0, 1.0, trail_len, dtype=np.float32)
    glottal_decay = tail_src * np.exp(-6.0 * t_norm) * (1.0 - t_norm)

    if breath.size < trail_len:
        breath_seg = np.pad(breath, (0, trail_len - breath.size))
    else:
        breath_seg = breath[:trail_len]
    breath_window = np.sin(np.pi * t_norm) * 0.25
    trail = np.clip(glottal_decay + breath_seg * breath_window, -1.0, 1.0).astype(np.float32)

    # Zero-click boundary crossfade over first 24 samples (1 ms at 24 kHz)
    xfade = min(24, trail_len)
    if xfade > 1:
        w = np.linspace(1.0, 0.0, xfade, dtype=np.float32)
        trail[:xfade] = prefix[-1] * w + trail[:xfade] * (1.0 - w)

    combined = np.concatenate([prefix, trail], axis=0)
    return combined, safe_cut
