"""Voice enrollment safety gate and inaudible provenance watermarking."""

from hmv.safety.enrollment import EnrollmentError, EnrollmentResult, enroll_voice_dna
from hmv.safety.watermark import (
    WatermarkResult,
    decode_mulaw_8k,
    embed_watermark,
    encode_mulaw_8k,
    verify_watermark,
)

__all__ = [
    "EnrollmentError",
    "EnrollmentResult",
    "enroll_voice_dna",
    "WatermarkResult",
    "embed_watermark",
    "verify_watermark",
    "encode_mulaw_8k",
    "decode_mulaw_8k",
]
