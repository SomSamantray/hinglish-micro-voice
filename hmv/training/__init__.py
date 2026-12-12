"""Colab T4/L4 multi-stage dataset curation, teacher filtering, and resumable training."""

from hmv.training.datasets import (
    ALLOWED_COMMERCIAL_LICENSES,
    DatasetManifestEntry,
    LicenseAuditError,
    ShardStore,
    default_indic_manifest,
    filter_top_snr_utterances,
    validate_manifest_licenses,
)
from hmv.training.real_data import (
    extract_acoustic_features,
    pack_utterances_to_shards,
    stream_hf_indic_utterances,
)
from hmv.training.teacher_pipeline import (
    ALLOWED_HINGLISH_TEACHERS,
    build_studio_barge_in_pair,
    filter_synthetic_utterance,
    validate_teacher_model,
)
from hmv.training.trainer import ColabStageConfig, ResumableColabTrainer

__all__ = [
    "ALLOWED_COMMERCIAL_LICENSES",
    "ALLOWED_HINGLISH_TEACHERS",
    "DatasetManifestEntry",
    "LicenseAuditError",
    "ShardStore",
    "default_indic_manifest",
    "filter_top_snr_utterances",
    "validate_manifest_licenses",
    "extract_acoustic_features",
    "pack_utterances_to_shards",
    "stream_hf_indic_utterances",
    "build_studio_barge_in_pair",
    "filter_synthetic_utterance",
    "validate_teacher_model",
    "ColabStageConfig",
    "ResumableColabTrainer",
]
