"""Tests for Colab T4/L4 dataset license gating, teacher filtering, barge-in slicing, and checkpoint resume."""

from pathlib import Path

import nbformat
import numpy as np
import pytest
import torch

from hmv.formats import MAX_CLONER_BYTES, MAX_V2V_HEAD_BYTES, VDNA_TOTAL_DIM
from hmv.training import (
    ColabStageConfig,
    DatasetManifestEntry,
    LicenseAuditError,
    ResumableColabTrainer,
    ShardStore,
    build_studio_barge_in_pair,
    default_indic_manifest,
    filter_synthetic_utterance,
    filter_top_snr_utterances,
    validate_manifest_licenses,
    validate_teacher_model,
)


def test_license_and_teacher_allowlists() -> None:
    manifest = default_indic_manifest(spicor_cleared=False)
    validate_manifest_licenses(manifest)

    # Unverified SPICOR or GPL corpus must be rejected
    bad_unverified = DatasetManifestEntry("spicor", "iisc/SPICOR", "CC-BY-4.0", 30.0, "anchor", verified=False)
    with pytest.raises(LicenseAuditError):
        validate_manifest_licenses([bad_unverified])

    bad_gpl = DatasetManifestEntry("espeak_dump", "espeak-ng", "GPL-3.0", 10.0, "g2p", verified=True)
    with pytest.raises(LicenseAuditError):
        validate_manifest_licenses([bad_gpl])

    # Approved Hinglish teachers pass; Kokoro-82M is explicitly blocked for Hinglish generation
    assert validate_teacher_model("ai4bharat/IndicF5") == "MIT"
    assert validate_teacher_model("ai4bharat/indic-parler-tts") == "Apache-2.0"
    with pytest.raises(LicenseAuditError):
        validate_teacher_model("hexgrad/Kokoro-82M")

    # Synthetic ASR & speaker-continuity gate
    assert filter_synthetic_utterance(asr_wer=0.04, speaker_cosine=0.81).accepted
    assert not filter_synthetic_utterance(asr_wer=0.14, speaker_cosine=0.81).accepted
    assert not filter_synthetic_utterance(asr_wer=0.04, speaker_cosine=0.55).accepted


def test_top_snr_filter_and_studio_sliced_barge_in_pair() -> None:
    utts = [
        {"id": 1, "snr_db": 18.0, "duration_sec": 5.0},
        {"id": 2, "snr_db": 32.0, "duration_sec": 4.0},
        {"id": 3, "snr_db": 26.0, "duration_sec": 4.0},
    ]
    picked = filter_top_snr_utterances(utts, min_snr_db=22.0, max_hours=1.0)
    assert [p["id"] for p in picked] == [2, 3]

    sr = 24_000
    t = np.arange(sr, dtype=np.float32) / float(sr)
    speech = (0.4 * np.sin(2 * np.pi * 175.0 * t)).astype(np.float32)
    breath = (np.random.default_rng(5).normal(0.0, 0.05, size=sr // 4)).astype(np.float32)
    combined, cut = build_studio_barge_in_pair(speech, breath, cut_sample=12_000, trail_ms=90, sample_rate=sr)
    assert cut == 12_000
    assert combined.size == 12_000 + int(sr * 0.09)
    assert abs(float(combined[cut] - combined[cut - 1])) < 0.05
    assert abs(float(combined[-1])) < 0.05


def test_resumable_3stage_colab_trainer_and_notebook_validity(tmp_path: Path) -> None:
    torch.manual_seed(3)
    cfg = ColabStageConfig(work_dir=tmp_path, gpu_profile="L4", batch_size=2, checkpoint_every_steps=1)
    trainer = ResumableColabTrainer(cfg, device="cpu")

    # Pre-populate one synthetic feature shard simulating Drive/GCS persistent cache
    rng = np.random.default_rng(1)
    trainer.shards.write_shard(
        "shard_000",
        {
            "phoneme_ids": rng.integers(5, 50, size=(2, 12), dtype=np.int64),
            "teacher_vdna": rng.normal(0.0, 0.2, size=(2, VDNA_TOTAL_DIM)).astype(np.float32),
            "target_latents": rng.normal(0.0, 0.5, size=(2, 24, 80)).astype(np.float32),
            "ref_mel": rng.normal(-2.0, 1.0, size=(2, 64, 32)).astype(np.float32),
            "accent_labels": np.array([0, 1], dtype=np.int64),
        },
        meta={"hours": 0.01},
    )
    assert trainer.shards.has_shard("shard_000")

    # Run Stage 1 for 1 step, simulate Colab disconnect, instantiate a fresh trainer, and resume at step 2
    s1_a = trainer.train_stage1(steps=1)
    assert s1_a["step"] == 1.0

    resumed = ResumableColabTrainer(cfg, device="cpu")
    s1_b = resumed.train_stage1(steps=1)
    assert s1_b["step"] == 2.0

    # Snapshot Stage 1 weights before Stage 2 & Stage 3 to verify core stays strictly frozen
    frozen_snap = {k: v.detach().clone() for k, v in resumed.core.state_dict().items()}
    s2 = resumed.train_stage2(steps=1)
    s3 = resumed.train_stage3(steps=1)
    assert s2["step"] == 1.0 and s3["step"] == 1.0
    for k, orig in frozen_snap.items():
        assert torch.equal(orig, resumed.core.state_dict()[k]), f"Stage 1 parameter '{k}' mutated during Stage 2/3!"

    exported = resumed.export_all_modules()
    assert exported["stage2_cloner"][1] <= MAX_CLONER_BYTES
    assert exported["stage3_v2v"][1] <= MAX_V2V_HEAD_BYTES
    assert (tmp_path / "exports" / "personas" / "ananya_care.vdna").exists()

    # Validate the turnkey Google Colab T4/L4 notebook JSON schema
    nb_path = Path(__file__).resolve().parent.parent / "notebooks" / "colab_t4_l4_pipeline.ipynb"
    nb = nbformat.read(nb_path, as_version=4)
    nbformat.validate(nb)
    assert len(nb.cells) >= 6
