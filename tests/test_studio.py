"""Tests for SWAR Studio API and real-speech acoustic feature shard extraction."""

from __future__ import annotations

import numpy as np

from hmv.studio import create_app
from hmv.training import ColabStageConfig, ResumableColabTrainer, pack_utterances_to_shards


def test_real_speech_shard_extraction_and_training(tmp_path):
    sr = 24_000
    t = np.arange(int(sr * 1.2), dtype=np.float32) / float(sr)
    wav = (0.35 * np.sin(2.0 * np.pi * 175.0 * t) + 0.12 * np.sin(2.0 * np.pi * 350.0 * t)).astype(np.float32)

    cfg = ColabStageConfig(work_dir=tmp_path, gpu_profile="T4", batch_size=2, grad_accum_steps=1)
    trainer = ResumableColabTrainer(cfg, device="cpu")
    written = pack_utterances_to_shards(
        trainer.shards,
        [
            {"audio": wav, "sample_rate": sr, "text": "Namaste ji, Rs. 450 confirm ho gaya.", "speaker_id": "s1", "accent_label": 1},
            {"audio": wav, "sample_rate": sr, "text": "Meeting kal 3:30 PM par hai.", "speaker_id": "s2", "accent_label": 0},
        ],
        batch_size=2,
        max_phonemes=32,
        max_frames=64,
        max_shards=2,
    )
    assert len(written) == 1
    shard = trainer.shards.load_shard(written[0])
    assert "target_mag" in shard and "target_f0" in shard and "target_energy" in shard

    r1 = trainer.train_stage1(steps=1)
    assert r1["step"] == 1.0
    exported = trainer.export_all_modules()
    assert (trainer.export_dir / "stage1_core.pt").exists()
    assert (trainer.export_dir / "stage1_core.hmv").exists()
    assert exported["stage1_core"][1] > 0


def test_studio_api_end_to_end(tmp_path):
    app = create_app(weights_dir=tmp_path)
    client = app.test_client()

    # Home page + status
    res = client.get("/")
    assert res.status_code == 200
    assert b"SWAR" in res.data

    st = client.get("/api/status").get_json()
    assert len(st["cartridges"]) == 6
    assert st["runtime_binary_bytes"] > 10_000

    # Stage 1 synthesis (24 kHz + 8 kHz mu-law)
    syn = client.post(
        "/api/synthesize",
        json={"text": "Namaste ji, Rs. 450 confirm ho gaya.", "persona": "ananya_care", "engine": "native", "format": "mulaw8k"},
    ).get_json()
    assert syn["total_samples_24k"] > 0
    assert len(syn["spans"]) >= 4
    assert syn["wav_b64"]

    # Mid-syllable barge-in rollback
    mid_sample = syn["total_samples_24k"] // 2
    brg = client.post("/api/interrupt", json={"played_sample_offset": mid_sample, "duration_ms": 90}).get_json()
    assert 60.0 <= brg["yield_duration_ms"] <= 125.0
    assert brg["heard_text"] + brg["unspoken_text"] == "Namaste ji, Rs. 450 confirm ho gaya."

    # Backchannel cue
    bc = client.post("/api/backchannel", json={"cue": "achha", "persona": "arjun_care"}).get_json()
    assert bc["duration_ms"] > 50.0
    assert bc["wav_b64"]

    # Stage 2 enrollment rejects without consent
    rej = client.post(
        "/api/enroll",
        json={"name": "unconsented", "speaker_consent_verified": False, "use_demo_sample": True},
    )
    assert rej.status_code == 422

    # Stage 2 enrollment succeeds with consent + triggers watermark on cloned synthesis
    ok = client.post(
        "/api/enroll",
        json={"name": "priya_test", "speaker_consent_verified": True, "use_demo_sample": True},
    )
    assert ok.status_code == 200
    enrolled = ok.get_json()
    assert enrolled["cartridge"]["is_cloned"] is True
    assert enrolled["cartridge"]["bytes"] < 4096

    cloned_syn = client.post(
        "/api/synthesize",
        json={"text": "Haan bhai, sab theek chal raha hai.", "persona": "priya_test", "engine": "native"},
    ).get_json()
    assert cloned_syn["watermark"]["active"] is True
    assert cloned_syn["watermark"]["pcm24k_verified"] is True
    assert cloned_syn["watermark"]["mulaw8k_verified"] is True

    # Stage 3 Live V2V morphing
    v2v = client.post(
        "/api/v2v",
        json={"target_persona": "priya_test", "denoise_strength": 0.7, "use_demo_input": True},
    )
    assert v2v.status_code == 200
    v2v_data = v2v.get_json()
    assert v2v_data["output_wav_b64"]
    assert v2v_data["frame_latency_ms"] >= 0.0
