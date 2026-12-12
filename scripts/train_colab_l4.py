"""End-to-end Google Colab T4/L4 GPU training & export runner (invoked via colab CLI)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO_DIR = Path("/content/hinglish-micro-voice")
WORK_DIR = Path("/content/hmv_colab_run")


def run_cmd(cmd: list[str], cwd: Path | None = None) -> None:
    print(f"$ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def main() -> None:
    import torch

    assert torch.cuda.is_available(), "CUDA GPU required (provision with colab new --gpu L4 or --gpu T4)"
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    gpu_profile = "L4" if "L4" in gpu_name or "A100" in gpu_name else "T4"
    print(f"=== GPU: {gpu_name} ({vram_gb:.1f} GB VRAM) -> profile={gpu_profile} ===", flush=True)

    # 1. Clone/update repo from GitHub main
    if not REPO_DIR.exists():
        run_cmd(["git", "clone", "https://github.com/SomSamantray/hinglish-micro-voice.git", str(REPO_DIR)])
    else:
        run_cmd(["git", "-C", str(REPO_DIR), "pull", "--ff-only"])

    os.chdir(REPO_DIR)
    if str(REPO_DIR) not in sys.path:
        sys.path.insert(0, str(REPO_DIR))

    # 2. Install audio/dataset packages & compile native C++17 runtime on the VM
    run_cmd([sys.executable, "-m", "pip", "install", "-q", "datasets<4.0", "soundfile", "scipy", "numpy"])
    run_cmd(["cmake", "-S", "runtime", "-B", "runtime/build", "-DCMAKE_BUILD_TYPE=Release"])
    run_cmd(["cmake", "--build", "runtime/build", "--parallel"])

    # 3. Validate commercial zero-GPL manifest & teachers
    from hmv.formats import make_builtin_personas
    from hmv.frontend import MixlingualG2P
    from hmv.training import (
        ColabStageConfig,
        ResumableColabTrainer,
        default_indic_manifest,
        pack_utterances_to_shards,
        stream_hf_indic_utterances,
        validate_manifest_licenses,
        validate_teacher_model,
    )

    manifest = default_indic_manifest(spicor_cleared=False)
    validate_manifest_licenses(manifest)
    assert validate_teacher_model("ai4bharat/IndicF5")
    assert validate_teacher_model("ai4bharat/indic-parler-tts")
    print("Manifest & zero-GPL teacher allowlists verified.", flush=True)

    # 4. Stream real commercial-permissive Indian English & Hindi speech into sharded cache
    stage1_steps = int(os.environ.get("HMV_STAGE1_STEPS", "600"))
    stage2_steps = int(os.environ.get("HMV_STAGE2_STEPS", "250"))
    stage3_steps = int(os.environ.get("HMV_STAGE3_STEPS", "250"))
    samples_per_lang = int(os.environ.get("HMV_SAMPLES_PER_LANG", "256"))
    batch_size = 8 if gpu_profile == "L4" else 4

    cfg = ColabStageConfig(
        work_dir=WORK_DIR,
        gpu_profile=gpu_profile,
        batch_size=batch_size,
        grad_accum_steps=2,
        lr=3e-4,
        checkpoint_every_steps=100,
    )
    trainer = ResumableColabTrainer(cfg)

    t_data = time.perf_counter()
    # Ensure both Hindi and English shards are packed (32 shards = 1 language, 64 = both)
    if len(trainer.shards.list_shards()) < 48:
        print(f"Streaming up to {samples_per_lang}/lang real Hindi + English utterances from HF...", flush=True)
        written = pack_utterances_to_shards(
            trainer.shards,
            stream_hf_indic_utterances(max_samples_per_lang=samples_per_lang, hf_token=os.environ.get("HF_TOKEN") or None),
            batch_size=batch_size,
            max_phonemes=96,
            max_frames=240,
            max_shards=64,
        )
        print(f"Packed {len(written)} new real speech shards (total={len(trainer.shards.list_shards())}) in {time.perf_counter() - t_data:.1f}s.", flush=True)
    else:
        print(f"Reusing {len(trainer.shards.list_shards())} cached shards.", flush=True)

    # 5. Train Stage 1 -> Stage 2 (frozen core) -> Stage 3 (frozen core)
    t_train = time.perf_counter()
    s1 = trainer.train_stage1(steps=stage1_steps, log_every=50)
    print(f"Stage 1 done: {s1}", flush=True)
    s2 = trainer.train_stage2(steps=stage2_steps, log_every=50)
    print(f"Stage 2 done: {s2}", flush=True)
    s3 = trainer.train_stage3(steps=stage3_steps, log_every=50)
    print(f"Stage 3 done: {s3}", flush=True)
    train_sec = round(time.perf_counter() - t_train, 2)

    # 6. Export quantized HMV1 bundles, PyTorch weights, personas, sample WAV, and archive
    import numpy as np
    from scipy.io import wavfile

    exported = trainer.export_all_modules()
    g2p = MixlingualG2P()
    sample_text = "Namaste ji, Rs. 450 ka UPI payment abhi confirm ho gaya hai."
    spans = g2p.convert(sample_text)
    ph_ids = torch.tensor([[pid for sp in spans for pid in sp.phoneme_ids]], dtype=torch.long, device=trainer.device)
    vdna = torch.from_numpy(make_builtin_personas()["ananya_care"].as_vector()).unsqueeze(0).to(trainer.device)
    with torch.no_grad():
        wav = trainer.core.eval()(ph_ids, vdna, noise_scale=0.15)["waveform"][0].cpu().numpy()
    wav_rms = float(np.sqrt(np.mean(wav ** 2) + 1e-12))
    wav_i16 = np.clip(wav * 32767.0, -32768, 32767).astype(np.int16)
    wavfile.write(trainer.export_dir / "sample_hinglish_preview.wav", 24_000, wav_i16)

    summary = {
        "gpu_name": gpu_name,
        "gpu_profile": gpu_profile,
        "shards_count": len(trainer.shards.list_shards()),
        "train_elapsed_sec": train_sec,
        "sample_wav_rms": round(wav_rms, 4),
        "stages": {"stage1": s1, "stage2": s2, "stage3": s3},
        "exports": {k: {"path": str(p), "bytes": int(sz), "mb": round(sz / 1e6, 3)} for k, (p, sz) in exported.items()},
    }
    (trainer.export_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Bundle all exports into a single tarball for fast colab download
    tar_path = WORK_DIR / "hmv_trained_exports.tar.gz"
    run_cmd(["tar", "-czf", str(tar_path), "-C", str(trainer.export_dir), "."])
    print(f"Export bundle ready: {tar_path} ({tar_path.stat().st_size / 1e6:.2f} MB)", flush=True)
    print(json.dumps(summary, indent=2), flush=True)

    # Run CI verification on VM
    run_cmd([sys.executable, "-m", "hmv.eval.benchmark", "--ci", "--check-licenses"])
    print("COLAB_TRAINING_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
