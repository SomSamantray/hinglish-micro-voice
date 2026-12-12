"""Automated byte-budget, CPU latency/RTF, watermark, and license audit CLI."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np

from hmv.formats import (
    MAX_CLONER_BYTES,
    MAX_CORE_SELF_CONTAINED_BYTES,
    MAX_FRONTEND_BYTES,
    MAX_FULL_BUNDLE_BYTES,
    MAX_RUNTIME_BIN_BYTES,
    MAX_TTS_PLUS_CLONER_BYTES,
    MAX_TTS_PLUS_V2V_BYTES,
    MAX_V2V_HEAD_BYTES,
    ModuleKind,
    make_builtin_personas,
)
from hmv.frontend import MixlingualG2P
from hmv.models import CoreLiveReflexTTS
from hmv.models.live_v2v import CausalLiveV2VHead
from hmv.models.voice_dna import SlimVoiceDNACloner
from hmv.quant import pack_module_to_hmv
from hmv.runtime import NativeVoiceEngine
from hmv.safety import decode_mulaw_8k, embed_watermark, encode_mulaw_8k, verify_watermark
from hmv.training import default_indic_manifest, validate_manifest_licenses


@dataclass(frozen=True)
class BenchmarkSummary:
    runtime_binary_bytes: int
    frontend_bytes: int
    personas_bytes: int
    stage1_core_weights_bytes: int
    stage1_self_contained_bytes: int
    stage2_cloner_bytes: int
    stage3_v2v_bytes: int
    tts_plus_cloner_bytes: int
    tts_plus_v2v_bytes: int
    full_bundle_bytes: int
    ttfa_ms: float
    cpu_rtf: float
    vdna_compile_ms: float
    v2v_frame_ms: float
    barge_in_span_exact: bool
    watermark_24k_ok: bool
    watermark_8k_mulaw_ok: bool


def evaluate_cross_lingual_similarity_delta(
    cloned_cosine: float,
    human_bilingual_cosine: float,
    hinglish_wer: float,
    max_delta: float = 0.08,
    max_wer: float = 0.055,
) -> bool:
    """Gate cross-lingual Voice-DNA similarity relative to held-out bilingual human ground truth."""
    delta = abs(float(human_bilingual_cosine) - float(cloned_cosine))
    return (delta <= max_delta) and (float(hinglish_wer) <= max_wer)


def evaluate_live_v2v_gate(
    noisy_hinglish_wer: float,
    dnsmos_score: float,
    target_cosine_delta: float,
) -> bool:
    """Gate Stage 3 Live V2V fidelity under 5-10 dB street/fan noise."""
    return (
        float(noisy_hinglish_wer) <= 0.08
        and float(dnsmos_score) >= 3.8
        and float(target_cosine_delta) <= 0.08
    )


def audit_licenses(repo_root: Path) -> List[str]:
    """Verify zero GPL/LGPL/AGPL dependencies across project config, C++ runtime, and datasets."""
    violations: List[str] = []
    validate_manifest_licenses(default_indic_manifest(spicor_cleared=False))

    pyproject = (repo_root / "pyproject.toml").read_text(encoding="utf-8").lower()
    for bad in ("gpl", "espeak", "lgpl", "agpl"):
        if bad in pyproject:
            violations.append(f"Forbidden token '{bad}' found in pyproject.toml")

    for src in (repo_root / "runtime").rglob("*"):
        if src.is_file() and src.suffix in {".cpp", ".hpp", ".txt", ".sh"}:
            txt = src.read_text(encoding="utf-8", errors="ignore").lower()
            for bad in ("espeak", "gplv3", "lgpl"):
                if bad in txt:
                    violations.append(f"Forbidden token '{bad}' found in {src.relative_to(repo_root)}")
    return violations


def run_ci_benchmark() -> BenchmarkSummary:
    """Execute end-to-end byte-budget, CPU latency, barge-in, Voice-DNA, V2V, and watermark audit."""
    engine = NativeVoiceEngine()
    try:
        runtime_bytes = engine.lib_path.stat().st_size
        frontend_blob = MixlingualG2P().pack_assets()
        personas_bytes = sum(len(v.to_bytes()) for v in make_builtin_personas().values())
        core_blob, _ = pack_module_to_hmv(CoreLiveReflexTTS().eval(), ModuleKind.CORE_TTS)
        cloner_blob, _ = pack_module_to_hmv(SlimVoiceDNACloner().eval(), ModuleKind.VOICE_CLONER)
        v2v_blob, _ = pack_module_to_hmv(CausalLiveV2VHead().eval(), ModuleKind.LIVE_V2V)

        stage1_self = runtime_bytes + len(frontend_blob) + personas_bytes + len(core_blob)
        tts_plus_cloner = stage1_self + len(cloner_blob)
        tts_plus_v2v = stage1_self + len(v2v_blob)
        full_bundle = stage1_self + len(cloner_blob) + len(v2v_blob)

        assert runtime_bytes <= MAX_RUNTIME_BIN_BYTES
        assert len(frontend_blob) <= MAX_FRONTEND_BYTES
        assert stage1_self <= MAX_CORE_SELF_CONTAINED_BYTES
        assert len(cloner_blob) <= MAX_CLONER_BYTES
        assert len(v2v_blob) <= MAX_V2V_HEAD_BYTES
        assert tts_plus_cloner <= MAX_TTS_PLUS_CLONER_BYTES
        assert tts_plus_v2v <= MAX_TTS_PLUS_V2V_BYTES
        assert full_bundle <= MAX_FULL_BUNDLE_BYTES

        raw = "Yaar, Q3 ka refund ₹1,50,000 hai, jaldi approve-karo please kal meeting se pehle."
        chunks = engine.push_text_token(raw, flush=True)
        ttfa_ms = chunks[0].ttfa_ms
        total_synth_ms = sum(c.ttfa_ms for c in chunks)
        total_audio_ms = (chunks[-1].sample_end / 24_000.0) * 1000.0
        cpu_rtf = total_synth_ms / max(total_audio_ms, 1e-6)

        c_chunk = next(c for c in chunks if raw[c.char_start : c.char_end] == "₹1,50,000")
        barge = engine.interrupt((c_chunk.sample_start + c_chunk.sample_end) // 2, duration_ms=90)
        barge_exact = raw[barge.last_heard_char_start : barge.last_heard_char_end] == "₹1,50,000"

        # 4s clean reference clip for native Voice-DNA compilation + V2V timing
        sr = 24_000
        t = np.arange(sr * 4, dtype=np.float32) / float(sr)
        env = np.zeros_like(t)
        env[int(0.2 * sr) : int(1.4 * sr)] = 1.0
        env[int(1.7 * sr) : int(2.8 * sr)] = 1.0
        env[int(3.0 * sr) : int(3.8 * sr)] = 1.0
        clip = (env * 0.35 * np.sin(2 * np.pi * 170.0 * t) + 0.002 * np.sin(2 * np.pi * 43.0 * t)).astype(np.float32)

        vdna_bytes, vdna_ms = engine.compile_vdna_native(clip, sample_rate=sr, consent=True, name="ci_donor")
        engine.set_vdna(vdna_bytes)
        _, v2v_ms = engine.v2v_convert_frame(clip[:480])

        marked = embed_watermark(clip[: sr * 2], 0x99887766, sample_rate=sr)
        wm_24k = verify_watermark(marked, 0x99887766, sample_rate=sr).detected
        wm_8k = verify_watermark(decode_mulaw_8k(encode_mulaw_8k(marked, sr)), 0x99887766, sample_rate=8_000).detected

        assert ttfa_ms <= 25.0
        assert cpu_rtf <= 0.03
        assert vdna_ms < 15.0
        assert v2v_ms <= 25.0
        assert barge_exact
        assert wm_24k and wm_8k

        return BenchmarkSummary(
            runtime_binary_bytes=runtime_bytes,
            frontend_bytes=len(frontend_blob),
            personas_bytes=personas_bytes,
            stage1_core_weights_bytes=len(core_blob),
            stage1_self_contained_bytes=stage1_self,
            stage2_cloner_bytes=len(cloner_blob),
            stage3_v2v_bytes=len(v2v_blob),
            tts_plus_cloner_bytes=tts_plus_cloner,
            tts_plus_v2v_bytes=tts_plus_v2v,
            full_bundle_bytes=full_bundle,
            ttfa_ms=round(ttfa_ms, 3),
            cpu_rtf=round(cpu_rtf, 5),
            vdna_compile_ms=round(vdna_ms, 3),
            v2v_frame_ms=round(v2v_ms, 3),
            barge_in_span_exact=barge_exact,
            watermark_24k_ok=wm_24k,
            watermark_8k_mulaw_ok=wm_8k,
        )
    finally:
        engine.close()


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Hinglish Micro Voice CI benchmark & license auditor")
    parser.add_argument("--ci", action="store_true", help="Run full byte-budget, latency, and watermark CI suite")
    parser.add_argument("--check-licenses", action="store_true", help="Audit project for zero-GPL commercial compliance")
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[2]
    if args.check_licenses:
        violations = audit_licenses(repo_root)
        if violations:
            for v in violations:
                print(f"LICENSE VIOLATION: {v}", file=sys.stderr)
            return 1
        print("License audit passed: zero GPL/LGPL/AGPL dependencies detected.")

    if args.ci or not args.check_licenses:
        summary = run_ci_benchmark()
        print(json.dumps(asdict(summary), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
