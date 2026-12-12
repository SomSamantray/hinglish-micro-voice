"""End-to-end tests for compiled C++17 SIMD runtime, audible barge-in, Voice-DNA, and Live V2V."""

import numpy as np
import pytest
import torch

from hmv.formats import (
    MAX_CLONER_BYTES,
    MAX_CORE_SELF_CONTAINED_BYTES,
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
from hmv.safety import EnrollmentError


def _clean_4s_speech() -> np.ndarray:
    sr = 24_000
    n = sr * 4
    t = np.arange(n, dtype=np.float32) / float(sr)
    env = np.zeros(n, dtype=np.float32)
    env[int(0.2 * sr) : int(1.4 * sr)] = 1.0
    env[int(1.7 * sr) : int(2.8 * sr)] = 1.0
    env[int(3.0 * sr) : int(3.8 * sr)] = 1.0
    rng = np.random.default_rng(77)
    return (env * 0.35 * np.sin(2 * np.pi * 170.0 * t) + rng.normal(0.0, 0.002, size=n)).astype(np.float32)


def test_real_compiled_binary_and_all_modular_byte_budgets() -> None:
    engine = NativeVoiceEngine()
    try:
        runtime_bytes = engine.lib_path.stat().st_size
        assert runtime_bytes <= MAX_RUNTIME_BIN_BYTES, (
            f"Compiled runtime binary {runtime_bytes} bytes exceeds {MAX_RUNTIME_BIN_BYTES}"
        )

        core_blob, _ = pack_module_to_hmv(CoreLiveReflexTTS().eval(), ModuleKind.CORE_TTS)
        cloner_blob, _ = pack_module_to_hmv(SlimVoiceDNACloner().eval(), ModuleKind.VOICE_CLONER)
        v2v_blob, _ = pack_module_to_hmv(CausalLiveV2VHead().eval(), ModuleKind.LIVE_V2V)
        frontend_blob = MixlingualG2P().pack_assets()
        personas_bytes = sum(len(v.to_bytes()) for v in make_builtin_personas().values())

        core_total = runtime_bytes + len(frontend_blob) + personas_bytes + len(core_blob)
        assert core_total <= MAX_CORE_SELF_CONTAINED_BYTES
        assert len(cloner_blob) <= MAX_CLONER_BYTES
        assert len(v2v_blob) <= MAX_V2V_HEAD_BYTES
        assert core_total + len(cloner_blob) <= MAX_TTS_PLUS_CLONER_BYTES
        assert core_total + len(v2v_blob) <= MAX_TTS_PLUS_V2V_BYTES
        assert core_total + len(cloner_blob) + len(v2v_blob) <= MAX_FULL_BUNDLE_BYTES

        # Runtime loads all three packed binary containers cleanly
        engine.load_module_bytes(core_blob)
        engine.load_module_bytes(cloner_blob)
        engine.load_module_bytes(v2v_blob)
    finally:
        engine.close()


def test_streaming_ttfa_rtf_and_audible_barge_in_rollback() -> None:
    engine = NativeVoiceEngine()
    try:
        raw = "Yaar, Q3 ka refund ₹1,50,000 hai, jaldi approve-karo please kal meeting se pehle."
        chunks = engine.push_text_token(raw, flush=True)
        assert chunks

        # Verify TTFA <= 25 ms and RTF <= 0.03 on CPU
        assert chunks[0].ttfa_ms <= 25.0
        total_synth_ms = sum(c.ttfa_ms for c in chunks)
        total_audio_ms = (chunks[-1].sample_end / 24_000.0) * 1000.0
        rtf = total_synth_ms / max(total_audio_ms, 1e-6)
        assert rtf <= 0.03, f"CPU RTF {rtf:.4f} exceeded 0.03"

        # Locate the synthesized chunk corresponding to the expanded currency token ₹1,50,000
        currency_chunk = next(c for c in chunks if raw[c.char_start : c.char_end] == "₹1,50,000")
        # Simulate listener interrupting mid-way through ₹1,50,000 even though synthesis finished all words
        played_cursor = (currency_chunk.sample_start + currency_chunk.sample_end) // 2
        barge = engine.interrupt(played_sample_offset=played_cursor, duration_ms=90)

        assert raw[barge.last_heard_char_start : barge.last_heard_char_end] == "₹1,50,000"
        assert barge.yield_trail_24k.size == int(24_000 * 0.09)
        assert np.isfinite(barge.yield_trail_24k).all()
        # Smooth tail decay to near-silence at end of yield trail
        assert abs(float(barge.yield_trail_24k[-1])) < 0.05

        # Immediate backchannel synthesis within TTFA budget
        for cue in ("hmm", "achha", "haan", "ek_second"):
            bc_wav, bc_ms = engine.synthesize_backchannel(cue)
            assert bc_ms <= 25.0
            assert bc_wav.size > 1000
    finally:
        engine.close()


def test_native_voice_dna_cloning_and_live_v2v_latency_and_telephony_framing() -> None:
    engine = NativeVoiceEngine()
    try:
        clip = _clean_4s_speech()
        # Unconsented enrollment must fail cleanly
        with pytest.raises(EnrollmentError) as exc:
            engine.compile_vdna_native(clip, sample_rate=24_000, consent=False)
        assert exc.value.code == "CONSENT_REQUIRED"

        # Consented 4s enrollment compiles in < 15 ms into a <= 2 KB cartridge portable across C++ & Python
        vdna_bytes, compile_ms = engine.compile_vdna_native(
            clip, sample_rate=24_000, consent=True, name="यूज़र_" + "अ" * 25
        )
        assert compile_ms < 15.0, f"Voice-DNA compile took {compile_ms:.2f} ms (>= 15 ms)"
        assert len(vdna_bytes) <= 2048

        from hmv.formats import VoiceDNA
        from hmv.safety import decode_mulaw_8k, verify_watermark

        parsed_vdna = VoiceDNA.from_bytes(vdna_bytes)
        assert parsed_vdna.is_cloned and parsed_vdna.watermark_required
        engine.set_vdna(parsed_vdna)

        # C++-synthesized cloned speech must pass Python provenance watermark verification at 24 kHz and 8 kHz mu-law
        engine.reset_stream()
        cloned_chunks = engine.push_text_token(
            "Kal subah office aana hai, pakka na? Yaar refund approve-karo please.", flush=True
        )
        cloned_wav = np.concatenate([c.pcm_24k for c in cloned_chunks])
        assert verify_watermark(cloned_wav, parsed_vdna.watermark_key, sample_rate=24_000).detected
        cloned_8k = decode_mulaw_8k(engine.to_8k_mulaw(cloned_wav))
        assert verify_watermark(cloned_8k, parsed_vdna.watermark_key, sample_rate=8_000).detected

        # Live V2V 20 ms frame conversion executes within <= 25 ms and emits 16k PCM / 8k mu-law
        frame = clip[:480]  # 20 ms at 24 kHz
        out_frame, frame_ms = engine.v2v_convert_frame(frame)
        assert frame_ms <= 25.0
        assert out_frame.size == 480
        assert np.isfinite(out_frame).all()

        pcm_16k = engine.to_16k_pcm(out_frame)
        mulaw_8k = engine.to_8k_mulaw(out_frame)
        assert pcm_16k.size == 320
        assert len(mulaw_8k) == 160
    finally:
        engine.close()
