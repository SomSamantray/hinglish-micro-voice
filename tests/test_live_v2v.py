"""Tests for Stage 3 Snap-On Causal Live V2V Content Head."""

import numpy as np
import torch

from hmv.formats import (
    MAX_CORE_SELF_CONTAINED_BYTES,
    MAX_RUNTIME_BIN_BYTES,
    MAX_TTS_PLUS_V2V_BYTES,
    MAX_V2V_HEAD_BYTES,
    ModuleKind,
    make_builtin_personas,
)
from hmv.frontend import MixlingualG2P
from hmv.models import CoreLiveReflexTTS
from hmv.models.live_v2v import CausalLiveV2VHead
from hmv.quant import pack_module_to_hmv


def test_live_v2v_head_noise_stripping_and_budget() -> None:
    torch.manual_seed(11)
    core = CoreLiveReflexTTS().eval()
    v2v = CausalLiveV2VHead().eval()

    v2v_blob, _ = pack_module_to_hmv(v2v, ModuleKind.LIVE_V2V)
    assert len(v2v_blob) <= MAX_V2V_HEAD_BYTES, f"V2V head {len(v2v_blob)} exceeds {MAX_V2V_HEAD_BYTES}"

    core_blob, _ = pack_module_to_hmv(core, ModuleKind.CORE_TTS)
    g2p_blob = MixlingualG2P().pack_assets()
    personas_bytes = sum(len(v.to_bytes()) for v in make_builtin_personas().values())
    core_total = MAX_RUNTIME_BIN_BYTES + len(g2p_blob) + personas_bytes + len(core_blob)
    assert core_total <= MAX_CORE_SELF_CONTAINED_BYTES
    assert core_total + len(v2v_blob) <= MAX_TTS_PLUS_V2V_BYTES

    # Simulate noisy street/fan speech chunk + target enterprise Voice-DNA cartridge
    sr = 24_000
    t = np.arange(sr // 2, dtype=np.float32) / float(sr)
    rng = np.random.default_rng(7)
    noisy_speech = (0.3 * np.sin(2 * np.pi * 180.0 * t) + rng.normal(0.0, 0.12, size=t.size)).astype(np.float32)
    target = torch.from_numpy(make_builtin_personas()["vikram_corp"].as_vector()).unsqueeze(0)

    out_wav, noise_ratio = v2v.convert_stream_chunk(noisy_speech, target, core, sample_rate=sr)
    assert out_wav.size >= 512
    assert np.isfinite(out_wav).all()
    assert noise_ratio < 0.95  # Ambient stationary noise attenuated
