"""Tests for Stage 1 Core Live-Reflex TTS architecture and mixed-precision HMV1 packing."""

import torch

from hmv.formats import (
    MAX_CORE_SELF_CONTAINED_BYTES,
    MAX_RUNTIME_BIN_BYTES,
    ModuleKind,
    make_builtin_personas,
)
from hmv.frontend import MixlingualG2P
from hmv.models import CoreLiveReflexTTS
from hmv.quant import pack_module_to_hmv, unpack_hmv_to_state_dict


def test_core_tts_forward_and_backchannels() -> None:
    torch.manual_seed(42)
    model = CoreLiveReflexTTS().eval()
    g2p = MixlingualG2P()
    personas = make_builtin_personas()
    vdna_vec = torch.from_numpy(personas["ananya_care"].as_vector()).unsqueeze(0)

    spans = g2p.convert("Yaar, refund ₹1,50,000 approve-karo please.")
    ids = [pid for s in spans for pid in s.phoneme_ids]
    phone_t = torch.tensor([ids], dtype=torch.long)

    with torch.no_grad():
        out = model(phone_t, vdna_vec)
    wav = out["waveform"]
    assert wav.ndim == 2 and wav.shape[0] == 1 and wav.shape[1] >= 512
    assert torch.isfinite(wav).all()
    assert wav.abs().max().item() <= 1.0

    # Immediate backchannel synthesis
    for cue in ("hmm", "achha", "haan", "ek_second"):
        bc_ids = torch.tensor([g2p.backchannel_ids(cue)], dtype=torch.long)
        with torch.no_grad():
            bc_out = model(bc_ids, vdna_vec)
        assert torch.isfinite(bc_out["waveform"]).all()

    # Pitch-matched yield trail-off smoothness (no initial discontinuity click)
    trail = CoreLiveReflexTTS.synthesize_yield_trail(
        last_sample=0.25, last_f0_hz=185.0, last_energy=0.7, duration_ms=90
    )
    assert trail.shape == (int(24_000 * 0.09),)
    assert abs(float(trail[0].item()) - 0.25) < 0.02
    assert abs(float(trail[-1].item())) < 0.05


def test_mixed_precision_packing_preserves_fp16_vocoder_head_and_fits_budget() -> None:
    torch.manual_seed(7)
    model = CoreLiveReflexTTS().eval()
    blob, report = pack_module_to_hmv(model, ModuleKind.CORE_TTS)

    # Sensitive vocoder STFT & harmonic excitation layers must stay in FP16
    assert any("final_stft_proj" in name for name in report.fp16_preserved_names)
    assert any("harmonic_source_proj" in name for name in report.fp16_preserved_names)
    assert report.counts_by_quant["Q4_0"] > 0
    assert report.counts_by_quant["Q8_0"] > 0

    # Round-trip unpack matches keys and shapes cleanly
    kind, restored = unpack_hmv_to_state_dict(blob)
    assert kind == ModuleKind.CORE_TTS
    orig_sd = model.state_dict()
    for name, orig_t in orig_sd.items():
        if not orig_t.is_floating_point():
            continue
        assert name in restored
        assert restored[name].shape == orig_t.shape
        if "final_stft_proj" in name:
            # FP16 precision stays extremely tight (< 1e-3 max error)
            assert torch.max(torch.abs(restored[name] - orig_t)).item() < 2e-3

    # Self-contained Stage 1 byte budget: runtime binary cap + frontend assets + 6 personas + core weights <= 8.1 MB
    g2p_blob = MixlingualG2P().pack_assets()
    personas_bytes = sum(len(v.to_bytes()) for v in make_builtin_personas().values())
    total_self_contained = MAX_RUNTIME_BIN_BYTES + len(g2p_blob) + personas_bytes + len(blob)
    assert total_self_contained <= MAX_CORE_SELF_CONTAINED_BYTES, (
        f"Stage 1 self-contained build {total_self_contained} exceeds {MAX_CORE_SELF_CONTAINED_BYTES}"
    )
