"""Stage 1 Core Live-Reflex Speech Generator: ALBERT + 1-Step MeanFlow + HiFTNet."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from hmv.formats import VDNA_DIM_FORMANT, VDNA_DIM_PROSODY, VDNA_DIM_TIMBRE, VDNA_TOTAL_DIM
from hmv.frontend.g2p import PHONEME_VOCAB
from hmv.models.hiftnets import CausalConvNeXtBlock, HarmonicISTFTVocoder


MEL_MEAN = -4.5
MEL_STD = 3.5


@dataclass
class CoreTTSConfig:
    vocab_size: int = len(PHONEME_VOCAB)
    d_model: int = 256
    n_heads: int = 4
    albert_physical_layers: int = 2
    albert_virtual_passes: int = 6
    meanflow_blocks: int = 4
    latent_dim: int = 80
    vocoder_channels: int = 192
    vocoder_blocks: int = 6
    sample_rate: int = 24_000
    hop_length: int = 240  # 10 ms frame step at 24 kHz


def _sinusoidal_pos_encoding(seq_len: int, d_model: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    pos = torch.arange(seq_len, device=device, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, d_model, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / d_model))
    pe = torch.zeros(seq_len, d_model, device=device, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe.unsqueeze(0).to(dtype)


class CausalSharedALBERTLayer(nn.Module):
    """Weight-shared transformer block with local lookahead window for crisp syllable prosody."""

    def __init__(self, d_model: int, n_heads: int, ffn_mult: int = 4) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * ffn_mult),
            nn.GELU(),
            nn.Linear(d_model * ffn_mult, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.shape[1]
        # Allow 4-phoneme streaming lookahead (~1 word) so coarticulation & Hindi schwa timing work naturally.
        lookahead_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool), diagonal=5
        )
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, attn_mask=lookahead_mask, need_weights=False)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x


class OneStepMeanFlowHead(nn.Module):
    """Single-pass (1-NFE) variance-adapted acoustic mel generator.

    Predicts F0 and energy strictly from phoneme content + Voice-DNA (zero target leakage),
    adds pitch/energy embeddings back into the frame stream, and decodes normalized 80-bin
    log-mel spectrograms in a single deterministic pass.
    """

    def __init__(self, d_model: int, latent_dim: int, num_blocks: int = 4) -> None:
        super().__init__()
        self.cond_in = nn.Linear(d_model + latent_dim + 2, d_model)
        self.style_adaln = nn.Linear(VDNA_TOTAL_DIM, d_model * 2)
        # Dedicated variance predictors running purely on phoneme content + speaker style
        self.f0_net = nn.Sequential(
            CausalConvNeXtBlock(d_model, kernel_size=5, mult=2),
            nn.Conv1d(d_model, 1, kernel_size=1),
        )
        self.energy_net = nn.Sequential(
            CausalConvNeXtBlock(d_model, kernel_size=5, mult=2),
            nn.Conv1d(d_model, 1, kernel_size=1),
        )
        self.f0_emb = nn.Linear(1, d_model)
        self.energy_emb = nn.Linear(1, d_model)
        self.blocks = nn.ModuleList([CausalConvNeXtBlock(d_model, kernel_size=7, mult=3) for _ in range(num_blocks)])
        self.norm_out = nn.LayerNorm(d_model)
        self.velocity_out = nn.Linear(d_model, latent_dim)
        # Kept for backward compatibility with older checkpoints
        self.f0_head = nn.Linear(d_model, 1)
        self.energy_head = nn.Linear(d_model, 1)

    def predict_prosody(
        self, content_frames: torch.Tensor, vdna_vec: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict clean frame-rate F0 (Hz) and energy solely from content + speaker style."""
        gamma_beta = self.style_adaln(vdna_vec).unsqueeze(1)
        gamma, beta = gamma_beta.chunk(2, dim=-1)
        styled = content_frames * (1.0 + 0.1 * torch.tanh(gamma)) + 0.1 * beta
        styled_t = styled.transpose(1, 2)
        f0_hz = 80.0 + 260.0 * torch.sigmoid(self.f0_net(styled_t).squeeze(1))
        energy = F.softplus(self.energy_net(styled_t).squeeze(1)) + 0.05
        return styled, f0_hz, energy

    def decode_mel(
        self,
        styled_content: torch.Tensor,
        f0_hz: torch.Tensor,
        energy: torch.Tensor,
    ) -> torch.Tensor:
        """Single-pass deterministic 80-bin normalized log-mel decoding conditioned on F0 & energy."""
        f0_norm = ((f0_hz - 170.0) / 80.0).unsqueeze(-1)
        en_norm = energy.unsqueeze(-1)
        h = styled_content + self.f0_emb(f0_norm) + self.energy_emb(en_norm)
        h = h.transpose(1, 2)
        for blk in self.blocks:
            h = blk(h)
        h = self.norm_out(h.transpose(1, 2))
        return self.velocity_out(h)

    def predict_velocity(
        self,
        z_t: torch.Tensor,
        content_frames: torch.Tensor,
        vdna_vec: torch.Tensor,
        r: torch.Tensor,
        t: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Unified interface returning (predicted_mel_or_vel, f0_hz, energy) with zero target leakage."""
        styled, f0_hz, energy = self.predict_prosody(content_frames, vdna_vec)
        mel_pred = self.decode_mel(styled, f0_hz, energy)
        return mel_pred - z_t, f0_hz, energy

    def sample_one_step(
        self,
        content_frames: torch.Tensor,
        vdna_vec: torch.Tensor,
        noise_scale: float = 0.0,
        steps: int = 1,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single deterministic 1-NFE forward pass producing sharp normalized log-mel, F0, and energy."""
        styled, f0_hz, energy = self.predict_prosody(content_frames, vdna_vec)
        mel_pred = self.decode_mel(styled, f0_hz, energy)
        return mel_pred, f0_hz, energy


class CoreLiveReflexTTS(nn.Module):
    """Unified Stage 1 Core Generator shared by Hinglish TTS, Voice-DNA Cloning, and Live V2V."""

    def __init__(self, config: Optional[CoreTTSConfig] = None) -> None:
        super().__init__()
        self.config = config or CoreTTSConfig()
        c = self.config

        self.phoneme_emb = nn.Embedding(c.vocab_size, c.d_model)
        self.albert_layers = nn.ModuleList(
            [CausalSharedALBERTLayer(c.d_model, c.n_heads) for _ in range(c.albert_physical_layers)]
        )
        self.duration_head = nn.Sequential(
            nn.Linear(c.d_model + VDNA_DIM_PROSODY, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )
        # Shared frame-rate bottleneck frozen after Stage 1 so Stage 3 Live V2V snaps cleanly.
        self.content_bottleneck = nn.Linear(c.d_model, c.d_model)
        self.meanflow = OneStepMeanFlowHead(c.d_model, c.latent_dim, num_blocks=c.meanflow_blocks)
        self.vocoder = HarmonicISTFTVocoder(
            latent_dim=c.latent_dim,
            formant_dim=VDNA_DIM_FORMANT,
            channels=c.vocoder_channels,
            num_blocks=c.vocoder_blocks,
            hop_length=c.hop_length,
            sample_rate=c.sample_rate,
        )

    def encode_phonemes_with_log_dur(
        self, phoneme_ids: torch.Tensor, vdna_vec: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode phoneme IDs via weight-shared ALBERT layers with sinusoidal position encoding."""
        h = self.phoneme_emb(phoneme_ids) * math.sqrt(float(self.config.d_model))
        h = h + _sinusoidal_pos_encoding(h.shape[1], h.shape[2], h.device, h.dtype)
        for step in range(self.config.albert_virtual_passes):
            layer = self.albert_layers[step % self.config.albert_physical_layers]
            h = layer(h)
        prosody_vec = vdna_vec[:, VDNA_DIM_TIMBRE + VDNA_DIM_FORMANT :]
        p_exp = prosody_vec.unsqueeze(1).expand(-1, h.shape[1], -1)
        log_dur = F.softplus(self.duration_head(torch.cat([h, p_exp], dim=-1)).squeeze(-1))
        frames_per_phone = torch.clamp(torch.round(torch.expm1(log_dur)), min=2.0, max=24.0).long()
        return self.content_bottleneck(h), frames_per_phone, log_dur

    def encode_phonemes(
        self, phoneme_ids: torch.Tensor, vdna_vec: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode phoneme IDs via weight-shared ALBERT layers and predict frame durations."""
        enc, frames_per_phone, _ = self.encode_phonemes_with_log_dur(phoneme_ids, vdna_vec)
        return enc, frames_per_phone

    def synthesize_from_content_frames(
        self,
        content_frames: torch.Tensor,
        vdna_vec: torch.Tensor,
        f0_override: Optional[torch.Tensor] = None,
        energy_override: Optional[torch.Tensor] = None,
        noise_scale: float = 0.15,
        flow_steps: int = 4,
    ) -> Dict[str, torch.Tensor]:
        """Shared decoder path consumed by both Stage 1 TTS and Stage 3 Live V2V."""
        latents, f0_hz, energy = self.meanflow.sample_one_step(
            content_frames, vdna_vec, noise_scale=noise_scale, steps=flow_steps
        )
        if f0_override is not None:
            f0_hz = f0_override
        if energy_override is not None:
            energy = energy_override
        formant_vec = vdna_vec[:, VDNA_DIM_TIMBRE : VDNA_DIM_TIMBRE + VDNA_DIM_FORMANT]
        wav, mag = self.vocoder(latents, f0_hz, energy, formant_vec)
        return {
            "waveform": wav,
            "latents": latents,
            "f0_hz": f0_hz,
            "energy": energy,
            "spec_mag": mag,
        }

    def forward(
        self,
        phoneme_ids: torch.Tensor,
        vdna_vec: torch.Tensor,
        noise_scale: float = 0.15,
        flow_steps: int = 4,
    ) -> Dict[str, torch.Tensor]:
        """End-to-end Hinglish TTS synthesis."""
        enc, durations = self.encode_phonemes(phoneme_ids, vdna_vec)
        # Expand phoneme-level hidden states to frame-rate content sequence (batch item loop for ragged lengths)
        expanded = []
        max_frames = int(durations.sum(dim=1).max().item())
        for b in range(enc.shape[0]):
            rep = torch.repeat_interleave(enc[b], durations[b], dim=0)
            if rep.shape[0] < max_frames:
                rep = F.pad(rep, (0, 0, 0, max_frames - rep.shape[0]))
            expanded.append(rep)
        content_frames = torch.stack(expanded, dim=0)
        out = self.synthesize_from_content_frames(
            content_frames, vdna_vec, noise_scale=noise_scale, flow_steps=flow_steps
        )
        out["durations"] = durations
        return out

    @staticmethod
    def synthesize_yield_trail(
        last_sample: float,
        last_f0_hz: float,
        last_energy: float,
        duration_ms: int = 90,
        sample_rate: int = 24_000,
    ) -> torch.Tensor:
        """Render a 60-120 ms pitch-matched glottal decay + soft breath release on barge-in."""
        dur_clamped = max(60, min(120, int(duration_ms)))
        n = int(sample_rate * dur_clamped / 1000)
        t = torch.arange(n, dtype=torch.float32) / float(sample_rate)
        progress = t / max(t[-1].item(), 1e-6)
        # Natural downward pitch glide + exponential glottal amplitude decay + subtle breath exhale
        f0_glide = max(70.0, last_f0_hz) * (1.0 - 0.18 * progress)
        phase = 2.0 * math.pi * torch.cumsum(f0_glide, dim=0) / float(sample_rate)
        env = torch.exp(-5.0 * progress) * (1.0 - progress)
        glottal = torch.sin(phase) * 0.65 + 0.25 * torch.sin(2.0 * phase)
        breath = torch.randn(n) * 0.04 * torch.sin(math.pi * progress)
        amp = max(0.05, min(0.6, float(last_energy) * 0.25))
        trail = amp * env * glottal + breath
        # Anchor initial sample smoothly to last heard sample to prevent click discontinuity
        blend_len = min(48, n)
        blend = torch.linspace(1.0, 0.0, blend_len)
        trail[:blend_len] = trail[:blend_len] * (1.0 - blend) + float(last_sample) * blend
        return torch.clamp(trail, -1.0, 1.0)
