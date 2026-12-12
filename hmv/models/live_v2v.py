"""Stage 3 Snap-On Causal Live V2V Content Head (<= 1.8 MB)."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from hmv.models.core_tts import CoreLiveReflexTTS
from hmv.models.hiftnets import CausalConvNeXtBlock
from hmv.models.voice_dna import compute_fast_log_mel


class CausalLiveV2VHead(nn.Module):
    """Streaming causal audio content extractor feeding the frozen Stage 1 generator.

    Processes 20 ms streaming audio hops into speaker-independent content latents aligned
    to Stage 1's 256-d bottleneck while estimating denoised energy and whitened F0.
    """

    def __init__(
        self,
        n_mels: int = 64,
        channels: int = 192,
        out_dim: int = 256,
        num_blocks: int = 4,
    ) -> None:
        super().__init__()
        self.n_mels = n_mels
        self.channels = channels
        self.out_dim = out_dim
        self.in_conv = nn.Conv1d(n_mels, channels, kernel_size=1)
        # Learnable spectral noise-gate mask suppresses stationary fan/street ambient energy.
        self.noise_gate = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=3, padding=0, groups=channels),
            nn.Sigmoid(),
        )
        self.blocks = nn.ModuleList(
            [CausalConvNeXtBlock(channels, kernel_size=5, mult=3) for _ in range(num_blocks)]
        )
        self.norm = nn.LayerNorm(channels)
        self.content_proj = nn.Linear(channels, out_dim)
        self.f0_proj = nn.Linear(channels, 1)
        self.energy_proj = nn.Linear(channels, 1)

    def forward(self, log_mel: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Extract denoised content frames (B, T, 256), F0 (B, T), and energy (B, T)."""
        h = self.in_conv(log_mel)
        gate = self.noise_gate(F.pad(h, (2, 0)))
        h = h * gate
        for blk in self.blocks:
            h = blk(h)
        h = self.norm(h.transpose(1, 2))
        content = self.content_proj(h)
        f0_hz = 80.0 + 260.0 * torch.sigmoid(self.f0_proj(h).squeeze(-1))
        energy = F.softplus(self.energy_proj(h).squeeze(-1)) + 0.05
        return {"content_frames": content, "f0_hz": f0_hz, "energy": energy}

    @torch.no_grad()
    def convert_stream_chunk(
        self,
        audio_chunk: np.ndarray,
        target_vdna_vec: torch.Tensor,
        core_generator: CoreLiveReflexTTS,
        sample_rate: int = 24_000,
    ) -> Tuple[np.ndarray, float]:
        """Convert one live speech chunk into target Voice-DNA timbre through frozen Stage 1 core."""
        x = np.asarray(audio_chunk, dtype=np.float32).reshape(-1)
        # Simple causal spectral subtraction pre-gate for heavy stationary street/fan noise
        spec = np.fft.rfft(x)
        mag = np.abs(spec)
        noise_floor = np.percentile(mag, 20) * 1.15
        clean_mag = np.maximum(mag - noise_floor, 0.0)
        denoised = np.fft.irfft(clean_mag * np.exp(1j * np.angle(spec)), n=x.size).astype(np.float32)

        mel = compute_fast_log_mel(denoised, sample_rate=sample_rate, n_mels=self.n_mels)
        mel_t = torch.from_numpy(mel).unsqueeze(0)
        v2v_out = self.forward(mel_t)
        gen = core_generator.synthesize_from_content_frames(
            v2v_out["content_frames"],
            target_vdna_vec,
            f0_override=v2v_out["f0_hz"],
            energy_override=v2v_out["energy"],
            noise_scale=0.15,
        )
        wav = gen["waveform"].squeeze(0).cpu().numpy()
        noise_reduction_ratio = float(
            (np.sqrt(np.mean(denoised ** 2)) + 1e-8) / (np.sqrt(np.mean(x ** 2)) + 1e-8)
        )
        return wav, noise_reduction_ratio
