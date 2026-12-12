"""Physics-guided Harmonic-plus-Noise iSTFT 24 kHz neural vocoder."""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalConvNeXtBlock(nn.Module):
    """Lightweight depthwise-separable 1D ConvNeXt block with bounded lookahead for crisp phase."""

    def __init__(self, channels: int, kernel_size: int = 7, mult: int = 3, lookahead: int = 0) -> None:
        super().__init__()
        self.right_pad = max(0, min(lookahead, kernel_size - 1))
        self.left_pad = (kernel_size - 1) - self.right_pad
        self.dwconv = nn.Conv1d(channels, channels, kernel_size, groups=channels)
        self.norm = nn.LayerNorm(channels)
        self.pwconv1 = nn.Linear(channels, channels * mult)
        self.pwconv2 = nn.Linear(channels * mult, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        h = F.pad(x, (self.left_pad, self.right_pad))
        h = self.dwconv(h).transpose(1, 2)
        h = self.norm(h)
        h = self.pwconv2(F.gelu(self.pwconv1(h))).transpose(1, 2)
        return residual + h


class HarmonicISTFTVocoder(nn.Module):
    """Frequency-domain Harmonic-plus-Noise source-filter vocoder with analytic iSTFT.

    The harmonic excitation projection (`harmonic_source_proj`) and final STFT
    magnitude/phase projection (`final_stft_proj`) stay in FP16 during quantization
    to avoid metallic phase artifacts.
    """

    def __init__(
        self,
        latent_dim: int = 80,
        formant_dim: int = 64,
        channels: int = 192,
        num_blocks: int = 6,
        n_fft: int = 512,
        hop_length: int = 240,
        sample_rate: int = 24_000,
        n_harmonics: int = 8,
    ) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.sample_rate = sample_rate
        self.n_bins = n_fft // 2 + 1
        self.n_harmonics = n_harmonics

        self.in_proj = nn.Conv1d(latent_dim, channels, kernel_size=1)
        self.formant_film = nn.Linear(formant_dim, channels * 2)
        # Sensitive source-filter projection kept in FP16 by the mixed-precision packer.
        self.harmonic_source_proj = nn.Linear(n_harmonics + 2, channels)
        self.blocks = nn.ModuleList([CausalConvNeXtBlock(channels, kernel_size=7, mult=3, lookahead=2) for _ in range(num_blocks)])
        self.out_norm = nn.LayerNorm(channels)
        # Sensitive final STFT (log_mag, phase_cos, phase_sin) kept in FP16 by the packer.
        self.final_stft_proj = nn.Linear(channels, self.n_bins * 3)
        self.register_buffer("hann_window", torch.hann_window(n_fft), persistent=False)

    def _build_harmonic_excitation(
        self, f0_hz: torch.Tensor, energy: torch.Tensor
    ) -> torch.Tensor:
        """Synthesize explicit F0-driven periodic harmonic cues + aperiodic breath noise."""
        # f0_hz: (B, T), energy: (B, T)
        bsz, steps = f0_hz.shape
        device = f0_hz.device
        phase_base = 2.0 * math.pi * torch.cumsum(f0_hz.clamp(min=50.0, max=600.0), dim=1) * (
            self.hop_length / float(self.sample_rate)
        )
        harmonics = []
        for k in range(1, self.n_harmonics + 1):
            harmonics.append(torch.sin(phase_base * k) / float(k))
        # Aperiodic noise channel for natural human breathiness & fricatives
        noise = torch.randn(bsz, steps, device=device, dtype=f0_hz.dtype) * 0.05
        voiced_gate = (f0_hz > 55.0).to(f0_hz.dtype)
        feats = torch.stack(harmonics + [noise, energy * voiced_gate], dim=-1)
        return self.harmonic_source_proj(feats).transpose(1, 2)

    def forward(
        self,
        acoustic_latents: torch.Tensor,
        f0_hz: torch.Tensor,
        energy: torch.Tensor,
        formant_vec: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Reconstruct 24 kHz mono audio via frequency-domain iSTFT.

        Args:
            acoustic_latents: (B, T, latent_dim)
            f0_hz: (B, T) fundamental frequency contour in Hz
            energy: (B, T) frame energy envelope
            formant_vec: (B, formant_dim) speaker formant tilt from Voice-DNA
        Returns:
            waveform: (B, T * hop_length) float32 mono waveform in [-1, 1]
            spec_mag: (B, n_bins, T) predicted linear magnitude spectrum
        """
        h = self.in_proj(acoustic_latents.transpose(1, 2))
        gamma_beta = self.formant_film(formant_vec).unsqueeze(-1)
        gamma, beta = gamma_beta.chunk(2, dim=1)
        h = h * (1.0 + 0.1 * torch.tanh(gamma)) + 0.1 * beta
        h = h + self._build_harmonic_excitation(f0_hz, energy)

        for blk in self.blocks:
            h = blk(h)

        h = self.out_norm(h.transpose(1, 2))
        stft_raw = self.final_stft_proj(h).float()  # (B, T, n_bins * 3)
        log_mag, phase_x, phase_y = stft_raw.chunk(3, dim=-1)
        # Vocos-style exact unit-circle complex iSTFT parameterization (no +/-pi wrap discontinuity).
        mag = torch.exp(log_mag.clamp(min=-11.5, max=4.5)).transpose(1, 2)
        px = phase_x.transpose(1, 2)
        py = phase_y.transpose(1, 2)
        norm = torch.sqrt(px * px + py * py + 1e-6)
        spec = torch.complex(mag * (px / norm), mag * (py / norm))
        orig_frames = acoustic_latents.shape[1]
        # Ensure at least 3 STFT frames so center=True torch.istft never emits short-signal warnings.
        if spec.shape[-1] < 3:
            spec = F.pad(spec, (0, 3 - spec.shape[-1]), mode="replicate")
        target_len = max(self.hop_length, orig_frames * self.hop_length)
        wav = torch.istft(
            spec,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=self.hann_window.to(device=spec.device, dtype=torch.float32),
            center=True,
        )
        if wav.shape[-1] >= target_len:
            wav = wav[:, :target_len]
        else:
            wav = F.pad(wav, (0, target_len - wav.shape[-1]))
        wav = torch.clamp(wav, -1.0, 1.0)
        return wav, mag
