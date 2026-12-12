"""Stage 2 Snap-On Voice-DNA Cloner: <= 1.1 MB slim depthwise-separable ECAPA-TDNN."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from hmv.formats import VDNA_DIM_FORMANT, VDNA_DIM_PROSODY, VDNA_DIM_TIMBRE, VDNA_TOTAL_DIM


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lambd: float) -> torch.Tensor:
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> Tuple[torch.Tensor, None]:
        return -ctx.lambd * grad_output, None


class DepthwiseSEBlock(nn.Module):
    """Slim depthwise-separable 1D TDNN block with Squeeze-and-Excitation."""

    def __init__(self, channels: int, kernel_size: int = 5, dilation: int = 1) -> None:
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        self.dw = nn.Conv1d(
            channels, channels, kernel_size, padding=padding, dilation=dilation, groups=channels
        )
        self.pw = nn.Conv1d(channels, channels, kernel_size=1)
        self.norm = nn.GroupNorm(8, channels)
        self.se = nn.Sequential(
            nn.Linear(channels, channels // 4),
            nn.SiLU(),
            nn.Linear(channels // 4, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.norm(self.pw(self.dw(x))))
        w = self.se(h.mean(dim=-1)).unsqueeze(-1)
        return x + h * w


class SlimVoiceDNACloner(nn.Module):
    """Ultra-compact (<1.1 MB INT8) transcript-free 3-5s Voice-DNA compiler.

    Extracts disentangled physical vocal-tract timbre (128-d), harmonic formant tilt (64-d),
    and habitual pitch/pace cadence (64-d) aligned to the frozen Stage 1 Voice-DNA manifold.
    """

    def __init__(
        self,
        n_mels: int = 64,
        channels: int = 128,
        num_accent_classes: int = 3,
    ) -> None:
        super().__init__()
        self.n_mels = n_mels
        self.stem = nn.Sequential(
            nn.Conv1d(n_mels, channels, kernel_size=5, padding=2),
            nn.GroupNorm(8, channels),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList(
            [
                DepthwiseSEBlock(channels, kernel_size=5, dilation=1),
                DepthwiseSEBlock(channels, kernel_size=5, dilation=2),
                DepthwiseSEBlock(channels, kernel_size=5, dilation=3),
                DepthwiseSEBlock(channels, kernel_size=3, dilation=1),
            ]
        )
        # Attentive Statistics Pooling (mean + std across frames)
        self.asp_attn = nn.Sequential(
            nn.Conv1d(channels, channels // 2, kernel_size=1),
            nn.Tanh(),
            nn.Conv1d(channels // 2, channels, kernel_size=1),
        )
        pooled_dim = channels * 2
        self.timbre_proj = nn.Linear(pooled_dim, VDNA_DIM_TIMBRE)
        self.formant_proj = nn.Linear(pooled_dim, VDNA_DIM_FORMANT)
        self.prosody_proj = nn.Linear(pooled_dim, VDNA_DIM_PROSODY)
        # Adversarial language/accent classifier used during Colab Stage 2 distillation
        # to strip source-clip language accent from timbre embeddings.
        self.accent_head = nn.Linear(VDNA_DIM_TIMBRE, num_accent_classes)

    def forward(
        self, log_mel: torch.Tensor, grl_lambda: float = 0.0
    ) -> Dict[str, torch.Tensor]:
        """Compile frame-level log-mel features (B, n_mels, T) into Voice-DNA components."""
        h = self.stem(log_mel)
        for blk in self.blocks:
            h = blk(h)
        attn_w = torch.softmax(self.asp_attn(h), dim=-1)
        mean = torch.sum(h * attn_w, dim=-1)
        var = torch.sum(((h - mean.unsqueeze(-1)) ** 2) * attn_w, dim=-1)
        std = torch.sqrt(var.clamp(min=1e-6))
        pooled = torch.cat([mean, std], dim=-1)

        timbre = F.normalize(self.timbre_proj(pooled), dim=-1)
        formant = torch.tanh(self.formant_proj(pooled))
        prosody = torch.tanh(self.prosody_proj(pooled))
        vdna_vec = torch.cat([timbre, formant, prosody], dim=-1)

        out: Dict[str, torch.Tensor] = {
            "timbre": timbre,
            "formant": formant,
            "prosody": prosody,
            "vdna_vec": vdna_vec,
        }
        if grl_lambda > 0.0:
            rev = _GradReverse.apply(timbre, grl_lambda)
            out["accent_logits"] = self.accent_head(rev)
        return out


def compute_fast_log_mel(
    audio: np.ndarray,
    sample_rate: int = 24_000,
    n_mels: int = 64,
    n_fft: int = 512,
    hop_length: int = 240,
) -> np.ndarray:
    """Fast vectorized log-mel extraction for 3-5s CPU/edge Voice-DNA compilation."""
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if x.size < n_fft:
        x = np.pad(x, (0, n_fft - x.size))
    num_frames = 1 + (x.size - n_fft) // hop_length
    stride = x.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        x, shape=(num_frames, n_fft), strides=(hop_length * stride, stride)
    )
    win = np.hanning(n_fft).astype(np.float32)
    spec = np.abs(np.fft.rfft(frames * win[None, :], axis=1)) ** 2  # (T, n_bins)
    n_bins = spec.shape[1]

    # Simple triangular mel filterbank cached by (sample_rate, n_mels, n_bins)
    fb = _mel_filterbank(sample_rate, n_mels, n_bins)
    mel = np.maximum(spec @ fb.T, 1e-6)
    return np.log(mel).T.astype(np.float32)  # (n_mels, T)


_FB_CACHE: Dict[Tuple[int, int, int], np.ndarray] = {}


def _mel_filterbank(sample_rate: int, n_mels: int, n_bins: int) -> np.ndarray:
    key = (sample_rate, n_mels, n_bins)
    if key in _FB_CACHE:
        return _FB_CACHE[key]
    f_max = sample_rate / 2.0
    mel_min = 0.0
    mel_max = 2595.0 * np.log10(1.0 + f_max / 700.0)
    mels = np.linspace(mel_min, mel_max, n_mels + 2)
    hz = 700.0 * (10.0 ** (mels / 2595.0) - 1.0)
    bins = np.floor((2 * (n_bins - 1)) * hz / sample_rate).astype(int)
    fb = np.zeros((n_mels, n_bins), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center > left:
            fb[m - 1, left:center] = np.linspace(0.0, 1.0, center - left, endpoint=False)
        if right > center:
            fb[m - 1, center:right] = np.linspace(1.0, 0.0, right - center, endpoint=False)
    _FB_CACHE[key] = fb
    return fb
