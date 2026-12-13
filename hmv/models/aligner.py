"""Training-only Monotonic Alignment Learning (RAD-TTS / FastPitch) for crisp phoneme timing."""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from numba import njit as _njit  # type: ignore
except ImportError:
    def _njit(fn):
        return fn


@_njit
def _viterbi_core(log_prob: np.ndarray) -> np.ndarray:
    t_len, l_len = log_prob.shape
    neg_inf = -1e9
    q = np.full((t_len, l_len), neg_inf, dtype=np.float64)
    q[0, 0] = log_prob[0, 0]
    for t in range(1, t_len):
        max_j = l_len - 1 if t >= l_len - 1 else t
        min_j = l_len - (t_len - t)
        if min_j < 0:
            min_j = 0
        for j in range(min_j, max_j + 1):
            stay = q[t - 1, j]
            step = q[t - 1, j - 1] if j > 0 else neg_inf
            q[t, j] = log_prob[t, j] + (stay if stay >= step else step)

    path = np.zeros(t_len, dtype=np.int64)
    j = l_len - 1
    path[t_len - 1] = j
    for t in range(t_len - 1, 0, -1):
        if j > 0 and q[t - 1, j - 1] > q[t - 1, j]:
            j -= 1
        path[t - 1] = j

    durations = np.zeros(l_len, dtype=np.int64)
    for t in range(t_len):
        durations[path[t]] += 1
    return durations


def _beta_binomial_prior(n_text: int, n_mel: int, scaling: float = 1.0) -> np.ndarray:
    """Diagonal Beta-Binomial log-prior encouraging monotonic left-to-right alignment."""
    x = np.arange(n_mel, dtype=np.float64)[:, None]  # (T, 1)
    y = np.arange(n_text, dtype=np.float64)[None, :]  # (1, L)
    # Smooth Gaussian-diagonal approximation in log-space (fast, numerically stable for any L, T)
    expected_y = (x / max(1.0, float(n_mel - 1))) * max(1.0, float(n_text - 1))
    sigma = max(2.0, scaling * float(n_text) * 0.18)
    log_prior = -0.5 * ((y - expected_y) / sigma) ** 2
    return log_prior.astype(np.float32)  # (T, L)


def viterbi_monotonic_path(log_prob: np.ndarray) -> np.ndarray:
    """Exact Viterbi monotonic alignment path returning integer durations per phoneme.

    Args:
        log_prob: (T, L) float32 log-likelihood matrix for one utterance.
    Returns:
        durations: (L,) int64 durations summing strictly to T.
    """
    t_len, l_len = log_prob.shape
    if l_len <= 0:
        return np.zeros((0,), dtype=np.int64)
    if l_len == 1:
        return np.array([t_len], dtype=np.int64)
    if t_len <= l_len:
        # More phonemes than frames: assign 1 frame to first t_len phonemes
        durs = np.zeros((l_len,), dtype=np.int64)
        durs[:t_len] = 1
        return durs

    return _viterbi_core(np.ascontiguousarray(log_prob, dtype=np.float64))


class MonotonicAligner(nn.Module):
    """Training-only acoustic-to-phoneme alignment network (never shipped in client .hmv)."""

    def __init__(self, d_model: int = 256, n_mels: int = 80, proj_dim: int = 80) -> None:
        super().__init__()
        self.key_proj = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(d_model, proj_dim, kernel_size=1),
        )
        self.query_proj = nn.Sequential(
            nn.Conv1d(n_mels, n_mels * 2, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(n_mels * 2, proj_dim, kernel_size=1),
        )
        self.temperature = 1.0 / math.sqrt(float(proj_dim))

    def forward(
        self,
        text_enc: torch.Tensor,
        mel_target: torch.Tensor,
        text_lens: torch.Tensor,
        mel_lens: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute soft alignment log-probs, Forward-Sum CTC loss, and hard Viterbi durations.

        Args:
            text_enc: (B, L, D)
            mel_target: (B, T, n_mels) normalized log-mel target
            text_lens: (B,) valid phoneme counts
            mel_lens: (B,) valid mel frame counts
        Returns:
            align_loss: scalar Forward-Sum + binarization alignment loss
            durations: (B, L) int64 exact monotonic durations per phoneme
            soft_aligned: (B, T, D) soft-attended text features (useful for early warmup)
        """
        bsz, l_max, _ = text_enc.shape
        t_max = mel_target.shape[1]
        device = text_enc.device

        keys = self.key_proj(text_enc.transpose(1, 2).float()).transpose(1, 2)      # (B, L, P)
        queries = self.query_proj(mel_target.transpose(1, 2).float()).transpose(1, 2)  # (B, T, P)

        # Layer-normalized cosine/L2 similarity with sharp temperature so MAS locks cleanly!
        keys = F.layer_norm(keys, (keys.shape[-1],))
        queries = F.layer_norm(queries, (queries.shape[-1],))
        dist = torch.cdist(queries, keys, p=2.0) ** 2 / float(keys.shape[-1])
        raw_logits = -2.5 * dist

        # Mask padded phoneme columns and add diagonal Beta-Binomial prior per utterance
        attn_logprob = torch.full((bsz, t_max, l_max), -1e4, device=device, dtype=torch.float32)
        durations = torch.zeros((bsz, l_max), device=device, dtype=torch.long)

        ctc_losses = []
        bin_losses = []
        for b in range(bsz):
            l_b = max(1, min(l_max, int(text_lens[b].item())))
            t_b = max(1, min(t_max, int(mel_lens[b].item())))
            prior = torch.from_numpy(_beta_binomial_prior(l_b, t_b, scaling=0.6)).to(device)
            logits_b = raw_logits[b, :t_b, :l_b] + prior
            lp_b = F.log_softmax(logits_b, dim=-1)  # (t_b, l_b)
            attn_logprob[b, :t_b, :l_b] = lp_b

            # Exact CUDA Forward-Sum monotonic loss via CTC with near-zero blank class 0
            if t_b >= l_b:
                blank_col = torch.full((t_b, 1), -1e4, device=device, dtype=torch.float32)
                ctc_lp = F.log_softmax(torch.cat([blank_col, logits_b], dim=-1), dim=-1).unsqueeze(1)
                targets = torch.arange(1, l_b + 1, device=device, dtype=torch.long).unsqueeze(0)
                loss_b = F.ctc_loss(
                    ctc_lp,
                    targets,
                    input_lengths=torch.tensor([t_b], device=device, dtype=torch.long),
                    target_lengths=torch.tensor([l_b], device=device, dtype=torch.long),
                    blank=0,
                    reduction="mean",
                    zero_infinity=True,
                )
                ctc_losses.append(loss_b)

            # Hard monotonic Viterbi path + Binarization loss sharpening soft attn onto Viterbi path
            with torch.no_grad():
                durs_np = viterbi_monotonic_path(lp_b.detach().cpu().numpy())
                durs_t = torch.from_numpy(durs_np).to(device)
                durations[b, :l_b] = durs_t
                hard_idx = torch.repeat_interleave(torch.arange(l_b, device=device), durs_t)[:t_b]
            if hard_idx.numel() == t_b:
                bin_losses.append(-lp_b[torch.arange(t_b, device=device), hard_idx].mean())

        ctc_loss = torch.stack(ctc_losses).mean() if ctc_losses else text_enc.new_tensor(0.0)
        bin_loss = torch.stack(bin_losses).mean() if bin_losses else text_enc.new_tensor(0.0)
        align_loss = ctc_loss + 0.5 * bin_loss
        soft_weights = torch.softmax(attn_logprob, dim=-1)  # (B, T, L)
        soft_aligned = torch.bmm(soft_weights.to(text_enc.dtype), text_enc)
        return align_loss, durations, soft_aligned
