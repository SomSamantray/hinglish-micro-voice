"""Training-only Multi-Period and Multi-Resolution Discriminators (HiFi-GAN / Vocos)."""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm


class PeriodDiscriminator(nn.Module):
    def __init__(self, period: int) -> None:
        super().__init__()
        self.period = period
        self.convs = nn.ModuleList(
            [
                weight_norm(nn.Conv2d(1, 32, (5, 1), (3, 1), padding=(2, 0))),
                weight_norm(nn.Conv2d(32, 128, (5, 1), (3, 1), padding=(2, 0))),
                weight_norm(nn.Conv2d(128, 256, (5, 1), (3, 1), padding=(2, 0))),
                weight_norm(nn.Conv2d(256, 512, (5, 1), (3, 1), padding=(2, 0))),
                weight_norm(nn.Conv2d(512, 512, (3, 1), (1, 1), padding=(1, 0))),
            ]
        )
        self.conv_post = weight_norm(nn.Conv2d(512, 1, (3, 1), (1, 1), padding=(1, 0)))

    def forward(self, wav: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        # wav: (B, T)
        b, t = wav.shape
        if t % self.period != 0:
            pad = self.period - (t % self.period)
            wav = F.pad(wav, (0, pad), mode="reflect")
            t = t + pad
        x = wav.view(b, 1, t // self.period, self.period)
        fmaps: List[torch.Tensor] = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
            fmaps.append(x)
        x = self.conv_post(x)
        fmaps.append(x)
        return torch.flatten(x, 1, -1), fmaps


class SpectralDiscriminator(nn.Module):
    def __init__(self, n_fft: int, hop_length: int) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)
        self.convs = nn.ModuleList(
            [
                weight_norm(nn.Conv2d(1, 32, (3, 9), padding=(1, 4))),
                weight_norm(nn.Conv2d(32, 32, (3, 9), stride=(1, 2), padding=(1, 4))),
                weight_norm(nn.Conv2d(32, 32, (3, 9), stride=(1, 2), padding=(1, 4))),
                weight_norm(nn.Conv2d(32, 32, (3, 9), stride=(1, 2), padding=(1, 4))),
                weight_norm(nn.Conv2d(32, 32, (3, 3), padding=(1, 1))),
            ]
        )
        self.conv_post = weight_norm(nn.Conv2d(32, 1, (3, 3), padding=(1, 1)))

    def forward(self, wav: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        spec = torch.stft(
            wav.float(),
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window=self.window.to(wav.device),
            return_complex=True,
        )
        x = torch.abs(spec).unsqueeze(1)  # (B, 1, F, T)
        fmaps: List[torch.Tensor] = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
            fmaps.append(x)
        x = self.conv_post(x)
        fmaps.append(x)
        return torch.flatten(x, 1, -1), fmaps


class VocoderDiscriminatorSuite(nn.Module):
    """Combined MPD (2,3,5,7,11) + MRD (512,1024,2048) for crisp natural human speech."""

    def __init__(self) -> None:
        super().__init__()
        self.mpd = nn.ModuleList([PeriodDiscriminator(p) for p in (2, 3, 5, 7, 11)])
        self.mrd = nn.ModuleList(
            [
                SpectralDiscriminator(512, 128),
                SpectralDiscriminator(1024, 256),
                SpectralDiscriminator(2048, 512),
            ]
        )

    def forward(
        self, real_wav: torch.Tensor, fake_wav: torch.Tensor
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[List[torch.Tensor]], List[List[torch.Tensor]]]:
        r_outs, f_outs, r_fmaps, f_fmaps = [], [], [], []
        for disc in (*self.mpd, *self.mrd):
            ro, rf = disc(real_wav)
            fo, ff = disc(fake_wav)
            r_outs.append(ro)
            f_outs.append(fo)
            r_fmaps.append(rf)
            f_fmaps.append(ff)
        return r_outs, f_outs, r_fmaps, f_fmaps


def discriminator_loss(real_outs: List[torch.Tensor], fake_outs: List[torch.Tensor]) -> torch.Tensor:
    loss = real_outs[0].new_tensor(0.0)
    for dr, df in zip(real_outs, fake_outs):
        loss = loss + torch.mean((1.0 - dr) ** 2) + torch.mean(df ** 2)
    return loss / float(len(real_outs))


def generator_adv_and_fm_loss(
    fake_outs: List[torch.Tensor],
    real_fmaps: List[List[torch.Tensor]],
    fake_fmaps: List[List[torch.Tensor]],
) -> Tuple[torch.Tensor, torch.Tensor]:
    adv = fake_outs[0].new_tensor(0.0)
    for df in fake_outs:
        adv = adv + torch.mean((1.0 - df) ** 2)
    adv = adv / float(len(fake_outs))

    fm = fake_outs[0].new_tensor(0.0)
    count = 0
    for rf_list, ff_list in zip(real_fmaps, fake_fmaps):
        for rf, ff in zip(rf_list, ff_list):
            fm = fm + F.l1_loss(ff, rf.detach())
            count += 1
    fm = fm / float(max(1, count))
    return adv, fm
