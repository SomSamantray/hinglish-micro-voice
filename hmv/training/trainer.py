"""Resumable 3-stage single-GPU Google Colab T4 / L4 distillation & QAT trainer."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from hmv.formats import ModuleKind, make_builtin_personas
from hmv.models import CoreLiveReflexTTS
from hmv.models.aligner import MonotonicAligner
from hmv.models.discriminators import VocoderDiscriminatorSuite, discriminator_loss, generator_adv_and_fm_loss
from hmv.models.live_v2v import CausalLiveV2VHead
from hmv.models.voice_dna import SlimVoiceDNACloner
from hmv.quant import pack_module_to_hmv
from hmv.training.datasets import ShardStore


def _multi_res_stft_loss(pred_wav: torch.Tensor, target_wav: torch.Tensor) -> torch.Tensor:
    """Multi-resolution STFT spectral convergence + log-magnitude loss driving phase coherence."""
    pred_f32 = pred_wav.float()
    tgt_f32 = target_wav.float()
    min_len = min(pred_f32.shape[-1], tgt_f32.shape[-1])
    pred_f32 = pred_f32[:, :min_len]
    tgt_f32 = tgt_f32[:, :min_len]
    total = pred_f32.new_tensor(0.0)
    for n_fft, hop in ((256, 64), (512, 128), (1024, 256)):
        if min_len < n_fft:
            continue
        win = torch.hann_window(n_fft, device=pred_f32.device)
        p_spec = torch.stft(pred_f32, n_fft=n_fft, hop_length=hop, window=win, return_complex=True)
        t_spec = torch.stft(tgt_f32, n_fft=n_fft, hop_length=hop, window=win, return_complex=True)
        p_mag = torch.abs(p_spec) + 1e-5
        t_mag = torch.abs(t_spec) + 1e-5
        sc = torch.norm(t_mag - p_mag, p="fro") / (torch.norm(t_mag, p="fro") + 1e-5)
        log_l1 = F.l1_loss(torch.log(p_mag), torch.log(t_mag))
        total = total + sc + log_l1
    return total / 3.0


@dataclass
class ColabStageConfig:
    work_dir: Path
    gpu_profile: str = "L4"  # "T4" (16 GB fp16) or "L4" (24 GB bf16)
    batch_size: int = 8
    grad_accum_steps: int = 4
    lr: float = 2e-4
    checkpoint_every_steps: int = 50
    max_steps_per_stage: int = 1000

    @property
    def amp_dtype(self) -> torch.dtype:
        return torch.bfloat16 if self.gpu_profile.upper() == "L4" else torch.float16


class ResumableColabTrainer:
    """Executes Stage 1 (Multi-Speaker Core), Stage 2 (Voice-DNA Cloner), and Stage 3 (Live V2V).

    Freezes Stage 1 core weights before training Stages 2 and 3 so snap-on modules remain
    strictly compatible with shipped Stage 1 weights and built-in Voice-DNA cartridges.
    """

    def __init__(self, config: ColabStageConfig, device: Optional[str] = None) -> None:
        self.config = config
        self.work_dir = Path(config.work_dir)
        self.ckpt_dir = self.work_dir / "checkpoints"
        self.export_dir = self.work_dir / "exports"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.export_dir.mkdir(parents=True, exist_ok=True)
        self.shards = ShardStore(self.work_dir / "cache")

        if device is not None:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.core = CoreLiveReflexTTS().to(self.device)
        self.aligner = MonotonicAligner(
            d_model=self.core.config.d_model, n_mels=self.core.config.latent_dim
        ).to(self.device)
        self.disc = VocoderDiscriminatorSuite().to(self.device)
        self.cloner = SlimVoiceDNACloner().to(self.device)
        self.v2v = CausalLiveV2VHead().to(self.device)

    def _ckpt_path(self, stage: int) -> Path:
        return self.ckpt_dir / f"stage{stage}_latest.pt"

    def save_checkpoint(
        self,
        stage: int,
        step: int,
        module: nn.Module,
        optimizer: torch.optim.Optimizer,
        extra: Optional[Dict[str, object]] = None,
    ) -> Path:
        path = self._ckpt_path(stage)
        tmp = path.with_suffix(".pt.tmp")
        payload = {
            "stage": stage,
            "step": step,
            "model": module.state_dict(),
            "optimizer": optimizer.state_dict(),
            "extra": extra or {},
        }
        torch.save(payload, tmp)
        tmp.replace(path)
        return path

    def load_checkpoint(
        self, stage: int, module: nn.Module, optimizer: Optional[torch.optim.Optimizer] = None
    ) -> int:
        path = self._ckpt_path(stage)
        if not path.exists():
            return 0
        payload = torch.load(path, map_location=self.device)
        module.load_state_dict(payload["model"])
        if optimizer is not None and "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        return int(payload["step"])

    def freeze_stage1_core(self) -> None:
        self.core.eval()
        for p in self.core.parameters():
            p.requires_grad = False

    def train_stage1(self, steps: int = 2, log_every: int = 0) -> Dict[str, float]:
        """Stage 1: Multi-speaker Voice-DNA manifold + MAS Aligner + Flow Matching + HiFTNet GAN."""
        self.core.train()
        self.aligner.train()
        self.disc.train()
        opt = torch.optim.AdamW(
            list(self.core.parameters()) + list(self.aligner.parameters()),
            lr=self.config.lr,
            weight_decay=1e-2,
        )
        opt_d = torch.optim.AdamW(self.disc.parameters(), lr=self.config.lr * 0.5, betas=(0.8, 0.99))
        start_step = self.load_checkpoint(1, self.core, opt)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt,
            T_max=max(1, (steps + max(1, self.config.grad_accum_steps) - 1) // max(1, self.config.grad_accum_steps)),
            eta_min=self.config.lr * 0.1,
        )
        shard_ids = self.shards.list_shards()
        if not shard_ids:
            raise RuntimeError("No pre-extracted feature shards found for Stage 1 training")

        last_loss = 0.0
        use_amp = self.device.type == "cuda"
        opt.zero_grad(set_to_none=True)
        for idx, step in enumerate(range(start_step + 1, start_step + steps + 1), start=1):
            shard = self.shards.load_shard(shard_ids[(step - 1) % len(shard_ids)])
            phonemes = torch.from_numpy(shard["phoneme_ids"]).long().to(self.device)
            vdna = torch.from_numpy(shard["teacher_vdna"]).float().to(self.device)
            target_latents = torch.from_numpy(shard["target_latents"]).float().to(self.device)
            bsz, t_frames, _ = target_latents.shape

            if "frame_lens" in shard:
                frame_lens = torch.from_numpy(shard["frame_lens"]).long().to(self.device)
                frame_mask = (torch.arange(t_frames, device=self.device).unsqueeze(0) < frame_lens.unsqueeze(1)).float()
            else:
                frame_lens = torch.full((bsz,), t_frames, device=self.device, dtype=torch.long)
                frame_mask = torch.ones((bsz, t_frames), device=self.device)

            ph_lens = (
                torch.from_numpy(shard["phoneme_lens"]).long().to(self.device)
                if "phoneme_lens" in shard
                else torch.full((bsz,), phonemes.shape[1], device=self.device, dtype=torch.long)
            )
            ph_mask = (torch.arange(phonemes.shape[1], device=self.device).unsqueeze(0) < ph_lens.unsqueeze(1)).float()

            with torch.amp.autocast(device_type=self.device.type, dtype=self.config.amp_dtype, enabled=use_amp):
                enc, _, pred_log_dur = self.core.encode_phonemes_with_log_dur(phonemes, vdna)
                align_loss, mas_durs, soft_content = self.aligner(enc, target_latents, ph_lens, frame_lens)

                # Hard MAS-aligned content frames (falls back cleanly to soft_content if degenerate)
                hard_aligned = []
                for b in range(bsz):
                    l_b = max(1, int(ph_lens[b].item()))
                    d_b = mas_durs[b, :l_b]
                    if int(d_b.sum().item()) > 0:
                        rep = torch.repeat_interleave(enc[b, :l_b], d_b, dim=0)
                        if rep.shape[0] < t_frames:
                            rep = F.pad(rep, (0, 0, 0, t_frames - rep.shape[0]))
                        else:
                            rep = rep[:t_frames]
                        hard_aligned.append(rep)
                    else:
                        hard_aligned.append(soft_content[b])
                content = torch.stack(hard_aligned, dim=0)

                # Rectified Flow Matching over t ~ U(0, 1)
                z0 = torch.randn_like(target_latents) * 0.15
                t_sample = torch.rand(bsz, device=self.device)
                t_view = t_sample.view(bsz, 1, 1)
                z_t = (1.0 - t_view) * z0 + t_view * target_latents
                pred_vel, pred_f0, pred_en = self.core.meanflow.predict_velocity(
                    z_t, content, vdna, t_sample, torch.ones_like(t_sample)
                )
                target_vel = target_latents - z0

                target_f0 = (
                    torch.from_numpy(shard["target_f0"]).float().to(self.device)
                    if "target_f0" in shard
                    else torch.full_like(pred_f0, 165.0)
                )
                target_en = (
                    torch.from_numpy(shard["target_energy"]).float().to(self.device)
                    if "target_energy" in shard
                    else torch.full_like(pred_en, 0.30)
                )

                # Ground-truth mel teacher-forcing on vocoder for crisp phase/magnitude reconstruction
                formant_vec = vdna[:, 128:192]
                pred_wav, pred_mag = self.core.vocoder(target_latents, target_f0, target_en, formant_vec)

                mask_sum = frame_mask.sum().clamp(min=1.0)
                vel_loss = (((pred_vel - target_vel) ** 2).mean(dim=-1) * frame_mask).sum() / mask_sum
                f0_loss = ((((pred_f0 - target_f0) / 200.0) ** 2) * frame_mask).sum() / mask_sum
                en_loss = (((pred_en - target_en) ** 2) * frame_mask).sum() / mask_sum
                target_log_dur = torch.log1p(mas_durs.float().clamp(min=1.0))
                dur_loss = (((pred_log_dur - target_log_dur) ** 2) * ph_mask).sum() / ph_mask.sum().clamp(min=1.0)

                if "target_mag" in shard:
                    target_mag = torch.from_numpy(shard["target_mag"]).float().to(self.device)
                    m3 = frame_mask.unsqueeze(1)
                    voc_loss = (torch.abs(torch.log(pred_mag + 1e-4) - torch.log(target_mag + 1e-4)) * m3).sum() / (
                        m3.sum() * pred_mag.shape[1] + 1e-5
                    )
                else:
                    voc_loss = 0.05 * pred_mag.mean()

                adv_loss = pred_wav.new_tensor(0.0)
                if "target_wav" in shard:
                    target_wav = torch.from_numpy(shard["target_wav"]).float().to(self.device)
                    min_w = min(pred_wav.shape[-1], target_wav.shape[-1])
                    wav_mask = frame_mask.repeat_interleave(self.core.config.hop_length, dim=1)[:, :min_w]
                    pw = pred_wav[:, :min_w] * wav_mask
                    tw = target_wav[:, :min_w] * wav_mask
                    voc_loss = voc_loss + _multi_res_stft_loss(pw, tw)

                    if step > 50:
                        opt_d.zero_grad(set_to_none=True)
                        r_o, f_o, _, _ = self.disc(tw, pw.detach())
                        d_loss = discriminator_loss(r_o, f_o)
                        d_loss.backward()
                        opt_d.step()

                        _, f_o_g, r_fm, f_fm = self.disc(tw, pw)
                        g_adv, g_fm = generator_adv_and_fm_loss(f_o_g, r_fm, f_fm)
                        adv_loss = 0.5 * g_adv + 2.0 * g_fm

                loss = (
                    vel_loss
                    + 0.50 * align_loss
                    + 0.25 * dur_loss
                    + 0.10 * f0_loss
                    + 0.20 * en_loss
                    + 1.00 * voc_loss
                    + adv_loss
                ) / float(max(1, self.config.grad_accum_steps))

            loss.backward()
            if idx % max(1, self.config.grad_accum_steps) == 0 or idx == steps:
                torch.nn.utils.clip_grad_norm_(
                    list(self.core.parameters()) + list(self.aligner.parameters()), 1.0
                )
                opt.step()
                scheduler.step()
                opt.zero_grad(set_to_none=True)
            last_loss = float(loss.item() * max(1, self.config.grad_accum_steps))
            if log_every > 0 and (idx == 1 or idx % log_every == 0 or idx == steps):
                print(f"[stage1] step={step} ({idx}/{steps}) loss={last_loss:.4f} align={float(align_loss.item()):.3f}", flush=True)
            if step % max(1, self.config.checkpoint_every_steps) == 0:
                self.save_checkpoint(1, step, self.core, opt, {"loss": last_loss})

        self.save_checkpoint(1, start_step + steps, self.core, opt, {"loss": last_loss})
        return {"stage": 1.0, "step": float(start_step + steps), "loss": last_loss}

    def train_stage2(self, steps: int = 2, log_every: int = 0) -> Dict[str, float]:
        """Stage 2: Distill <= 1.1 MB Voice-DNA cloner against frozen Stage 1 manifold."""
        self.freeze_stage1_core()
        self.cloner.train()
        opt = torch.optim.AdamW(self.cloner.parameters(), lr=self.config.lr)
        start_step = self.load_checkpoint(2, self.cloner, opt)
        shard_ids = self.shards.list_shards()
        last_loss = 0.0
        use_amp = self.device.type == "cuda"

        for idx, step in enumerate(range(start_step + 1, start_step + steps + 1), start=1):
            shard = self.shards.load_shard(shard_ids[(step - 1) % len(shard_ids)])
            mel = torch.from_numpy(shard["ref_mel"]).float().to(self.device)
            if mel.shape[1] != self.cloner.n_mels:
                mel = F.interpolate(
                    mel.transpose(1, 2), size=self.cloner.n_mels, mode="linear", align_corners=False
                ).transpose(1, 2)
            teacher_vdna = torch.from_numpy(shard["teacher_vdna"]).float().to(self.device)
            accent_labels = torch.from_numpy(shard["accent_labels"]).long().to(self.device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=self.device.type, dtype=self.config.amp_dtype, enabled=use_amp):
                out = self.cloner(mel, grl_lambda=0.5)
                cos_loss = 1.0 - F.cosine_similarity(out["timbre"], teacher_vdna[:, :128], dim=-1).mean()
                vec_mse = F.mse_loss(out["vdna_vec"], teacher_vdna)
                adv_loss = F.cross_entropy(out["accent_logits"], accent_labels)
                loss = cos_loss + vec_mse + 0.1 * adv_loss
            loss.backward()
            opt.step()
            last_loss = float(loss.item())
            if log_every > 0 and (idx == 1 or idx % log_every == 0 or idx == steps):
                print(f"[stage2] step={step} ({idx}/{steps}) loss={last_loss:.4f}", flush=True)
            if step % max(1, self.config.checkpoint_every_steps) == 0:
                self.save_checkpoint(2, step, self.cloner, opt, {"loss": last_loss})

        self.save_checkpoint(2, start_step + steps, self.cloner, opt, {"loss": last_loss})
        return {"stage": 2.0, "step": float(start_step + steps), "loss": last_loss}

    def train_stage3(self, steps: int = 2, log_every: int = 0) -> Dict[str, float]:
        """Stage 3: Train <= 1.8 MB causal Live V2V head with noise aug against frozen Stage 1 core."""
        self.freeze_stage1_core()
        self.v2v.train()
        opt = torch.optim.AdamW(self.v2v.parameters(), lr=self.config.lr)
        start_step = self.load_checkpoint(3, self.v2v, opt)
        shard_ids = self.shards.list_shards()
        last_loss = 0.0
        use_amp = self.device.type == "cuda"

        for idx, step in enumerate(range(start_step + 1, start_step + steps + 1), start=1):
            shard = self.shards.load_shard(shard_ids[(step - 1) % len(shard_ids)])
            clean_mel = torch.from_numpy(shard["ref_mel"]).float().to(self.device)
            if clean_mel.shape[1] != self.v2v.n_mels:
                clean_mel = F.interpolate(
                    clean_mel.transpose(1, 2), size=self.v2v.n_mels, mode="linear", align_corners=False
                ).transpose(1, 2)
            noisy_mel = clean_mel + torch.randn_like(clean_mel) * 0.25
            phonemes = torch.from_numpy(shard["phoneme_ids"]).long().to(self.device)
            vdna = torch.from_numpy(shard["teacher_vdna"]).float().to(self.device)

            with torch.no_grad():
                enc, _ = self.core.encode_phonemes(phonemes, vdna)
                target_content = F.interpolate(
                    enc.transpose(1, 2), size=clean_mel.shape[2], mode="nearest"
                ).transpose(1, 2)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=self.device.type, dtype=self.config.amp_dtype, enabled=use_amp):
                out = self.v2v(noisy_mel)
                loss = F.mse_loss(out["content_frames"], target_content)
            loss.backward()
            opt.step()
            last_loss = float(loss.item())
            if log_every > 0 and (idx == 1 or idx % log_every == 0 or idx == steps):
                print(f"[stage3] step={step} ({idx}/{steps}) loss={last_loss:.4f}", flush=True)
            if step % max(1, self.config.checkpoint_every_steps) == 0:
                self.save_checkpoint(3, step, self.v2v, opt, {"loss": last_loss})

        self.save_checkpoint(3, start_step + steps, self.v2v, opt, {"loss": last_loss})
        return {"stage": 3.0, "step": float(start_step + steps), "loss": last_loss}

    def export_all_modules(self) -> Dict[str, Tuple[Path, int]]:
        """Quantize and export all three modular HMV1 artifacts, PyTorch weights, and personas."""
        exported: Dict[str, Tuple[Path, int]] = {}
        for key, mod, kind in (
            ("stage1_core", self.core, ModuleKind.CORE_TTS),
            ("stage2_cloner", self.cloner, ModuleKind.VOICE_CLONER),
            ("stage3_v2v", self.v2v, ModuleKind.LIVE_V2V),
        ):
            mod.eval()
            blob, _ = pack_module_to_hmv(mod, kind)
            out_path = self.export_dir / f"{key}.hmv"
            out_path.write_bytes(blob)
            torch.save(mod.state_dict(), self.export_dir / f"{key}.pt")
            exported[key] = (out_path, len(blob))

        personas_dir = self.export_dir / "personas"
        personas_dir.mkdir(exist_ok=True)
        for name, vdna in make_builtin_personas().items():
            (personas_dir / f"{name}.vdna").write_bytes(vdna.to_bytes())
        return exported
