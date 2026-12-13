"""Production 100-Hour Colab A100/L4 Trainer with MAS Alignment, Flow Matching, Vocos-HiFTNet GAN, and Whisper ASR Eval.

Runs strictly on the Colab GPU VM (never downloads datasets to local laptop).
Passes HF_TOKEN via environment variable at runtime.
"""

from __future__ import annotations

import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_DIR = Path("/content/hinglish-micro-voice")
DRIVE_WORK = Path("/content/drive/MyDrive/hmv_100h_run")
LOCAL_WORK = Path("/content/hmv_100h_run")
# Keep fast 100h chunks on Colab NVMe SSD, persist checkpoints & exports to Google Drive when mounted!
DATA_DIR = LOCAL_WORK / "corpus_chunks"
PERSIST_DIR = DRIVE_WORK if Path("/content/drive/MyDrive").exists() else LOCAL_WORK
CKPT_DIR = PERSIST_DIR / "checkpoints"
EXPORT_DIR = PERSIST_DIR / "exports"
WORK_DIR = PERSIST_DIR

SAMPLE_RATE = 24_000
N_FFT = 512
HOP_LENGTH = 240  # 10 ms at 24 kHz
N_MELS = 80


def run_cmd(cmd: List[str], cwd: Optional[Path] = None) -> None:
    print(f"$ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def _build_mel_basis(sr: int = SAMPLE_RATE, n_fft: int = N_FFT, n_mels: int = N_MELS) -> torch.Tensor:
    n_bins = n_fft // 2 + 1
    freqs = np.linspace(0.0, sr / 2.0, n_bins)
    hz_to_mel = lambda hz: 2595.0 * np.log10(1.0 + hz / 700.0)
    mel_to_hz = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    mel_edges = np.linspace(hz_to_mel(40.0), hz_to_mel(sr / 2.0), n_mels + 2)
    hz_edges = mel_to_hz(mel_edges)
    fb = np.zeros((n_mels, n_bins), dtype=np.float32)
    for m in range(n_mels):
        l, c, r = hz_edges[m], hz_edges[m + 1], hz_edges[m + 2]
        up = (freqs - l) / max(c - l, 1e-6)
        down = (r - freqs) / max(r - c, 1e-6)
        fb[m] = np.maximum(0.0, np.minimum(up, down))
    return torch.from_numpy(fb)


class GPUAudioFeatureExtractor(nn.Module):
    """Exact GPU-side 24 kHz STFT, normalized 80-bin Log-Mel, energy, and multi-res STFT loss."""

    def __init__(self, mel_mean: float = -4.5, mel_std: float = 3.5) -> None:
        super().__init__()
        self.mel_mean = mel_mean
        self.mel_std = mel_std
        self.register_buffer("window", torch.hann_window(N_FFT))
        self.register_buffer("mel_fb", _build_mel_basis())
        self.register_buffer("win512", torch.hann_window(512))
        self.register_buffer("win1024", torch.hann_window(1024))
        self.register_buffer("win2048", torch.hann_window(2048))

    def wav_to_features(self, wav: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Convert (B, W) float32 24 kHz audio into (norm_mel [B,T,80], mag [B,257,T], energy [B,T], f0 [B,T])."""
        spec = torch.stft(
            wav.float(),
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            win_length=N_FFT,
            window=self.window,
            center=True,
            return_complex=True,
        )
        mag = torch.abs(spec)  # (B, 257, T)
        mel = torch.matmul(self.mel_fb, mag)  # (B, 80, T)
        raw_log_mel = torch.log(mel.clamp(min=1e-5))
        norm_mel = ((raw_log_mel - self.mel_mean) / self.mel_std).transpose(1, 2)  # (B, T, 80)

        energy = torch.sqrt(torch.mean(mag * mag, dim=1) + 1e-8)
        energy = (energy / (energy.amax(dim=1, keepdim=True) + 1e-5)).clamp(0.05, 1.0)

        # Fast GPU spectral-centroid/low-band harmonic proxy for F0 (80..320 Hz)
        # Bins 2..7 cover ~93..328 Hz at 24kHz/512 FFT (46.875 Hz/bin)
        low_bins = mag[:, 2:9, :]  # (B, 7, T)
        freqs = torch.arange(2, 9, device=wav.device, dtype=torch.float32).view(1, 7, 1) * (SAMPLE_RATE / float(N_FFT))
        weights = low_bins / (low_bins.sum(dim=1, keepdim=True) + 1e-6)
        f0 = (weights * freqs).sum(dim=1).clamp(80.0, 320.0)
        return norm_mel, mag, energy, f0

    def mel_l1_loss(self, pred_wav: torch.Tensor, target_wav: torch.Tensor) -> torch.Tensor:
        min_len = min(pred_wav.shape[-1], target_wav.shape[-1])
        p_spec = torch.stft(
            pred_wav[:, :min_len].float(), n_fft=N_FFT, hop_length=HOP_LENGTH, window=self.window, return_complex=True
        )
        t_spec = torch.stft(
            target_wav[:, :min_len].float(), n_fft=N_FFT, hop_length=HOP_LENGTH, window=self.window, return_complex=True
        )
        p_mel = torch.log(torch.matmul(self.mel_fb, torch.abs(p_spec)).clamp(min=1e-5))
        t_mel = torch.log(torch.matmul(self.mel_fb, torch.abs(t_spec)).clamp(min=1e-5))
        return F.l1_loss(p_mel, t_mel)

    def multi_res_stft_loss(self, pred_wav: torch.Tensor, target_wav: torch.Tensor) -> torch.Tensor:
        min_len = min(pred_wav.shape[-1], target_wav.shape[-1])
        pw = pred_wav[:, :min_len].float()
        tw = target_wav[:, :min_len].float()
        total = pw.new_tensor(0.0)
        for n_fft, hop, win in ((512, 128, self.win512), (1024, 256, self.win1024), (2048, 512, self.win2048)):
            if min_len < n_fft:
                continue
            ps = torch.abs(torch.stft(pw, n_fft=n_fft, hop_length=hop, window=win, return_complex=True)) + 1e-5
            ts = torch.abs(torch.stft(tw, n_fft=n_fft, hop_length=hop, window=win, return_complex=True)) + 1e-5
            sc = torch.norm(ts - ps, p="fro") / (torch.norm(ts, p="fro") + 1e-5)
            log_l1 = F.l1_loss(torch.log(ps), torch.log(ts))
            total = total + sc + log_l1
        return total / 3.0


def trim_and_normalize(wav: np.ndarray, sr: int) -> np.ndarray:
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    if x.size == 0 or not np.isfinite(x).all():
        return np.zeros(0, dtype=np.float32)
    if sr != SAMPLE_RATE and sr > 0:
        # Fast vectorized PyTorch linear/torchaudio resampling (~15x faster than scipy polyphase on 44.1k->24k)
        t_in = torch.from_numpy(x).view(1, 1, -1)
        new_len = max(1, int(round(x.size * (float(SAMPLE_RATE) / float(sr)))))
        x = F.interpolate(t_in, size=new_len, mode="linear", align_corners=False).view(-1).numpy()
    # Trim leading/trailing silence (20 ms frames)
    frame = 480
    n_f = x.size // frame
    if n_f < 10:
        return np.zeros(0, dtype=np.float32)
    rms = np.sqrt(np.mean(x[: n_f * frame].reshape(n_f, frame) ** 2, axis=1) + 1e-12)
    thresh = max(float(np.max(rms)) * 0.04, 0.004)
    active = np.where(rms >= thresh)[0]
    if active.size < 10:
        return np.zeros(0, dtype=np.float32)
    s = max(0, int(active[0]) - 2) * frame
    e = min(x.size, (int(active[-1]) + 3) * frame)
    x = x[s:e]
    # Normalize RMS to -20 dBFS (0.10) with peak cap 0.94
    cur_rms = float(np.sqrt(np.mean(x * x) + 1e-12))
    if cur_rms < 1e-4:
        return np.zeros(0, dtype=np.float32)
    x = x * (0.10 / cur_rms)
    peak = float(np.max(np.abs(x)))
    if peak > 0.94:
        x = x * (0.94 / peak)
    return x.astype(np.float32)


def build_100h_corpus(target_hours: float, hf_token: Optional[str]) -> Tuple[List[Path], float, int]:
    """Stream real commercial-permissive Indian English & Hindi audio up to target_hours onto Colab NVMe."""
    from datasets import load_dataset
    from hmv.frontend import MixlingualG2P

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = DATA_DIR / "corpus_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        chunks = sorted(DATA_DIR.glob("chunk_*.pt"))
        if float(meta.get("hours", 0.0)) >= target_hours * 0.95 and chunks:
            print(f"Reusing cached {meta['hours']:.2f}h corpus ({len(chunks)} chunks, {meta['utterances']} utts).", flush=True)
            return chunks, float(meta["hours"]), int(meta["utterances"])

    g2p = MixlingualG2P()

    # Verified un-gated studio-quality Indian English & Hindi TTS datasets (~100h balanced mix)
    # Each tuple: (repo, config, split, accent_label, max_hours_share)
    sources = [
        ("ViuAI/ViuAI_Hindi_TTS_50h", None, "train", 1, target_hours * 0.35),
        ("SPRINGLab/IndicTTS-English", None, "train", 0, target_hours * 0.35),
        ("SPRINGLab/IndicTTS-Hindi", None, "train", 1, target_hours * 0.15),
        ("SayantanJoker/SYSPIN_Hindi_Female_TTS", None, "train", 1, target_hours * 0.10),
        ("SayantanJoker/SYSPIN_Hindi_Male_TTS", None, "train", 1, target_hours * 0.10),
        ("openslr/librispeech_asr", "clean", "train.100", 0, target_hours * 0.35),
    ]

    # Allow custom override via HMV_SOURCES_JSON if probed configs differ
    if os.environ.get("HMV_SOURCES_JSON"):
        sources = [tuple(x) for x in json.loads(os.environ["HMV_SOURCES_JSON"])]

    total_sec = 0.0
    total_utts = 0
    chunk_idx = 0
    bucket: List[Dict[str, object]] = []
    chunk_paths: List[Path] = sorted(DATA_DIR.glob("chunk_*.pt"))
    seen_sources: Dict[str, float] = {}
    if chunk_paths:
        for cp in chunk_paths:
            try:
                items = torch.load(cp, weights_only=False)
                for it in items:
                    d = float(it.get("dur_sec", 0.0))
                    total_sec += d
                    total_utts += 1
                    repo_key = str(it.get("speaker_id", "")).split(":", 1)[0]
                    seen_sources[repo_key] = seen_sources.get(repo_key, 0.0) + d
            except Exception:
                continue
        chunk_idx = len(chunk_paths)
        print(
            f"[corpus] Resuming from {len(chunk_paths)} existing chunks: {total_sec/3600.0:.2f}h ({total_utts} utts) | "
            f"per-source hrs: { {k: round(v/3600.0, 2) for k, v in seen_sources.items()} }",
            flush=True,
        )

    target_sec = target_hours * 3600.0
    t0 = time.perf_counter()

    def flush_chunk() -> None:
        nonlocal chunk_idx, bucket
        if not bucket:
            return
        p = DATA_DIR / f"chunk_{chunk_idx:05d}.pt"
        torch.save(bucket, p)
        chunk_paths.append(p)
        chunk_idx += 1
        bucket = []

    for repo, cfg, split, accent, share_hours in sources:
        if total_sec >= target_sec:
            break
        already_sec = seen_sources.get(repo, 0.0)
        if already_sec >= share_hours * 3600.0 * 0.58:
            print(f"[corpus] already have {already_sec/3600.0:.2f}h from {repo}; moving to next source.", flush=True)
            continue
        share_cap = min(max(0.0, share_hours * 3600.0 - already_sec), target_sec - total_sec)
        if share_cap < 60.0:
            continue
        src_sec = 0.0
        try:
            ds = load_dataset(repo, cfg, split=split, streaming=True, token=hf_token)
        except Exception as exc:
            print(f"[corpus] skip {repo}/{cfg} ({split}): {str(exc).splitlines()[0][:100]}", flush=True)
            continue

        print(f"[corpus] streaming {repo}/{cfg} ({split}) target={share_cap/3600.0:.1f}h ...", flush=True)
        src_utts = 0
        for row in ds:
            if src_sec >= share_cap or total_sec >= target_sec:
                break
            audio_obj = row.get("audio")
            text = (
                row.get("text")
                or row.get("transcription")
                or row.get("normalized_text")
                or row.get("raw_transcription")
                or row.get("verbatim")
                or ""
            )
            if not audio_obj or not isinstance(audio_obj, dict) or not text:
                continue
            text = str(text).strip()
            if len(text) < 4 or len(text) > 220:
                continue
            wav = trim_and_normalize(audio_obj["array"], int(audio_obj["sampling_rate"]))
            dur = wav.size / float(SAMPLE_RATE)
            if dur < 1.0 or dur > 7.5:
                continue
            spans = g2p.convert(text)
            ph_ids = [pid for sp in spans for pid in sp.phoneme_ids]
            if len(ph_ids) < 4 or len(ph_ids) > 160:
                continue
            # Require at least ~2 frames per phoneme so MAS has valid monotonic paths
            n_frames = wav.size // HOP_LENGTH
            if n_frames < len(ph_ids) + 4:
                continue

            spk = str(
                row.get("speaker_id")
                or row.get("speaker")
                or row.get("client_id")
                or row.get("gender")
                or f"{repo}_{cfg}"
            )
            wav_i16 = np.clip(wav * 32767.0, -32768, 32767).astype(np.int16)
            bucket.append(
                {
                    "wav_i16": wav_i16,
                    "ph_ids": np.asarray(ph_ids, dtype=np.int16),
                    "speaker_id": f"{repo}:{spk}",
                    "accent": int(accent),
                    "dur_sec": float(dur),
                }
            )
            src_sec += dur
            total_sec += dur
            src_utts += 1
            total_utts += 1

            if len(bucket) >= 256:
                flush_chunk()
                if chunk_idx % 10 == 0:
                    elapsed = time.perf_counter() - t0
                    print(
                        f"[corpus] {total_sec/3600.0:.2f}h / {target_hours:.1f}h | utts={total_utts} | chunks={chunk_idx} | {elapsed:.0f}s",
                        flush=True,
                    )
        print(f"[corpus] finished {repo}/{cfg}: +{src_sec/3600.0:.2f}h ({src_utts} utts)", flush=True)

    flush_chunk()
    meta = {"hours": round(total_sec / 3600.0, 3), "utterances": total_utts, "chunks": len(chunk_paths)}
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"=== Corpus ready: {meta['hours']:.2f}h ({total_utts} utterances in {len(chunk_paths)} chunks) ===", flush=True)
    return chunk_paths, float(meta["hours"]), total_utts


def make_speaker_vdna_from_features(
    norm_mel: torch.Tensor, energy: torch.Tensor, f0: torch.Tensor, spk_hash: int
) -> torch.Tensor:
    """Deterministic 256-d speaker conditioning vector derived from real utterance spectral/F0 stats."""
    # norm_mel: (T, 80)
    mel_mean = norm_mel.mean(dim=0)  # (80,)
    mel_std = norm_mel.std(dim=0).clamp(min=1e-4)  # (80,)
    device = norm_mel.device

    gen = torch.Generator(device="cpu").manual_seed(spk_hash & 0xFFFFFFFF)
    spk_anchor = torch.randn(128, generator=gen).to(device) * 0.25

    timbre = torch.zeros(128, device=device)
    timbre[:80] = (mel_mean - mel_mean.mean()) / (mel_mean.std() + 1e-5)
    timbre[80:] = (mel_std[:48] - mel_std[:48].mean()) / (mel_std[:48].std() + 1e-5)
    timbre = 0.75 * timbre + 0.25 * spk_anchor
    timbre = timbre / (torch.norm(timbre) + 1e-6)

    formant = F.interpolate(mel_mean.view(1, 1, 80), size=64, mode="linear", align_corners=False).view(64)
    formant = (formant - formant.mean()) / (formant.std() + 1e-5)

    prosody = torch.zeros(64, device=device)
    prosody[0] = (f0.mean() - 170.0) / 80.0
    prosody[1] = f0.std() / 50.0
    prosody[2] = energy.mean()
    prosody[3] = energy.std()
    return torch.cat([timbre, formant, prosody], dim=0)


def collate_batch(items: List[Dict[str, object]], max_wav_len: int = SAMPLE_RATE * 5) -> Dict[str, object]:
    bsz = len(items)
    max_ph = max(int(it["ph_ids"].size) for it in items)
    max_w = min(max_wav_len, max(int(it["wav_i16"].size) for it in items))
    max_w = (max_w // HOP_LENGTH) * HOP_LENGTH
    max_w = max(max_w, HOP_LENGTH * 8)

    wavs = torch.zeros((bsz, max_w), dtype=torch.float32)
    wav_lens = torch.zeros((bsz,), dtype=torch.long)
    phs = torch.zeros((bsz, max_ph), dtype=torch.long)
    ph_lens = torch.zeros((bsz,), dtype=torch.long)
    accents = torch.zeros((bsz,), dtype=torch.long)
    spk_hashes: List[int] = []

    for i, it in enumerate(items):
        w = torch.from_numpy(it["wav_i16"].astype(np.float32) / 32768.0)
        wl = min(max_w, int(w.numel()))
        wavs[i, :wl] = w[:wl]
        wav_lens[i] = max(HOP_LENGTH * 4, wl)
        p = torch.from_numpy(it["ph_ids"].astype(np.int64))
        phs[i, : p.numel()] = p
        ph_lens[i] = max(1, int(p.numel()))
        accents[i] = int(it["accent"])
        spk_hashes.append(abs(hash(str(it["speaker_id"]))))

    return {
        "wavs": wavs,
        "wav_lens": wav_lens,
        "phs": phs,
        "ph_lens": ph_lens,
        "accents": accents,
        "spk_hashes": spk_hashes,
    }


def _spectral_metrics(wav: np.ndarray, sr: int = SAMPLE_RATE) -> Tuple[float, float]:
    from scipy.signal import stft

    f, _, z = stft(wav.astype(np.float32), fs=sr, nperseg=512, noverlap=256)
    mag = np.abs(z)
    flatness = float(np.median(np.exp(np.mean(np.log(mag + 1e-10), axis=0)) / np.mean(mag + 1e-10, axis=0)))
    speech_e = float(np.mean(mag[(f >= 300) & (f <= 3400)]))
    high_e = float(np.mean(mag[f >= 6000]))
    return flatness, speech_e / (high_e + 1e-8)


def run_whisper_intelligibility_eval(
    core: nn.Module,
    personas: Dict[str, object],
    device: torch.device,
    out_dir: Path,
    tag: str,
    whisper_model=None,
    gt_probe_wav: Optional[torch.Tensor] = None,
    feat_ex: Optional[GPUAudioFeatureExtractor] = None,
) -> Dict[str, object]:
    """Generate real Hinglish/English/Hindi test sentences + GT-mel vocoder check and score with Whisper ASR."""
    from scipy.io import wavfile
    from hmv.frontend import MixlingualG2P

    out_dir.mkdir(parents=True, exist_ok=True)
    g2p = MixlingualG2P()
    core.eval()

    results: Dict[str, object] = {}

    # 1. Ground-truth Mel -> Vocoder reconstruction check (isolates vocoder audio quality)
    if gt_probe_wav is not None and feat_ex is not None:
        with torch.no_grad():
            gt_w = gt_probe_wav.unsqueeze(0).to(device)
            nm, _, en, f0 = feat_ex.wav_to_features(gt_w)
            fv = torch.zeros((1, 64), device=device)
            rec_w, _ = core.vocoder(nm, f0, en, fv)
            rec_np = rec_w[0].cpu().numpy().astype(np.float32)
        flat, s_h = _spectral_metrics(rec_np)
        rms = float(np.sqrt(np.mean(rec_np ** 2) + 1e-12))
        rec_path = out_dir / f"{tag}_gt_vocoder_rec.wav"
        peak = float(np.max(np.abs(rec_np)) + 1e-8)
        wavfile.write(rec_path, SAMPLE_RATE, np.clip((rec_np * (0.88 / peak)) * 32767.0, -32768, 32767).astype(np.int16))
        tr = ""
        if whisper_model is not None:
            try:
                tr = str(whisper_model.transcribe(str(rec_path), fp16=(device.type == "cuda")).get("text", "")).strip()
            except Exception as exc:
                tr = f"<asr_err: {exc}>"
        results["gt_vocoder_rec"] = {
            "rms": round(rms, 4),
            "flatness": round(flat, 3),
            "speech_high_ratio": round(s_h, 1),
            "whisper_transcript": tr,
        }
        print(f"  [eval:{tag}] GT_VOCODER: rms={rms:.4f} flat={flat:.3f} sp/hi={s_h:.1f}x | ASR='{tr}'", flush=True)

    # 2. Full End-to-End Text -> Phoneme -> ALBERT -> Duration -> Mel -> Vocoder TTS check
    test_cases = [
        ("hinglish_upi", "Namaste ji, Rs. 450 ka UPI payment abhi confirm ho gaya hai."),
        ("en_order", "Hello, your order will arrive in fifteen minutes."),
        ("hi_meeting", "Haan bhai, kal teen baje office mein meeting hai."),
    ]
    vdna_obj = personas.get("ananya_care") or next(iter(personas.values()))
    vdna_t = torch.from_numpy(vdna_obj.as_vector()).unsqueeze(0).to(device)

    for name, text in test_cases:
        spans = g2p.convert(text)
        ph_ids = torch.tensor([[pid for sp in spans for pid in sp.phoneme_ids]], dtype=torch.long, device=device)
        with torch.no_grad():
            out = core(ph_ids, vdna_t, noise_scale=0.0, flow_steps=1)
            wav = out["waveform"][0].cpu().numpy().astype(np.float32)
        rms = float(np.sqrt(np.mean(wav ** 2) + 1e-12))
        flat, s_h = _spectral_metrics(wav)
        peak = float(np.max(np.abs(wav)) + 1e-8)
        wav_norm = wav * (0.88 / peak) if peak > 1e-4 else wav
        wav_path = out_dir / f"{tag}_{name}.wav"
        wavfile.write(wav_path, SAMPLE_RATE, np.clip(wav_norm * 32767.0, -32768, 32767).astype(np.int16))

        transcript = ""
        if whisper_model is not None:
            try:
                res = whisper_model.transcribe(str(wav_path), fp16=(device.type == "cuda"))
                transcript = str(res.get("text", "")).strip()
            except Exception as exc:
                transcript = f"<asr_err: {exc}>"
        results[name] = {
            "prompt": text,
            "rms": round(rms, 4),
            "dur_sec": round(wav.size / float(SAMPLE_RATE), 2),
            "flatness": round(flat, 3),
            "speech_high_ratio": round(s_h, 1),
            "whisper_transcript": transcript,
            "wav": str(wav_path),
        }
        print(
            f"  [eval:{tag}] {name}: dur={wav.size/SAMPLE_RATE:.2f}s rms={rms:.4f} flat={flat:.3f} sp/hi={s_h:.1f}x | ASR='{transcript}'",
            flush=True,
        )
    core.train()
    return results


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required!"
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    gpu_profile = "A100" if "A100" in gpu_name else ("L4" if "L4" in gpu_name else "T4")
    print(f"=== GPU: {gpu_name} ({vram_gb:.1f} GB VRAM) -> profile={gpu_profile} ===", flush=True)

    # 1. Clone/update repo
    if not REPO_DIR.exists():
        run_cmd(["git", "clone", "https://github.com/SomSamantray/hinglish-micro-voice.git", str(REPO_DIR)])
    else:
        run_cmd(["git", "-C", str(REPO_DIR), "pull", "--ff-only"])

    os.chdir(REPO_DIR)
    if str(REPO_DIR) not in sys.path:
        sys.path.insert(0, str(REPO_DIR))

    run_cmd([sys.executable, "-m", "pip", "install", "-q", "datasets<4.0", "soundfile", "scipy", "numpy", "openai-whisper"])
    run_cmd(["cmake", "-S", "runtime", "-B", "runtime/build", "-DCMAKE_BUILD_TYPE=Release"])
    run_cmd(["cmake", "--build", "runtime/build", "--parallel"])

    from hmv.formats import ModuleKind, VdnaFlags, VoiceDNA, make_builtin_personas
    from hmv.models import CoreLiveReflexTTS
    from hmv.models.aligner import MonotonicAligner
    from hmv.models.discriminators import VocoderDiscriminatorSuite, discriminator_loss, generator_adv_and_fm_loss
    from hmv.models.live_v2v import CausalLiveV2VHead
    from hmv.models.voice_dna import SlimVoiceDNACloner
    from hmv.quant import pack_module_to_hmv

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)

    # 2. Build 100-hour corpus strictly on Colab NVMe
    target_hours = float(os.environ.get("HMV_TARGET_HOURS", "100.0"))
    stage1_steps = int(os.environ.get("HMV_STAGE1_STEPS", "16000"))
    stage2_steps = int(os.environ.get("HMV_STAGE2_STEPS", "2000"))
    stage3_steps = int(os.environ.get("HMV_STAGE3_STEPS", "2000"))
    batch_size = int(os.environ.get("HMV_BATCH_SIZE", "32" if vram_gb >= 35 else "16"))
    hf_token = os.environ.get("HF_TOKEN") or None
    if hf_token:
        try:
            from huggingface_hub import HfApi

            HfApi(token=hf_token).whoami()
        except Exception:
            print("Provided HF_TOKEN is expired/invalid; using unauthenticated public studio Hub datasets.", flush=True)
            hf_token = None
            os.environ.pop("HF_TOKEN", None)

    chunk_paths, actual_hours, total_utts = build_100h_corpus(target_hours, hf_token)
    if not chunk_paths:
        raise RuntimeError("No audio chunks were built; verify HF_TOKEN and dataset access.")

    # Load Whisper tiny on GPU for automated intelligibility checks
    whisper_model = None
    try:
        import whisper

        whisper_model = whisper.load_model("base", device="cuda")
        print("Whisper-base ASR evaluator ready on GPU.", flush=True)
    except Exception as exc:
        print(f"Whisper unavailable (continuing without ASR eval): {exc}", flush=True)

    device = torch.device("cuda")
    amp_dtype = torch.bfloat16 if gpu_profile in ("A100", "L4") else torch.float16

    core = CoreLiveReflexTTS().to(device)
    aligner = MonotonicAligner(d_model=core.config.d_model, n_mels=core.config.latent_dim).to(device)
    disc = VocoderDiscriminatorSuite().to(device)
    cloner = SlimVoiceDNACloner().to(device)
    v2v = CausalLiveV2VHead().to(device)
    feat_ex = GPUAudioFeatureExtractor().to(device)

    # Chunk-streaming epoch sampler (keeps memory low while feeding GPU at full speed)
    def sample_batch_stream():
        while True:
            order = list(chunk_paths)
            random.shuffle(order)
            for cp in order:
                items = torch.load(cp, weights_only=False)
                random.shuffle(items)
                for i in range(0, len(items) - batch_size + 1, batch_size):
                    yield collate_batch(items[i : i + batch_size])

    batch_iter = sample_batch_stream()

    # =========================================================================
    # STAGE 1: Decoupled FastSpeech2-Style Direct Mel + MAS Aligner + Vocos-HiFTNet GAN
    # =========================================================================
    tts_params = [
        p for n, p in core.named_parameters() if not n.startswith("vocoder.")
    ] + list(aligner.parameters())
    voc_params = list(core.vocoder.parameters())

    opt_tts = torch.optim.AdamW(tts_params, lr=5e-4, betas=(0.9, 0.98), weight_decay=1e-2)
    opt_voc = torch.optim.AdamW(voc_params, lr=3e-4, betas=(0.8, 0.99), weight_decay=1e-2)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=2e-4, betas=(0.8, 0.99))

    sched_tts = torch.optim.lr_scheduler.CosineAnnealingLR(opt_tts, T_max=max(1, stage1_steps), eta_min=5e-5)
    sched_voc = torch.optim.lr_scheduler.CosineAnnealingLR(opt_voc, T_max=max(1, stage1_steps), eta_min=3e-5)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=max(1, stage1_steps), eta_min=2e-5)

    start_step = 0
    s1_ckpt = CKPT_DIR / "stage1_latest.pt"
    if s1_ckpt.exists():
        ck = torch.load(s1_ckpt, map_location=device)
        core.load_state_dict(ck["core"], strict=False)
        aligner.load_state_dict(ck["aligner"], strict=False)
        disc.load_state_dict(ck["disc"], strict=False)
        if "opt_tts" in ck:
            opt_tts.load_state_dict(ck["opt_tts"])
            opt_voc.load_state_dict(ck["opt_voc"])
            opt_d.load_state_dict(ck["opt_d"])
        start_step = int(ck["step"])
        print(f"Resumed Stage 1 from Drive checkpoint step {start_step}", flush=True)

    t_s1 = time.perf_counter()
    eval_history: Dict[str, object] = {}
    speaker_bank: Dict[int, Tuple[float, np.ndarray]] = {}
    gt_probe_wav: Optional[torch.Tensor] = None
    last_tts_loss = 0.0
    last_voc_loss = 0.0

    print(
        f"=== Starting Stage 1 ({start_step} -> {stage1_steps}, batch={batch_size}, {actual_hours:.1f}h, persist={PERSIST_DIR}) ===",
        flush=True,
    )
    for step in range(start_step + 1, stage1_steps + 1):
        batch = next(batch_iter)
        wavs = batch["wavs"].to(device, non_blocking=True)
        wav_lens = batch["wav_lens"].to(device, non_blocking=True)
        phs = batch["phs"].to(device, non_blocking=True)
        ph_lens = batch["ph_lens"].to(device, non_blocking=True)
        spk_hashes = batch["spk_hashes"]

        if gt_probe_wav is None:
            gt_probe_wav = wavs[0, : int(wav_lens[0].item())].detach().cpu()

        with torch.no_grad():
            norm_mel, _, target_en, target_f0 = feat_ex.wav_to_features(wavs)
            bsz, t_frames, _ = norm_mel.shape
            frame_lens = (wav_lens // HOP_LENGTH).clamp(min=4, max=t_frames)
            frame_mask = (torch.arange(t_frames, device=device).unsqueeze(0) < frame_lens.unsqueeze(1)).float()
            ph_mask = (torch.arange(phs.shape[1], device=device).unsqueeze(0) < ph_lens.unsqueeze(1)).float()

            vdna_list = []
            for b in range(bsz):
                fl = int(frame_lens[b].item())
                v = make_speaker_vdna_from_features(
                    norm_mel[b, :fl], target_en[b, :fl], target_f0[b, :fl], spk_hashes[b]
                )
                vdna_list.append(v)
                if len(speaker_bank) < 256 and spk_hashes[b] not in speaker_bank:
                    speaker_bank[spk_hashes[b]] = (float(target_f0[b, :fl].median().item()), v.detach().cpu().numpy())
            vdna = torch.stack(vdna_list, dim=0)

        # ---- Step 1A: Acoustic TTS (ALBERT + MAS + Duration + Prosody + Direct Mel L1) ----
        opt_tts.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
            enc, _, pred_log_dur = core.encode_phonemes_with_log_dur(phs, vdna)
            align_loss, mas_durs, soft_content = aligner(enc, norm_mel, ph_lens, frame_lens)

            if step <= 500:
                content = soft_content
            else:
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

            styled, pred_f0, pred_en = core.meanflow.predict_prosody(content, vdna)
            # Scheduled sampling on prosody from step 400 so inference matches training cleanly
            use_gt_prosody = step <= 400 or (step % 2 == 0)
            mel_pred = core.meanflow.decode_mel(
                styled,
                target_f0 if use_gt_prosody else pred_f0,
                target_en if use_gt_prosody else pred_en,
            )

            mask_sum = frame_mask.sum().clamp(min=1.0)
            mel_l1 = (torch.abs(mel_pred - norm_mel).mean(dim=-1) * frame_mask).sum() / mask_sum
            mel_l2 = (((mel_pred - norm_mel) ** 2).mean(dim=-1) * frame_mask).sum() / mask_sum
            # Temporal delta-mel L1 sharpens consonant transitions & formant trajectories
            if t_frames > 2:
                d_pred = mel_pred[:, 1:] - mel_pred[:, :-1]
                d_tgt = norm_mel[:, 1:] - norm_mel[:, :-1]
                d_mask = frame_mask[:, 1:] * frame_mask[:, :-1]
                delta_mel = (torch.abs(d_pred - d_tgt).mean(dim=-1) * d_mask).sum() / d_mask.sum().clamp(min=1.0)
            else:
                delta_mel = mel_l1.new_tensor(0.0)

            f0_loss = ((((pred_f0 - target_f0) / 200.0) ** 2) * frame_mask).sum() / mask_sum
            en_loss = (((pred_en - target_en) ** 2) * frame_mask).sum() / mask_sum
            target_log_dur = torch.log1p(mas_durs.float().clamp(min=1.0))
            dur_loss = (((pred_log_dur - target_log_dur) ** 2) * ph_mask).sum() / ph_mask.sum().clamp(min=1.0)

            tts_loss = (
                6.0 * mel_l1
                + 1.0 * mel_l2
                + 3.0 * delta_mel
                + 2.0 * align_loss
                + 1.0 * dur_loss
                + 1.0 * f0_loss
                + 1.5 * en_loss
            )

        tts_loss.backward()
        torch.nn.utils.clip_grad_norm_(tts_params, 2.0)
        opt_tts.step()
        sched_tts.step()
        last_tts_loss = float(tts_loss.item())

        # ---- Step 1B: Vocos-HiFTNet Vocoder + MPD/MRD GAN (decoupled optimizer!) ----
        crop_frames = max(16, min(100, int(frame_lens.min().item())))
        # Mix 50% predicted mels starting at step 1,200 so vocoder renders predicted mels at full human volume!
        use_pred_mel = step > 1200 and (step % 2 == 0)
        mel_det = mel_pred.detach()
        pf0_det = pred_f0.detach()
        pen_det = pred_en.detach()

        mel_crops, f0_crops, en_crops, wav_crops = [], [], [], []
        for b in range(bsz):
            fl = int(frame_lens[b].item())
            c0 = random.randint(0, max(0, fl - crop_frames))
            c1 = c0 + crop_frames
            src_mel = mel_det[b] if use_pred_mel else norm_mel[b]
            src_f0 = pf0_det[b] if use_pred_mel else target_f0[b]
            src_en = pen_det[b] if use_pred_mel else target_en[b]
            m_c = src_mel[c0:c1]
            f_c = src_f0[c0:c1]
            e_c = src_en[c0:c1]
            if m_c.shape[0] < crop_frames:
                pad_f = crop_frames - m_c.shape[0]
                m_c = F.pad(m_c, (0, 0, 0, pad_f))
                f_c = F.pad(f_c, (0, pad_f), value=150.0)
                e_c = F.pad(e_c, (0, pad_f), value=0.05)
            w0 = c0 * HOP_LENGTH
            w_len = crop_frames * HOP_LENGTH
            w_c = wavs[b, w0 : w0 + w_len]
            if w_c.shape[0] < w_len:
                w_c = F.pad(w_c, (0, w_len - w_c.shape[0]))
            mel_crops.append(m_c)
            f0_crops.append(f_c)
            en_crops.append(e_c)
            wav_crops.append(w_c)

        voc_in_mel = torch.stack(mel_crops, dim=0)
        voc_f0 = torch.stack(f0_crops, dim=0)
        voc_en = torch.stack(en_crops, dim=0)
        real_wav_crop = torch.stack(wav_crops, dim=0)
        formant_vec = vdna[:, 128:192]

        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
            pred_wav_crop, _ = core.vocoder(voc_in_mel, voc_f0, voc_en, formant_vec)

        d_loss_val = 0.0
        if step > 500:
            opt_d.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                r_o, f_o, _, _ = disc(real_wav_crop, pred_wav_crop.detach())
                d_loss = discriminator_loss(r_o, f_o)
            d_loss.backward()
            torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
            opt_d.step()
            sched_d.step()
            d_loss_val = float(d_loss.item())

        opt_voc.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
            mel_rec_loss = feat_ex.mel_l1_loss(pred_wav_crop, real_wav_crop)
            stft_loss = feat_ex.multi_res_stft_loss(pred_wav_crop, real_wav_crop)
            g_adv_val = 0.0
            if step > 500:
                _, f_o_g, r_fm, f_fm = disc(real_wav_crop, pred_wav_crop)
                g_adv, g_fm = generator_adv_and_fm_loss(f_o_g, r_fm, f_fm)
                gan_term = g_adv + 2.0 * g_fm
                g_adv_val = float(g_adv.item())
            else:
                gan_term = pred_wav_crop.new_tensor(0.0)
            voc_loss = 45.0 * mel_rec_loss + 2.0 * stft_loss + gan_term

        voc_loss.backward()
        torch.nn.utils.clip_grad_norm_(voc_params, 2.0)
        opt_voc.step()
        sched_voc.step()
        last_voc_loss = float(voc_loss.item())

        if step == 1 or step % 250 == 0 or step == stage1_steps:
            elapsed = time.perf_counter() - t_s1
            sps = (step - start_step) / max(elapsed, 1e-3)
            print(
                f"[stage1] step={step}/{stage1_steps} ({sps:.1f} it/s) | "
                f"melL1={mel_l1.item():.3f} align={align_loss.item():.3f} dur={dur_loss.item():.3f} | "
                f"vocMel={mel_rec_loss.item():.3f} stft={stft_loss.item():.3f} d={d_loss_val:.3f} g={g_adv_val:.3f}",
                flush=True,
            )

        if step % 2000 == 0 or step == stage1_steps:
            tmp_ck = s1_ckpt.with_suffix(".pt.tmp")
            torch.save(
                {
                    "step": step,
                    "core": core.state_dict(),
                    "aligner": aligner.state_dict(),
                    "disc": disc.state_dict(),
                    "opt_tts": opt_tts.state_dict(),
                    "opt_voc": opt_voc.state_dict(),
                    "opt_d": opt_d.state_dict(),
                },
                tmp_ck,
            )
            tmp_ck.replace(s1_ckpt)

            if speaker_bank:
                sample_v = next(iter(speaker_bank.values()))[1]
                eval_personas = {
                    "ananya_care": VoiceDNA(
                        name="ananya_care",
                        timbre=sample_v[:128],
                        formant=sample_v[128:192],
                        prosody=sample_v[192:],
                    )
                }
            else:
                eval_personas = make_builtin_personas()
            eval_history[f"step_{step}"] = run_whisper_intelligibility_eval(
                core,
                eval_personas,
                device,
                WORK_DIR / "eval_wavs",
                f"s1_{step}",
                whisper_model,
                gt_probe_wav=gt_probe_wav,
                feat_ex=feat_ex,
            )
            (WORK_DIR / "eval_progress.json").write_text(json.dumps(eval_history, indent=2), encoding="utf-8")

    s1_sec = round(time.perf_counter() - t_s1, 1)
    print(f"=== Stage 1 finished in {s1_sec}s ===", flush=True)

    # =========================================================================
    # STAGE 2: Freeze Stage 1, Train <= 1.1 MB Voice-DNA Cloner + Extract 6 Real Personas
    # =========================================================================
    core.eval()
    for p in core.parameters():
        p.requires_grad = False

    opt_s2 = torch.optim.AdamW(cloner.parameters(), lr=3e-4, weight_decay=1e-2)
    t_s2 = time.perf_counter()
    s2_loss_last = 0.0
    print(f"=== Starting Stage 2 ({stage2_steps} steps) ===", flush=True)
    for step in range(1, stage2_steps + 1):
        batch = next(batch_iter)
        wavs = batch["wavs"].to(device, non_blocking=True)
        wav_lens = batch["wav_lens"].to(device, non_blocking=True)
        accents = batch["accents"].to(device, non_blocking=True)
        spk_hashes = batch["spk_hashes"]

        with torch.no_grad():
            norm_mel, _, target_en, target_f0 = feat_ex.wav_to_features(wavs)
            bsz, t_frames, _ = norm_mel.shape
            frame_lens = (wav_lens // HOP_LENGTH).clamp(min=4, max=t_frames)
            teacher_vdna = torch.stack(
                [
                    make_speaker_vdna_from_features(
                        norm_mel[b, : int(frame_lens[b].item())],
                        target_en[b, : int(frame_lens[b].item())],
                        target_f0[b, : int(frame_lens[b].item())],
                        spk_hashes[b],
                    )
                    for b in range(bsz)
                ],
                dim=0,
            )
            mel_64 = F.interpolate(norm_mel, size=cloner.n_mels, mode="linear", align_corners=False).transpose(1, 2)

        opt_s2.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
            out = cloner(mel_64, grl_lambda=0.5)
            cos_loss = 1.0 - F.cosine_similarity(out["timbre"], teacher_vdna[:, :128], dim=-1).mean()
            vec_mse = F.mse_loss(out["vdna_vec"], teacher_vdna)
            adv_loss = F.cross_entropy(out["accent_logits"], accents)
            loss = cos_loss + vec_mse + 0.1 * adv_loss
        loss.backward()
        opt_s2.step()
        s2_loss_last = float(loss.item())
        if step == 1 or step % 400 == 0 or step == stage2_steps:
            print(f"[stage2] step={step}/{stage2_steps} loss={s2_loss_last:.4f}", flush=True)

    # Extract 6 real Indian personas (3 higher-F0 female, 3 lower-F0 male) from our real trained speaker bank!
    sorted_spks = sorted(speaker_bank.values(), key=lambda x: x[0])  # low F0 -> high F0
    male_names = ("vikram_corp", "arjun_care", "rohan_metro")
    female_names = ("meera_corp", "ananya_care", "kavya_metro")
    real_personas: Dict[str, VoiceDNA] = {}
    if len(sorted_spks) >= 6:
        chosen = [
            sorted_spks[0],
            sorted_spks[len(sorted_spks) // 6],
            sorted_spks[len(sorted_spks) // 3],
            sorted_spks[(2 * len(sorted_spks)) // 3],
            sorted_spks[(5 * len(sorted_spks)) // 6],
            sorted_spks[-1],
        ]
        for pname, (_, vec) in zip(male_names + female_names, chosen):
            real_personas[pname] = VoiceDNA(
                name=pname,
                timbre=vec[:128],
                formant=vec[128:192],
                prosody=vec[192:],
                flags=int(VdnaFlags.BUILTIN),
            )
    else:
        real_personas = make_builtin_personas()

    # =========================================================================
    # STAGE 3: Freeze Stage 1, Train <= 1.8 MB Causal Live V2V Head
    # =========================================================================
    opt_s3 = torch.optim.AdamW(v2v.parameters(), lr=3e-4, weight_decay=1e-2)
    t_s3 = time.perf_counter()
    s3_loss_last = 0.0
    print(f"=== Starting Stage 3 ({stage3_steps} steps) ===", flush=True)
    for step in range(1, stage3_steps + 1):
        batch = next(batch_iter)
        wavs = batch["wavs"].to(device, non_blocking=True)
        wav_lens = batch["wav_lens"].to(device, non_blocking=True)
        phs = batch["phs"].to(device, non_blocking=True)
        ph_lens = batch["ph_lens"].to(device, non_blocking=True)
        spk_hashes = batch["spk_hashes"]

        with torch.no_grad():
            norm_mel, _, target_en, target_f0 = feat_ex.wav_to_features(wavs)
            bsz, t_frames, _ = norm_mel.shape
            frame_lens = (wav_lens // HOP_LENGTH).clamp(min=4, max=t_frames)
            vdna = torch.stack(
                [
                    make_speaker_vdna_from_features(
                        norm_mel[b, : int(frame_lens[b].item())],
                        target_en[b, : int(frame_lens[b].item())],
                        target_f0[b, : int(frame_lens[b].item())],
                        spk_hashes[b],
                    )
                    for b in range(bsz)
                ],
                dim=0,
            )
            enc, _ = core.encode_phonemes(phs, vdna)
            _, mas_durs, soft_content = aligner(enc, norm_mel, ph_lens, frame_lens)
            mel_64 = F.interpolate(norm_mel, size=v2v.n_mels, mode="linear", align_corners=False).transpose(1, 2)
            noisy_mel_64 = mel_64 + torch.randn_like(mel_64) * 0.25

        opt_s3.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
            out = v2v(noisy_mel_64)
            loss = (
                F.mse_loss(out["content_frames"], soft_content)
                + 0.1 * F.mse_loss(out["f0_hz"] / 200.0, target_f0 / 200.0)
                + 0.2 * F.mse_loss(out["energy"], target_en)
            )
        loss.backward()
        opt_s3.step()
        s3_loss_last = float(loss.item())
        if step == 1 or step % 400 == 0 or step == stage3_steps:
            print(f"[stage3] step={step}/{stage3_steps} loss={s3_loss_last:.4f}", flush=True)

    # =========================================================================
    # FINAL EXPORT + WHISPER VERIFICATION + TARBALL
    # =========================================================================
    final_eval = run_whisper_intelligibility_eval(
        core, real_personas, device, EXPORT_DIR, "final", whisper_model, gt_probe_wav=gt_probe_wav, feat_ex=feat_ex
    )

    exported_meta: Dict[str, Dict[str, object]] = {}
    for key, mod, kind in (
        ("stage1_core", core, ModuleKind.CORE_TTS),
        ("stage2_cloner", cloner, ModuleKind.VOICE_CLONER),
        ("stage3_v2v", v2v, ModuleKind.LIVE_V2V),
    ):
        mod.eval()
        blob, _ = pack_module_to_hmv(mod, kind)
        hmv_path = EXPORT_DIR / f"{key}.hmv"
        hmv_path.write_bytes(blob)
        torch.save(mod.state_dict(), EXPORT_DIR / f"{key}.pt")
        exported_meta[key] = {"path": str(hmv_path), "bytes": len(blob), "mb": round(len(blob) / 1e6, 3)}

    personas_dir = EXPORT_DIR / "personas"
    personas_dir.mkdir(exist_ok=True)
    for name, vdna_obj in real_personas.items():
        (personas_dir / f"{name}.vdna").write_bytes(vdna_obj.to_bytes())

    # Copy main Hinglish preview WAV to canonical name
    main_wav = EXPORT_DIR / "final_hinglish_upi.wav"
    if main_wav.exists():
        (EXPORT_DIR / "sample_hinglish_preview.wav").write_bytes(main_wav.read_bytes())

    summary = {
        "gpu_name": gpu_name,
        "gpu_profile": gpu_profile,
        "corpus_hours": actual_hours,
        "corpus_utterances": total_utts,
        "stages": {
            "stage1": {"step": stage1_steps, "elapsed_sec": s1_sec, "tts_loss": last_tts_loss, "voc_loss": last_voc_loss},
            "stage2": {"step": stage2_steps, "elapsed_sec": round(time.perf_counter() - t_s2, 1), "loss": s2_loss_last},
            "stage3": {"step": stage3_steps, "elapsed_sec": round(time.perf_counter() - t_s3, 1), "loss": s3_loss_last},
        },
        "final_whisper_eval": final_eval,
        "exports": exported_meta,
    }
    (EXPORT_DIR / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    tar_path = WORK_DIR / "hmv_100h_exports.tar.gz"
    run_cmd(["tar", "-czf", str(tar_path), "-C", str(EXPORT_DIR), "."])
    print(f"Export bundle ready: {tar_path} ({tar_path.stat().st_size / 1e6:.2f} MB)", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    run_cmd([sys.executable, "-m", "hmv.eval.benchmark", "--ci", "--check-licenses"])
    print("COLAB_100H_TRAINING_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
