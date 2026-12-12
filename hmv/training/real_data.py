"""Real speech audio feature extraction for Google Colab T4/L4 sharded training."""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
from scipy import signal

from hmv.formats import VDNA_DIM_FORMANT, VDNA_DIM_PROSODY, VDNA_DIM_TIMBRE, VDNA_TOTAL_DIM
from hmv.frontend.g2p import MixlingualG2P
from hmv.models.core_tts import MEL_MEAN, MEL_STD
from hmv.training.datasets import ShardStore

SAMPLE_RATE = 24_000
N_FFT = 512
HOP_LENGTH = 240  # 10 ms frame step at 24 kHz
N_MELS = 80


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _mel_filterbank(sr: int = SAMPLE_RATE, n_fft: int = N_FFT, n_mels: int = N_MELS) -> np.ndarray:
    n_bins = n_fft // 2 + 1
    freqs = np.linspace(0.0, sr / 2.0, n_bins)
    mel_edges = np.linspace(_hz_to_mel(np.array(40.0)), _hz_to_mel(np.array(sr / 2.0)), n_mels + 2)
    hz_edges = _mel_to_hz(mel_edges)
    fb = np.zeros((n_mels, n_bins), dtype=np.float32)
    for m in range(n_mels):
        left, center, right = hz_edges[m], hz_edges[m + 1], hz_edges[m + 2]
        up = (freqs - left) / max(center - left, 1e-6)
        down = (right - freqs) / max(right - center, 1e-6)
        fb[m] = np.maximum(0.0, np.minimum(up, down))
    return fb


_MEL_FB = _mel_filterbank()


def resample_to_24k(audio: np.ndarray, orig_sr: int) -> np.ndarray:
    wav = np.asarray(audio, dtype=np.float32).reshape(-1)
    if wav.size == 0:
        return np.zeros(HOP_LENGTH * 4, dtype=np.float32)
    if orig_sr != SAMPLE_RATE and orig_sr > 0:
        g = math.gcd(int(orig_sr), SAMPLE_RATE)
        wav = signal.resample_poly(wav, SAMPLE_RATE // g, int(orig_sr) // g).astype(np.float32)
    peak = float(np.max(np.abs(wav)))
    if peak > 1e-6:
        wav = wav / max(peak, 1.0)
    return wav


def extract_acoustic_features(wav_24k: np.ndarray) -> Dict[str, np.ndarray]:
    """Compute STFT magnitude (257, T), log-mel (80, T), F0 contour (T,), and energy (T,)."""
    wav = np.asarray(wav_24k, dtype=np.float32).reshape(-1)
    if wav.size < N_FFT:
        wav = np.pad(wav, (0, N_FFT - wav.size))
    _, _, zxx = signal.stft(
        wav,
        fs=SAMPLE_RATE,
        window="hann",
        nperseg=N_FFT,
        noverlap=N_FFT - HOP_LENGTH,
        nfft=N_FFT,
        boundary="zeros",
        padded=True,
    )
    mag = np.abs(zxx).astype(np.float32)  # (257, T)
    # Scale to match PyTorch unnormalized STFT magnitude convention
    mag = mag * (N_FFT / 2.0)
    mel = np.matmul(_MEL_FB, mag)
    log_mel = ((np.log(np.maximum(mel, 1e-5)) - MEL_MEAN) / MEL_STD).astype(np.float32)  # (80, T) normalized

    t_frames = mag.shape[1]
    energy = np.sqrt(np.mean(mag * mag, axis=0) + 1e-8).astype(np.float32)
    energy = np.clip(energy / (np.max(energy) + 1e-5), 0.05, 1.0)

    # Lightweight autocorrelation pitch tracker per frame
    f0 = np.full(t_frames, 165.0, dtype=np.float32)
    min_lag = SAMPLE_RATE // 340
    max_lag = SAMPLE_RATE // 80
    for i in range(t_frames):
        s = i * HOP_LENGTH
        frame = wav[s : s + N_FFT]
        if frame.size < max_lag + 4:
            continue
        frame_z = frame - float(np.mean(frame))
        rms = float(np.sqrt(np.mean(frame_z * frame_z)))
        if rms < 0.015:
            f0[i] = 110.0
            continue
        ac = np.correlate(frame_z, frame_z, mode="full")[frame_z.size - 1 :]
        if max_lag < ac.size and ac[0] > 1e-8:
            seg = ac[min_lag:max_lag]
            best = int(np.argmax(seg)) + min_lag
            if ac[best] / ac[0] > 0.28:
                f0[i] = float(np.clip(SAMPLE_RATE / float(best), 80.0, 340.0))

    return {
        "mag": mag,
        "log_mel": log_mel,
        "f0": f0,
        "energy": energy,
    }


def extract_speaker_vdna_target(log_mel: np.ndarray, f0: np.ndarray, energy: np.ndarray, speaker_seed: int) -> np.ndarray:
    """Derive a deterministic 256-d Voice-DNA target anchored in real spectral/formant/pitch stats."""
    rng = np.random.default_rng(speaker_seed & 0xFFFFFFFF)
    mel_mean = np.mean(log_mel, axis=1)
    mel_std = np.std(log_mel, axis=1)

    timbre = np.zeros(VDNA_DIM_TIMBRE, dtype=np.float32)
    timbre[:80] = (mel_mean - float(np.mean(mel_mean))) / (float(np.std(mel_mean)) + 1e-5)
    timbre[80:] = mel_std[: VDNA_DIM_TIMBRE - 80] / (float(np.std(mel_std)) + 1e-5)
    timbre = 0.7 * timbre + 0.3 * rng.normal(0.0, 0.2, size=VDNA_DIM_TIMBRE).astype(np.float32)
    timbre /= float(np.linalg.norm(timbre)) + 1e-8

    formant = np.interp(
        np.linspace(0, N_MELS - 1, VDNA_DIM_FORMANT),
        np.arange(N_MELS),
        mel_mean,
    ).astype(np.float32)
    formant = (formant - float(np.mean(formant))) / (float(np.std(formant)) + 1e-5)

    prosody = np.zeros(VDNA_DIM_PROSODY, dtype=np.float32)
    prosody[0] = (float(np.mean(f0)) - 170.0) / 80.0
    prosody[1] = float(np.std(f0)) / 50.0
    prosody[2] = float(np.mean(energy))
    prosody[3] = float(np.std(energy))
    prosody[4:] = rng.normal(0.0, 0.08, size=VDNA_DIM_PROSODY - 4).astype(np.float32)
    return np.concatenate([timbre, formant, prosody], axis=0).astype(np.float32)


def pack_utterances_to_shards(
    store: ShardStore,
    utterances: Iterable[Dict[str, object]],
    batch_size: int = 8,
    max_phonemes: int = 96,
    max_frames: int = 240,
    max_shards: int = 64,
    g2p: Optional[MixlingualG2P] = None,
) -> List[str]:
    """Convert raw audio+transcript dicts into padded NPZ shards on persistent storage."""
    g2p = g2p or MixlingualG2P()
    written: List[str] = []
    bucket: List[Dict[str, np.ndarray]] = []
    shard_idx = 0

    def _flush_bucket(items: List[Dict[str, np.ndarray]], idx: int) -> Optional[str]:
        if not items:
            return None
        sid = f"real_shard_{idx:04d}"
        if store.has_shard(sid):
            return sid
        bsz = len(items)
        ph_arr = np.zeros((bsz, max_phonemes), dtype=np.int64)
        ph_len_arr = np.zeros((bsz,), dtype=np.int64)
        lat_arr = np.zeros((bsz, max_frames, N_MELS), dtype=np.float32)
        mag_arr = np.zeros((bsz, N_FFT // 2 + 1, max_frames), dtype=np.float32)
        mel_arr = np.zeros((bsz, N_MELS, max_frames), dtype=np.float32)
        f0_arr = np.full((bsz, max_frames), 150.0, dtype=np.float32)
        en_arr = np.full((bsz, max_frames), 0.15, dtype=np.float32)
        frame_len_arr = np.zeros((bsz,), dtype=np.int64)
        wav_arr = np.zeros((bsz, max_frames * HOP_LENGTH), dtype=np.float32)
        vdna_arr = np.zeros((bsz, VDNA_TOTAL_DIM), dtype=np.float32)
        acc_arr = np.zeros((bsz,), dtype=np.int64)

        for i, item in enumerate(items):
            p = item["phoneme_ids"][:max_phonemes]
            ph_arr[i, : p.size] = p
            ph_len_arr[i] = max(1, int(p.size))
            tf = min(max_frames, item["log_mel"].shape[1])
            frame_len_arr[i] = max(3, int(tf))
            mel_arr[i, :, :tf] = item["log_mel"][:, :tf]
            lat_arr[i, :tf, :] = item["log_mel"][:, :tf].T
            mag_arr[i, :, :tf] = item["mag"][:, :tf]
            f0_arr[i, :tf] = item["f0"][:tf]
            en_arr[i, :tf] = item["energy"][:tf]
            w = item["wav"][: tf * HOP_LENGTH]
            wav_arr[i, : w.size] = w
            vdna_arr[i] = item["teacher_vdna"]
            acc_arr[i] = int(item["accent_label"])

        store.write_shard(
            sid,
            {
                "phoneme_ids": ph_arr,
                "phoneme_lens": ph_len_arr,
                "target_latents": lat_arr,
                "target_mag": mag_arr,
                "target_wav": wav_arr,
                "frame_lens": frame_len_arr,
                "ref_mel": mel_arr,
                "target_f0": f0_arr,
                "target_energy": en_arr,
                "teacher_vdna": vdna_arr,
                "accent_labels": acc_arr,
            },
            {"batch_size": bsz, "max_frames": max_frames, "source": "real_speech"},
        )
        return sid

    for sample in utterances:
        if shard_idx >= max_shards:
            break
        text = str(sample.get("text", "")).strip()
        if not text:
            continue
        wav = resample_to_24k(np.asarray(sample["audio"], dtype=np.float32), int(sample.get("sample_rate", SAMPLE_RATE)))
        if wav.size < SAMPLE_RATE * 0.4:
            continue
        feats = extract_acoustic_features(wav)
        spans = g2p.convert(text)
        ph_ids = np.array([pid for sp in spans for pid in sp.phoneme_ids], dtype=np.int64)
        if ph_ids.size == 0:
            continue
        spk_seed = abs(hash(str(sample.get("speaker_id", "spk0"))))
        vdna = extract_speaker_vdna_target(feats["log_mel"], feats["f0"], feats["energy"], spk_seed)
        accent_label = int(sample.get("accent_label", 0))
        bucket.append(
            {
                "phoneme_ids": ph_ids,
                "wav": wav,
                "log_mel": feats["log_mel"],
                "mag": feats["mag"],
                "f0": feats["f0"],
                "energy": feats["energy"],
                "teacher_vdna": vdna,
                "accent_label": accent_label,
            }
        )
        if len(bucket) >= batch_size:
            sid = _flush_bucket(bucket, shard_idx)
            if sid:
                written.append(sid)
            bucket = []
            shard_idx += 1

    if bucket and shard_idx < max_shards:
        sid = _flush_bucket(bucket, shard_idx)
        if sid:
            written.append(sid)
    return written


def stream_hf_indic_utterances(
    max_samples_per_lang: int = 160,
    hf_token: Optional[str] = None,
) -> Iterable[Dict[str, object]]:
    """Stream real commercial-permissive Indian English + Hindi speech from HuggingFace.

    Uses un-gated Apache-2.0 `google/fleurs` (`en_in` + `hi_in`) out of the box so Colab
    T4/L4 runs work with zero authentication friction, and optionally mixes in CC-BY-4.0
    `ai4bharat/Rasa` when `hf_token` is supplied.
    """
    from datasets import load_dataset  # type: ignore

    sources: List[Tuple[str, str, int]] = [
        ("google/fleurs", "hi_in", 1),
        ("google/fleurs", "en_us", 0),
    ]
    if hf_token:
        sources.insert(0, ("ai4bharat/Rasa", "hi", 1))

    for repo, cfg, accent in sources:
        try:
            ds = load_dataset(
                repo,
                cfg,
                split="train",
                streaming=True,
                token=hf_token,
                trust_remote_code=True,
            )
        except Exception as exc:
            print(f"[real_data] skipping {repo}/{cfg}: {exc}")
            continue
        count = 0
        for row in ds:
            audio_obj = row.get("audio")
            text = row.get("transcription") or row.get("text") or row.get("raw_transcription") or ""
            if not audio_obj or not text:
                continue
            yield {
                "audio": np.asarray(audio_obj["array"], dtype=np.float32),
                "sample_rate": int(audio_obj["sampling_rate"]),
                "text": str(text),
                "speaker_id": str(row.get("id", f"{cfg}_{count}")),
                "accent_label": accent,
            }
            count += 1
            if count >= max_samples_per_lang:
                break
