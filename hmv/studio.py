"""Interactive Studio backend for Hinglish Micro Voice (Native C++17 + Neural PyTorch)."""

from __future__ import annotations

import base64
import io
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from flask import Flask, jsonify, request, send_from_directory
from scipy.io import wavfile

from hmv.formats import (
    MAX_CORE_SELF_CONTAINED_BYTES,
    MAX_FULL_BUNDLE_BYTES,
    VoiceDNA,
    make_builtin_personas,
)
from hmv.frontend import MixlingualG2P
from hmv.models import CoreLiveReflexTTS
from hmv.models.live_v2v import CausalLiveV2VHead
from hmv.models.voice_dna import SlimVoiceDNACloner
from hmv.runtime import NativeVoiceEngine
from hmv.safety import (
    EnrollmentError,
    decode_mulaw_8k,
    embed_watermark,
    encode_mulaw_8k,
    verify_watermark,
)
from hmv.safety.enrollment import assess_reference_clip
from hmv.training.real_data import extract_acoustic_features, resample_to_24k

REPO_ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = REPO_ROOT / "web"
DEFAULT_WEIGHTS_DIR = REPO_ROOT / "artifacts" / "trained"

PERSONA_META: Dict[str, Dict[str, str]] = {
    "ananya_care": {"label": "Ananya", "role": "Warm Care · Hinglish", "accent": "Pan-India Warm"},
    "kavya_metro": {"label": "Kavya", "role": "Urban Metro · Hinglish", "accent": "Mumbai / Bengaluru"},
    "meera_corp": {"label": "Meera", "role": "Enterprise · Indian EN", "accent": "Crisp Broadcast"},
    "arjun_care": {"label": "Arjun", "role": "Warm Care · Hinglish", "accent": "Delhi / NCR Calm"},
    "rohan_metro": {"label": "Rohan", "role": "Casual Tech · Hinglish", "accent": "Bengaluru Startup"},
    "vikram_corp": {"label": "Vikram", "role": "Executive · Indian EN", "accent": "Studio Baritone"},
}


def _pcm_to_wav_b64(pcm: np.ndarray, sample_rate: int = 24_000) -> str:
    arr = np.asarray(pcm, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        arr = np.zeros(240, dtype=np.float32)
    peak = float(np.max(np.abs(arr)))
    if peak > 1e-4:
        arr = arr / peak * 0.88
    i16 = np.clip(arr * 32767.0, -32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    wavfile.write(buf, int(sample_rate), i16)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _wav_b64_to_pcm24k(wav_b64: str) -> np.ndarray:
    raw = base64.b64decode(wav_b64)
    buf = io.BytesIO(raw)
    sr, data = wavfile.read(buf)
    if data.ndim > 1:
        data = np.mean(data, axis=1)
    if np.issubdtype(data.dtype, np.integer):
        max_val = float(np.iinfo(data.dtype).max)
        arr = data.astype(np.float32) / max(max_val, 1.0)
    else:
        arr = data.astype(np.float32)
    return resample_to_24k(arr, int(sr))


def _downsample_envelope(pcm: np.ndarray, points: int = 240) -> List[float]:
    arr = np.asarray(pcm, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return [0.0] * points
    chunks = np.array_split(arr, points)
    return [round(float(np.max(np.abs(c))) if c.size else 0.0, 4) for c in chunks]


def _vdna_summary(vdna: VoiceDNA) -> Dict[str, object]:
    raw = vdna.to_bytes()
    crc_hex = raw[-8:].hex()
    meta = PERSONA_META.get(
        vdna.name,
        {
            "label": vdna.name.replace("_", " ").title(),
            "role": "Cloned Voice-DNA",
            "accent": "Accent-Stripped Custom",
        },
    )
    # 16-band timbre signature for the radar dial
    bins = np.array_split(vdna.timbre, 16)
    radar = [round(float(np.clip(np.mean(np.abs(b)) * 4.0, 0.08, 1.0)), 3) for b in bins]
    return {
        "id": vdna.name,
        "label": meta["label"],
        "role": meta["role"],
        "accent": meta["accent"],
        "bytes": len(raw),
        "checksum": crc_hex,
        "is_cloned": vdna.is_cloned,
        "watermark_required": vdna.watermark_required,
        "watermark_key": int(vdna.watermark_key),
        "radar": radar,
    }


class StudioEngineState:
    """Holds live C++17 native runtime, neural PyTorch modules, and session Voice-DNA cartridges."""

    def __init__(self, weights_dir: Optional[Path] = None) -> None:
        self.weights_dir = Path(weights_dir) if weights_dir else DEFAULT_WEIGHTS_DIR
        self.native = NativeVoiceEngine()
        self.g2p = MixlingualG2P()
        self.cartridges: Dict[str, VoiceDNA] = make_builtin_personas()
        self.active_cartridge: str = "ananya_care"

        self.core_neural = CoreLiveReflexTTS().eval()
        self.cloner_neural = SlimVoiceDNACloner().eval()
        self.v2v_neural = CausalLiveV2VHead().eval()

        self.trained_loaded = False
        self.training_summary: Dict[str, object] = {}
        self.last_text: str = ""
        self.last_spans: List[Dict[str, object]] = []
        self.last_pcm_24k: np.ndarray = np.zeros(0, dtype=np.float32)
        self.last_watermark_key: int = 0

        self.reload_weights()

    def reload_weights(self) -> Dict[str, object]:
        self.trained_loaded = False
        self.training_summary = {}
        if not self.weights_dir.exists():
            return {"trained_loaded": False, "weights_dir": str(self.weights_dir)}

        loaded_parts: List[str] = []
        for name, mod in (
            ("stage1_core.pt", self.core_neural),
            ("stage2_cloner.pt", self.cloner_neural),
            ("stage3_v2v.pt", self.v2v_neural),
        ):
            pt_path = self.weights_dir / name
            if pt_path.exists():
                state = torch.load(pt_path, map_location="cpu")
                if isinstance(state, dict) and "model" in state:
                    state = state["model"]
                mod.load_state_dict(state, strict=False)
                mod.eval()
                loaded_parts.append(name)

        for hmv_name in ("stage1_core.hmv", "stage2_cloner.hmv", "stage3_v2v.hmv"):
            hmv_path = self.weights_dir / hmv_name
            if hmv_path.exists():
                try:
                    self.native.load_module_bytes(hmv_path.read_bytes())
                except Exception:
                    pass

        summary_path = self.weights_dir / "training_summary.json"
        if summary_path.exists():
            try:
                self.training_summary = json.loads(summary_path.read_text(encoding="utf-8"))
            except Exception:
                self.training_summary = {}

        # Load real trained speaker Voice-DNA cartridges when exported from Colab
        personas_dir = self.weights_dir / "personas"
        if personas_dir.exists():
            for p_file in sorted(personas_dir.glob("*.vdna")):
                try:
                    loaded_v = VoiceDNA.from_bytes(p_file.read_bytes())
                    self.cartridges[loaded_v.name] = loaded_v
                except Exception:
                    pass

        self.trained_loaded = "stage1_core.pt" in loaded_parts
        return {
            "trained_loaded": self.trained_loaded,
            "loaded_parts": loaded_parts,
            "weights_dir": str(self.weights_dir),
            "training_summary": self.training_summary,
        }

    def get_cartridge(self, name: Optional[str]) -> VoiceDNA:
        key = name or self.active_cartridge
        if key not in self.cartridges:
            key = "ananya_care"
        self.active_cartridge = key
        return self.cartridges[key]

    def _synthesize_neural(self, text: str, vdna: VoiceDNA) -> Tuple[np.ndarray, List[Dict[str, object]], float]:
        """Coherent sentence-level neural synthesis preserving prosody + exact word sample spans."""
        g2p_spans = self.g2p.convert(text)
        if not g2p_spans:
            return np.zeros(240, dtype=np.float32), [], 0.0

        all_ids: List[int] = []
        span_phone_ranges: List[Tuple[int, int]] = []
        for sp in g2p_spans:
            s_idx = len(all_ids)
            all_ids.extend(sp.phoneme_ids)
            span_phone_ranges.append((s_idx, len(all_ids)))

        vdna_t = torch.from_numpy(vdna.as_vector()).unsqueeze(0)
        ids_t = torch.tensor([all_ids], dtype=torch.long)

        t0 = time.perf_counter()
        with torch.no_grad():
            out = self.core_neural(ids_t, vdna_t, noise_scale=0.10, flow_steps=4)
        total_ms = (time.perf_counter() - t0) * 1000.0

        pcm = out["waveform"][0].cpu().numpy().astype(np.float32)
        durations = out["durations"][0].cpu().numpy()
        hop = int(self.core_neural.config.hop_length)

        if vdna.watermark_required and vdna.watermark_key:
            pcm = embed_watermark(pcm, vdna.watermark_key, sample_rate=24_000)

        span_records: List[Dict[str, object]] = []
        frame_cursor = 0
        for sp, (p_start, p_end) in zip(g2p_spans, span_phone_ranges):
            n_frames = int(np.sum(durations[p_start:p_end]))
            s_start = frame_cursor * hop
            frame_cursor += n_frames
            s_end = min(int(pcm.size), frame_cursor * hop)
            span_records.append(
                {
                    "raw_token": sp.word or text[sp.char_start : sp.char_end],
                    "lang": sp.lang,
                    "phonemes": list(sp.phonemes),
                    "char_start": sp.char_start,
                    "char_end": sp.char_end,
                    "sample_start": s_start,
                    "sample_end": max(s_start + hop, s_end),
                    "ttfa_ms": round(total_ms / max(1, len(g2p_spans)), 3),
                }
            )
        return pcm, span_records, float(total_ms)

    def _synthesize_native(self, text: str, vdna: VoiceDNA) -> Tuple[np.ndarray, List[Dict[str, object]], float]:
        self.native.reset_stream()
        self.native.set_vdna(vdna)
        chunks = self.native.push_text_token(text, flush=True)
        # Collect aligned spoken-word + IPA metadata in emission order so expanded tokens
        # (like "Rs. 450" -> rupees/four/hundred/fifty) show each spoken word distinctly.
        g2p_spans = self.g2p.convert(text)

        wav_parts: List[np.ndarray] = []
        span_records: List[Dict[str, object]] = []
        first_ms: Optional[float] = None
        for idx, ch in enumerate(chunks):
            if first_ms is None:
                first_ms = ch.ttfa_ms
            wav_parts.append(ch.pcm_24k)
            meta = g2p_spans[idx] if idx < len(g2p_spans) else None
            span_records.append(
                {
                    "raw_token": meta.word if meta else text[ch.char_start : ch.char_end],
                    "lang": meta.lang if meta else "hi",
                    "phonemes": list(meta.phonemes) if meta else [],
                    "char_start": ch.char_start,
                    "char_end": ch.char_end,
                    "sample_start": ch.sample_start,
                    "sample_end": ch.sample_end,
                    "ttfa_ms": round(ch.ttfa_ms, 3),
                }
            )
        pcm = np.concatenate(wav_parts) if wav_parts else np.zeros(240, dtype=np.float32)
        return pcm, span_records, float(first_ms or 0.0)

    def synthesize(
        self,
        text: str,
        persona: Optional[str] = None,
        engine_mode: str = "auto",
        output_format: str = "pcm24k",
    ) -> Dict[str, object]:
        vdna = self.get_cartridge(persona)
        resolved_mode = engine_mode
        if resolved_mode == "auto":
            resolved_mode = "neural" if self.trained_loaded else "native"

        t_total = time.perf_counter()
        if resolved_mode == "neural":
            pcm_24k, span_records, ttfa_ms = self._synthesize_neural(text, vdna)
        else:
            pcm_24k, span_records, ttfa_ms = self._synthesize_native(text, vdna)
        total_ms = (time.perf_counter() - t_total) * 1000.0

        self.last_text = text
        self.last_spans = span_records
        self.last_pcm_24k = pcm_24k
        self.last_watermark_key = int(vdna.watermark_key) if vdna.watermark_required else 0

        # Render requested output format while keeping playback compatible with WebAudio
        if output_format == "mulaw8k":
            ulaw_bytes = encode_mulaw_8k(pcm_24k)
            playback_pcm = decode_mulaw_8k(ulaw_bytes)
            playback_sr = 8_000
            wire_bytes = len(ulaw_bytes)
        elif output_format == "pcm16k":
            playback_pcm = self.native.to_16k_pcm(pcm_24k)
            playback_sr = 16_000
            wire_bytes = playback_pcm.size * 2
        else:
            playback_pcm = pcm_24k
            playback_sr = 24_000
            wire_bytes = pcm_24k.size * 2

        duration_s = max(pcm_24k.size / 24_000.0, 1e-4)
        rtf = (total_ms / 1000.0) / duration_s

        wm_info = None
        if vdna.watermark_required and vdna.watermark_key:
            res24 = verify_watermark(pcm_24k, vdna.watermark_key, sample_rate=24_000)
            res8 = verify_watermark(
                decode_mulaw_8k(encode_mulaw_8k(pcm_24k)),
                vdna.watermark_key,
                sample_rate=8_000,
            )
            wm_info = {
                "active": True,
                "key": int(vdna.watermark_key),
                "pcm24k_verified": bool(res24.detected),
                "pcm24k_score": round(float(res24.correlation), 4),
                "mulaw8k_verified": bool(res8.detected),
                "mulaw8k_score": round(float(res8.correlation), 4),
            }
        else:
            wm_info = {"active": False, "key": 0}

        return {
            "engine_used": resolved_mode,
            "trained_loaded": self.trained_loaded,
            "persona": vdna.name,
            "format": output_format,
            "sample_rate": playback_sr,
            "total_samples_24k": int(pcm_24k.size),
            "duration_ms": round(duration_s * 1000.0, 1),
            "ttfa_ms": round(ttfa_ms, 3),
            "total_ms": round(total_ms, 3),
            "rtf": round(rtf, 5),
            "wire_bytes": int(wire_bytes),
            "wav_b64": _pcm_to_wav_b64(playback_pcm, playback_sr),
            "envelope": _downsample_envelope(pcm_24k, 240),
            "spans": span_records,
            "watermark": wm_info,
        }

    def interrupt(self, played_sample_offset: int, duration_ms: int = 90) -> Dict[str, object]:
        played = max(0, int(played_sample_offset))
        cs, ce = 0, 0
        for sp in self.last_spans:
            if int(sp["sample_start"]) <= played < int(sp["sample_end"]):
                cs, ce = int(sp["char_start"]), int(sp["char_end"])
                break
            if int(sp["sample_end"]) <= played:
                cs, ce = int(sp["char_start"]), int(sp["char_end"])

        # Use compiled C++ runtime interrupt when active, or synthesize pitch-matched yield trail directly
        if self.last_pcm_24k.size > 0 and played < self.last_pcm_24k.size:
            last_sample = float(self.last_pcm_24k[min(played, self.last_pcm_24k.size - 1)])
        else:
            last_sample = 0.0

        native_res = self.native.interrupt(played, duration_ms=duration_ms)
        trail = native_res.yield_trail_24k
        if trail.size < 240:
            trail = CoreLiveReflexTTS.synthesize_yield_trail(
                last_sample=last_sample,
                last_f0_hz=172.0,
                last_energy=0.35,
                duration_ms=duration_ms,
            ).numpy()

        heard_text = self.last_text[:ce] if ce > 0 else ""
        unspoken_text = self.last_text[ce:] if ce > 0 else self.last_text
        return {
            "played_sample_offset": played,
            "yield_duration_ms": round(trail.size / 24.0, 1),
            "last_heard_char_start": cs,
            "last_heard_char_end": ce,
            "heard_text": heard_text,
            "unspoken_text": unspoken_text,
            "wav_b64": _pcm_to_wav_b64(trail, 24_000),
            "envelope": _downsample_envelope(trail, 64),
        }

    def enroll_voice(
        self,
        wav_b64: Optional[str],
        name: str,
        consent: bool,
        use_demo_sample: bool = False,
    ) -> Dict[str, object]:
        clean_name = "".join(ch if (ch.isalnum() or ch in "_-") else "_" for ch in name.strip().lower())[:48]
        if not clean_name:
            clean_name = f"custom_{int(time.time()) % 10000}"

        if use_demo_sample or not wav_b64:
            # Generate a realistic 3.6s harmonic formant-modulated reference voice for instant sandbox testing
            rng = np.random.default_rng(abs(hash(clean_name)) & 0xFFFFFFFF)
            t = np.arange(int(24_000 * 3.6), dtype=np.float32) / 24_000.0
            f0 = 145.0 + 45.0 * float(rng.random()) + 16.0 * np.sin(2.0 * np.pi * 2.4 * t)
            phase = 2.0 * np.pi * np.cumsum(f0) / 24_000.0
            syllable = np.clip(0.55 + 0.55 * np.sin(2.0 * np.pi * 3.6 * t), 0.0, 1.0)
            audio = syllable * (
                0.42 * np.sin(phase)
                + 0.24 * np.sin(2.0 * phase + 0.3)
                + 0.14 * np.sin(3.0 * phase + 0.7)
            ) + rng.normal(0.0, 0.004, size=t.size).astype(np.float32)
            audio = audio.astype(np.float32)
        else:
            audio = _wav_b64_to_pcm24k(wav_b64)

        if not consent:
            raise EnrollmentError(
                "CONSENT_REQUIRED",
                "Explicit speaker_consent_verified=True is required for Voice-DNA cloning.",
            )
        active_sec, snr_db = assess_reference_clip(audio, sample_rate=24_000)
        blob, compile_ms = self.native.compile_vdna_native(
            audio, sample_rate=24_000, consent=consent, name=clean_name
        )
        vdna = VoiceDNA.from_bytes(blob)
        self.cartridges[vdna.name] = vdna
        self.active_cartridge = vdna.name
        return {
            "cartridge": _vdna_summary(vdna),
            "compile_ms": round(compile_ms, 3),
            "quality": {
                "clean_speech_sec": round(active_sec, 2),
                "snr_db": round(snr_db, 1),
                "clipped_ratio": round(float(np.mean(np.abs(audio) >= 0.99)), 5),
            },
        }

    def v2v_morph(
        self,
        wav_b64: Optional[str],
        target_persona: str,
        denoise_strength: float = 0.65,
        use_demo_input: bool = False,
    ) -> Dict[str, object]:
        vdna = self.get_cartridge(target_persona)
        if use_demo_input or not wav_b64:
            # Synthesize a noisy 2.2s caller utterance to demonstrate live noise suppression + morphing
            t = np.arange(int(24_000 * 2.2), dtype=np.float32) / 24_000.0
            f0 = 132.0 + 24.0 * np.sin(2.0 * np.pi * 1.9 * t)
            ph = 2.0 * np.pi * np.cumsum(f0) / 24_000.0
            env = np.clip(0.5 + 0.6 * np.sin(2.0 * np.pi * 4.2 * t), 0.0, 1.0)
            rng = np.random.default_rng(42)
            clean_in = env * (0.45 * np.sin(ph) + 0.20 * np.sin(2.0 * ph))
            src = (clean_in + rng.normal(0.0, 0.045, size=t.size)).astype(np.float32)
        else:
            src = _wav_b64_to_pcm24k(wav_b64)

        self.native.set_vdna(vdna)
        frame_len = 480  # 20 ms causal streaming frame at 24 kHz
        out_frames: List[np.ndarray] = []
        latencies: List[float] = []

        if self.trained_loaded:
            t0 = time.perf_counter()
            feats = extract_acoustic_features(src)
            mel = torch.from_numpy(feats["log_mel"]).unsqueeze(0)
            if mel.shape[1] != self.v2v_neural.n_mels:
                mel = torch.nn.functional.interpolate(
                    mel.transpose(1, 2), size=self.v2v_neural.n_mels, mode="linear", align_corners=False
                ).transpose(1, 2)
            vdna_t = torch.from_numpy(vdna.as_vector()).unsqueeze(0)
            with torch.no_grad():
                v2v_out = self.v2v_neural(mel)
                syn = self.core_neural.synthesize_from_content_frames(
                    v2v_out["content_frames"],
                    vdna_t,
                    f0_override=v2v_out["f0_hz"],
                    energy_override=v2v_out["energy"],
                    noise_scale=0.12,
                )
                morphed = syn["waveform"][0].cpu().numpy().astype(np.float32)
            frame_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, src.size // frame_len)
            mode_used = "neural"
        else:
            for start in range(0, src.size, frame_len):
                frame = src[start : start + frame_len]
                if frame.size < frame_len:
                    frame = np.pad(frame, (0, frame_len - frame.size))
                # Soft spectral noise gate proportional to denoise_strength
                rms = float(np.sqrt(np.mean(frame * frame)))
                if rms < 0.03 * float(denoise_strength):
                    frame = frame * (1.0 - 0.85 * float(denoise_strength))
                conv, ms = self.native.v2v_convert_frame(frame)
                out_frames.append(conv)
                latencies.append(ms)
            morphed = np.concatenate(out_frames)[: src.size] if out_frames else src
            frame_ms = float(np.mean(latencies)) if latencies else 0.0
            mode_used = "native"

        return {
            "engine_used": mode_used,
            "target_persona": vdna.name,
            "frame_latency_ms": round(frame_ms, 3),
            "duration_ms": round(morphed.size / 24.0, 1),
            "input_wav_b64": _pcm_to_wav_b64(src, 24_000),
            "output_wav_b64": _pcm_to_wav_b64(morphed, 24_000),
            "input_envelope": _downsample_envelope(src, 140),
            "output_envelope": _downsample_envelope(morphed, 140),
        }

    def status_payload(self) -> Dict[str, object]:
        lib_bytes = self.native.lib_path.stat().st_size if self.native.lib_path.exists() else 0
        export_sizes: Dict[str, int] = {}
        if self.weights_dir.exists():
            for p in self.weights_dir.glob("*.hmv"):
                export_sizes[p.stem] = p.stat().st_size

        return {
            "trained_loaded": self.trained_loaded,
            "default_engine": "neural" if self.trained_loaded else "native",
            "runtime_binary_bytes": lib_bytes,
            "caps": {
                "stage1_self_contained_mb": round(MAX_CORE_SELF_CONTAINED_BYTES / 1e6, 2),
                "full_bundle_mb": round(MAX_FULL_BUNDLE_BYTES / 1e6, 2),
            },
            "export_sizes": export_sizes,
            "training_summary": self.training_summary,
            "active_cartridge": self.active_cartridge,
            "cartridges": [_vdna_summary(v) for v in self.cartridges.values()],
            "backchannels": [
                {"id": "hmm", "label": "Hmm", "hint": "Listening nod"},
                {"id": "achha", "label": "Achha", "hint": "Warm acknowledgement"},
                {"id": "haan", "label": "Haan", "hint": "Affirmation"},
                {"id": "ek_second", "label": "Ek second", "hint": "Natural hold cue"},
            ],
        }


def create_app(weights_dir: Optional[Path] = None) -> Flask:
    app = Flask(__name__, static_folder=str(WEB_DIR), static_url_path="/static")
    state = StudioEngineState(weights_dir=weights_dir)
    app.config["HMV_STATE"] = state

    @app.get("/")
    def index():
        return send_from_directory(WEB_DIR, "index.html")

    @app.get("/api/status")
    def api_status():
        return jsonify(state.status_payload())

    @app.get("/api/artifacts/<path:filename>")
    def api_download_artifact(filename: str):
        allowed = {
            "stage1_core.hmv",
            "stage2_cloner.hmv",
            "stage3_v2v.hmv",
            "training_summary.json",
            "sample_hinglish_preview.wav",
        }
        if filename not in allowed or not (state.weights_dir / filename).exists():
            return jsonify({"error": "Artifact not found"}), 404
        return send_from_directory(state.weights_dir, filename, as_attachment=True)

    @app.post("/api/reload-weights")
    def api_reload_weights():
        return jsonify(state.reload_weights())

    @app.post("/api/synthesize")
    def api_synthesize():
        body = request.get_json(silent=True) or {}
        text = str(body.get("text", "")).strip()
        if not text:
            return jsonify({"error": "Enter a Hinglish or Indian English sentence to synthesize."}), 400
        res = state.synthesize(
            text=text,
            persona=body.get("persona"),
            engine_mode=str(body.get("engine", "auto")),
            output_format=str(body.get("format", "pcm24k")),
        )
        return jsonify(res)

    @app.post("/api/interrupt")
    def api_interrupt():
        body = request.get_json(silent=True) or {}
        played = int(body.get("played_sample_offset", 0))
        dur = int(body.get("duration_ms", 90))
        return jsonify(state.interrupt(played_sample_offset=played, duration_ms=dur))

    @app.post("/api/backchannel")
    def api_backchannel():
        body = request.get_json(silent=True) or {}
        cue = str(body.get("cue", "hmm"))
        persona = body.get("persona")
        vdna = state.get_cartridge(persona)
        state.native.set_vdna(vdna)
        try:
            pcm, ms = state.native.synthesize_backchannel(cue)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify(
            {
                "cue": cue,
                "persona": vdna.name,
                "latency_ms": round(ms, 3),
                "duration_ms": round(pcm.size / 24.0, 1),
                "wav_b64": _pcm_to_wav_b64(pcm, 24_000),
                "envelope": _downsample_envelope(pcm, 80),
            }
        )

    @app.post("/api/enroll")
    def api_enroll():
        body = request.get_json(silent=True) or {}
        try:
            res = state.enroll_voice(
                wav_b64=body.get("wav_b64"),
                name=str(body.get("name", "my_voice")),
                consent=bool(body.get("speaker_consent_verified", False)),
                use_demo_sample=bool(body.get("use_demo_sample", False)),
            )
            return jsonify(res)
        except EnrollmentError as exc:
            return jsonify({"error": str(exc), "code": exc.code}), 422

    @app.post("/api/v2v")
    def api_v2v():
        body = request.get_json(silent=True) or {}
        res = state.v2v_morph(
            wav_b64=body.get("wav_b64"),
            target_persona=str(body.get("target_persona", state.active_cartridge)),
            denoise_strength=float(body.get("denoise_strength", 0.65)),
            use_demo_input=bool(body.get("use_demo_input", False)),
        )
        return jsonify(res)

    return app


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="SWAR — Hinglish Micro-Voice Interactive Studio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--weights-dir", type=Path, default=DEFAULT_WEIGHTS_DIR)
    args = parser.parse_args()

    app = create_app(weights_dir=args.weights_dir)
    print(f"SWAR Hinglish Micro-Voice Studio running at http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
