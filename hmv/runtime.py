"""Python SDK wrapping the zero-dependency C++17 SIMD runtime and Hinglish frontend."""

from __future__ import annotations

import ctypes
import platform
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from hmv.formats import VoiceDNA, make_builtin_personas
from hmv.frontend import MixlingualG2P, StreamingMicroSpanBuffer
from hmv.safety import EnrollmentError

_STATUS_CODES = {
    1: "CONSENT_REQUIRED",
    2: "INSUFFICIENT_CLEAN_SPEECH",
    3: "LOW_SNR",
    4: "INVALID_INPUT",
}

_BACKCHANNEL_MAP = {
    "hmm": 0,
    "achha": 1,
    "haan": 2,
    "ek_second": 3,
}


def find_runtime_library(build_dir: Optional[Path] = None) -> Path:
    """Locate the compiled native libhmv_runtime shared library."""
    root = Path(__file__).resolve().parent.parent / "runtime" / "build"
    search_dir = Path(build_dir) if build_dir else root
    ext = ".dylib" if platform.system() == "Darwin" else (".dll" if platform.system() == "Windows" else ".so")
    candidates = [
        search_dir / f"libhmv_runtime{ext}",
        search_dir / f"hmv_runtime{ext}",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Compiled native runtime not found in {search_dir}. Build via: cmake -S runtime -B runtime/build && cmake --build runtime/build"
    )


@dataclass(frozen=True)
class StreamAudioChunk:
    pcm_24k: np.ndarray
    sample_start: int
    sample_end: int
    char_start: int
    char_end: int
    ttfa_ms: float


@dataclass(frozen=True)
class BargeInResult:
    yield_trail_24k: np.ndarray
    last_heard_char_start: int
    last_heard_char_end: int


class NativeVoiceEngine:
    """High-speed production voice engine backed by the compiled C++17 SIMD runtime."""

    def __init__(self, lib_path: Optional[Path] = None) -> None:
        self.lib_path = find_runtime_library(lib_path.parent if lib_path and lib_path.is_file() else lib_path)
        self._lib = ctypes.CDLL(str(self.lib_path))
        self._bind_signatures()
        self._handle = self._lib.hmv_create()
        self.g2p = MixlingualG2P()
        self.streamer = StreamingMicroSpanBuffer(g2p=self.g2p, lookahead_words=1)
        self._sample_cursor = 0
        self.personas = make_builtin_personas()
        self.set_vdna(self.personas["ananya_care"])

    def _bind_signatures(self) -> None:
        c = self._lib
        c.hmv_create.restype = ctypes.c_void_p
        c.hmv_destroy.argtypes = [ctypes.c_void_p]
        c.hmv_load_module.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        c.hmv_load_module.restype = ctypes.c_int32
        c.hmv_set_vdna.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        c.hmv_set_vdna.restype = ctypes.c_int32
        c.hmv_reset_stream.argtypes = [ctypes.c_void_p]
        c.hmv_synthesize_span.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_size_t,
            ctypes.c_int32, ctypes.c_int32, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t,
        ]
        c.hmv_synthesize_span.restype = ctypes.c_size_t
        c.hmv_synthesize_backchannel.argtypes = [
            ctypes.c_void_p, ctypes.c_int32, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t,
        ]
        c.hmv_synthesize_backchannel.restype = ctypes.c_size_t
        c.hmv_interrupt.argtypes = [
            ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32,
            ctypes.POINTER(ctypes.c_float), ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ]
        c.hmv_interrupt.restype = ctypes.c_size_t
        c.hmv_compile_vdna.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t),
        ]
        c.hmv_compile_vdna.restype = ctypes.c_int32
        c.hmv_v2v_convert_frame.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_float), ctypes.c_size_t,
        ]
        c.hmv_v2v_convert_frame.restype = ctypes.c_size_t
        c.hmv_resample_16k.argtypes = [
            ctypes.POINTER(ctypes.c_float), ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_float), ctypes.c_size_t,
        ]
        c.hmv_resample_16k.restype = ctypes.c_size_t
        c.hmv_encode_mulaw_8k.argtypes = [
            ctypes.POINTER(ctypes.c_float), ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
        ]
        c.hmv_encode_mulaw_8k.restype = ctypes.c_size_t

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.hmv_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def load_module_bytes(self, blob: bytes) -> None:
        buf = (ctypes.c_uint8 * len(blob)).from_buffer_copy(blob)
        ok = self._lib.hmv_load_module(self._handle, buf, len(blob))
        if ok != 1:
            raise ValueError("Failed to load HMV1 module into C++17 runtime")

    def set_vdna(self, vdna: VoiceDNA | bytes) -> None:
        raw = vdna.to_bytes() if isinstance(vdna, VoiceDNA) else vdna
        buf = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
        ok = self._lib.hmv_set_vdna(self._handle, buf, len(raw))
        if ok != 1:
            raise ValueError("Invalid VoiceDNA cartridge rejected by runtime")

    def reset_stream(self) -> None:
        self._lib.hmv_reset_stream(self._handle)
        self.streamer.reset()
        self._sample_cursor = 0

    def push_text_token(self, token_chunk: str, flush: bool = False) -> List[StreamAudioChunk]:
        """Push incremental LLM text tokens and synthesize any commit-ready micro-spans."""
        committed = self.streamer.push(token_chunk)
        if flush:
            committed.extend(self.streamer.flush())

        outputs: List[StreamAudioChunk] = []
        for micro in committed:
            for span in micro.spans:
                t0 = time.perf_counter()
                ids = np.asarray(span.phoneme_ids, dtype=np.int32)
                cap = max(2048, ids.size * 4 * 240)
                out = np.empty(cap, dtype=np.float32)
                n = self._lib.hmv_synthesize_span(
                    self._handle,
                    ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    ids.size,
                    int(span.char_start),
                    int(span.char_end),
                    out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    cap,
                )
                ttfa_ms = (time.perf_counter() - t0) * 1000.0
                wav = out[:n].copy()
                start_s = self._sample_cursor
                self._sample_cursor += int(n)
                outputs.append(
                    StreamAudioChunk(
                        pcm_24k=wav,
                        sample_start=start_s,
                        sample_end=self._sample_cursor,
                        char_start=span.char_start,
                        char_end=span.char_end,
                        ttfa_ms=ttfa_ms,
                    )
                )
        return outputs

    def synthesize_backchannel(self, cue_name: str) -> Tuple[np.ndarray, float]:
        key = cue_name.strip().lower().replace(" ", "_")
        if key not in _BACKCHANNEL_MAP:
            raise ValueError(f"Unknown backchannel cue: {cue_name}")
        t0 = time.perf_counter()
        cap = 24_000
        out = np.empty(cap, dtype=np.float32)
        n = self._lib.hmv_synthesize_backchannel(
            self._handle,
            _BACKCHANNEL_MAP[key],
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            cap,
        )
        return out[:n].copy(), (time.perf_counter() - t0) * 1000.0

    def interrupt(self, played_sample_offset: int, duration_ms: int = 90) -> BargeInResult:
        """Stop active playback at the caller's actual audible cursor and return yield trail + raw span."""
        cap = 4096
        out = np.empty(cap, dtype=np.float32)
        cs = ctypes.c_int32(0)
        ce = ctypes.c_int32(0)
        n = self._lib.hmv_interrupt(
            self._handle,
            int(played_sample_offset),
            int(duration_ms),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            cap,
            ctypes.byref(cs),
            ctypes.byref(ce),
        )
        self.streamer.reset()
        self._sample_cursor = 0
        return BargeInResult(
            yield_trail_24k=out[:n].copy(),
            last_heard_char_start=int(cs.value),
            last_heard_char_end=int(ce.value),
        )

    def compile_vdna_native(
        self,
        audio: np.ndarray,
        sample_rate: int = 24_000,
        consent: bool = False,
        name: str = "cloned_voice",
    ) -> Tuple[bytes, float]:
        """Compile 3-5s reference audio into a portable <= 2 KB Voice-DNA cartridge on CPU."""
        x = np.ascontiguousarray(audio, dtype=np.float32).reshape(-1)
        out = (ctypes.c_uint8 * 4096)()
        out_len = ctypes.c_size_t(0)
        t0 = time.perf_counter()
        status = self._lib.hmv_compile_vdna(
            self._handle,
            x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            x.size,
            int(sample_rate),
            1 if consent else 0,
            name.encode("utf-8"),
            out,
            4096,
            ctypes.byref(out_len),
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if status != 0:
            code = _STATUS_CODES.get(status, "ENROLLMENT_FAILED")
            raise EnrollmentError(code, f"Native Voice-DNA enrollment rejected ({code}).")
        return bytes(out[: out_len.value]), elapsed_ms

    def v2v_convert_frame(self, frame_24k: np.ndarray) -> Tuple[np.ndarray, float]:
        x = np.ascontiguousarray(frame_24k, dtype=np.float32).reshape(-1)
        out = np.empty(x.size, dtype=np.float32)
        t0 = time.perf_counter()
        n = self._lib.hmv_v2v_convert_frame(
            self._handle,
            x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            x.size,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out.size,
        )
        return out[:n].copy(), (time.perf_counter() - t0) * 1000.0

    def to_16k_pcm(self, pcm_24k: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(pcm_24k, dtype=np.float32).reshape(-1)
        cap = (x.size * 2) // 3 + 4
        out = np.empty(cap, dtype=np.float32)
        n = self._lib.hmv_resample_16k(
            x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            x.size,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            cap,
        )
        return out[:n].copy()

    def to_8k_mulaw(self, pcm_24k: np.ndarray) -> bytes:
        x = np.ascontiguousarray(pcm_24k, dtype=np.float32).reshape(-1)
        cap = x.size // 3 + 4
        out = (ctypes.c_uint8 * cap)()
        n = self._lib.hmv_encode_mulaw_8k(
            x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            x.size,
            out,
            cap,
        )
        return bytes(out[:n])
