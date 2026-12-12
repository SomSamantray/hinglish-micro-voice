"""Binary wire formats and byte-budget constants for Hinglish Micro Voice."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from enum import IntEnum
from typing import Dict, List, Tuple

import numpy as np


def _fnv1a_64(data: bytes) -> bytes:
    """Deterministic 64-bit FNV-1a integrity tag matching the zero-dependency C++17 runtime."""
    h = 14695981039346656037
    for b in data:
        h = ((h ^ b) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return struct.pack("<Q", h)

# Self-contained on-disk byte budgets (including native/WASM SIMD runtime binary).
MAX_RUNTIME_BIN_BYTES = 700_000        # <= 0.70 MB compiled runtime library
MAX_FRONTEND_BYTES = 850_000           # <= 0.85 MB lexicon + G2P asset blob
MAX_CORE_SELF_CONTAINED_BYTES = 8_100_000  # <= 8.10 MB core TTS + runtime + frontend + 6 personas
MAX_CLONER_BYTES = 1_100_000           # <= 1.10 MB Stage 2 snap-on cloner
MAX_V2V_HEAD_BYTES = 1_800_000         # <= 1.80 MB Stage 3 snap-on Live V2V head
MAX_TTS_PLUS_CLONER_BYTES = 9_200_000  # <= 9.20 MB (< 10.0 MB)
MAX_TTS_PLUS_V2V_BYTES = 9_900_000     # <= 9.90 MB (< 10.0 MB)
MAX_FULL_BUNDLE_BYTES = 11_000_000     # <= 11.00 MB all three modules combined
MAX_VDNA_BYTES = 4_096                 # <= 4 KB ceiling (~600 B typical)

VDNA_MAGIC = b"VDNA"
VDNA_VERSION = 1
VDNA_DIM_TIMBRE = 128
VDNA_DIM_FORMANT = 64
VDNA_DIM_PROSODY = 64
VDNA_TOTAL_DIM = VDNA_DIM_TIMBRE + VDNA_DIM_FORMANT + VDNA_DIM_PROSODY

HMV_MAGIC = b"HMV1"
HMV_VERSION = 1


class VdnaFlags(IntEnum):
    BUILTIN = 0
    CLONED = 1 << 0
    CONSENT_VERIFIED = 1 << 1
    WATERMARK_REQUIRED = 1 << 2


class ModuleKind(IntEnum):
    CORE_TTS = 1
    VOICE_CLONER = 2
    LIVE_V2V = 3
    FRONTEND_ASSETS = 4


class QuantType(IntEnum):
    FP32 = 0
    FP16 = 1
    Q8_0 = 2
    Q4_0 = 3


@dataclass
class VoiceDNA:
    """Compact portable Voice-DNA cartridge encoding disentangled speaker traits."""

    name: str
    timbre: np.ndarray   # (128,) float32 vocal-tract embedding
    formant: np.ndarray  # (64,) float32 harmonic formant tilt for HiFTNet vocoder
    prosody: np.ndarray  # (64,) float32 baseline pitch/energy/pace prior
    flags: int = int(VdnaFlags.BUILTIN)
    watermark_key: int = 0

    def __post_init__(self) -> None:
        self.timbre = np.asarray(self.timbre, dtype=np.float32).reshape(VDNA_DIM_TIMBRE)
        self.formant = np.asarray(self.formant, dtype=np.float32).reshape(VDNA_DIM_FORMANT)
        self.prosody = np.asarray(self.prosody, dtype=np.float32).reshape(VDNA_DIM_PROSODY)

    @property
    def is_cloned(self) -> bool:
        return bool(self.flags & VdnaFlags.CLONED)

    @property
    def watermark_required(self) -> bool:
        return bool(self.flags & VdnaFlags.WATERMARK_REQUIRED)

    def as_vector(self) -> np.ndarray:
        return np.concatenate([self.timbre, self.formant, self.prosody], axis=0)

    def to_bytes(self) -> bytes:
        raw_name = self.name.encode("utf-8")
        if len(raw_name) > 64:
            # Truncate cleanly on UTF-8 codepoint boundary so Devanagari names never split mid-char.
            raw_name = raw_name[:64].decode("utf-8", errors="ignore").encode("utf-8")
        name_bytes = raw_name
        vec_fp16 = self.as_vector().astype(np.float16).tobytes()
        header = struct.pack(
            "<4sBBHIH",
            VDNA_MAGIC,
            VDNA_VERSION,
            len(name_bytes),
            self.flags,
            self.watermark_key & 0xFFFFFFFF,
            VDNA_TOTAL_DIM,
        )
        body = header + name_bytes + vec_fp16
        crc = _fnv1a_64(body)
        out = body + crc
        if len(out) > MAX_VDNA_BYTES:
            raise ValueError(f"VoiceDNA cartridge exceeds {MAX_VDNA_BYTES} bytes: {len(out)}")
        return out

    @classmethod
    def from_bytes(cls, data: bytes) -> "VoiceDNA":
        if len(data) < 22:
            raise ValueError("Truncated VoiceDNA cartridge")
        body, crc = data[:-8], data[-8:]
        if _fnv1a_64(body) != crc:
            raise ValueError("VoiceDNA checksum mismatch")
        magic, ver, name_len, flags, wm_key, total_dim = struct.unpack("<4sBBHIH", body[:14])
        if magic != VDNA_MAGIC or ver != VDNA_VERSION or total_dim != VDNA_TOTAL_DIM:
            raise ValueError("Invalid VoiceDNA header")
        name = body[14 : 14 + name_len].decode("utf-8")
        vec_bytes = body[14 + name_len :]
        vec = np.frombuffer(vec_bytes, dtype=np.float16).astype(np.float32)
        if vec.size != VDNA_TOTAL_DIM:
            raise ValueError(f"Unexpected VoiceDNA vector length: {vec.size}")
        return cls(
            name=name,
            timbre=vec[:VDNA_DIM_TIMBRE],
            formant=vec[VDNA_DIM_TIMBRE : VDNA_DIM_TIMBRE + VDNA_DIM_FORMANT],
            prosody=vec[VDNA_DIM_TIMBRE + VDNA_DIM_FORMANT :],
            flags=flags,
            watermark_key=wm_key,
        )


def make_builtin_personas() -> Dict[str, VoiceDNA]:
    """Generate 6 deterministic curated Indian persona Voice-DNA cartridges."""
    specs = [
        ("ananya_care", 101, 0.25, 0.15, 0.10),     # warm female customer care Hinglish
        ("kavya_metro", 102, 0.35, 0.25, 0.22),     # casual urban female Hinglish
        ("meera_corp", 103, 0.18, 0.08, -0.05),     # crisp enterprise female Indian English
        ("arjun_care", 201, -0.30, -0.18, -0.10),   # warm male customer care Hinglish
        ("rohan_metro", 202, -0.22, -0.10, 0.12),   # casual urban male Hinglish
        ("vikram_corp", 203, -0.38, -0.25, -0.14),  # crisp enterprise male Indian English
    ]
    personas: Dict[str, VoiceDNA] = {}
    for name, seed, timbre_bias, formant_bias, prosody_bias in specs:
        rng = np.random.default_rng(seed)
        timbre = rng.normal(timbre_bias, 0.25, size=VDNA_DIM_TIMBRE).astype(np.float32)
        timbre /= np.linalg.norm(timbre) + 1e-8
        formant = rng.normal(formant_bias, 0.20, size=VDNA_DIM_FORMANT).astype(np.float32)
        prosody = rng.normal(prosody_bias, 0.15, size=VDNA_DIM_PROSODY).astype(np.float32)
        personas[name] = VoiceDNA(
            name=name,
            timbre=timbre,
            formant=formant,
            prosody=prosody,
            flags=int(VdnaFlags.BUILTIN),
            watermark_key=0,
        )
    return personas


@dataclass
class PackedTensorMeta:
    name: str
    quant_type: QuantType
    shape: Tuple[int, ...]
    data_offset: int
    data_size: int
    scale_offset: int
    scale_count: int
    group_size: int


def write_hmv_container(
    kind: ModuleKind,
    tensors: List[Tuple[str, QuantType, Tuple[int, ...], bytes, bytes, int]],
) -> bytes:
    """Serialize quantized tensors into the compact HMV1 binary container."""
    # Directory entries: name_len(H), name, qtype(B), ndim(B), shape(I*ndim),
    # data_offset(Q), data_size(Q), scale_offset(Q), scale_count(I), group_size(H)
    data_chunks: List[bytes] = []
    scale_chunks: List[bytes] = []
    data_cursor = 0
    scale_cursor = 0

    dir_entries: List[bytes] = []
    for name, qtype, shape, qbytes, sbytes, group_size in tensors:
        nb = name.encode("utf-8")
        scount = len(sbytes) // 2  # fp16 scales
        entry = struct.pack("<H", len(nb)) + nb
        entry += struct.pack("<BB", int(qtype), len(shape))
        entry += struct.pack(f"<{len(shape)}I", *shape)
        entry += struct.pack("<QQQIH", data_cursor, len(qbytes), scale_cursor, scount, group_size)
        dir_entries.append(entry)
        data_chunks.append(qbytes)
        scale_chunks.append(sbytes)
        data_cursor += len(qbytes)
        scale_cursor += len(sbytes)

    dir_blob = b"".join(dir_entries)
    scales_blob = b"".join(scale_chunks)
    data_blob = b"".join(data_chunks)

    # Header: magic(4s), version(H), kind(H), num_tensors(I), dir_size(I), scales_size(Q), data_size(Q)
    header = struct.pack(
        "<4sHHIIQQ",
        HMV_MAGIC,
        HMV_VERSION,
        int(kind),
        len(tensors),
        len(dir_blob),
        len(scales_blob),
        len(data_blob),
    )
    return header + dir_blob + scales_blob + data_blob


def read_hmv_container(blob: bytes) -> Tuple[ModuleKind, List[PackedTensorMeta], bytes, bytes]:
    """Read an HMV1 binary container header, tensor directory, scales, and weight payload."""
    if len(blob) < 32:
        raise ValueError("Truncated HMV1 binary")
    magic, ver, kind_id, n_tensors, dir_size, scales_size, data_size = struct.unpack(
        "<4sHHIIQQ", blob[:32]
    )
    if magic != HMV_MAGIC or ver != HMV_VERSION:
        raise ValueError("Invalid HMV1 header")
    pos = 32
    dir_end = pos + dir_size
    metas: List[PackedTensorMeta] = []
    while pos < dir_end:
        (name_len,) = struct.unpack("<H", blob[pos : pos + 2])
        pos += 2
        name = blob[pos : pos + name_len].decode("utf-8")
        pos += name_len
        qtype, ndim = struct.unpack("<BB", blob[pos : pos + 2])
        pos += 2
        shape = struct.unpack(f"<{ndim}I", blob[pos : pos + 4 * ndim])
        pos += 4 * ndim
        doff, dsize, soff, scount, gsize = struct.unpack("<QQQIH", blob[pos : pos + 30])
        pos += 30
        metas.append(
            PackedTensorMeta(
                name=name,
                quant_type=QuantType(qtype),
                shape=shape,
                data_offset=doff,
                data_size=dsize,
                scale_offset=soff,
                scale_count=scount,
                group_size=gsize,
            )
        )
    if len(metas) != n_tensors:
        raise ValueError(f"Tensor count mismatch: {len(metas)} != {n_tensors}")
    scales_blob = blob[dir_end : dir_end + scales_size]
    data_blob = blob[dir_end + scales_size : dir_end + scales_size + data_size]
    return ModuleKind(kind_id), metas, scales_blob, data_blob
