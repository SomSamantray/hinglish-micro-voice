"""Mixed INT4 / INT8 / FP16 packer preserving FP16 on sensitive vocoder output layers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

from hmv.formats import ModuleKind, QuantType, read_hmv_container, write_hmv_container

# Vocoder harmonic excitation & final STFT magnitude/phase projections MUST stay FP16
# to prevent metallic phase artifacts during low-bit quantization.
FP16_SENSITIVE_SUBSTRINGS: Tuple[str, ...] = (
    "final_stft_proj",
    "harmonic_source_proj",
    "out_norm",
)


@dataclass
class PackReport:
    total_bytes: int
    tensor_count: int
    counts_by_quant: Dict[str, int]
    bytes_by_quant: Dict[str, int]
    fp16_preserved_names: List[str]


def _quantize_q8_0(arr: np.ndarray, group_size: int = 32) -> Tuple[bytes, bytes]:
    flat = arr.astype(np.float32).reshape(-1)
    pad = (-flat.size) % group_size
    if pad:
        flat = np.pad(flat, (0, pad))
    groups = flat.reshape(-1, group_size)
    max_abs = np.max(np.abs(groups), axis=1)
    scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float16)
    scales_f32 = scales.astype(np.float32)[:, None]
    q = np.clip(np.round(groups / scales_f32), -127, 127).astype(np.int8)
    return q.tobytes(), scales.tobytes()


def _dequantize_q8_0(qbytes: bytes, sbytes: bytes, shape: Tuple[int, ...], group_size: int) -> np.ndarray:
    scales = np.frombuffer(sbytes, dtype=np.float16).astype(np.float32)
    q = np.frombuffer(qbytes, dtype=np.int8).reshape(-1, group_size).astype(np.float32)
    deq = (q * scales[:, None]).reshape(-1)
    total = int(np.prod(shape))
    return deq[:total].reshape(shape)


def _quantize_q4_0(arr: np.ndarray, group_size: int = 32) -> Tuple[bytes, bytes]:
    flat = arr.astype(np.float32).reshape(-1)
    pad = (-flat.size) % group_size
    if pad:
        flat = np.pad(flat, (0, pad))
    groups = flat.reshape(-1, group_size)
    max_abs = np.max(np.abs(groups), axis=1)
    scales = np.where(max_abs > 1e-8, max_abs / 7.0, 1.0).astype(np.float16)
    scales_f32 = scales.astype(np.float32)[:, None]
    q = np.clip(np.round(groups / scales_f32), -7, 7).astype(np.int8)
    # Shift [-7, 7] -> [0, 14] and pack two 4-bit nibbles per byte.
    u = (q + 7).astype(np.uint8).reshape(-1, 2)
    packed = ((u[:, 0] & 0x0F) | ((u[:, 1] & 0x0F) << 4)).astype(np.uint8)
    return packed.tobytes(), scales.tobytes()


def _dequantize_q4_0(qbytes: bytes, sbytes: bytes, shape: Tuple[int, ...], group_size: int) -> np.ndarray:
    scales = np.frombuffer(sbytes, dtype=np.float16).astype(np.float32)
    packed = np.frombuffer(qbytes, dtype=np.uint8)
    lo = (packed & 0x0F).astype(np.int8) - 7
    hi = ((packed >> 4) & 0x0F).astype(np.int8) - 7
    unpacked = np.stack([lo, hi], axis=1).reshape(-1, group_size).astype(np.float32)
    deq = (unpacked * scales[:, None]).reshape(-1)
    total = int(np.prod(shape))
    return deq[:total].reshape(shape)


def select_quant_type(name: str, tensor: torch.Tensor, kind: ModuleKind) -> QuantType:
    """Choose heterogeneous bit-width per layer to balance size against MOS fidelity."""
    if any(tok in name for tok in FP16_SENSITIVE_SUBSTRINGS):
        return QuantType.FP16
    if tensor.ndim <= 1 or tensor.numel() < 1024:
        return QuantType.FP16
    if kind == ModuleKind.CORE_TTS:
        # Vocoder middle blocks use INT8; ALBERT & MeanFlow linear/conv weights use INT4.
        if name.startswith("vocoder."):
            return QuantType.Q8_0
        return QuantType.Q4_0
    # Cloner and Live V2V heads default to Q8_0 for crisp speaker/content fidelity.
    return QuantType.Q8_0


def pack_module_to_hmv(
    module: nn.Module,
    kind: ModuleKind,
    group_size: int = 32,
) -> Tuple[bytes, PackReport]:
    """Pack a PyTorch module into a heterogeneous INT4/INT8/FP16 HMV1 binary artifact."""
    packed_tensors = []
    counts: Dict[str, int] = {"FP16": 0, "Q8_0": 0, "Q4_0": 0}
    byte_totals: Dict[str, int] = {"FP16": 0, "Q8_0": 0, "Q4_0": 0}
    fp16_preserved: List[str] = []

    for name, param in module.state_dict().items():
        if not param.is_floating_point():
            continue
        arr = param.detach().cpu().numpy()
        qtype = select_quant_type(name, param, kind)
        if qtype == QuantType.FP16:
            qbytes = arr.astype(np.float16).tobytes()
            sbytes = b""
            if any(tok in name for tok in FP16_SENSITIVE_SUBSTRINGS):
                fp16_preserved.append(name)
        elif qtype == QuantType.Q8_0:
            qbytes, sbytes = _quantize_q8_0(arr, group_size=group_size)
        elif qtype == QuantType.Q4_0:
            qbytes, sbytes = _quantize_q4_0(arr, group_size=group_size)
        else:
            qbytes = arr.astype(np.float32).tobytes()
            sbytes = b""

        packed_tensors.append((name, qtype, tuple(arr.shape), qbytes, sbytes, group_size))
        counts[qtype.name] = counts.get(qtype.name, 0) + 1
        byte_totals[qtype.name] = byte_totals.get(qtype.name, 0) + len(qbytes) + len(sbytes)

    blob = write_hmv_container(kind, packed_tensors)
    report = PackReport(
        total_bytes=len(blob),
        tensor_count=len(packed_tensors),
        counts_by_quant=counts,
        bytes_by_quant=byte_totals,
        fp16_preserved_names=fp16_preserved,
    )
    return blob, report


def unpack_hmv_to_state_dict(blob: bytes) -> Tuple[ModuleKind, Dict[str, torch.Tensor]]:
    """Unpack an HMV1 binary back into a PyTorch float32 state_dict."""
    kind, metas, scales_blob, data_blob = read_hmv_container(blob)
    state: Dict[str, torch.Tensor] = {}
    for m in metas:
        qbytes = data_blob[m.data_offset : m.data_offset + m.data_size]
        sbytes = scales_blob[m.scale_offset : m.scale_offset + m.scale_count * 2]
        if m.quant_type == QuantType.FP16:
            arr = np.frombuffer(qbytes, dtype=np.float16).astype(np.float32).reshape(m.shape)
        elif m.quant_type == QuantType.Q8_0:
            arr = _dequantize_q8_0(qbytes, sbytes, m.shape, m.group_size)
        elif m.quant_type == QuantType.Q4_0:
            arr = _dequantize_q4_0(qbytes, sbytes, m.shape, m.group_size)
        else:
            arr = np.frombuffer(qbytes, dtype=np.float32).reshape(m.shape)
        state[m.name] = torch.from_numpy(arr.copy())
    return kind, state
