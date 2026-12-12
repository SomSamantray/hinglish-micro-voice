"""Commercial-license-checked dataset manifest and sharded Colab feature cache."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import numpy as np

ALLOWED_COMMERCIAL_LICENSES = frozenset(
    {"CC-BY-4.0", "MIT", "Apache-2.0", "BSD-3-Clause", "PROPRIETARY_CLEARED"}
)
FORBIDDEN_LICENSE_TOKENS = ("GPL", "LGPL", "AGPL", "NC", "NON-COMMERCIAL", "UNVERIFIED", "RESTRICTED")


class LicenseAuditError(ValueError):
    """Raised when a dataset or dependency fails commercial zero-GPL license compliance."""


@dataclass(frozen=True)
class DatasetManifestEntry:
    name: str
    source: str
    license: str
    target_hours: float
    role: str
    verified: bool = True


def default_indic_manifest(spicor_cleared: bool = False) -> List[DatasetManifestEntry]:
    """Return the default 300-400 hour hybrid Indian English / Hinglish dataset plan."""
    entries = [
        DatasetManifestEntry(
            name="ai4bharat_rasa",
            source="ai4bharat/Rasa",
            license="CC-BY-4.0",
            target_hours=40.0,
            role="expressive_studio_and_breath_releases",
            verified=True,
        ),
        DatasetManifestEntry(
            name="ai4bharat_indicvoices_r_top_snr",
            source="ai4bharat/IndicVoices-R",
            license="CC-BY-4.0",
            target_hours=260.0,
            role="stage1_multispeaker_voice_dna_manifold",
            verified=True,
        ),
        DatasetManifestEntry(
            name="filtered_synthetic_hinglish_and_barge_in",
            source="colab_teacher_filtered_indicf5_plus_studio_slicing",
            license="MIT",
            target_hours=50.0,
            role="hinglish_code_switch_backchannels_and_yield_trails",
            verified=True,
        ),
    ]
    if spicor_cleared:
        entries.append(
            DatasetManifestEntry(
                name="iisc_spicor_indian_english",
                source="iisc-spire/SPICOR",
                license="CC-BY-4.0",
                target_hours=35.0,
                role="studio_indian_english_phonetic_anchor",
                verified=True,
            )
        )
    return entries


def validate_manifest_licenses(entries: Sequence[DatasetManifestEntry]) -> None:
    """Enforce zero-GPL, commercial-permissive license clearance across every corpus entry."""
    for entry in entries:
        lic_upper = entry.license.upper()
        if not entry.verified:
            raise LicenseAuditError(
                f"Dataset '{entry.name}' license '{entry.license}' is unverified for commercial redistribution."
            )
        if any(bad in lic_upper for bad in FORBIDDEN_LICENSE_TOKENS):
            raise LicenseAuditError(
                f"Dataset '{entry.name}' carries forbidden license '{entry.license}'."
            )
        if entry.license not in ALLOWED_COMMERCIAL_LICENSES:
            raise LicenseAuditError(
                f"Dataset '{entry.name}' license '{entry.license}' is not in commercial allowlist."
            )


def filter_top_snr_utterances(
    utterances: Iterable[Dict[str, float]],
    min_snr_db: float = 22.0,
    max_hours: float = 280.0,
) -> List[Dict[str, float]]:
    """Select highest-SNR studio-grade utterances up to max_hours for Stage 1 multi-speaker pretraining."""
    eligible = [u for u in utterances if float(u.get("snr_db", 0.0)) >= min_snr_db]
    eligible.sort(key=lambda u: float(u.get("snr_db", 0.0)), reverse=True)
    selected: List[Dict[str, float]] = []
    acc_sec = 0.0
    cap_sec = max_hours * 3600.0
    for item in eligible:
        dur = float(item.get("duration_sec", 0.0))
        if dur <= 0.0:
            continue
        if acc_sec + dur > cap_sec:
            break
        selected.append(item)
        acc_sec += dur
    return selected


class ShardStore:
    """Persistent sharded acoustic/speaker feature cache surviving Google Colab disconnects."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = Path(root_dir)
        self.shards_dir = self.root_dir / "shards"
        self.shards_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root_dir / "shard_index.json"

    def _load_index(self) -> Dict[str, Dict[str, object]]:
        if not self.index_path.exists():
            return {}
        return json.loads(self.index_path.read_text(encoding="utf-8"))

    def _save_index(self, idx: Dict[str, Dict[str, object]]) -> None:
        tmp = self.index_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(idx, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(self.index_path)

    def has_shard(self, shard_id: str) -> bool:
        idx = self._load_index()
        return shard_id in idx and (self.shards_dir / f"{shard_id}.npz").exists()

    def write_shard(self, shard_id: str, arrays: Dict[str, np.ndarray], meta: Dict[str, object]) -> Path:
        out_path = self.shards_dir / f"{shard_id}.npz"
        tmp_path = self.shards_dir / f"{shard_id}.tmp.npz"
        np.savez_compressed(tmp_path, **arrays)
        tmp_path.replace(out_path)
        idx = self._load_index()
        idx[shard_id] = dict(meta)
        self._save_index(idx)
        return out_path

    def load_shard(self, shard_id: str) -> Dict[str, np.ndarray]:
        path = self.shards_dir / f"{shard_id}.npz"
        with np.load(path) as data:
            return {k: data[k].copy() for k in data.files}

    def list_shards(self) -> List[str]:
        return sorted(self._load_index().keys())
