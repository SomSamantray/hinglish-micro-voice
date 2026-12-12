"""Commit-ready micro-span streaming chunker for low-latency LLM token streams."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

from hmv.frontend.g2p import MixlingualG2P, PhonemeSpan

_OPEN_SPAN_TAIL_RE = re.compile(
    r"(?:₹|Rs\.?|INR|\+91|\d[\d,./-]*|[A-Za-z\u0900-\u097F]+-)$",
    re.IGNORECASE,
)
_SENTENCE_END_RE = re.compile(r"(?<!\bRs)(?<!\bDr)(?<!\bMr)(?<!\bMs)(?<!\bSt)[.!?।]\s*$", re.IGNORECASE)
_HOMOGRAPH_WORDS = frozenset({"main", "to", "is", "us", "hum"})


@dataclass(frozen=True)
class CommittedMicroSpan:
    """A commit-ready text micro-span with phonemes and exact raw input character bounds."""

    raw_text: str
    char_start: int
    char_end: int
    spans: Tuple[PhonemeSpan, ...]


class StreamingMicroSpanBuffer:
    """Buffers streaming sub-word tokens until open spans close and lookahead words arrive."""

    def __init__(self, g2p: Optional[MixlingualG2P] = None, lookahead_words: int = 1) -> None:
        self.g2p = g2p or MixlingualG2P()
        self.lookahead_words = max(1, min(2, lookahead_words))
        self._buffer = ""
        self._committed_offset = 0

    def reset(self) -> None:
        self._buffer = ""
        self._committed_offset = 0

    def push(self, token_chunk: str) -> List[CommittedMicroSpan]:
        """Push an incremental LLM text chunk and emit any commit-ready micro-spans."""
        if not token_chunk:
            return []
        self._buffer += token_chunk
        return self._drain(force=False)

    def flush(self) -> List[CommittedMicroSpan]:
        """Force-commit all remaining buffered text immediately."""
        return self._drain(force=True)

    def _drain(self, force: bool) -> List[CommittedMicroSpan]:
        if not self._buffer:
            return []
        if force:
            return [self._emit_slice(len(self._buffer))]

        # Never commit while inside an open word/number/currency/hyphenated span unless whitespace follows.
        if _SENTENCE_END_RE.search(self._buffer):
            return [self._emit_slice(len(self._buffer))]

        # Find completed whitespace-delimited word boundaries.
        boundaries = [m.end() for m in re.finditer(r"\S+\s+", self._buffer)]
        if not boundaries:
            return []

        # Hold back lookahead_words trailing words so opening/boundary Hinglish homographs disambiguate.
        if len(boundaries) <= self.lookahead_words:
            return []

        words = [m.group(0) for m in re.finditer(r"\S+", self._buffer[: boundaries[-1]])]
        if not words:
            return []

        commit_idx = len(boundaries) - self.lookahead_words - 1
        candidate_end = boundaries[commit_idx]
        candidate_text = self._buffer[:candidate_end].rstrip()
        if _OPEN_SPAN_TAIL_RE.search(candidate_text):
            return []

        # If the earliest uncommitted word is an ambiguous homograph, confirm right-context word exists.
        if words[0].lower().strip(",;:") in _HOMOGRAPH_WORDS and len(words) < self.lookahead_words + 1:
            return []

        return [self._emit_slice(candidate_end)]

    def _emit_slice(self, end_idx: int) -> CommittedMicroSpan:
        full_context = self._buffer
        raw_piece = full_context[:end_idx]
        start_offset = self._committed_offset
        end_offset = start_offset + len(raw_piece)
        self._buffer = full_context[end_idx:]
        self._committed_offset = end_offset

        # Phonemize with held lookahead context intact so boundary homographs disambiguate accurately,
        # then retain only spans originating inside the committed slice.
        context_spans = self.g2p.convert(full_context)
        local_spans = [s for s in context_spans if s.char_start < end_idx]
        shifted = tuple(
            PhonemeSpan(
                word=s.word,
                lang=s.lang,
                phonemes=s.phonemes,
                phoneme_ids=s.phoneme_ids,
                char_start=start_offset + s.char_start,
                char_end=start_offset + min(s.char_end, end_idx),
            )
            for s in local_spans
        )
        return CommittedMicroSpan(
            raw_text=raw_piece,
            char_start=start_offset,
            char_end=end_offset,
            spans=shifted,
        )
