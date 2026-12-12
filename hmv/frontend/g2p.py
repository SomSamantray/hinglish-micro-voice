"""Zero-GPL mixlingual Indian English and Hinglish Grapheme-to-Phoneme frontend."""

from __future__ import annotations

import json
import re
import zlib
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from hmv.formats import MAX_FRONTEND_BYTES, ModuleKind, QuantType, read_hmv_container, write_hmv_container
from hmv.frontend.normalizer import NormalizedToken, normalize_indic_text

# Unified Indic-IPA + Indian English phoneme inventory (zero GPL / no eSpeak-NG).
PHONEME_VOCAB: Tuple[str, ...] = (
    "<PAD>", "<BOS>", "<EOS>", "<SP>", "<PAUSE>", "<BREATH>",
    "<BC_HMM>", "<BC_ACHHA>", "<BC_HAAN>", "<BC_EK_SECOND>", "<YIELD_BREATH>",
    # Vowels (shared Indic + Indian English)
    "a", "aː", "i", "iː", "u", "uː", "e", "eː", "ɛ", "o", "oː", "ɔ", "ə", "ʌ", "ɪ", "ʊ",
    "aɪ", "aʊ", "ɔɪ", "ə̃", "ãː", "ĩː", "ũː", "ẽː", "õː",
    # Stops (aspirated + unaspirated + retroflex + dental)
    "p", "pʰ", "b", "bʰ", "t̪", "t̪ʰ", "d̪", "d̪ʰ", "ʈ", "ʈʰ", "ɖ", "ɖʰ",
    "k", "kʰ", "g", "gʰ", "tʃ", "tʃʰ", "dʒ", "dʒʰ",
    # Nasals, liquids, glides, fricatives
    "m", "n", "ɳ", "ŋ", "ɲ", "r", "ɽ", "ɽʰ", "l", "ʋ", "w", "j",
    "f", "v", "s", "z", "ʃ", "ʒ", "h", "ɦ", "x", "ɣ", "q",
    # Prosodic boundary markers
    ",", ".", "?", "!",
)

PHONEME_TO_ID: Dict[str, int] = {p: i for i, p in enumerate(PHONEME_VOCAB)}
ID_TO_PHONEME: Dict[int, str] = {i: p for i, p in enumerate(PHONEME_VOCAB)}

BACKCHANNEL_TOKENS: Dict[str, str] = {
    "hmm": "<BC_HMM>",
    "achha": "<BC_ACHHA>",
    "haan": "<BC_HAAN>",
    "ek_second": "<BC_EK_SECOND>",
}

# High-frequency Romanized Hindi function & conversational lexicon (zero-GPL, curated).
_HINDI_ROMAN_LEXICON: Dict[str, List[str]] = {
    "yaar": ["j", "aː", "r"],
    "ka": ["k", "aː"],
    "ke": ["k", "eː"],
    "ki": ["k", "iː"],
    "ko": ["k", "oː"],
    "hai": ["h", "ɛ"],
    "hain": ["h", "ɛ", "ə̃"],
    "ho": ["h", "oː"],
    "tha": ["t̪ʰ", "aː"],
    "thi": ["t̪ʰ", "iː"],
    "the": ["t̪ʰ", "eː"],
    "kal": ["k", "ə", "l"],
    "aaj": ["aː", "dʒ"],
    "abhi": ["ə", "bʰ", "iː"],
    "subah": ["s", "ʊ", "b", "ə", "h"],
    "shaam": ["ʃ", "aː", "m"],
    "jaldi": ["dʒ", "ə", "l", "d̪", "iː"],
    "thoda": ["t̪ʰ", "oː", "ɽ", "aː"],
    "bahut": ["b", "ə", "h", "ʊ", "t̪"],
    "karo": ["k", "ə", "r", "oː"],
    "kardo": ["k", "ə", "r", "d̪", "oː"],
    "karna": ["k", "ə", "r", "n", "aː"],
    "kara": ["k", "ə", "r", "aː"],
    "aana": ["aː", "n", "aː"],
    "jaana": ["dʒ", "aː", "n", "aː"],
    "jana": ["dʒ", "aː", "n", "aː"],
    "pakka": ["p", "ə", "k", "k", "aː"],
    "na": ["n", "aː"],
    "nahi": ["n", "ə", "h", "ĩː"],
    "nahin": ["n", "ə", "h", "ĩː"],
    "haan": ["h", "ãː"],
    "achha": ["ə", "tʃ", "tʃʰ", "aː"],
    "accha": ["ə", "tʃ", "tʃʰ", "aː"],
    "theek": ["ʈʰ", "iː", "k"],
    "thik": ["ʈʰ", "iː", "k"],
    "mujhe": ["m", "ʊ", "dʒʰ", "eː"],
    "aapka": ["aː", "p", "k", "aː"],
    "aap": ["aː", "p"],
    "mera": ["m", "eː", "r", "aː"],
    "hum": ["h", "ə", "m"],
    "yeh": ["j", "eː", "h"],
    "woh": ["ʋ", "oː"],
    "kya": ["k", "j", "aː"],
    "kyun": ["k", "j", "ũː"],
    "kaise": ["k", "ɛ", "s", "eː"],
    "kab": ["k", "ə", "b"],
    "kahan": ["k", "ə", "h", "ãː"],
    "bhai": ["bʰ", "aː", "iː"],
    "ji": ["dʒ", "iː"],
    "dekhiye": ["d̪", "eː", "kʰ", "i", "j", "eː"],
    "samajh": ["s", "ə", "m", "ə", "dʒʰ"],
    "gaya": ["g", "ə", "j", "aː"],
    "raha": ["r", "ə", "h", "aː"],
    "rahi": ["r", "ə", "h", "iː"],
    "rahe": ["r", "ə", "h", "eː"],
    "lag": ["l", "ə", "g"],
    "wala": ["ʋ", "aː", "l", "aː"],
    "wali": ["ʋ", "aː", "l", "iː"],
    "wale": ["ʋ", "aː", "l", "eː"],
    "milega": ["m", "ɪ", "l", "eː", "g", "aː"],
    "bata": ["b", "ə", "t̪", "aː"],
    "dena": ["d̪", "eː", "n", "aː"],
    "boliye": ["b", "oː", "l", "i", "j", "eː"],
    "ek": ["eː", "k"],
    "toh": ["t̪", "oː"],
    "par": ["p", "ə", "r"],
    "se": ["s", "eː"],
    "mein": ["m", "ẽː"],
    "aaunga": ["aː", "ũː", "g", "aː"],
    "karunga": ["k", "ə", "r", "ũː", "g", "aː"],
}

# Indian English pronunciation overrides (authentic Indian English phonology: retroflex t/d, unaspirated stops).
_INDIAN_ENGLISH_LEXICON: Dict[str, List[str]] = {
    "please": ["p", "l", "iː", "z"],
    "office": ["ɔ", "f", "ɪ", "s"],
    "refund": ["r", "iː", "f", "ʌ", "n", "ɖ"],
    "approve": ["ə", "p", "r", "uː", "ʋ"],
    "update": ["ʌ", "p", "ɖ", "eː", "ʈ"],
    "booking": ["b", "ʊ", "k", "ɪ", "ŋ"],
    "meeting": ["m", "iː", "ʈ", "ɪ", "ŋ"],
    "invoice": ["ɪ", "n", "ʋ", "ɔɪ", "s"],
    "cancel": ["k", "ɛ", "n", "s", "ə", "l"],
    "adjust": ["ə", "ɖ", "dʒ", "ʌ", "s", "ʈ"],
    "print": ["p", "r", "ɪ", "n", "ʈ"],
    "leave": ["l", "iː", "ʋ"],
    "boss": ["b", "ɔ", "s"],
    "second": ["s", "e", "k", "ə", "n", "ɖ"],
    "minute": ["m", "ɪ", "n", "ə", "ʈ"],
    "one": ["ʋ", "ʌ", "n"],
    "two": ["ʈ", "uː"],
    "three": ["t̪ʰ", "r", "iː"],
    "four": ["f", "oː", "r"],
    "five": ["f", "aɪ", "ʋ"],
    "six": ["s", "ɪ", "k", "s"],
    "seven": ["s", "e", "ʋ", "ə", "n"],
    "eight": ["eː", "ʈ"],
    "nine": ["n", "aɪ", "n"],
    "zero": ["z", "iː", "r", "oː"],
    "fifty": ["f", "ɪ", "f", "ʈ", "iː"],
    "hundred": ["h", "ʌ", "n", "ɖ", "r", "ə", "ɖ"],
    "thousand": ["t̪ʰ", "aʊ", "z", "ə", "n", "ɖ"],
    "lakh": ["l", "aː", "kʰ"],
    "crore": ["k", "ə", "r", "oː", "ɽ"],
    "rupees": ["r", "uː", "p", "iː", "z"],
    "cue": ["k", "j", "uː"],
    "road": ["r", "oː", "ɖ"],
    "point": ["p", "ɔɪ", "n", "ʈ"],
    "plus": ["p", "l", "ʌ", "s"],
}

# Homographs disambiguated by right/left lexical context (Hindi vs Indian English).
_HOMOGRAPHS: Dict[str, Tuple[List[str], List[str]]] = {
    "main": (["m", "ɛ", "ə̃"], ["m", "eː", "n"]),      # Hindi "I" vs English "main"
    "to": (["t̪", "oː"], ["ʈ", "uː"]),                 # Hindi "toh" vs English "to"
    "is": (["ɪ", "s"], ["ɪ", "z"]),                    # Hindi "this" vs English "is"
    "us": (["ʊ", "s"], ["ʌ", "s"]),                    # Hindi "that" vs English "us"
    "hum": (["h", "ə", "m"], ["h", "ʌ", "m"]),
}

# Common Hindi suffixes/verbs attached directly to English stems via hyphen or compound form.
_HYBRID_HINDI_SUFFIXES = (
    "wala", "wali", "wale", "karo", "kardo", "karna", "kara", "kar", "milega", "hogaya", "hoga", "hai",
)

# Devanagari character maps (phonetic Indic parser with schwa deletion).
_DEV_VOWELS: Dict[str, List[str]] = {
    "अ": ["ə"], "आ": ["aː"], "इ": ["ɪ"], "ई": ["iː"], "उ": ["ʊ"], "ऊ": ["uː"],
    "ए": ["eː"], "ऐ": ["ɛ"], "ओ": ["oː"], "औ": ["ɔ"], "ऋ": ["r", "ɪ"],
}
_DEV_MATRAS: Dict[str, List[str]] = {
    "ा": ["aː"], "ि": ["ɪ"], "ी": ["iː"], "ु": ["ʊ"], "ू": ["uː"],
    "े": ["eː"], "ै": ["ɛ"], "ो": ["oː"], "ौ": ["ɔ"], "ृ": ["r", "ɪ"],
}
_DEV_CONSONANTS: Dict[str, str] = {
    "क": "k", "ख": "kʰ", "ग": "g", "घ": "gʰ", "ङ": "ŋ",
    "च": "tʃ", "छ": "tʃʰ", "ज": "dʒ", "झ": "dʒʰ", "ञ": "ɲ",
    "ट": "ʈ", "ठ": "ʈʰ", "ड": "ɖ", "ढ": "ɖʰ", "ण": "ɳ",
    "त": "t̪", "थ": "t̪ʰ", "द": "d̪", "ध": "d̪ʰ", "न": "n",
    "प": "p", "फ": "pʰ", "ब": "b", "भ": "bʰ", "म": "m",
    "य": "j", "र": "r", "ल": "l", "व": "ʋ",
    "श": "ʃ", "ष": "ʃ", "स": "s", "ह": "h",
    "ड़": "ɽ", "ढ़": "ɽʰ", "फ़": "f", "ज़": "z", "क़": "q", "ख़": "x", "ग़": "ɣ",
}

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")


@dataclass(frozen=True)
class PhonemeSpan:
    """Phoneme ID sequence for one normalized word linked to raw input character indices."""

    word: str
    lang: str  # "hi", "en", "hinglish", "punct"
    phonemes: Tuple[str, ...]
    phoneme_ids: Tuple[int, ...]
    char_start: int
    char_end: int


def _devanagari_to_phonemes(word: str) -> List[str]:
    phones: List[str] = []
    n = len(word)
    i = 0
    while i < n:
        ch = word[i]
        # Handle nukta combinations (e.g. क + ़)
        if i + 1 < n and word[i + 1] == "़" and (ch + "़") in _DEV_CONSONANTS:
            cons = _DEV_CONSONANTS[ch + "़"]
            i += 2
        elif ch in _DEV_CONSONANTS:
            cons = _DEV_CONSONANTS[ch]
            i += 1
        elif ch in _DEV_VOWELS:
            phones.extend(_DEV_VOWELS[ch])
            i += 1
            continue
        elif ch in ("ं", "ँ"):
            phones.append("ə̃")
            i += 1
            continue
        else:
            i += 1
            continue

        phones.append(cons)
        if i < n and word[i] == "्":  # halant suppresses inherent schwa
            i += 1
        elif i < n and word[i] in _DEV_MATRAS:
            phones.extend(_DEV_MATRAS[word[i]])
            i += 1
        else:
            # Word-final schwa deletion in Hindi (keep schwa if word is single consonant)
            if i < n or len(phones) == 1:
                phones.append("ə")
    return phones


def _fallback_roman_to_phonemes(word: str, indic_style: bool) -> List[str]:
    w = word.lower()
    phones: List[str] = []
    i = 0
    n = len(w)
    digraphs = {
        "kh": "kʰ", "gh": "gʰ", "ch": "tʃ", "jh": "dʒʰ", "sh": "ʃ",
        "th": "t̪ʰ" if indic_style else "t̪ʰ",
        "dh": "d̪ʰ", "ph": "pʰ" if indic_style else "f", "bh": "bʰ",
        "ng": "ŋ", "aa": "aː", "ee": "iː", "oo": "uː", "ai": "ɛ" if indic_style else "aɪ",
        "au": "ɔ" if indic_style else "aʊ",
    }
    singles = {
        "a": "ə" if indic_style else "a", "e": "eː", "i": "ɪ", "o": "oː", "u": "ʊ",
        "b": "b", "c": "k", "d": "d̪" if indic_style else "ɖ", "f": "f", "g": "g",
        "h": "h", "j": "dʒ", "k": "k", "l": "l", "m": "m", "n": "n", "p": "p",
        "q": "k", "r": "r", "s": "s", "t": "t̪" if indic_style else "ʈ",
        "v": "ʋ", "w": "ʋ", "x": "k", "y": "j", "z": "z",
    }
    while i < n:
        if i + 2 <= n and w[i : i + 2] in digraphs:
            phones.append(digraphs[w[i : i + 2]])
            i += 2
        else:
            ph = singles.get(w[i])
            if ph:
                phones.append(ph)
            i += 1
    return phones or ["ə"]


class MixlingualG2P:
    """Zero-GPL tag-free Indian English / Devanagari / Romanized Hinglish G2P."""

    def __init__(
        self,
        hindi_lexicon: Optional[Dict[str, List[str]]] = None,
        english_lexicon: Optional[Dict[str, List[str]]] = None,
    ) -> None:
        self.hindi_lexicon = dict(hindi_lexicon or _HINDI_ROMAN_LEXICON)
        self.english_lexicon = dict(english_lexicon or _INDIAN_ENGLISH_LEXICON)

    def _is_hindi_context(self, tokens: Sequence[NormalizedToken], idx: int) -> bool:
        score = 0
        for offset in (-2, -1, 1, 2):
            j = idx + offset
            if 0 <= j < len(tokens) and not tokens[j].is_punct:
                w = tokens[j].text.lower()
                if _DEVANAGARI_RE.search(w) or w in self.hindi_lexicon:
                    score += 1
                elif w in self.english_lexicon:
                    score -= 1
        return score >= 0

    def _phonemize_single(
        self, word: str, hindi_ctx: bool
    ) -> Tuple[str, List[str]]:
        if _DEVANAGARI_RE.search(word):
            return "hi", _devanagari_to_phonemes(word)
        low = word.lower()
        if low in _HOMOGRAPHS:
            hi_p, en_p = _HOMOGRAPHS[low]
            return ("hi", list(hi_p)) if hindi_ctx else ("en", list(en_p))
        if "-" in low:
            parts = [p for p in low.split("-") if p]
            combined: List[str] = []
            langs = set()
            for p in parts:
                plang, pphones = self._phonemize_single(p, hindi_ctx=hindi_ctx)
                langs.add(plang)
                combined.extend(pphones)
            return ("hinglish" if len(langs) > 1 else next(iter(langs), "en")), combined
        if low in self.hindi_lexicon:
            return "hi", list(self.hindi_lexicon[low])
        if low in self.english_lexicon:
            return "en", list(self.english_lexicon[low])
        # Intra-word compound suffix detection (e.g., "bookingwala")
        for suf in _HYBRID_HINDI_SUFFIXES:
            if low.endswith(suf) and len(low) > len(suf) + 2:
                stem = low[: -len(suf)]
                _, s_phones = self._phonemize_single(stem, hindi_ctx=False)
                h_phones = self.hindi_lexicon.get(suf, _fallback_roman_to_phonemes(suf, True))
                return "hinglish", s_phones + list(h_phones)
        return ("hi" if hindi_ctx else "en"), _fallback_roman_to_phonemes(low, indic_style=hindi_ctx)

    def convert(self, raw_text: str) -> List[PhonemeSpan]:
        """Normalize raw Hinglish/English/Devanagari text and produce unified PhonemeSpans."""
        _, tokens = normalize_indic_text(raw_text)
        spans: List[PhonemeSpan] = []
        for idx, tok in enumerate(tokens):
            if tok.is_punct:
                sym = tok.text if tok.text in PHONEME_TO_ID else "<PAUSE>"
                spans.append(
                    PhonemeSpan(
                        word=tok.text,
                        lang="punct",
                        phonemes=(sym,),
                        phoneme_ids=(PHONEME_TO_ID[sym],),
                        char_start=tok.char_start,
                        char_end=tok.char_end,
                    )
                )
                continue
            hi_ctx = self._is_hindi_context(tokens, idx)
            lang, phones = self._phonemize_single(tok.text, hindi_ctx=hi_ctx)
            # Co-articulated space marker preserves smooth cross-language prosody without artificial stops
            ids = tuple(PHONEME_TO_ID.get(p, PHONEME_TO_ID["ə"]) for p in phones)
            spans.append(
                PhonemeSpan(
                    word=tok.text,
                    lang=lang,
                    phonemes=tuple(phones),
                    phoneme_ids=ids,
                    char_start=tok.char_start,
                    char_end=tok.char_end,
                )
            )
        return spans

    def backchannel_ids(self, cue_name: str) -> Tuple[int, ...]:
        key = cue_name.strip().lower().replace(" ", "_")
        if key not in BACKCHANNEL_TOKENS:
            raise ValueError(f"Unknown backchannel cue: {cue_name}")
        return (PHONEME_TO_ID[BACKCHANNEL_TOKENS[key]],)

    def pack_assets(self) -> bytes:
        """Serialize compact zero-GPL lexicon + G2P tables into an HMV1 frontend blob."""
        payload = json.dumps(
            {
                "vocab": PHONEME_VOCAB,
                "hi": self.hindi_lexicon,
                "en": self.english_lexicon,
            },
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
        compressed = zlib.compress(payload, level=9)
        blob = write_hmv_container(
            ModuleKind.FRONTEND_ASSETS,
            [("frontend_g2p_zlib", QuantType.Q8_0, (len(compressed),), compressed, b"", 1)],
        )
        if len(blob) > MAX_FRONTEND_BYTES:
            raise ValueError(f"Frontend asset blob exceeds {MAX_FRONTEND_BYTES} bytes: {len(blob)}")
        return blob

    @classmethod
    def from_packed_assets(cls, blob: bytes) -> "MixlingualG2P":
        kind, metas, _, data = read_hmv_container(blob)
        if kind != ModuleKind.FRONTEND_ASSETS or not metas:
            raise ValueError("Invalid frontend asset container")
        m = metas[0]
        raw = zlib.decompress(data[m.data_offset : m.data_offset + m.data_size])
        parsed = json.loads(raw.decode("utf-8"))
        return cls(hindi_lexicon=parsed["hi"], english_lexicon=parsed["en"])
