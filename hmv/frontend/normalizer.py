"""Zero-GPL Indic and Indian English context normalizer with source-span tracking."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Tuple

_ONES = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
]
_TENS = [
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"
]

_MONTHS = {
    1: "january", 2: "february", 3: "march", 4: "april", 5: "may", 6: "june",
    7: "july", 8: "august", 9: "september", 10: "october", 11: "november", 12: "december",
}

_ACRONYMS = {
    "UPI": "you pee eye",
    "OTP": "oh tee pee",
    "KYC": "kay why see",
    "EMI": "ee em eye",
    "GST": "jee ess tee",
    "PAN": "pee ay en",
    "API": "ay pee eye",
    "AI": "ay eye",
    "TTS": "tee tee ess",
    "V2V": "vee to vee",
    "CPU": "see pee you",
    "GPU": "jee pee you",
    "INR": "rupees",
    "RS": "rupees",
    "PIN": "pin",
    "IFSC": "eye eff ess see",
}

_DIGIT_WORDS = {str(i): _ONES[i] for i in range(10)}

_LETTER_NAMES = {
    "A": "ay", "B": "bee", "C": "see", "D": "dee", "E": "ee", "F": "eff",
    "G": "jee", "H": "aitch", "I": "eye", "J": "jay", "K": "kay", "L": "ell",
    "M": "em", "N": "en", "O": "oh", "P": "pee", "Q": "cue", "R": "are",
    "S": "ess", "T": "tee", "U": "you", "V": "vee", "W": "double you",
    "X": "ex", "Y": "why", "Z": "zed",
}


@dataclass(frozen=True)
class NormalizedToken:
    """One normalized spoken word linked back to its raw unnormalized input slice."""

    text: str
    char_start: int
    char_end: int
    is_punct: bool = False


def _under_thousand_en(n: int) -> str:
    parts: List[str] = []
    if n >= 100:
        parts.append(f"{_ONES[n // 100]} hundred")
        n %= 100
    if n >= 20:
        t = _TENS[n // 10]
        o = _ONES[n % 10] if n % 10 else ""
        parts.append(f"{t} {o}".strip())
    elif n > 0 or not parts:
        parts.append(_ONES[n])
    return " ".join(parts)


def number_to_indian_words(n: int) -> str:
    """Convert non-negative integer into natural Indian numbering (lakh / crore)."""
    if n < 0:
        return "minus " + number_to_indian_words(-n)
    if n == 0:
        return "zero"

    parts: List[str] = []
    crores, rem = divmod(n, 10_000_000)
    if crores:
        parts.append(f"{number_to_indian_words(crores)} crore")
    lakhs, rem = divmod(rem, 100_000)
    if lakhs:
        parts.append(f"{_under_thousand_en(lakhs)} lakh")
    thousands, rem = divmod(rem, 1_000)
    if thousands:
        parts.append(f"{_under_thousand_en(thousands)} thousand")
    if rem:
        parts.append(_under_thousand_en(rem))
    return " ".join(parts)


def _expand_decimal_indian(raw_num: str) -> str:
    clean = raw_num.replace(",", "")
    if "." in clean:
        whole_s, frac_s = clean.split(".", 1)
        whole = number_to_indian_words(int(whole_s)) if whole_s else "zero"
        frac = " ".join(_DIGIT_WORDS[c] for c in frac_s if c.isdigit())
        return f"{whole} point {frac}".strip()
    return number_to_indian_words(int(clean))


def _expand_digits(raw: str) -> str:
    return " ".join(_DIGIT_WORDS[c] for c in raw if c.isdigit())


def _expand_date(day_s: str, month_s: str, year_s: str) -> str:
    day = int(day_s)
    month = int(month_s)
    year = int(year_s)
    if month < 1 or month > 12 or day < 1 or day > 31:
        return f"{_expand_digits(day_s)} {_expand_digits(month_s)} {_expand_digits(year_s)}"
    day_w = _under_thousand_en(day)
    month_w = _MONTHS[month]
    if 2000 <= year <= 2099:
        year_w = f"twenty {_under_thousand_en(year - 2000)}" if year > 2000 else "two thousand"
    elif 1900 <= year <= 1999:
        year_w = f"nineteen {_under_thousand_en(year - 1900)}"
    else:
        year_w = number_to_indian_words(year)
    return f"{day_w} {month_w} {year_w}"


# Tokenization regex matching currency, dates, phones, alphanumeric codes, Devanagari/Latin words, and punctuation.
_TOKEN_RE = re.compile(
    r"(?P<currency>(?:₹|Rs\.?\s?|INR\s?)\d[\d,]*(?:\.\d+)?(?:\s?(?:lakh|lakhs|crore|crores|cr|k)\b)?)"
    r"|(?P<phone>\+91[\s-]?\d{5}[\s-]?\d{5})"
    r"|(?P<date>\b\d{1,2}[/-]\d{1,2}[/-]\d{4}\b)"
    r"|(?P<mixed_acronym>\bV2V\b)"
    r"|(?P<alnum_code>\b[A-Z]{1,3}\d{1,2}\b)"
    r"|(?P<number>\b\d[\d,]*(?:\.\d+)?\b)"
    r"|(?P<word>[\u0900-\u097FA-Za-z]+(?:-[\u0900-\u097FA-Za-z]+)*)"
    r"|(?P<punct>[.,!?;:।—–])",
    re.IGNORECASE,
)


def normalize_indic_text(text: str) -> Tuple[str, List[NormalizedToken]]:
    """Expand Indic currency, lakh/crore numbers, dates, OTPs, and acronyms with source spans."""
    tokens: List[NormalizedToken] = []
    prev_word_lower = ""

    for m in _TOKEN_RE.finditer(text):
        kind = m.lastgroup
        raw = m.group(0)
        start, end = m.start(), m.end()

        if kind == "punct":
            tokens.append(NormalizedToken(text=raw, char_start=start, char_end=end, is_punct=True))
            continue

        expanded = raw
        if kind == "currency":
            body = re.sub(r"^(?:₹|Rs\.?\s?|INR\s?)", "", raw, flags=re.IGNORECASE).strip()
            unit_m = re.search(r"\s?(lakh|lakhs|crore|crores|cr|k)$", body, flags=re.IGNORECASE)
            unit_word = ""
            if unit_m:
                u = unit_m.group(1).lower()
                unit_word = {"lakh": "lakh", "lakhs": "lakh", "crore": "crore", "crores": "crore", "cr": "crore", "k": "thousand"}[u]
                body = body[: unit_m.start()].strip()
            num_words = _expand_decimal_indian(body)
            expanded = f"{num_words} {unit_word} rupees".replace("  ", " ").strip()
        elif kind == "phone":
            digits = re.sub(r"\D", "", raw)
            expanded = "plus " + _expand_digits(digits)
        elif kind == "date":
            d, mo, yr = re.split(r"[/-]", raw)
            expanded = _expand_date(d, mo, yr)
        elif kind == "mixed_acronym":
            expanded = _ACRONYMS[raw.upper()]
        elif kind == "alnum_code":
            if raw.upper() in _ACRONYMS:
                expanded = _ACRONYMS[raw.upper()]
            else:
                letters = " ".join(_LETTER_NAMES.get(c.upper(), c.lower()) for c in raw if c.isalpha())
                digits = number_to_indian_words(int("".join(c for c in raw if c.isdigit())))
                expanded = f"{letters} {digits}".strip()
        elif kind == "number":
            clean = raw.replace(",", "")
            if prev_word_lower in {"otp", "pin", "code", "number", "mobile", "phone"} or (
                clean.isdigit() and len(clean) in {6, 10} and "," not in raw
            ):
                expanded = _expand_digits(clean)
            else:
                expanded = _expand_decimal_indian(raw)
        elif kind == "word":
            if raw.isupper() and raw in _ACRONYMS:
                expanded = _ACRONYMS[raw]
            else:
                expanded = raw

        for piece in expanded.split():
            tokens.append(NormalizedToken(text=piece, char_start=start, char_end=end, is_punct=False))
            prev_word_lower = piece.lower()

    normalized = " ".join(t.text for t in tokens)
    return normalized, tokens
