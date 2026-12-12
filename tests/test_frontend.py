"""Tests for zero-GPL Indic normalization, Hinglish G2P, and streaming micro-spans."""

from hmv.formats import MAX_FRONTEND_BYTES, VoiceDNA, make_builtin_personas
from hmv.frontend import MixlingualG2P, StreamingMicroSpanBuffer, normalize_indic_text


def test_mixed_hinglish_indian_currency_and_source_spans() -> None:
    raw = "Yaar, Q3 ka refund ₹1,50,000 hai, jaldi approve-karo please."
    norm, tokens = normalize_indic_text(raw)
    assert "one lakh fifty thousand rupees" in norm
    assert "cue three" in norm

    # Every expanded word from ₹1,50,000 maps cleanly back to the exact raw currency substring.
    rupee_tokens = [t for t in tokens if t.text in {"lakh", "thousand", "rupees"}]
    assert rupee_tokens
    for t in rupee_tokens:
        assert raw[t.char_start : t.char_end] == "₹1,50,000"

    g2p = MixlingualG2P()
    spans = g2p.convert(raw)
    approve_span = next(s for s in spans if s.word == "approve-karo")
    assert approve_span.lang == "hinglish"
    assert len(approve_span.phoneme_ids) >= 6
    assert raw[approve_span.char_start : approve_span.char_end] == "approve-karo"


def test_devanagari_homographs_dates_and_otps() -> None:
    g2p = MixlingualG2P()

    # Devanagari mixed with English word without language tags
    dev_spans = g2p.convert("कल मुझे office जाना है")
    langs = [s.lang for s in dev_spans]
    assert langs == ["hi", "hi", "en", "hi", "hi"]

    # Homograph "main" disambiguated by lexical context
    hi_main = g2p.convert("main kal aaunga")[0]
    en_main = g2p.convert("main road please")[0]
    assert hi_main.lang == "hi"
    assert en_main.lang == "en"
    assert hi_main.phonemes != en_main.phonemes

    # Dates and OTP digit expansion
    norm_meta, _ = normalize_indic_text("Meeting 15/08/2026 ko hai, OTP 482910 hai.")
    assert "fifteen august twenty twenty six" in norm_meta
    assert "four eight two nine one zero" in norm_meta


def test_streaming_micro_span_holds_currency_and_homographs() -> None:
    streamer = StreamingMicroSpanBuffer(lookahead_words=1)
    # Feed sub-word BPE pieces of a currency token; must not commit mid-number
    assert streamer.push("₹") == []
    assert streamer.push("1,") == []
    assert streamer.push("50,") == []
    assert streamer.push("000") == []

    # Closing whitespace + lookahead word allows commit with intact ₹1,50,000 expansion
    emitted = streamer.push(" hai ")
    flushed = streamer.flush()
    all_chunks = emitted + flushed
    joined = "".join(c.raw_text for c in all_chunks)
    assert joined == "₹1,50,000 hai "
    all_words = [s.word for c in all_chunks for s in c.spans]
    assert "lakh" in all_words and "rupees" in all_words

    # Ambiguous opening homograph waits for right context before committing
    streamer.reset()
    assert streamer.push("main ") == []
    chunks = streamer.push("kal aaunga") + streamer.flush()
    first_span = chunks[0].spans[0]
    assert first_span.word == "main"
    assert first_span.lang == "hi"


def test_frontend_packed_assets_and_builtin_vdna_sizes() -> None:
    g2p = MixlingualG2P()
    blob = g2p.pack_assets()
    assert len(blob) <= MAX_FRONTEND_BYTES
    restored = MixlingualG2P.from_packed_assets(blob)
    assert restored.convert("booking-wala")[0].phoneme_ids == g2p.convert("booking-wala")[0].phoneme_ids

    personas = make_builtin_personas()
    assert len(personas) == 6
    for name, vdna in personas.items():
        raw = vdna.to_bytes()
        assert len(raw) <= 2048
        roundtrip = VoiceDNA.from_bytes(raw)
        assert roundtrip.name == name
        assert not roundtrip.is_cloned
