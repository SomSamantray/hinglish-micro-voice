# Hinglish Micro Voice Engine

A modular, zero-GPL Indian English and Hinglish speech synthesis, 3–5 second Voice-DNA cloning, and real-time Live Voice-to-Voice (`V2V`) engine engineered to run offline on standard CPUs across servers, iOS/Android mobile apps, and browser WebAssembly.

## Modular Footprint

All client combinations include the zero-dependency compiled `C++17` SIMD runtime binary (`<= 0.70 MB`), zero-GPL mixlingual Hinglish frontend (`<= 0.85 MB`), and six built-in Indian personas (`<= 2 KB` each):

| Bundle Configuration | Hard Budget | Contents |
|---|---|---|
| Core Live-Reflex Hinglish TTS | `<= 8.1 MB` | Runtime binary + Hinglish frontend + Stage 1 Core (`ALBERT` + `1-Step MeanFlow` + `HiFTNet` with `FP16` final STFT head) + 6 `.vdna` personas |
| Offline TTS + 3–5s Voice Cloning | `<= 9.2 MB` | Core + Stage 2 snap-on slim `ECAPA-TDNN` Voice-DNA cloner (`<= 1.1 MB`) |
| Offline TTS + Live V2V Morphing | `<= 9.9 MB` | Core + Stage 3 snap-on causal Live V2V audio content head (`<= 1.8 MB`) |
| Full All-in-One Suite | `<= 11.0 MB` | Core + Voice-DNA Cloner + Live V2V Head |

## Key Capabilities

- **Zero-GPL Hinglish Frontend:** Tag-free Indian English, Devanagari, Romanized Hindi, and intra-word hybrids (*"booking-wala"*, *"approve-karo"*) with Indic `₹` / lakh / crore / date / OTP expansion and commit-ready `1–2 word` streaming lookahead.
- **Live-Reflex Barge-In & Backchannels:** Sub-25 ms CPU Time-to-First-Audio streaming with sample-to-input-span mapping; `interrupt(played_sample_offset)` renders a `60–120 ms` pitch-matched glottal/breath release at the listener's heard syllable and returns the exact raw unnormalized input character offset.
- **One-Shot `2 KB` Voice-DNA Cloning:** Transcript-free 3–5s enrollment in `< 15 ms` on CPU with explicit speaker consent gating, VAD/SNR validation, and telephony-resilient inaudible provenance watermarking.
- **Real-Time Live V2V:** Causal `<= 25 ms` live speech-to-speech morphing and ambient noise suppression outputting `24 kHz` PCM, `16 kHz` PCM, and `8 kHz` `μ-law` telephony frames.

## Local Build and Verification

```bash
# 1. Build the zero-dependency C++17 SIMD runtime
cmake -S runtime -B runtime/build -DCMAKE_BUILD_TYPE=Release
cmake --build runtime/build

# 2. Run the full test suite
pytest tests/ -v

# 3. Run Node/Web SDK self-test
node sdk/node/index.mjs --self-test

# 4. Run byte-budget, CPU latency/RTF, watermark, and license CI audit
python3 -m hmv.eval.benchmark --ci --check-licenses
```

To compile WebAssembly SIMD (`hmv_runtime.wasm`), run `./runtime/build_wasm.sh` with Emscripten (`em++`) installed.

## Interactive Studio UI (SWAR Console)

Launch the interactive acoustic studio to test live Hinglish micro-span streaming, mid-syllable barge-in rollback, Indian backchannel pads, 3–5s Voice-DNA cloning, provenance watermark inspection, and Stage 3 Live V2V morphing:

```bash
python3 -m hmv.studio --port 7860
# Open http://127.0.0.1:7860
```

Drop Colab-trained `.pt` / `.hmv` exports into `artifacts/trained/` and click **Reload Weights** in the top console bar to switch live between trained neural weights and the native C++17 SIMD core.

## Training on Google Colab (T4 / L4 GPUs)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SomSamantray/hinglish-micro-voice/blob/main/notebooks/colab_t4_l4_pipeline.ipynb)

All training runs exclusively on single-GPU Google Colab `T4` (`16 GB` FP16) or `L4` (`24 GB` BF16) sessions via [`notebooks/colab_t4_l4_pipeline.ipynb`](notebooks/colab_t4_l4_pipeline.ipynb):

1. Mount persistent storage (Google Drive / GCS / S3) for sharded acoustic feature caches and automatic checkpoint resumption across Colab session disconnects.
2. Validate commercial-permissive corpus licenses (`AI4Bharat Rasa` `CC-BY-4.0`, top-SNR `IndicVoices-R` `CC-BY-4.0`, optional cleared `SPICOR`/`SYSPIN`, plus ASR/speaker-filtered phonetic-prompted `IndicF5`/`IndicParler-TTS` switches and studio-sliced mid-syllable barge-in yields).
3. Run **Stage 1** multi-speaker core pretraining + mixed-precision QAT -> freeze core weights -> train additive **Stage 2** Voice-DNA cloner and **Stage 3** Live V2V head -> export packed `.hmv` and `.vdna` artifacts.
