---
title: Hinglish Micro Voice Engine - Plan
type: feat
date: 2026-12-12
topic: hinglish-micro-voice-engine
artifact_contract: ce-unified-plan/v1
product_contract_source: ce-brainstorm
execution: code
---

# Hinglish Micro Voice Engine - Plan

## Goal Capsule

- **Objective:** Enable developers and voice platforms to run natural, unscripted Indian English and Hinglish voice interactions—from streaming text or live microphone audio, in curated or user-cloned voices—locally across phones, browsers, and CPU call servers with human interruption reflexes and zero per-character cloud API fees.
- **Means:** Modular neural speech engine trained via multi-stage teacher distillation on Google Colab T4/L4 GPUs over 300–400 hours of studio audio, pairing a shared Live-Reflex speech generator with portable Voice-DNA cartridges and snap-on voice-cloning and live Voice-to-Voice heads (`KTD1`–`KTD6`).
- **Product authority:** Settled product decisions and requirements (`R1`–`R20`) govern product behavior and resource budgets; `KTD1`–`KTD6` govern implementation mechanisms within those constraints.
- **Execution profile:** Single-repository greenfield build shipping in one coherent commit/PR series across seven implementation units (`U1`–`U7`) with native `C++17` compilation, PyTorch architecture/packer modules, turnkey Colab T4/L4 training scripts/notebook, and full automated verification (zero local laptop GPU training per `R18`).
- **Stop conditions:** Stop if compiled native runtime binary plus packed quantized core exceeds `8.1 MB` (`R1`), combined builds exceed `10.0 MB` (`R2`/`R3`), any `GPL` dependency enters the build (`R5`), or any core unit/integration test fails.
- **Open blockers:** None.

---

## Product Contract

### Summary

We are building a modular, cross-platform Indian English and Hinglish speech engine centered on a compact Live-Reflex TTS player with six built-in Indian personas, sub-second token streaming, natural mid-syllable interruption trail-offs with spoken-word rollback, and tone-matched Indian listening cues. Two snap-on cartridges extend the same core generator without duplicating weights: a one-shot cloner that compiles a short voice sample into a tiny accent-safe Voice-DNA file, and a real-time Voice-to-Voice audio head that morphs live incoming speech into any Voice-DNA persona while stripping ambient noise. All modules train sequentially on Google Colab T4/L4 GPUs over a curated studio and synthetic code-switched corpus, keeping single-feature client builds under the 10 MB mark.

### Problem Frame

Teams shipping conversational voice products for Indian users currently face an expensive three-way compromise. Cloud voice APIs such as Sarvam Bulbul, ElevenLabs Flash, and Cartesia deliver warm Indian accents and low server latency, yet charge recurring per-character fees, degrade or fail on congested mobile networks, cannot embed offline inside mobile apps or browser widgets, and expose an immediate bot tell by cutting audio dead mid-syllable when a human caller interrupts.

Existing open-source alternatives break down from the opposite direction. High-naturalness speech and zero-shot cloning models such as Kokoro-82M, Supertonic, Pocket TTS, and IndicF5 weigh between 236 MB and over 1 GB, spending vast parameter budgets re-encoding reference audio on every turn while leaking foreign accents across Hindi-English switches. Ultra-small offline engines under 25 MB such as KittenTTS Pico/Nano, Nix-TTS, and stripped VITS checkpoints lack native Romanized Hinglish code-switching, flatten human pitch variance into monotonous GPS-like cadence, and silently rely on external GPLv3 phonemizers like `eSpeak-NG` that add tens of megabytes and taint commercial mobile SDKs. Meanwhile, end-to-end conversational Speech-to-Speech LLMs start at 0.5B–7B parameters, placing them orders of magnitude outside client bundle budgets and single-GPU Colab training limits while reasoning worse than dedicated text LLMs.

### Key Decisions

- **Modular core plus snap-on cartridges** (session-settled: user-approved — chosen over a monolithic ~11 MB all-in-one binary and a server-only cloning split: keeps TTS-only, TTS-plus-cloning, and TTS-plus-V2V client builds each under 10 MB while permitting offline full-bundle deployment). Separates the shared Hinglish player from optional on-device voice enrollment and live audio morphing so client bundles pay only for active capabilities. Governs R1, R2, R3, R20.
- **Live-Reflex duplex primitives built into the speech generator** (session-settled: user-directed — chosen over sentence-buffered monologue synthesis: eliminates dead-air waiting and abrupt mid-word audio cuts that expose AI bots). Embeds causal low-lookahead streaming, pitch-matched mid-syllable interruption trail-offs with word-index reporting, and conversational Indian backchannels directly into the model runtime. Governs R9, R10, R11.
- **Shared studio-human generator for both TTS and Live V2V** (session-settled: user-approved — chosen over building a standalone V2V model or a multi-hundred-megabyte Speech-to-Speech LLM: reuses the entire speech decoder and persona system with only a small causal audio content head while leaving dialogue reasoning to external LLMs or human agents). Routes both normalized Hinglish text representations and live speech content features into one expressive frequency-domain generator. Governs R1, R3, R16, R17.
- **One-shot transcript-free Voice-DNA compilation** (session-settled: user-directed — chosen over fixed-voices-only and per-turn reference-audio cross-attention: unlocks instant short-clip voice cloning across Hinglish TTS and Live V2V with zero per-turn latency penalty). Compiles physical vocal-tract timbre and formant envelope once at enrollment into the exact cartridge format used by built-in personas, stripping source-clip accent leakage. Governs R2, R12, R13, R14.
- **Staged Colab T4/L4 training on a curated 300–400 hour hybrid corpus** (session-settled: user-directed — chosen over noisy thousand-hour raw scraping, laptop training, or holding release until un-staged training finishes: protects studio voice fidelity within single-GPU Colab session windows while shipping all stages). Blends commercial-permissive studio speech with teacher-generated Romanized Hinglish, backchannels, and interruption trails across resumable checkpoints. Governs R18, R19, R20.
- **Zero-GPL mixlingual Hinglish frontend**. Replaces `eSpeak-NG` and bulky external transliterators with a permissive, sub-megabyte unified phonetic and Indic text-normalization pipeline so commercial mobile and browser distributions stay legally unencumbered and within size caps. Governs R1, R5, R6, R7.
- **Enrollment consent gate and inaudible provenance watermarking**. Protects commercial deployments of short-clip transcript-free voice cloning against non-consensual impersonation and spoofing abuse without adding perceptible audio artifacts. Governs R15.

```mermaid
flowchart TB
  subgraph Inputs["Runtime Inputs"]
    Txt["Streaming Hinglish / English Text"]
    Ref["3-5s Reference Voice Clip + Consent Flag"]
    Mic["Live Microphone / Telephony Speech Stream"]
  end

  subgraph Modules["Modular Snap-On Frontends"]
    FE["Zero-GPL Mixlingual Hinglish Frontend (Core)"]
    Cloner["Snap-On Voice-DNA Compiler (Stage 2)"]
    V2VHead["Snap-On Causal Live V2V Content Head (Stage 3)"]
  end

  subgraph Core["Shared Live-Reflex Speech Generator (Core)"]
    VDNA["Portable Voice-DNA Cartridges (6 Built-In + Cloned)"]
    Gen["Causal Expressive Prosody + Harmonic-iSTFT Generator"]
    Reflex["Live-Reflex Controller: Backchannels + Barge-In Yield"]
  end

  subgraph Outputs["Production Outputs"]
    Audio["Streaming Audio + Frame-to-Text Span Metadata"]
    Offset["Exact Unnormalized Input-Text Offset on Interruption"]
  end

  Txt --> FE --> Gen
  Ref --> Cloner --> VDNA
  Mic --> V2VHead --> Gen
  VDNA --> Gen
  Reflex --> Gen
  Gen --> Audio
  Reflex --> Offset
```

### Actors

- A1. **Application Developer / Platform Integrator** — embeds the speech SDK into telephony voice-agent servers, iOS/Android mobile applications, or browser WebAssembly widgets, selecting which snap-on modules to bundle.
- A2. **End Listener / Caller** — converses with a voice agent or app in Indian English, Hindi, or mixed Hinglish, interrupting mid-sentence and expecting immediate, human-sounding responses.
- A3. **Voice Donor / Live Speaker** — provides either a short reference clip with consent to enroll a custom Voice-DNA cartridge, or speaks live through the V2V head for real-time voice morphing and noise removal.
- A4. **ML Training Operator** — executes and resumes the multi-stage dataset curation, teacher distillation, and quantization workflows inside Google Colab T4/L4 notebooks.

### Requirements

**Modular Packaging, Footprint, and Portability**

- R1. The self-contained core Live-Reflex Hinglish TTS client build—including the stripped CPU/mobile/WASM inference runtime binary, neural generator weights, six built-in persona cartridges, Indic text normalization, and mixlingual phonemization assets—fits within `8.1 MB` on disk.
- R2. The snap-on Voice-DNA cloner module fits within `1.1 MB` on disk, keeping combined offline TTS-plus-cloning client builds within `9.2 MB` and strictly under `10.0 MB`.
- R3. The snap-on Live V2V audio content head fits within `1.8 MB` on disk, keeping TTS-plus-V2V client builds within `9.9 MB` under the `10.0 MB` ceiling and the full three-module distribution within `11.0 MB`.
- R4. All runtime modules execute offline with consistent functional behavior on standard CPUs across Linux/macOS servers, iOS/Android native runtimes, and browser WebAssembly without requiring a runtime GPU.
- R5. Every shipped code module, model checkpoint, lexicon, and training dataset derivative carries a commercial-permissive license (`MIT`, `Apache-2.0`, or `CC-BY-4.0`) with zero `GPL`, `LGPL`, or `AGPL` dependencies.

**Hinglish and Indian English Linguistic Realism**

- R6. The text frontend processes pure English, pure Devanagari Hindi, pure Romanized Hindi, and intra-sentence or intra-word Hinglish code-switching such as *"booking-wala"* or *"invoice update-karo"* without caller-supplied language tags.
- R7. Built-in Indic context normalization expands `₹` currency values, Indian numbering (`lakh`, `crore`), dates, acronyms, and phone or OTP digit sequences into natural spoken phrasing matched to surrounding sentence context.
- R8. Synthesis preserves continuous vocal timbre, loudness, and co-articulated prosody across Hindi-English word boundaries without foreign accent jumps or artificial boundary silences.

**Live-Reflex Conversational UX**

- R9. Once a commit-ready micro-span arrives—1–2 lookahead words with any open numeric, currency, date, acronym, or hyphenated token span closed, or on explicit stream flush—incremental streaming emits the first audio frame within `25 ms` Time-to-First-Audio on server/desktop CPU and within `65 ms` on mid-range mobile CPU or browser WebAssembly without waiting for clause-ending punctuation.
- R10. Outbound audio frames carry input-text span metadata and a rolling acoustic-state buffer so calling `interrupt` with A1's audible played-sample cursor renders a `60–120 ms` pitch-matched yield trail-off from the heard syllable and returns the exact last-heard offset in A1's unnormalized input text.
- R11. The runtime exposes immediate Indian conversational backchannels and thinking cues—including *"hmm"*, *"achha"*, *"haan"*, and *"ek second"*—triggered without waiting on LLM tokens and synthesized dynamically within R9's latency budget to match the active Voice-DNA persona and recent pitch state.

**Personas, Voice-DNA Cloning, and Safety**

- R12. The core package includes six curated Indian personas spanning female and male voices across warm customer care, casual urban Hinglish, and crisp enterprise Indian English, each stored as a `<= 4 KB` Voice-DNA cartridge (`~2 KB` target).
- R13. Given `3–5 seconds` of clean speech from A3, the Voice-DNA cloner compiles a portable `<= 4 KB` Voice-DNA cartridge in under `15 ms` on CPU without requiring a transcript and adds `0 ms` per-turn latency during subsequent synthesis.
- R14. Voice-DNA compilation disentangles vocal-tract timbre from source-clip language so a mono-lingual English or Hindi sample synthesizes fluent Hinglish, backchannels, and interruption trail-offs in A3's vocal timbre.
- R15. Voice enrollment verifies an explicit consent flag from A1, rejects clips failing voice-activity or signal-to-noise thresholds with a diagnostic code, and embeds an inaudible provenance watermark in all audio synthesized from cloned Voice-DNA cartridges.

**Real-Time Live Voice-to-Voice Mode**

- R16. When the Live V2V head is attached, incoming live speech from A3 transforms into any built-in or cloned Voice-DNA cartridge within `25 ms` frame-processing latency on CPU while preserving spoken lexical content and live emotional inflection.
- R17. Both TTS and Live V2V outputs emit `24 kHz` mono audio natively alongside built-in `16 kHz` PCM and `8 kHz` `μ-law` telephony framing, while Live V2V strips ambient background noise during resynthesis.

**Colab T4/L4 Training and Staged Delivery**

- R18. All data preprocessing, teacher feature extraction, distillation, quantization-aware training, and export workflows run exclusively on single-GPU Google Colab `T4` 16 GB or `L4` 24 GB sessions with zero laptop GPU training.
- R19. The `300–400 hour` hybrid corpus combines high-SNR commercial-cleared Indian English, Hindi, and optional bilingual Hinglish studio recordings with unified-phonetic teacher-generated Hinglish code-switches gated by automated ASR and speaker-continuity filtering, while `60–120 ms` interruption trail-offs are constructed by slicing active studio speech mid-syllable with real studio breath and glottal releases.
- R20. Training saves sharded intermediate features and automatic resumable checkpoints to persistent cloud storage across three sequential release stages: Stage 1 pretrains the shared multi-speaker Voice-DNA manifold and frame-level content bottleneck across the multi-speaker and studio corpus before freezing core weights and six hero cartridges, while Stage 2 Voice-DNA Cloner and Stage 3 Live V2V Head train strictly as additive snap-on encoders against frozen Stage 1 core weights.

### Key Flows

- F1. Live-Reflex streaming conversation with mid-sentence caller barge-in
  - **Trigger:** A1 streams incremental LLM text tokens to the core engine while A2 listens on a call or app.
  - **Actors:** A1, A2
  - **Steps:** While waiting on initial LLM tokens, A1 optionally triggers a persona-matched thinking cue; as tokens arrive, the frontend normalizes Hinglish chunks and streams audio frames tagged with source-text offsets ahead of real-time playback; mid-sentence, A2 speaks over the agent and A1 passes its actual audible played-sample cursor to `interrupt`; the generator splices a short human trail-off breath from the buffered acoustic state at that heard frame and returns the exact unnormalized input-text offset so A1 flushes unplayed buffers and rolls back unuttered LLM context.
  - **Outcome:** A2 hears an immediate, human-sounding Hinglish response that yields naturally at the exact syllable interrupted, and A1 keeps conversation history synchronized with what A2 actually heard even when numbers or `₹` amounts expanded into multiple spoken words.
  - **Covered by:** R6, R7, R8, R9, R10, R11, R17

- F2. One-shot Voice-DNA enrollment and cross-lingual playback
  - **Trigger:** A3 records or uploads a short voice clip and grants enrollment consent through A1.
  - **Actors:** A1, A3, A2
  - **Steps:** The cloner validates the consent flag, checks speech duration and SNR, and compiles a portable Voice-DNA cartridge; A1 caches or distributes the cartridge and passes it to either TTS or Live V2V synthesis; synthesized output embeds the inaudible provenance watermark.
  - **Outcome:** A monolingual sample immediately powers fluent Hinglish speech, backchannels, and live V2V morphing across any client surface without shipping the reference audio clip or paying per-turn cloning latency.
  - **Covered by:** R2, R13, R14, R15

- F3. Real-time Live Voice-to-Voice morphing and noise-clean resynthesis
  - **Trigger:** A3 speaks live into a headset or phone microphone routed through an SDK instance with the Live V2V head attached.
  - **Actors:** A1, A3, A2
  - **Steps:** Causal audio frames pass through the Live V2V content head to extract speaker-independent phonetic units and pitch dynamics while suppressing background noise; the shared generator resynthesizes the stream using the active Voice-DNA cartridge and emits telephony or wideband frames.
  - **Outcome:** A2 hears A3's live words and emotional cadence rendered cleanly in the target persona timbre within conversational real-time latency.
  - **Covered by:** R3, R4, R16, R17

### Acceptance Examples

- AE1. Mixed Romanized Hinglish with Indian currency normalization
  - **Covers R6, R7, R8.**
  - **Given:** Core TTS engine running with a default Hinglish persona and no language hints.
  - **When:** A1 streams `"Yaar, Q3 ka refund ₹1,50,000 hai, jaldi approve-karo please."`
  - **Then:** The engine expands `"₹1,50,000"` naturally in Indian lakh phrasing, co-articulates `"approve-karo"` without pause or foreign vowel distortion, and maintains one consistent speaker identity from start to finish.

- AE2. Mid-word caller barge-in and LLM context rollback
  - **Covers R9, R10.**
  - **Given:** Core TTS has already synthesized a 15-word Hinglish response ahead of real time while A2's audio output buffer is currently playing word 6.
  - **When:** A2 interrupts during word 6 and A1 calls `interrupt` with the audio player's current played-sample offset.
  - **Then:** The engine renders a `60–120 ms` pitch-matched breath/yield trail-off spliced cleanly from word 6's buffered acoustic state, A1 flushes queued unplayed frames for words 7–15, and `interrupt` returns the exact unnormalized input-text character/token span ending at word 6.

- AE3. Cross-lingual Voice-DNA compilation from an English-only prompt
  - **Covers R13, R14, R15.**
  - **Given:** A clean 4-second English-only audio clip from A3 and `consent=true`.
  - **When:** A1 runs Voice-DNA enrollment and then synthesizes `"Kal subah office aana hai, pakka na?"` plus an `"achha"` backchannel.
  - **Then:** Enrollment completes in under `15 ms` producing a `<= 4 KB` cartridge, both utterances render in A3's vocal timbre with native Hindi/Hinglish retroflexion rather than an American/British accent, and watermark verification detects cloned provenance.

- AE4. Noisy or unconsented Voice-DNA enrollment rejection
  - **Covers R15.**
  - **Given:** Either `consent=false`, or a 4-second clip dominated by traffic horn noise with less than 2 seconds of clean speech.
  - **When:** A1 invokes Voice-DNA compilation.
  - **Then:** Compilation aborts without emitting a Voice-DNA cartridge and returns a structured rejection reason (`CONSENT_REQUIRED` or `INSUFFICIENT_CLEAN_SPEECH`).

- AE5. Live Voice-to-Voice street-noise stripping and persona morphing
  - **Covers R3, R16, R17.**
  - **Given:** Core engine plus Live V2V head (`< 10.0 MB` combined) loaded with a built-in enterprise Voice-DNA cartridge.
  - **When:** A3 speaks Hinglish live over background fan and street noise.
  - **Then:** Outgoing audio frames emit within `25 ms` per-frame processing delay in the target enterprise persona's timbre with background noise suppressed and A3's emphasis and pacing preserved.

- AE6. Colab disconnect recovery during 350-hour training
  - **Covers R18, R20.**
  - **Given:** Stage 1 distillation running on a Colab L4 session that disconnects 11 hours into an epoch.
  - **When:** A4 launches a fresh Colab T4 or L4 notebook pointed at the same persistent storage root.
  - **Then:** The training job detects pre-extracted feature shards and the latest saved checkpoint, resuming optimization without recomputing prior shards or requiring local machine compute.

### Success Criteria

| Evaluation Gate | Target Benchmark |
|---|---|
| Human naturalness (blind MUSHRA / MOS on Hinglish + Indian English) | Within `0.10 MOS` of cloud baseline (`Sarvam Bulbul` / `ElevenLabs Flash`) and `>= 4.2 MOS` on studio evaluation set, beating `< 25 MB` offline baselines (`KittenTTS`, `Piper`) by `>= 0.5 MOS` |
| AI-impersonation blind listening test (conversational barge-in + backchannels) | Listeners rate interactive turn transitions and mid-word interruptions significantly more human (`CMOS >= +0.40`) than hard-cut streaming TTS baselines |
| Hinglish pronunciation intelligibility | Multi-ASR consensus Word Error Rate (`WER`) `<= 5.5%` across code-switched Romanized Hinglish, Devanagari, Indian English, and `₹`/number test suites |
| Cloned Voice-DNA speaker similarity | On a frozen speaker-verification model independent of the distillation teacher, cross-lingual English-to-Hinglish cloned utterances stay within `<= 0.08` cosine delta of held-out bilingual same-speaker human recordings while passing `<= 5.5%` Hinglish WER and human accent-nativeness checks under `R14` |
| Live Voice-to-Voice fidelity and noise suppression | Under `5–10 dB SNR` street and fan noise, Live V2V preserves spoken Hinglish content at `WER <= 8.0%`, reaches `DNSMOS >= 3.8` output cleanliness, and matches target Voice-DNA similarity within `<= 0.08` cosine delta while de-identifying source-speaker timbre |
| CPU throughput and concurrency | Real-Time Factor `RTF <= 0.03` (`>= 33x` faster than real-time) on a single modern server CPU thread and `RTF <= 0.20` (`>= 5x` real-time) on mid-range mobile CPU / browser WASM |
| Quantization fidelity retention | Mixed-precision exported ONNX/runtime artifact loses `<= 0.05 UTMOS` relative to unquantized `FP32` student checkpoint, with zero metallic phase buzz |

### Scope Boundaries

**Deferred for later**

- Continuous `0–100%` live accent-register slider (*"Desi Tone Dial"* shifting a single persona dynamically from boardroom English to street Hinglish) once core v1 realism ships.
- Additional Indian regional languages and code-switched pairs (such as Tanglish, Benglish, Marathi, Telugu, and Kannada) beyond Hindi, Indian English, and Hinglish.
- Sub-15 MB acoustic emotion-ear input adapter for feeding caller frustration or sigh tags directly into external text LLMs.
- Fine-grained singing synthesis or non-speech sound-effect generation.

**Outside this product's identity**

- Embedding an all-in-one conversational LLM reasoning brain (`Moshi`, `Qwen-Omni`, or `Mini-Omni` style) inside the speech weights; reasoning and business logic belong in external LLMs or human operators.
- Cloud-only GPU-bound serving architectures that cannot execute offline inside client apps or commodity CPU containers.
- Unwatermarked or consent-free stealth voice spoofing tools.

### Dependencies / Assumptions

- **Dataset license clearance assumption:** Both `AI4Bharat Rasa` and `AI4Bharat IndicVoices-R` carry `CC-BY-4.0` commercial-permissive terms with attribution, whereas `IISc SPIRE SYSPIN` and `SPICOR` subsets must pass per-release license verification before inclusion so commercial distribution under `R5` stays unencumbered.
- **Teacher synthetic-data license assumption:** Any large teacher model used on Colab to generate synthetic Hinglish code-switched audio and backchannels must carry a license permitting commercial distillation—specifically `MIT` `IndicF5` or `Apache-2.0` `IndicParler-TTS` prompted via unified Indic phonetic conversion and bilingual studio references, excluding `Kokoro-82M` for Hinglish generation and excluding non-commercial community-licensed weights.
- **Colab storage assumption:** A4 provides persistent Google Drive or S3/GCS bucket credentials with sufficient capacity (`~150–300 GB`) to store sharded acoustic latents and checkpoints for a 300–400 hour corpus across Colab sessions.

### Outstanding Questions

**Deferred to Planning**

- **Exact 1-step generator formulation:** Should `ce-plan` specify a `1-Step MeanFlow` average-velocity flow-matching prosody/acoustic head or a distilled `StyleTTS2-ALBERT` non-diffusion predictor paired with Harmonic-plus-Noise `HiFTNet`/`iSTFTNet`, given Colab L4 convergence speed vs. conversational micro-prosody variance?
- **Cross-platform inference runtime packaging:** How should `ce-plan` implement the `<= 0.7 MB` runtime binary budget inside `R1`—via a minimal dependency-free `C++17` / `ggml` SIMD kernel compiled to native mobile and WebAssembly SIMD, or an aggressively operator-stripped micro-ONNX build?
- **Synthetic interruption and backchannel corpus ratio:** What exact hour split across the 300–400 hour training budget should come from raw studio recordings (`Rasa`, `SPICOR`, curated `IndicVoices-R`, plus any real bilingual Hinglish slice) versus filtered phonetic-prompted teacher code-switches and studio-sliced mid-syllable barge-in yields?
- **Inaudible watermarking primitive:** Which ultra-lightweight time-frequency watermarking scheme adds zero audible degradation at both `24 kHz` wideband and `8 kHz` `μ-law` telephony compression while fitting negligible CPU and byte budgets?

### Sources / Research

**Competitive Vendor and Open-Source Model Landscape (2025–2026)**

| System | Params / Disk Size | Architecture | Strengths & Key Gaps for Our Goal |
|---|---|---|---|
| `KittenTTS-2 Pico / Nano` | `7.2M–17M` / `4.0–8.8 MB` (`INT4`), `8–17 MB` (`INT8`) | Shared-layer `ALBERT` phoneme encoder + `iSTFTNet` 24 kHz ONNX | Proves `< 9 MB` CPU/WASM speech works; lacks native Romanized Hinglish code-switching, conversational barge-in, and v2 weights carry Stellon Community License restrictions |
| `Nix-TTS` & `LightSpeech` | `1.8M–6.0M` / `~5–7 MB` | Module-wise VITS knowledge distillation / NAS FastSpeech | Validates ~90% size compression via module-level teacher distillation; deterministic duration predictors sound read rather than spontaneously human |
| `Kokoro-82M` & `Supertonic-2/3` | `66M–99M` / `305–350 MB` | `StyleTTS2`-derived / ConvNeXt flow decoders (`Apache-2.0` on Kokoro) | Near-commercial prosody on CPU, useful as permissive distillation teachers, too large by `30x` for `< 10 MB` client bundles |
| `IndicF5` & `IndicParler-TTS` | `100M–600M+` / `1 GB+` | Flow-matching reference cloner (`MIT`) / Parler prompt TTS (`Apache-2.0`) | Strong open-source Indic foundation teachers trained on `Rasa` and `IndicVoices-R`; require GPUs and per-turn prompt encoding unsuitable for `< 10 MB` edge execution |
| `Sarvam Bulbul V3 / V4 Flash` | Cloud API only | Proprietary streaming Indic TTS | Commercial benchmark for fluid mid-sentence Hinglish code-switching, `₹` normalization, and `< 250 ms` WebSocket latency; incurs recurring per-character SaaS cost and cannot run offline |
| `Google StreamVC` & `LLVC` | `~5M–20M` / `< 20 MB` | Causal soft speech units + whitened `F0` + lightweight GAN/vocoder | Proves `< 20–70 ms` real-time CPU voice conversion without heavy HuBERT/Whisper runtime encoders; directly informs our Stage 3 `~1.8 MB` Live V2V audio content head |
| `Mini-Omni2` / `LFM2-Audio` / `Moshi` | `0.5B–7B` / `350 MB–14 GB` | End-to-end duplex Speech-to-Speech LLMs | Demonstrates full-duplex backchanneling UX, confirming why acoustic duplex reflexes should live in a `< 10 MB` speech layer while reasoning stays in external LLMs |

**Key Architectural Research Breadcrumbs for `ce-plan`**

- **Physics-guided vocoding (`HiFTNet` / Harmonic-plus-Noise `iSTFTNet`):** Generating explicit `F0`-driven sinusoidal harmonics plus filtered noise in the STFT frequency domain and reconstructing audio via analytic Inverse STFT eliminates ~80% of time-domain `HiFi-GAN` parameters while accelerating single-thread CPU SIMD execution.
- **The Vocoder Final-Layer Quantization Trap from `BitTTS` and 2025–2026 TTS PTQ benchmarks:** Aggressive `INT4`/`INT8` quantization-aware training works with near-zero MOS loss on text/ALBERT and prosody blocks, *provided* the vocoder's harmonic source excitation and final STFT magnitude/phase projection layers remain in `FP16` (`~0.4 MB`). Quantizing that final projection layer introduces metallic phase artifacts.
- **Sub-2M Speaker Encoder Distillation:** Replacing dense `C=1024` `ECAPA-TDNN` Res2Net blocks with `C=96–128` depthwise-separable 1D convolutions + Attentive Statistics Pooling drops speaker-timbre extraction below `1.2M` parameters (`~1.1 MB` `INT8`) when distilled from `WavLM-Large` / `22M ECAPA-TDNN` via cosine embedding + intermediate feature-map hint losses + adversarial language-accent reversal.
- **1-NFE Flow Matching via `MeanFlow` and `Shortcut Flow Matching`:** Learning integrated average velocity fields collapses 16–32 iterative ODE solver steps into a single forward pass (`1-NFE`), bringing flow-matching human micro-prosody and breath naturalness within tiny-CPU latency budgets.

**Candidate Open Datasets for the 300–400 Hour Hybrid Corpus**

| Dataset | Source & License | Scale & Role in Pipeline |
|---|---|---|
| `Rasa` | AI4Bharat (`CC-BY-4.0`, commercial-permissive) | Expressive studio Indian TTS recordings across 6 Ekman emotions plus conversational and command styles; ideal anchor for Stage 1 hero personas and Live-Reflex backchannels |
| `IndicVoices-R` | AI4Bharat (`CC-BY-4.0`, commercial-permissive) | `1,700+ hours` restored speech across `10,496` Indian speakers; filter top-SNR studio-grade `250–300 hour` multi-speaker subset into Stage 1 pretraining so the frozen core Voice-DNA manifold generalizes to unseen Stage 2 cloned speakers |
| `SPICOR` & `SYSPIN` | IISc SPIRE Lab / Bhashini (verify per-corpus commercial clause before merge) | High-grade studio Indian English (`SPICOR`) and Hindi (`SYSPIN`, 40+ hrs/speaker); prime Indian English phonetic anchor once license compatibility with `R5` is confirmed |
| Filtered Synthetic Hinglish & Studio-Sliced Reflex Set | Phonetic-prompted `MIT` `IndicF5` / `Apache-2.0` `IndicParler-TTS` + studio slicing on Colab | `40–60 hours` of ASR- and speaker-continuity-filtered Hinglish intra-word code-switches, `₹`/lakh utterances, `"hmm / achha"` backchannels, and `60–120 ms` mid-syllable studio truncations shaped with real `Rasa` breath/glottal releases |

---

## Planning Contract

### Key Technical Decisions

- KTD1. **Zero-dependency `C++17` SIMD runtime binary capped at `<= 0.7 MB`** (session-settled: user-approved — inherits Modular core plus snap-on cartridges over stripped ONNX Runtime: avoids 1–10 MB WASM/mobile runtime bloat so self-contained client bundles stay strictly within `R1`–`R3`). Builds natively with `clang++`/`g++ -O3` for Linux/macOS/mobile and cross-compiles to WebAssembly SIMD via `emcc`, exposing a minimal C ABI wrapped by Python `ctypes` and Node ESM bindings. Governs `R1`, `R2`, `R3`, `R4`, `R5`.
- KTD2. **Shared-layer `ALBERT` + `1-Step MeanFlow` causal prosody core + Harmonic-plus-Noise `HiFTNet`/`iSTFT` vocoder with `FP16` final projection**. Compresses expressive single-pass speech synthesis inside `<= 6.5 MB` mixed `INT4`/`INT8` weights while preserving `FP16` on harmonic excitation and final STFT magnitude/phase projection layers (`~0.35 MB`) to prevent metallic phase artifacts. Governs `R1`, `R8`, `R9`, `R11`, `R17`.
- KTD3. **Zero-GPL Mixlingual Hinglish frontend (`<= 0.85 MB`) with commit-ready `1–2 word` streaming lookahead**. Combines deterministic Indic `₹`/lakh/crore/date/OTP normalization, morphological intra-word split rules, a compact override lexicon (`<= 180 KB`), and a quantized `INT8` character-to-Unified-Indic-IPA G2P module (`<= 650 KB`) that holds emission only until open numeric, currency, date, acronym, or hyphenated spans close. Governs `R1`, `R5`, `R6`, `R7`, `R9`.
- KTD4. **Sample-to-source-span indexing plus rolling acoustic-state ring buffer for audible barge-in rollback**. Tags every synthesized frame with its unnormalized `(char_start, char_end)` input span and retains a compact rolling `F0`/phase/energy state ring so `interrupt(played_sample_offset)` splices a `60–120 ms` pitch-matched glottal/breath release at the listener's heard syllable and returns the exact raw input character offset. Governs `R10`, `F1`, `AE2`.
- KTD5. **Frozen Stage 1 multi-speaker Voice-DNA latent manifold (`256-d` -> `<= 2 KB` `.vdna` cartridge) with additive Stage 2 slim `ECAPA-TDNN` cloner (`<= 1.1 MB`) and Stage 3 causal `StreamVC` audio content head (`<= 1.8 MB`)**. Pretrains Stage 1 across multi-speaker `IndicVoices-R` plus studio corpora so Stage 2 depthwise-separable `C=96` cloner weights and Stage 3 causal soft-unit content weights snap onto frozen Stage 1 core weights without replacement. Governs `R2`, `R3`, `R12`, `R13`, `R14`, `R16`, `R20`.
- KTD6. **Dual-band inaudible spread-spectrum provenance watermarker plus strict enrollment gate and resumable Colab T4/L4 sharded trainer**. Enforces `consent=true` and minimum clean-speech duration/SNR checks before emitting `.vdna` cartridges, embeds an inaudible watermark detectable across `24 kHz` PCM and `8 kHz` `μ-law` framing on clips `>= 1.0 s`, and checkpoints sharded Colab T4/L4 runs with `bf16`/`fp16` mixed precision to persistent storage. Governs `R15`, `R17`, `R18`, `R19`, `R20`, `AE4`, `AE6`.

### High-Level Technical Design

The directional sketches below orient implementers across repository structure, binary byte-budget allocation, runtime streaming/barge-in state flow, and three-stage Colab T4/L4 training.

**1. Modular Runtime Binary & Artifact Byte Budget**

```mermaid
flowchart TB
  subgraph CoreBuild["Stage 1 Core Client Build <= 8.1 MB (R1)"]
    Bin["C++17 SIMD Runtime Binary <= 0.70 MB"]
    FE["Zero-GPL Hinglish Frontend + Lexicon <= 0.85 MB"]
    Acoust["Mixed INT4/INT8 ALBERT + 1-Step MeanFlow <= 3.10 MB"]
    Voc["INT8 HiFTNet + FP16 Final STFT Head <= 3.40 MB"]
    Pers["6 Built-In .vdna Cartridges <= 0.02 MB"]
  end

  subgraph SnapOns["Additive Snap-On Modules"]
    Stage2["Stage 2 Voice-DNA Cloner <= 1.10 MB (R2)"]
    Stage3["Stage 3 Live V2V Content Head <= 1.80 MB (R3)"]
  end

  CoreBuild -->|"Core + Cloner <= 9.2 MB"| ClientA["Offline TTS + Cloning (< 10 MB)"]
  CoreBuild -->|"Core + V2V <= 9.9 MB"| ClientB["Offline TTS + Live V2V (< 10 MB)"]
  CoreBuild -->|"All Three <= 11.0 MB"| ClientC["Full Server / Mobile Suite"]
  Stage2 --> ClientA
  Stage2 --> ClientC
  Stage3 --> ClientB
  Stage3 --> ClientC
```

**2. Streaming Barge-In State Machine (KTD3, KTD4)**

```mermaid
stateDiagram-v2
  [*] --> Idle
  Idle --> BufferingSpan: Push LLM token chunk
  Idle --> Backchanneling: Trigger immediate cue (R11)
  BufferingSpan --> BufferingSpan: Open numeric/currency/hyphen span
  BufferingSpan --> Synthesizing: Commit micro-span (1-2 lookahead words or flush)
  Synthesizing --> Synthesizing: Emit PCM + char-span map + push acoustic ring buffer
  Synthesizing --> Yielding: interrupt(played_sample_offset)
  Backchanneling --> Yielding: interrupt(played_sample_offset)
  Yielding --> Idle: Emit 60-120 ms pitch-matched breath release + return raw char offset
  Synthesizing --> Idle: Stream complete
  Backchanneling --> Idle: Cue complete
```

**3. Three-Stage Colab T4/L4 Training Pipeline (KTD5, KTD6)**

```mermaid
flowchart TB
  Data["300-400h Curated Corpus (Rasa + Top-SNR IndicVoices-R + Cleared SPICOR/SYSPIN)"]
  Synth["Filtered Phonetic IndicF5/IndicParler Hinglish + Studio-Sliced Barge-In Releases"]
  Shards["Persistent Sharded Acoustic/Speaker Feature Cache (Drive / GCS / S3)"]
  S1["Stage 1: Pretrain Multi-Speaker Core Generator + 6 Hero .vdna + Mixed QAT -> Freeze Core"]
  S2["Stage 2: Distill <= 1.1 MB Slim ECAPA-TDNN Cloner against Frozen Stage 1 Latents"]
  S3["Stage 3: Train <= 1.8 MB Causal Live V2V Content Head with Noise Aug against Frozen Core"]
  Pack["Custom Mixed-Precision Packer + Exact Byte-Budget & Latency Gate"]

  Data --> Shards
  Synth --> Shards
  Shards --> S1 --> S2 --> Pack
  S1 --> S3 --> Pack
```

**Output Structure**

```text
hinglish-micro-voice/
├── pyproject.toml
├── README.md
├── hmv/
│   ├── __init__.py
│   ├── formats.py
│   ├── runtime.py
│   ├── frontend/
│   │   ├── normalizer.py
│   │   ├── g2p.py
│   │   └── streamer.py
│   ├── models/
│   │   ├── core_tts.py
│   │   ├── hiftnets.py
│   │   ├── voice_dna.py
│   │   └── live_v2v.py
│   ├── quant/
│   │   └── packer.py
│   ├── safety/
│   │   ├── enrollment.py
│   │   └── watermark.py
│   ├── training/
│   │   ├── datasets.py
│   │   ├── teacher_pipeline.py
│   │   └── trainer.py
│   └── eval/
│       └── benchmark.py
├── runtime/
│   ├── CMakeLists.txt
│   ├── build_wasm.sh
│   ├── include/hmv_engine.hpp
│   └── src/
│       ├── hmv_engine.cpp
│       └── hmv_c_api.cpp
├── sdk/
│   └── node/index.mjs
├── notebooks/
│   └── colab_t4_l4_pipeline.ipynb
└── tests/
    ├── test_frontend.py
    ├── test_core_and_packing.py
    ├── test_voice_dna_and_safety.py
    ├── test_live_v2v.py
    ├── test_runtime_and_barge_in.py
    ├── test_colab_pipeline.py
    └── test_eval_and_budgets.py
```

### Implementation Constraints and Assumptions

- Local verification runs on CPU with synthetic smoke fixtures and real compiled `C++17` runtime binaries; no 300-hour GPU training executes on the local laptop (`R18`).
- `emcc` is not installed locally, so `runtime/build_wasm.sh` ships ready for Emscripten WASM SIMD compilation while native `clang++ -O3` builds and verifies the identical `C++17` core and size ceiling locally.
- Every shipped dependency is restricted to Python stdlib, `torch`, `numpy`, `scipy`, `nbformat`, and zero-dependency `C++17` stdlib, preserving zero-GPL licensing (`R5`).

---

## Implementation Units

### U1. Project Scaffold, Binary Wire Formats, and Zero-GPL Hinglish Frontend

- **Goal:** Establish the package layout, binary header/cartridge schemas (`.hmv` weights and `.vdna` voice files), zero-GPL Indic text normalizer, mixlingual Hinglish G2P with compact lexicon, and commit-ready streaming micro-span chunker.
- **Requirements:** `R1`, `R5`, `R6`, `R7`, `R8`, `R9`, `AE1`; implements `KTD3`.
- **Files:** `pyproject.toml`, `hmv/__init__.py`, `hmv/formats.py`, `hmv/frontend/__init__.py`, `hmv/frontend/normalizer.py`, `hmv/frontend/g2p.py`, `hmv/frontend/streamer.py`, `tests/test_frontend.py`.
- **Approach:** Build deterministic Indic context expansion for `₹` amounts (`₹1,50,000` -> Indian lakh/crore phrasing), dates, acronyms, and OTP/phone digits with source-character span tracking on every expanded token. Implement tag-free script detection and morphological splitting for intra-word Hinglish hybrids (*"booking-wala"*, *"approve-karo"*) feeding a compact unified Indic-IPA phoneticizer and `INT8`-packable G2P lookup table (`<= 0.85 MB` serialized). Implement the streaming chunker that buffers open numeric, currency, date, acronym, or hyphenated tokens until closed plus 1–2 lookahead words or explicit flush.
- **Test scenarios:**
  - Expanding `"Yaar, Q3 ka refund ₹1,50,000 hai, jaldi approve-karo please."` (`AE1`) produces Indian lakh phrasing, unified Hinglish phonemes without accent-boundary breaks, and accurate source-character span mappings back to the raw string.
  - Pure Devanagari (`"कल मुझे office जाना है"`), pure English, pure Romanized Hindi (`"main kal aaunga"` vs. `"main road"` homograph disambiguation), dates, and 6-digit OTPs normalize cleanly without caller language tags.
  - Streaming raw BPE sub-word tokens (`"₹"`, `"1,"`, `"50,"`, `"000"`, `" "`, `"hai"`) holds commit until the currency span closes and commits immediately on explicit flush.
  - Serialized frontend lexicon + G2P asset artifact fits strictly within `0.85 MB`.
- **Verification:** `pytest tests/test_frontend.py -v`.

### U2. Stage 1 Core Live-Reflex Neural Architecture and Mixed-Precision Packer

- **Goal:** Implement the Stage 1 weight-shared `ALBERT` + `1-Step MeanFlow` causal acoustic/prosody generator, Harmonic-plus-Noise `HiFTNet`/`iSTFT` 24 kHz vocoder, six built-in Indian persona `.vdna` presets, and mixed `INT4`/`INT8`/`FP16` binary weight packer.
- **Requirements:** `R1`, `R8`, `R11`, `R12`, `R17`; implements `KTD2`.
- **Files:** `hmv/models/__init__.py`, `hmv/models/core_tts.py`, `hmv/models/hiftnets.py`, `hmv/quant/__init__.py`, `hmv/quant/packer.py`, `tests/test_core_and_packing.py`.
- **Approach:** Author parameter-budgeted PyTorch modules with cross-layer shared ALBERT blocks, causal 1-step average-velocity MeanFlow prosody conditioning over a `256-d` Voice-DNA embedding, and a frequency-domain Harmonic-plus-Noise `iSTFT` vocoder outputting `24 kHz` mono PCM. Author the custom mixed-precision `.hmv` binary packer that quantizes ALBERT/MeanFlow blocks to packed `INT4`/`INT8`, vocoder residual blocks to `INT8`, and explicitly retains `FP16` on harmonic excitation and final STFT magnitude/phase projection tensors (`KTD2`). Generate six deterministic built-in Indian persona `.vdna` files (`<= 2 KB` each).
- **Test scenarios:**
  - Forward pass produces valid finite `24 kHz` waveforms from phoneme sequences, Voice-DNA embeddings, and backchannel cue IDs (`"hmm"`, `"achha"`, `"haan"`, `"ek second"`).
  - Packing the full Stage 1 model verifies `INT4`/`INT8` blocks plus `FP16` tag preservation on the final STFT projection and harmonic excitation layers, with exact round-trip dequantization accuracy bounds.
  - Combined serialized size of packed Stage 1 model + frontend assets + 6 built-in `.vdna` cartridges leaves `>= 0.70 MB` headroom inside `R1`'s `8.1 MB` self-contained cap.
- **Verification:** `pytest tests/test_core_and_packing.py -v`.

### U3. Stage 2 Snap-On Voice-DNA Cloner, Safety Gate, and Provenance Watermarker

- **Goal:** Implement the `<= 1.1 MB` slim depthwise-separable `ECAPA-TDNN` Voice-DNA cloner, consent and SNR/VAD enrollment validator, and dual-band inaudible provenance watermarker.
- **Requirements:** `R2`, `R12`, `R13`, `R14`, `R15`, `AE3`, `AE4`; implements `KTD5`, `KTD6`.
- **Files:** `hmv/models/voice_dna.py`, `hmv/safety/__init__.py`, `hmv/safety/enrollment.py`, `hmv/safety/watermark.py`, `tests/test_voice_dna_and_safety.py`.
- **Approach:** Build the `C=96` depthwise-separable slim `ECAPA-TDNN` with Attentive Statistics Pooling projecting log-mel features into the frozen `256-d` Stage 1 Voice-DNA space (`128-d` vocal tract timbre + `64-d` harmonic formant tilt + `64-d` baseline pitch/pace) with gradient-reversal accent-disentanglement training head. Implement `enroll_voice_dna(audio, sample_rate, consent)` enforcing `consent=True`, speech duration (`3–5 s` clean active speech), and SNR gating returning structured error codes (`CONSENT_REQUIRED`, `INSUFFICIENT_CLEAN_SPEECH`, `LOW_SNR`). Implement the inaudible dual-band spread-spectrum watermarker (`300–3400 Hz` telephony core + `4–10 kHz` wideband layer) and verifier surviving `24 kHz` PCM and `8 kHz` `μ-law` transcoding.
- **Test scenarios:**
  - Valid 4-second clean speech with `consent=True` compiles a `<= 2 KB` `.vdna` cartridge (`AE3`) and packed Stage 2 cloner weights fit strictly within `1.1 MB` (`R2`).
  - Enrollment with `consent=False` returns `CONSENT_REQUIRED`; noisy horn-dominated or silent clips return `INSUFFICIENT_CLEAN_SPEECH` or `LOW_SNR` without emitting a cartridge (`AE4`).
  - Watermark embeds with high perceptual SNR (`>= 32 dB` inaudible energy ratio) and verifies positive on `>= 1.0 s` cloned audio after both `24 kHz` PCM and `8 kHz` `μ-law` round-trips, while cleanly returning unverified on clean non-cloned persona audio.
- **Verification:** `pytest tests/test_voice_dna_and_safety.py -v`.

### U4. Stage 3 Snap-On Causal Live V2V Content Head

- **Goal:** Implement the `<= 1.8 MB` causal streaming audio content head (`StreamVC`-style soft phonetic units + whitened `F0`/energy extractor) that feeds the frozen Stage 1 generator for `< 25 ms` live Voice-to-Voice morphing and noise suppression.
- **Requirements:** `R3`, `R16`, `R17`, `AE5`; implements `KTD5`.
- **Files:** `hmv/models/live_v2v.py`, `tests/test_live_v2v.py`.
- **Approach:** Implement strictly causal depthwise-separable 1D convolutions over `20 ms` audio hops (`480` samples at `24 kHz`) emitting speaker-independent soft content latents aligned to the frozen Stage 1 bottleneck alongside whitened `F0` and spectral-gated noise suppression features. Support streaming hidden-state carryover frame by frame and pack quantized weights strictly within `1.8 MB` (`R3`).
- **Test scenarios:**
  - Streaming `20 ms` frames of noisy speech plus a target `.vdna` cartridge produces continuous artifact-free resynthesized audio preserving frame alignment and reducing injected background noise energy (`AE5`).
  - Packed Stage 3 weights fit strictly within `1.8 MB`, and combined `R1 + R3` stays strictly under `10.0 MB` (`R3`).
- **Verification:** `pytest tests/test_live_v2v.py -v`.

### U5. Zero-Dependency `C++17` SIMD Production Runtime, Live-Reflex Barge-In Engine, and SDKs

- **Goal:** Build the compiled `<= 0.70 MB` zero-dependency `C++17` inference runtime implementing mixed `INT4`/`INT8`/`FP16` kernels, `iSTFT` harmonic-plus-noise vocoding, `24 kHz`/`16 kHz`/`8 kHz` `μ-law` framing, audible `interrupt(played_sample_offset)` barge-in rollback, immediate backchannels, Voice-DNA enrollment, Live V2V frame conversion, and Python/Node SDK bindings.
- **Requirements:** `R1`–`R4`, `R9`–`R17`, `F1`–`F3`, `AE2`, `AE5`; implements `KTD1`, `KTD4`, `KTD6`.
- **Files:** `runtime/CMakeLists.txt`, `runtime/build_wasm.sh`, `runtime/include/hmv_engine.hpp`, `runtime/src/hmv_engine.cpp`, `runtime/src/hmv_c_api.cpp`, `hmv/runtime.py`, `sdk/node/index.mjs`, `tests/test_runtime_and_barge_in.py`.
- **Approach:** Author clean, self-contained `C++17` with zero external libraries: load `.hmv` mixed-precision bundles and `.vdna` cartridges, execute vectorized matmul/conv/iSTFT synthesis with `FP16` final projection, maintain a rolling acoustic-state ring buffer plus sample-to-char span table for `interrupt(played_sample_offset)` (`60–120 ms` pitch-matched glottal/breath decay + exact raw character offset return), embed the spread-spectrum watermark on cloned voices, and expose a stable C ABI loaded by `hmv/runtime.py` (`ctypes`) and `sdk/node/index.mjs` (Node bridge/WASM loader). Compile natively via `CMake` + `clang++ -O3` and ship `runtime/build_wasm.sh` for Emscripten WASM SIMD builds.
- **Test scenarios:**
  - Native compiled shared library `libhmv_runtime` builds cleanly with zero warnings/errors and weighs `<= 0.70 MB` on disk (`KTD1`), proving `R1 <= 8.1 MB`, `R1+R2 <= 9.2 MB`, `R1+R3 <= 9.9 MB`, and `R1+R2+R3 <= 11.0 MB` with real on-disk artifacts.
  - Streaming a 15-word Hinglish sentence with `₹1,50,000` emits sample-indexed span metadata ahead of real time (`TTFA <= 25 ms`, `RTF <= 0.03` on CPU); calling `interrupt(played_sample_offset)` during word 6 produces a smooth `60–120 ms` pitch-matched decay (no amplitude discontinuity click) and returns the exact raw unnormalized input-text character span (`AE2`, `F1`).
  - Immediate backchannels (`"hmm"`, `"achha"`, `"haan"`, `"ek second"`) render within `R9` latency in both built-in and cloned `.vdna` voices (`R11`, `AE3`).
  - Voice-DNA enrollment executes in `< 15 ms` on CPU (`R13`), enforces consent/SNR rejection (`AE4`), and Live V2V frame conversion executes in `<= 25 ms` per frame with `24 kHz`/`16 kHz`/`8 kHz` `μ-law` outputs (`R16`, `R17`, `AE5`).
- **Verification:** `cmake -S runtime -B runtime/build -DCMAKE_BUILD_TYPE=Release && cmake --build runtime/build && pytest tests/test_runtime_and_barge_in.py -v && node sdk/node/index.mjs --self-test`.

### U6. Colab T4/L4 Resumable Multi-Stage Training Pipeline and Notebook

- **Goal:** Deliver the complete single-GPU Google Colab `T4`/`L4` dataset curation, commercial-license validator, teacher-filtered Hinglish synthesis + studio mid-syllable barge-in builder, sharded feature cache, auto-resuming 3-stage trainer, and turnkey Colab notebook.
- **Requirements:** `R5`, `R18`, `R19`, `R20`, `AE6`; implements `KTD5`, `KTD6`.
- **Files:** `hmv/training/__init__.py`, `hmv/training/datasets.py`, `hmv/training/teacher_pipeline.py`, `hmv/training/trainer.py`, `notebooks/colab_t4_l4_pipeline.ipynb`, `tests/test_colab_pipeline.py`.
- **Approach:** Implement dataset manifest builders with explicit license allowlisting (`CC-BY-4.0`, `MIT`, `Apache-2.0`; hard-fail on `GPL`/`NC`/unverified datasets unless explicitly cleared), SNR top-k filtering for `IndicVoices-R` (250–300h Stage 1 manifold pretraining), unified-phonetic prompt builder for `IndicF5`/`IndicParler-TTS` with ASR + speaker-similarity rejection gates (explicitly blocking `Kokoro-82M` for Hinglish), and studio mid-syllable truncation + `Rasa` breath-release synthesizer for `60–120 ms` barge-in training pairs. Implement the `bf16`/`fp16` gradient-accumulated 3-stage trainer (`Stage 1` multi-speaker core + QAT -> freeze core -> `Stage 2` Voice-DNA cloner distillation -> `Stage 3` Live V2V causal content head distillation) with atomic checkpoint + shard-index persistence for seamless Colab disconnect recovery (`AE6`). Generate a clean, valid `nbformat` Jupyter notebook ready for Google Colab `T4`/`L4`.
- **Test scenarios:**
  - License gate accepts `CC-BY-4.0`/`MIT`/`Apache-2.0` datasets and rejects `GPLv3` or unverified `SPICOR` entries without an explicit clearance record (`R5`).
  - Simulated mid-epoch Colab disconnect stops Stage 1 at step `N` and resumes from persistent storage at step `N+1` without recomputing pre-extracted feature shards (`AE6`).
  - End-to-end 3-stage smoke run on synthetic mini-shards freezes Stage 1 core weights before Stage 2 and Stage 3 updates, exports real packed `.hmv` modules, and passes `nbformat` validation on `notebooks/colab_t4_l4_pipeline.ipynb`.
- **Verification:** `pytest tests/test_colab_pipeline.py -v`.

### U7. Evaluation Suite, Byte-Budget Auditor, and Project Documentation

- **Goal:** Provide an automated production benchmark/evaluation CLI verifying every measurable byte budget, latency/RTF target, watermark detection rate, and Success Criteria harness, plus concise operator/developer `README.md`.
- **Requirements:** `R1`–`R20`, all `Success Criteria` gates.
- **Files:** `hmv/eval/__init__.py`, `hmv/eval/benchmark.py`, `README.md`, `tests/test_eval_and_budgets.py`.
- **Approach:** Build a runnable benchmark script that compiles/packs real quantized Stage 1–3 artifacts, measures on-disk byte totals against `R1`/`R2`/`R3` limits, measures CPU `TTFA`, `RTF`, Voice-DNA compile time, and Live V2V frame latency, verifies watermark survival across `24 kHz` PCM and `8 kHz` `μ-law`, and exposes pluggable MUSHRA/WER/DNSMOS/independent-frozen-speaker-delta evaluators for post-Colab checkpoints. Write `README.md` documenting local build/test commands, SDK usage (Python & Node/WASM), and Colab T4/L4 training steps.
- **Test scenarios:**
  - Running `python3 -m hmv.eval.benchmark --ci` executes end-to-end against compiled native runtime + packed artifacts and exits `0` with all byte-budget, latency, barge-in, consent, and watermark assertions passing.
- **Verification:** `pytest tests/test_eval_and_budgets.py -v && python3 -m hmv.eval.benchmark --ci`.

---

## Verification Contract

| Gate | Exact Command | Required Outcome |
|---|---|---|
| Native C++17 SIMD Runtime Build | `cmake -S runtime -B runtime/build -DCMAKE_BUILD_TYPE=Release && cmake --build runtime/build` | Zero compile errors; compiled `libhmv_runtime` binary `<= 0.70 MB` (`KTD1`) |
| Full Python Unit & Integration Suite | `pytest tests/ -v` | 100% pass across `U1`–`U7`, covering `R1`–`R20` and `AE1`–`AE6` |
| Node / Web SDK Self-Test | `node sdk/node/index.mjs --self-test` | Exit `0`; streaming chunker, barge-in rollback contract, and native/WASM framing pass |
| Byte-Budget, Latency & Watermark CI Benchmark | `python3 -m hmv.eval.benchmark --ci` | Verified real artifacts: `R1 <= 8.1 MB`, `R1+R2 <= 9.2 MB`, `R1+R3 <= 9.9 MB`, `R1+R2+R3 <= 11.0 MB`; `TTFA <= 25 ms`; `RTF <= 0.03`; Voice-DNA compile `< 15 ms`; V2V frame `<= 25 ms`; watermark round-trip pass |
| License Hygiene Audit | `python3 -m hmv.eval.benchmark --check-licenses` | Zero `GPL`/`LGPL`/`AGPL` dependencies in `pyproject.toml`, `runtime/`, or dataset manifests (`R5`) |

---

## Definition of Done

- All seven implementation units (`U1`–`U7`) implemented with clean, modular code and zero abandoned or experimental dead-end files left in the working tree.
- Every command in the `Verification Contract` passes cleanly on the committed tree.
- Real compiled `C++17` runtime binary plus packed quantized Stage 1, Stage 2, and Stage 3 artifacts pass all strict byte ceilings (`R1 <= 8.1 MB`, `R1+R2 <= 9.2 MB`, `R1+R3 <= 9.9 MB`, `R1+R2+R3 <= 11.0 MB`) and CPU latency budgets (`R9`, `R13`, `R16`).
- Zero local laptop GPU training executed (`R18`); turnkey Colab T4/L4 training pipeline and notebook verified via smoke-shard checkpoint-resume tests (`AE6`).
- Code simplified, reviewed, eligible review fixes applied and committed cleanly to git.
