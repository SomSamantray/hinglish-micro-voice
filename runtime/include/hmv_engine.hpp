#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace hmv {

constexpr int kSampleRate = 24000;
constexpr int kHopLength = 240;         // 10 ms frame step at 24 kHz
constexpr int kVdnaTimbreDim = 128;
constexpr int kVdnaFormantDim = 64;
constexpr int kVdnaProsodyDim = 64;
constexpr int kVdnaTotalDim = kVdnaTimbreDim + kVdnaFormantDim + kVdnaProsodyDim;

constexpr uint16_t kFlagCloned = 1u << 0;
constexpr uint16_t kFlagConsentVerified = 1u << 1;
constexpr uint16_t kFlagWatermarkRequired = 1u << 2;

enum class EnrollmentStatus : int32_t {
    kOk = 0,
    kConsentRequired = 1,
    kInsufficientCleanSpeech = 2,
    kLowSnr = 3,
    kInvalidInput = 4,
};

struct VoiceDnaState {
    std::string name;
    float timbre[kVdnaTimbreDim]{};
    float formant[kVdnaFormantDim]{};
    float prosody[kVdnaProsodyDim]{};
    uint16_t flags = 0;
    uint32_t watermark_key = 0;
    bool loaded = false;
};

struct SpanIndexEntry {
    int64_t sample_start = 0;
    int64_t sample_end = 0;
    int32_t char_start = 0;
    int32_t char_end = 0;
};

struct AcousticFrameState {
    float last_sample = 0.0f;
    float f0_hz = 165.0f;
    float energy = 0.3f;
    float phase = 0.0f;
};

struct LoadedModuleStats {
    uint16_t kind = 0;
    uint32_t num_tensors = 0;
    uint64_t total_bytes = 0;
    bool loaded = false;
};

class Engine {
public:
    Engine();

    bool load_module(const uint8_t* data, size_t size);
    bool set_vdna(const uint8_t* data, size_t size);
    void reset_stream();

    // Synthesize a phoneme span linked to raw unnormalized character offsets.
    // Appends frames to rolling acoustic ring buffer and span map for audible barge-in.
    std::vector<float> synthesize_span(
        const int32_t* phoneme_ids,
        size_t num_phonemes,
        int32_t char_start,
        int32_t char_end);

    // Synthesize an immediate backchannel cue (0=hmm, 1=achha, 2=haan, 3=ek_second).
    std::vector<float> synthesize_backchannel(int32_t cue_id);

    // Interrupt playback at the caller's actual audible played_sample_offset.
    // Returns 60-120 ms pitch-matched yield trail-off and sets exact raw input char span.
    std::vector<float> interrupt(
        int64_t played_sample_offset,
        int32_t duration_ms,
        int32_t& out_char_start,
        int32_t& out_char_end);

    // Compile 3-5s reference audio into a portable VDNA cartridge (<= 2 KB) with safety gating.
    EnrollmentStatus compile_vdna(
        const float* audio,
        size_t num_samples,
        int32_t sample_rate,
        bool consent,
        const char* name,
        std::vector<uint8_t>& out_vdna_bytes);

    // Real-time causal Live V2V frame conversion with spectral noise suppression.
    std::vector<float> v2v_convert_frame(const float* audio_frame, size_t num_samples);

    // Downsample 24 kHz mono PCM to 16 kHz PCM or 8 kHz G.711 mu-law telephony framing.
    static std::vector<float> resample_to_16k(const float* pcm_24k, size_t num_samples);
    static std::vector<uint8_t> encode_mulaw_8k(const float* pcm_24k, size_t num_samples);

    int64_t total_synthesized_samples() const { return total_samples_; }
    const LoadedModuleStats& module_stats(int kind) const;

private:
    float fp16_to_fp32(uint16_t h) const;
    uint16_t fp32_to_fp16(float f) const;
    float base_f0_for_vdna() const;
    void apply_watermark_inplace(std::vector<float>& wav, int64_t stream_offset) const;

    LoadedModuleStats core_stats_{};
    LoadedModuleStats cloner_stats_{};
    LoadedModuleStats v2v_stats_{};
    VoiceDnaState vdna_{};

    int64_t total_samples_ = 0;
    float running_phase_ = 0.0f;
    float last_f0_hz_ = 165.0f;
    float last_energy_ = 0.25f;
    float v2v_noise_floor_ = 0.01f;
    std::vector<SpanIndexEntry> span_index_;
    std::vector<AcousticFrameState> frame_ring_;
};

}  // namespace hmv
