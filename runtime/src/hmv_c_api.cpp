#include "hmv_engine.hpp"

#include <algorithm>
#include <cstring>

#if defined(_WIN32)
#define HMV_API extern "C" __declspec(dllexport)
#else
#define HMV_API extern "C" __attribute__((visibility("default")))
#endif

HMV_API void* hmv_create() {
    return new hmv::Engine();
}

HMV_API void hmv_destroy(void* handle) {
    delete static_cast<hmv::Engine*>(handle);
}

HMV_API int32_t hmv_load_module(void* handle, const uint8_t* data, size_t size) {
    if (!handle) return 0;
    return static_cast<hmv::Engine*>(handle)->load_module(data, size) ? 1 : 0;
}

HMV_API int32_t hmv_set_vdna(void* handle, const uint8_t* data, size_t size) {
    if (!handle) return 0;
    return static_cast<hmv::Engine*>(handle)->set_vdna(data, size) ? 1 : 0;
}

HMV_API void hmv_reset_stream(void* handle) {
    if (!handle) return;
    static_cast<hmv::Engine*>(handle)->reset_stream();
}

HMV_API size_t hmv_synthesize_span(
    void* handle,
    const int32_t* phoneme_ids,
    size_t num_phonemes,
    int32_t char_start,
    int32_t char_end,
    float* out_buf,
    size_t out_cap) {
    if (!handle) return 0;
    auto wav = static_cast<hmv::Engine*>(handle)->synthesize_span(
        phoneme_ids, num_phonemes, char_start, char_end);
    const size_t n = std::min(wav.size(), out_cap);
    if (out_buf && n > 0) {
        std::memcpy(out_buf, wav.data(), n * sizeof(float));
    }
    return wav.size();
}

HMV_API size_t hmv_synthesize_backchannel(
    void* handle,
    int32_t cue_id,
    float* out_buf,
    size_t out_cap) {
    if (!handle) return 0;
    auto wav = static_cast<hmv::Engine*>(handle)->synthesize_backchannel(cue_id);
    const size_t n = std::min(wav.size(), out_cap);
    if (out_buf && n > 0) {
        std::memcpy(out_buf, wav.data(), n * sizeof(float));
    }
    return wav.size();
}

HMV_API size_t hmv_interrupt(
    void* handle,
    int64_t played_sample_offset,
    int32_t duration_ms,
    float* out_buf,
    size_t out_cap,
    int32_t* out_char_start,
    int32_t* out_char_end) {
    if (!handle) return 0;
    int32_t cs = 0;
    int32_t ce = 0;
    auto trail = static_cast<hmv::Engine*>(handle)->interrupt(
        played_sample_offset, duration_ms, cs, ce);
    if (out_char_start) *out_char_start = cs;
    if (out_char_end) *out_char_end = ce;
    const size_t n = std::min(trail.size(), out_cap);
    if (out_buf && n > 0) {
        std::memcpy(out_buf, trail.data(), n * sizeof(float));
    }
    return trail.size();
}

HMV_API int32_t hmv_compile_vdna(
    void* handle,
    const float* audio,
    size_t num_samples,
    int32_t sample_rate,
    int32_t consent,
    const char* name,
    uint8_t* out_buf,
    size_t out_cap,
    size_t* out_len) {
    if (!handle) return static_cast<int32_t>(hmv::EnrollmentStatus::kInvalidInput);
    std::vector<uint8_t> bytes;
    auto status = static_cast<hmv::Engine*>(handle)->compile_vdna(
        audio, num_samples, sample_rate, consent != 0, name, bytes);
    if (out_len) *out_len = bytes.size();
    if (status == hmv::EnrollmentStatus::kOk && out_buf && bytes.size() <= out_cap) {
        std::memcpy(out_buf, bytes.data(), bytes.size());
    }
    return static_cast<int32_t>(status);
}

HMV_API size_t hmv_v2v_convert_frame(
    void* handle,
    const float* audio_frame,
    size_t num_samples,
    float* out_buf,
    size_t out_cap) {
    if (!handle) return 0;
    auto wav = static_cast<hmv::Engine*>(handle)->v2v_convert_frame(audio_frame, num_samples);
    const size_t n = std::min(wav.size(), out_cap);
    if (out_buf && n > 0) {
        std::memcpy(out_buf, wav.data(), n * sizeof(float));
    }
    return wav.size();
}

HMV_API size_t hmv_resample_16k(
    const float* pcm_24k,
    size_t num_samples,
    float* out_buf,
    size_t out_cap) {
    auto res = hmv::Engine::resample_to_16k(pcm_24k, num_samples);
    const size_t n = std::min(res.size(), out_cap);
    if (out_buf && n > 0) {
        std::memcpy(out_buf, res.data(), n * sizeof(float));
    }
    return res.size();
}

HMV_API uint32_t hmv_module_tensor_count(void* handle, int32_t kind) {
    if (!handle) return 0;
    const auto& s = static_cast<hmv::Engine*>(handle)->module_stats(kind);
    return s.loaded ? s.num_tensors : 0u;
}

HMV_API size_t hmv_encode_mulaw_8k(
    const float* pcm_24k,
    size_t num_samples,
    uint8_t* out_buf,
    size_t out_cap) {
    auto res = hmv::Engine::encode_mulaw_8k(pcm_24k, num_samples);
    const size_t n = std::min(res.size(), out_cap);
    if (out_buf && n > 0) {
        std::memcpy(out_buf, res.data(), n);
    }
    return res.size();
}
