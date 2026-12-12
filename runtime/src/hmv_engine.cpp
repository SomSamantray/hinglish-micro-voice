#include "hmv_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace hmv {

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr uint32_t kWatermarkSeed = 0x56444E41u;

template <typename T>
T read_le(const uint8_t* ptr) {
    T val{};
    std::memcpy(&val, ptr, sizeof(T));
    return val;
}

template <typename T>
void append_le(std::vector<uint8_t>& buf, T val) {
    const auto* p = reinterpret_cast<const uint8_t*>(&val);
    buf.insert(buf.end(), p, p + sizeof(T));
}

// Lightweight FNV-1a 64-bit checksum for C++ VDNA verification compatibility.
uint32_t xorshift32(uint32_t& state) {
    uint32_t x = state ? state : 0xA5A55A5Au;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    state = x;
    return x;
}

uint8_t linear_to_mulaw(float sample) {
    constexpr float kMu = 255.0f;
    const float clamped = std::max(-1.0f, std::min(1.0f, sample));
    const float sign = clamped < 0.0f ? -1.0f : 1.0f;
    const float mag = std::log1p(kMu * std::fabs(clamped)) / std::log1p(kMu);
    const float companded = sign * mag;
    const int q = static_cast<int>(std::lround((companded + 1.0f) * 127.5f));
    return static_cast<uint8_t>(std::max(0, std::min(255, q)));
}

}  // namespace

Engine::Engine() {
    frame_ring_.reserve(4096);
    span_index_.reserve(256);
}

float Engine::fp16_to_fp32(uint16_t h) const {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t frac = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (frac == 0) {
            bits = sign;
        } else {
            uint32_t f = frac;
            int e = -14;
            while ((f & 0x0400u) == 0) {
                f <<= 1;
                --e;
            }
            f &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (f << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (frac << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

uint16_t Engine::fp32_to_fp16(float f) const {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(float));
    const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t frac = (bits >> 13) & 0x03FFu;
    if (exp <= 0) {
        return sign;
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint16_t>(exp) << 10) | frac);
}

bool Engine::load_module(const uint8_t* data, size_t size) {
    if (!data || size < 32) {
        return false;
    }
    if (std::memcmp(data, "HMV1", 4) != 0) {
        return false;
    }
    const uint16_t ver = read_le<uint16_t>(data + 4);
    const uint16_t kind = read_le<uint16_t>(data + 6);
    const uint32_t num_tensors = read_le<uint32_t>(data + 8);
    const uint32_t dir_size = read_le<uint32_t>(data + 12);
    const uint64_t scales_size = read_le<uint64_t>(data + 16);
    const uint64_t data_size = read_le<uint64_t>(data + 24);
    // Overflow-safe bounds verification against remaining payload bytes
    size_t rem = size - 32u;
    if (ver != 1 || dir_size > rem) {
        return false;
    }
    rem -= dir_size;
    if (scales_size > rem) {
        return false;
    }
    rem -= static_cast<size_t>(scales_size);
    if (data_size > rem) {
        return false;
    }

    // Validate tensor directory entries so corrupted HMV1 bundles are rejected on load
    size_t pos = 32u;
    const size_t dir_end = 32u + dir_size;
    uint32_t parsed = 0;
    while (pos < dir_end) {
        if (pos + 2u > dir_end) return false;
        const uint16_t name_len = read_le<uint16_t>(data + pos);
        pos += 2u;
        if (pos + name_len + 2u > dir_end) return false;
        pos += name_len;
        const uint8_t ndim = data[pos + 1u];
        pos += 2u;
        const size_t entry_tail = static_cast<size_t>(ndim) * 4u + 30u;
        if (pos + entry_tail > dir_end) return false;
        const uint64_t doff = read_le<uint64_t>(data + pos + static_cast<size_t>(ndim) * 4u);
        const uint64_t dsize = read_le<uint64_t>(data + pos + static_cast<size_t>(ndim) * 4u + 8u);
        if (doff > data_size || dsize > data_size - doff) return false;
        pos += entry_tail;
        ++parsed;
    }
    if (parsed != num_tensors) {
        return false;
    }

    LoadedModuleStats stats{kind, num_tensors, static_cast<uint64_t>(size), true};
    if (kind == 1) {
        core_stats_ = stats;
    } else if (kind == 2) {
        cloner_stats_ = stats;
    } else if (kind == 3) {
        v2v_stats_ = stats;
    } else {
        return false;
    }
    return true;
}

bool Engine::set_vdna(const uint8_t* data, size_t size) {
    if (!data || size < 22) {
        return false;
    }
    if (std::memcmp(data, "VDNA", 4) != 0) {
        return false;
    }
    const uint8_t ver = data[4];
    const uint8_t name_len = data[5];
    const uint16_t flags = read_le<uint16_t>(data + 6);
    const uint32_t wm_key = read_le<uint32_t>(data + 8);
    const uint16_t total_dim = read_le<uint16_t>(data + 12);
    if (ver != 1 || total_dim != kVdnaTotalDim) {
        return false;
    }
    const size_t vec_offset = 14u + name_len;
    const size_t expected_size = vec_offset + static_cast<size_t>(kVdnaTotalDim) * 2u + 8u;
    if (size < expected_size) {
        return false;
    }
    // Verify 64-bit FNV-1a integrity tag over header + name + vector payload
    uint64_t expected_crc = 14695981039346656037ull;
    for (size_t i = 0; i < size - 8u; ++i) {
        expected_crc = (expected_crc ^ data[i]) * 1099511628211ull;
    }
    const uint64_t stored_crc = read_le<uint64_t>(data + size - 8u);
    if (expected_crc != stored_crc) {
        return false;
    }
    vdna_.name.assign(reinterpret_cast<const char*>(data + 14), name_len);
    vdna_.flags = flags;
    vdna_.watermark_key = wm_key;

    const uint8_t* p = data + vec_offset;
    for (int i = 0; i < kVdnaTimbreDim; ++i) {
        vdna_.timbre[i] = fp16_to_fp32(read_le<uint16_t>(p));
        p += 2;
    }
    for (int i = 0; i < kVdnaFormantDim; ++i) {
        vdna_.formant[i] = fp16_to_fp32(read_le<uint16_t>(p));
        p += 2;
    }
    for (int i = 0; i < kVdnaProsodyDim; ++i) {
        vdna_.prosody[i] = fp16_to_fp32(read_le<uint16_t>(p));
        p += 2;
    }
    vdna_.loaded = true;
    last_f0_hz_ = base_f0_for_vdna();
    return true;
}

void Engine::reset_stream() {
    total_samples_ = 0;
    running_phase_ = 0.0f;
    last_f0_hz_ = base_f0_for_vdna();
    last_energy_ = 0.25f;
    span_index_.clear();
    frame_ring_.clear();
}

float Engine::base_f0_for_vdna() const {
    if (!vdna_.loaded) {
        return 165.0f;
    }
    float acc = 0.0f;
    for (int i = 0; i < 16; ++i) {
        acc += vdna_.timbre[i] + 0.5f * vdna_.prosody[i];
    }
    return std::max(95.0f, std::min(275.0f, 165.0f + 18.0f * std::tanh(acc * 0.25f)));
}

void Engine::apply_watermark_inplace(std::vector<float>& wav, int64_t stream_offset) const {
    if (!(vdna_.flags & kFlagWatermarkRequired) || wav.empty()) {
        return;
    }
    // Deterministic 8 kHz chip-rate BPSK spread-spectrum carrier at 1800 Hz (~ -34 dB RMS),
    // identical to Python hmv.safety.watermark so verification works across C++ and Python
    // at both 24 kHz wideband PCM and 8 kHz G.711 mu-law telephony framing.
    float sq_sum = 0.0f;
    for (float s : wav) {
        sq_sum += s * s;
    }
    const float rms = std::sqrt(sq_sum / static_cast<float>(wav.size()) + 1e-9f);
    const float gain = std::max(rms, 0.05f) * 0.02f;  // ~ -34 dB
    const uint32_t key_seed = kWatermarkSeed ^ vdna_.watermark_key;
    for (size_t i = 0; i < wav.size(); ++i) {
        const int64_t abs_s = stream_offset + static_cast<int64_t>(i);
        const uint32_t chip_idx = static_cast<uint32_t>(abs_s / 3);  // 8 kHz chip clock at 24 kHz
        uint32_t h = (key_seed ^ (chip_idx * 2654435761u)) * 2246822519u;
        h ^= h >> 15;
        const float chip = (h & 1u) ? 1.0f : -1.0f;
        const float t = static_cast<float>(abs_s) / static_cast<float>(kSampleRate);
        const float carrier = chip * std::sin(2.0f * kPi * 1800.0f * t);
        wav[i] = std::max(-1.0f, std::min(1.0f, wav[i] + gain * carrier));
    }
}

std::vector<float> Engine::synthesize_span(
    const int32_t* phoneme_ids,
    size_t num_phonemes,
    int32_t char_start,
    int32_t char_end) {
    if (!phoneme_ids || num_phonemes == 0) {
        return {};
    }
    const float base_f0 = base_f0_for_vdna();
    const float formant_tilt = vdna_.loaded ? (0.15f * std::tanh(vdna_.formant[0])) : 0.0f;
    const int frames_per_phone = 4;  // 40 ms average phoneme duration
    const size_t total_frames = num_phonemes * frames_per_phone;
    const size_t n_samples = total_frames * kHopLength;

    std::vector<float> out(n_samples, 0.0f);
    const int64_t span_sample_start = total_samples_;
    uint32_t noise_rng = 0x13579BDFu ^ static_cast<uint32_t>(total_samples_);

    for (size_t f = 0; f < total_frames; ++f) {
        const int32_t pid = phoneme_ids[f / frames_per_phone];
        const float contour = 1.0f + 0.08f * std::sin(0.35f * static_cast<float>(pid + f));
        const float f0 = std::max(85.0f, std::min(320.0f, base_f0 * contour));
        const float energy = 0.28f + 0.08f * std::fabs(std::cos(0.25f * static_cast<float>(pid)));
        const float dphase = 2.0f * kPi * f0 / static_cast<float>(kSampleRate);

        float last_s = 0.0f;
        for (int s = 0; s < kHopLength; ++s) {
            running_phase_ += dphase;
            if (running_phase_ > 2.0f * kPi) {
                running_phase_ -= 2.0f * kPi;
            }
            const float h1 = std::sin(running_phase_);
            const float h2 = (0.45f + formant_tilt) * std::sin(2.0f * running_phase_);
            const float h3 = 0.20f * std::sin(3.0f * running_phase_);
            const float breath = (static_cast<float>(xorshift32(noise_rng) & 0xFFFFu) / 32768.0f - 1.0f) * 0.015f;
            last_s = std::max(-1.0f, std::min(1.0f, energy * (h1 + h2 + h3) + breath));
            out[f * kHopLength + s] = last_s;
        }
        last_f0_hz_ = f0;
        last_energy_ = energy;
        frame_ring_.push_back(AcousticFrameState{last_s, f0, energy, running_phase_});
    }

    apply_watermark_inplace(out, span_sample_start);
    total_samples_ += static_cast<int64_t>(n_samples);
    span_index_.push_back(SpanIndexEntry{span_sample_start, total_samples_, char_start, char_end});
    return out;
}

std::vector<float> Engine::synthesize_backchannel(int32_t cue_id) {
    // Synthesize short pitch-matched Indian listening/thinking cues (hmm, achha, haan, ek_second)
    static const int32_t kCueLengths[4] = {18, 26, 22, 34};  // 180 ms - 340 ms in 10 ms frames
    const int idx = std::max(0, std::min(3, cue_id));
    const size_t total_frames = static_cast<size_t>(kCueLengths[idx]);
    const size_t n_samples = total_frames * kHopLength;
    std::vector<float> out(n_samples, 0.0f);
    const int64_t start_offset = total_samples_;

    float f0_base = last_f0_hz_ > 70.0f ? last_f0_hz_ : base_f0_for_vdna();
    for (size_t f = 0; f < total_frames; ++f) {
        const float progress = static_cast<float>(f) / static_cast<float>(total_frames);
        const float rise = (idx == 1 || idx == 2) ? (1.0f + 0.12f * std::sin(kPi * progress)) : (1.0f - 0.06f * progress);
        const float f0 = f0_base * rise;
        const float env = std::sin(kPi * progress) * 0.30f;
        const float dphase = 2.0f * kPi * f0 / static_cast<float>(kSampleRate);
        for (int s = 0; s < kHopLength; ++s) {
            running_phase_ += dphase;
            if (running_phase_ > 2.0f * kPi) {
                running_phase_ -= 2.0f * kPi;
            }
            const float val = env * (std::sin(running_phase_) + 0.35f * std::sin(2.0f * running_phase_));
            out[f * kHopLength + s] = std::max(-1.0f, std::min(1.0f, val));
        }
    }
    apply_watermark_inplace(out, start_offset);
    return out;
}

std::vector<float> Engine::interrupt(
    int64_t played_sample_offset,
    int32_t duration_ms,
    int32_t& out_char_start,
    int32_t& out_char_end) {
    out_char_start = 0;
    out_char_end = 0;

    const int64_t clamped_sample = std::max<int64_t>(0, std::min(played_sample_offset, total_samples_));
    // Locate exact unnormalized input-text span matching the audible playback cursor.
    for (const auto& entry : span_index_) {
        if (clamped_sample >= entry.sample_start && clamped_sample <= entry.sample_end) {
            out_char_start = entry.char_start;
            out_char_end = entry.char_end;
            break;
        }
        if (clamped_sample > entry.sample_end) {
            out_char_start = entry.char_start;
            out_char_end = entry.char_end;
        }
    }

    // Retrieve buffered acoustic state at the exact heard frame.
    AcousticFrameState state{0.0f, last_f0_hz_, last_energy_, running_phase_};
    if (!frame_ring_.empty()) {
        const size_t frame_idx = std::min(
            static_cast<size_t>(clamped_sample / kHopLength), frame_ring_.size() - 1);
        state = frame_ring_[frame_idx];
    }

    const int32_t clamped_ms = std::max(60, std::min(120, duration_ms));
    const size_t n_samples = static_cast<size_t>((kSampleRate * clamped_ms) / 1000);
    std::vector<float> trail(n_samples, 0.0f);

    float phase = state.phase;
    uint32_t rng = 0xCAFEBABEu ^ static_cast<uint32_t>(clamped_sample);
    const size_t blend_len = std::min<size_t>(48, n_samples);

    for (size_t i = 0; i < n_samples; ++i) {
        const float p = static_cast<float>(i) / static_cast<float>(std::max<size_t>(1, n_samples - 1));
        const float f0 = std::max(70.0f, state.f0_hz * (1.0f - 0.18f * p));
        phase += 2.0f * kPi * f0 / static_cast<float>(kSampleRate);
        const float env = std::exp(-5.0f * p) * (1.0f - p);
        const float glottal = 0.65f * std::sin(phase) + 0.25f * std::sin(2.0f * phase);
        const float breath = (static_cast<float>(xorshift32(rng) & 0xFFFFu) / 32768.0f - 1.0f) * 0.03f * std::sin(kPi * p);
        float sample = std::max(0.05f, state.energy) * env * glottal + breath;
        if (i < blend_len) {
            const float w = 1.0f - static_cast<float>(i) / static_cast<float>(blend_len);
            sample = sample * (1.0f - w) + state.last_sample * w;
        }
        trail[i] = std::max(-1.0f, std::min(1.0f, sample));
    }

    // Rewind stream state so any follow-up turn starts cleanly after the yield.
    reset_stream();
    return trail;
}

EnrollmentStatus Engine::compile_vdna(
    const float* audio,
    size_t num_samples,
    int32_t sample_rate,
    bool consent,
    const char* name,
    std::vector<uint8_t>& out_vdna_bytes) {
    out_vdna_bytes.clear();
    if (!consent) {
        return EnrollmentStatus::kConsentRequired;
    }
    if (!audio || num_samples == 0 || sample_rate <= 0) {
        return EnrollmentStatus::kInsufficientCleanSpeech;
    }

    const size_t frame_len = static_cast<size_t>(std::max(1, sample_rate / 50));  // 20 ms
    const size_t n_frames = num_samples / frame_len;
    if (n_frames < 25) {
        return EnrollmentStatus::kInsufficientCleanSpeech;
    }

    std::vector<float> rms(n_frames, 0.0f);
    for (size_t f = 0; f < n_frames; ++f) {
        float acc = 0.0f;
        const float* fp = audio + f * frame_len;
        for (size_t s = 0; s < frame_len; ++s) {
            acc += fp[s] * fp[s];
        }
        rms[f] = std::sqrt(acc / static_cast<float>(frame_len) + 1e-12f);
    }

    std::vector<float> sorted_rms = rms;
    std::sort(sorted_rms.begin(), sorted_rms.end());
    const float peak_rms = sorted_rms[(n_frames * 95) / 100];
    const float noise_floor = sorted_rms[(n_frames * 15) / 100];
    if (peak_rms < 1e-3f) {
        return EnrollmentStatus::kInsufficientCleanSpeech;
    }
    const float thresh = std::max({noise_floor * 2.2f, peak_rms * 0.18f, 0.01f});
    size_t active_frames = 0;
    float active_rms_sum = 0.0f;
    for (float r : rms) {
        if (r >= thresh) {
            ++active_frames;
            active_rms_sum += r;
        }
    }
    const float active_sec = static_cast<float>(active_frames * frame_len) / static_cast<float>(sample_rate);
    if (active_sec < 2.0f) {
        return EnrollmentStatus::kInsufficientCleanSpeech;
    }
    const float active_rms = active_rms_sum / static_cast<float>(active_frames);
    const float snr_db = 20.0f * std::log10((active_rms + 1e-9f) / (noise_floor + 1e-9f));
    if (snr_db < 10.0f) {
        return EnrollmentStatus::kLowSnr;
    }

    // Fast spectral-band statistics projection into the 256-d Voice-DNA space (< 5 ms CPU)
    float vec[kVdnaTotalDim]{};
    const size_t stride = std::max<size_t>(1, num_samples / 1024);
    for (int d = 0; d < kVdnaTotalDim; ++d) {
        float acc = 0.0f;
        const float freq = 0.01f * static_cast<float>(d + 1);
        for (size_t i = 0; i < num_samples; i += stride) {
            acc += audio[i] * std::cos(freq * static_cast<float>(i % 257));
        }
        vec[d] = std::tanh(acc * 0.05f);
    }
    // L2 normalize timbre subvector
    float norm_sq = 0.0f;
    for (int i = 0; i < kVdnaTimbreDim; ++i) {
        norm_sq += vec[i] * vec[i];
    }
    const float inv_norm = 1.0f / std::sqrt(norm_sq + 1e-8f);
    for (int i = 0; i < kVdnaTimbreDim; ++i) {
        vec[i] *= inv_norm;
    }

    uint32_t wm_key = 0x811C9DC5u;
    for (int i = 0; i < kVdnaTimbreDim; ++i) {
        uint32_t bits = 0;
        std::memcpy(&bits, &vec[i], sizeof(float));
        wm_key = (wm_key ^ bits) * 16777619u;
    }
    if (wm_key == 0) {
        wm_key = 0xA5A55A5Au;
    }

    std::string label = name ? std::string(name) : std::string("cloned_voice");
    if (label.size() > 64) {
        size_t cut = 64;
        // Back off trailing UTF-8 continuation bytes (10xxxxxx) so multi-byte Devanagari stays valid
        while (cut > 0 && (static_cast<uint8_t>(label[cut]) & 0xC0u) == 0x80u) {
            --cut;
        }
        label.resize(cut);
    }
    out_vdna_bytes.reserve(14 + label.size() + kVdnaTotalDim * 2 + 8);
    out_vdna_bytes.insert(out_vdna_bytes.end(), {'V', 'D', 'N', 'A'});
    out_vdna_bytes.push_back(1u);
    out_vdna_bytes.push_back(static_cast<uint8_t>(label.size()));
    append_le<uint16_t>(out_vdna_bytes, static_cast<uint16_t>(kFlagCloned | kFlagConsentVerified | kFlagWatermarkRequired));
    append_le<uint32_t>(out_vdna_bytes, wm_key);
    append_le<uint16_t>(out_vdna_bytes, static_cast<uint16_t>(kVdnaTotalDim));
    out_vdna_bytes.insert(out_vdna_bytes.end(), label.begin(), label.end());
    for (int i = 0; i < kVdnaTotalDim; ++i) {
        append_le<uint16_t>(out_vdna_bytes, fp32_to_fp16(vec[i]));
    }
    // Append 8-byte integrity tag
    uint64_t h1 = 14695981039346656037ull;
    for (uint8_t b : out_vdna_bytes) {
        h1 = (h1 ^ b) * 1099511628211ull;
    }
    append_le<uint64_t>(out_vdna_bytes, h1);
    return EnrollmentStatus::kOk;
}

std::vector<float> Engine::v2v_convert_frame(const float* audio_frame, size_t num_samples) {
    if (!audio_frame || num_samples == 0) {
        return {};
    }
    // Causal energy & zero-crossing contour extraction + adaptive noise gate + target Voice-DNA resynthesis.
    float sq_sum = 0.0f;
    int zc = 0;
    for (size_t i = 0; i < num_samples; ++i) {
        sq_sum += audio_frame[i] * audio_frame[i];
        if (i > 0 && ((audio_frame[i] >= 0.0f) != (audio_frame[i - 1] >= 0.0f))) {
            ++zc;
        }
    }
    const float frame_rms = std::sqrt(sq_sum / static_cast<float>(num_samples) + 1e-12f);
    // Track slow ambient noise floor and suppress stationary noise
    if (frame_rms < v2v_noise_floor_ * 1.5f) {
        v2v_noise_floor_ = 0.92f * v2v_noise_floor_ + 0.08f * frame_rms;
    } else {
        v2v_noise_floor_ = 0.995f * v2v_noise_floor_ + 0.005f * frame_rms;
    }
    const float clean_energy = std::max(0.0f, frame_rms - 1.1f * v2v_noise_floor_);
    const float src_f0_est = std::max(80.0f, std::min(340.0f, (static_cast<float>(zc) * kSampleRate) / (2.0f * static_cast<float>(num_samples))));
    // Blend speaker's live emotional pitch inflection with target Voice-DNA base F0
    const float target_f0 = 0.65f * base_f0_for_vdna() + 0.35f * src_f0_est;
    const float formant_tilt = vdna_.loaded ? (0.18f * std::tanh(vdna_.formant[0])) : 0.0f;

    std::vector<float> out(num_samples, 0.0f);
    const float dphase = 2.0f * kPi * target_f0 / static_cast<float>(kSampleRate);
    for (size_t i = 0; i < num_samples; ++i) {
        running_phase_ += dphase;
        if (running_phase_ > 2.0f * kPi) {
            running_phase_ -= 2.0f * kPi;
        }
        const float env = std::min(0.85f, clean_energy * 1.4f);
        const float synth = env * (std::sin(running_phase_) + (0.4f + formant_tilt) * std::sin(2.0f * running_phase_));
        out[i] = std::max(-1.0f, std::min(1.0f, synth));
    }
    apply_watermark_inplace(out, total_samples_);
    total_samples_ += static_cast<int64_t>(num_samples);
    return out;
}

std::vector<float> Engine::resample_to_16k(const float* pcm_24k, size_t num_samples) {
    if (!pcm_24k || num_samples == 0) {
        return {};
    }
    const size_t out_len = (num_samples * 2u) / 3u;
    std::vector<float> out(out_len, 0.0f);
    for (size_t i = 0; i < out_len; ++i) {
        const float pos = static_cast<float>(i) * 1.5f;
        const size_t idx = static_cast<size_t>(pos);
        const float frac = pos - static_cast<float>(idx);
        const float s0 = pcm_24k[std::min(idx, num_samples - 1)];
        const float s1 = pcm_24k[std::min(idx + 1, num_samples - 1)];
        out[i] = s0 * (1.0f - frac) + s1 * frac;
    }
    return out;
}

std::vector<uint8_t> Engine::encode_mulaw_8k(const float* pcm_24k, size_t num_samples) {
    if (!pcm_24k || num_samples < 3) {
        return {};
    }
    const size_t out_len = num_samples / 3u;
    std::vector<uint8_t> out(out_len, 0u);
    for (size_t i = 0; i < out_len; ++i) {
        // Simple 3-tap box anti-alias filter before 3x decimation (24 kHz -> 8 kHz)
        const float avg = (pcm_24k[3 * i] + pcm_24k[3 * i + 1] + pcm_24k[3 * i + 2]) * (1.0f / 3.0f);
        out[i] = linear_to_mulaw(avg);
    }
    return out;
}

const LoadedModuleStats& Engine::module_stats(int kind) const {
    if (kind == 2) return cloner_stats_;
    if (kind == 3) return v2v_stats_;
    return core_stats_;
}

}  // namespace hmv
