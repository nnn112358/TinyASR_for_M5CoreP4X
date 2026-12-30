// Author: @nnn112358 (https://github.com/nnn112358)
// TinyASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace tinyasr_p4 {

struct Timings {
    float fbank_ms = 0.0f;
    float embed_ms = 0.0f;
    float rans_ms = 0.0f;
    float encoder_ms = 0.0f;
    float decode_ms = 0.0f;
    float total_ms = 0.0f;
    float audio_sec = 0.0f;
};

struct RecognizeOptions {
    int beam = 4;      // 1 = greedy TDT, >1 = TDT beam search
    int lang_idx = 0;  // 0 = ja, 1 = ja-Hira, 2 = ja-Kana
    int chunk_size = 0;// 0 = full context
    int left_frames = 128;
};

struct Result {
    std::string text;
    std::vector<uint32_t> token_ids;
    Timings timings;
};

class Recognizer {
public:
    Recognizer();
    ~Recognizer();

    Recognizer(const Recognizer&) = delete;
    Recognizer& operator=(const Recognizer&) = delete;

    // Load .tza model from file path (PC or ESP32-P4 /sdcard/ja_p4.tza).
    bool load_file(const char* path, std::string* err = nullptr);

    // Recognize 16kHz mono float32 PCM in [-1, 1].
    Result recognize(const float* pcm, size_t n_samples, const RecognizeOptions& opt = {});

    // Memory stats (bytes)
    size_t static_unpacked_bytes() const;
    size_t layers_packed_bytes() const;
    size_t layer_scratch_bytes() const;
    bool is_loaded() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace tinyasr_p4
