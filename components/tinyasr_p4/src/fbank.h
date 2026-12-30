// Author: @nnn112358 (https://github.com/nnn112358)
// TinyASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstddef>
#include <vector>

namespace tinyasr_p4 {

class Fbank {
public:
    static constexpr int kBins = 80;
    static constexpr int kLen = 400;
    static constexpr int kShift = 160;
    static constexpr int kFft = 512;

    Fbank();

    static size_t num_frames(size_t n_samples) {
        return (n_samples + kShift / 2) / kShift;
    }

    // Compute all frames [0, num_frames(n_samples)) -> row-major [T, 80]
    std::vector<float> compute(const float* pcm, size_t n_samples) const;

private:
    struct MelBin {
        int first = 0;
        std::vector<float> w;
    };

    void compute_frame(const float* pcm, size_t n_samples, size_t frame_idx, float* out) const;
    void fft_half(float* re, float* im) const;

    std::vector<float> window_;
    std::vector<MelBin> mel_;
    std::vector<float> tw_re_;
    std::vector<float> tw_im_;
};

} // namespace tinyasr_p4
