// Author: @nnn112358 (https://github.com/nnn112358)
// TinyASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace tinyasr_p4 {

// Fast LUT-based activations & softmax exp (L1-cache friendly, ~8 KiB per table)
struct FastMath {
    static constexpr int kSize = 2048;
    static constexpr float kMin = -10.0f;
    static constexpr float kMax = 10.0f;
    static constexpr float kScale = static_cast<float>(kSize - 1) / (kMax - kMin);

    static constexpr float kExpMin = -16.0f;
    static constexpr float kExpScale = static_cast<float>(kSize - 1) / (-kExpMin);

    float sigmoid_lut[kSize];
    float silu_lut[kSize];
    float swash_lut[kSize];
    float exp_neg_lut[kSize]; // exp(x) for x in [-16, 0]

    FastMath() {
        for (int i = 0; i < kSize; ++i) {
            float x = kMin + (kMax - kMin) * static_cast<float>(i) / static_cast<float>(kSize - 1);
            float sig = 1.0f / (1.0f + std::exp(-x));
            sigmoid_lut[i] = sig;
            silu_lut[i] = x * sig;
            float sp = std::max(4.0f * x - 1.0f, 0.0f) + std::log(1.0f + std::exp(-std::fabs(4.0f * x - 1.0f)));
            swash_lut[i] = 0.25f * sp - 0.08f * x - 0.07831542f;

            float xe = kExpMin * static_cast<float>(i) / static_cast<float>(kSize - 1); // 0 -> -16
            exp_neg_lut[i] = std::exp(xe);
        }
    }

    static const FastMath& get() {
        static const FastMath instance;
        return instance;
    }

    inline float sigmoid(float x) const {
        if (x <= kMin) return 0.0f;
        if (x >= kMax) return 1.0f;
        float pos = (x - kMin) * kScale;
        int idx = static_cast<int>(pos);
        float frac = pos - static_cast<float>(idx);
        return sigmoid_lut[idx] + frac * (sigmoid_lut[idx + 1] - sigmoid_lut[idx]);
    }

    inline float silu(float x) const {
        if (x <= kMin) return 0.0f;
        if (x >= kMax) return x;
        float pos = (x - kMin) * kScale;
        int idx = static_cast<int>(pos);
        float frac = pos - static_cast<float>(idx);
        return silu_lut[idx] + frac * (silu_lut[idx + 1] - silu_lut[idx]);
    }

    inline float swash(float x) const {
        if (x <= kMin) return -0.08f * x - 0.07831542f;
        if (x >= kMax) return 0.92f * x - 0.32831542f;
        float pos = (x - kMin) * kScale;
        int idx = static_cast<int>(pos);
        float frac = pos - static_cast<float>(idx);
        return swash_lut[idx] + frac * (swash_lut[idx + 1] - swash_lut[idx]);
    }

    // Fast exp(x) for x <= 0 (used in softmax / log_sum_exp)
    inline float exp_neg(float x) const {
        if (x >= 0.0f) return 1.0f;
        if (x <= kExpMin) return 0.0f;
        float pos = (-x) * kExpScale;
        int idx = static_cast<int>(pos);
        float frac = pos - static_cast<float>(idx);
        return exp_neg_lut[idx] + frac * (exp_neg_lut[idx + 1] - exp_neg_lut[idx]);
    }
};

} // namespace tinyasr_p4
