// Author: @nnn112358 (https://github.com/nnn112358)
// TinyASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#include "fbank.h"
#include <algorithm>
#include <cmath>
#include <cfloat>
#include <cstring>

namespace tinyasr_p4 {

namespace {
constexpr double kPi = 3.14159265358979323846;

double mel_scale(double f) {
    return 1127.0 * std::log(1.0 + f / 700.0);
}
} // namespace

Fbank::Fbank() : window_(kLen), mel_(kBins), tw_re_(kFft / 2), tw_im_(kFft / 2) {
    for (int i = 0; i < kLen; ++i) {
        double h = 0.5 - 0.5 * std::cos(2.0 * kPi * i / (kLen - 1));
        window_[i] = static_cast<float>(std::pow(h, 0.85));
    }

    double lo = mel_scale(20.0);
    double hi = mel_scale(8000.0 - 400.0);
    double delta = (hi - lo) / (kBins + 1);

    for (int b = 0; b < kBins; ++b) {
        double l = lo + b * delta;
        double c = lo + (b + 1) * delta;
        double r = lo + (b + 2) * delta;
        int first = -1;
        for (int i = 0; i < kFft / 2; ++i) {
            double m = mel_scale(static_cast<double>(i) * 16000.0 / kFft);
            if (m > l && m < r) {
                if (first < 0) first = i;
                double w = (m <= c) ? (m - l) / (c - l) : (r - m) / (r - c);
                mel_[b].w.push_back(static_cast<float>(w));
            }
        }
        mel_[b].first = (first < 0) ? 0 : first;
    }

    for (int k = 0; k < kFft / 2; ++k) {
        double a = -2.0 * kPi * k / kFft;
        tw_re_[k] = static_cast<float>(std::cos(a));
        tw_im_[k] = static_cast<float>(std::sin(a));
    }
}

void Fbank::fft_half(float* re, float* im) const {
    constexpr int H = kFft / 2;
    int j = 0;
    for (int i = 1; i < H; ++i) {
        int bit = H >> 1;
        while (j & bit) {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if (i < j) {
            std::swap(re[i], re[j]);
            std::swap(im[i], im[j]);
        }
    }
    for (int len = 2; len <= H; len <<= 1) {
        int step = kFft / len;
        int half = len >> 1;
        for (int s = 0; s < H; s += len) {
            for (int k = 0; k < half; ++k) {
                float c = tw_re_[k * step];
                float d = tw_im_[k * step];
                int a = s + k;
                int b = a + half;
                float xr = re[b] * c - im[b] * d;
                float xi = re[b] * d + im[b] * c;
                re[b] = re[a] - xr;
                im[b] = im[a] - xi;
                re[a] += xr;
                im[a] += xi;
            }
        }
    }
}

void Fbank::compute_frame(const float* pcm, size_t n_samples, size_t frame_idx, float* out) const {
    ptrdiff_t n = static_cast<ptrdiff_t>(n_samples);
    ptrdiff_t start = static_cast<ptrdiff_t>(frame_idx * kShift) + (kShift / 2) - (kLen / 2);
    float w[kLen];
    if (start >= 0 && start + kLen <= n) {
        std::memcpy(w, pcm + start, kLen * sizeof(float));
    } else {
        for (int j = 0; j < kLen; ++j) {
            ptrdiff_t s = start + j;
            while (s < 0 || s >= n) {
                s = (s < 0) ? (-s - 1) : (2 * n - 1 - s);
            }
            w[j] = pcm[s];
        }
    }

    float sum = 0.0f;
    for (int j = 0; j < kLen; ++j) sum += w[j];
    float mean = sum / static_cast<float>(kLen);
    for (int j = 0; j < kLen; ++j) w[j] -= mean;

    for (int j = kLen - 1; j >= 1; --j) {
        w[j] -= 0.97f * w[j - 1];
    }
    w[0] -= 0.97f * w[0];

    constexpr int H = kFft / 2;
    float re[H] = {};
    float im[H] = {};
    for (int k = 0; k < kLen / 2; ++k) {
        re[k] = w[2 * k] * window_[2 * k];
        im[k] = w[2 * k + 1] * window_[2 * k + 1];
    }
    fft_half(re, im);

    float pow[H];
    float x0 = re[0] + im[0];
    pow[0] = x0 * x0;
    for (int k = 1; k < H / 2; ++k) {
        int nk = H - k;
        float zr = re[k], zi = im[k];
        float znr = re[nk], zni = im[nk];
        float er = 0.5f * (zr + znr), ei = 0.5f * (zi - zni);
        float or_ = 0.5f * (zi + zni), oi = 0.5f * (znr - zr);
        float c = tw_re_[k], s = tw_im_[k];
        float tr = or_ * c - oi * s, ti = or_ * s + oi * c;
        float ar = er + tr, ai = ei + ti;
        float br = er - tr, bi = ti - ei;
        pow[k] = ar * ar + ai * ai;
        pow[nk] = br * br + bi * bi;
    }
    int q = H / 2;
    pow[q] = re[q] * re[q] + im[q] * im[q];

    for (int b = 0; b < kBins; ++b) {
        const auto& m = mel_[b];
        float e = 0.0f;
        for (size_t k = 0; k < m.w.size(); ++k) {
            e += m.w[k] * pow[m.first + k];
        }
        out[b] = std::log(std::max(e, FLT_EPSILON));
    }
}

std::vector<float> Fbank::compute(const float* pcm, size_t n_samples) const {
    size_t nf = num_frames(n_samples);
    std::vector<float> out(nf * kBins);
    for (size_t i = 0; i < nf; ++i) {
        compute_frame(pcm, n_samples, i, out.data() + i * kBins);
    }
    return out;
}

} // namespace tinyasr_p4
