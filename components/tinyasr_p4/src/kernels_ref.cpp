// Author: @nnn112358 (https://github.com/nnn112358)
// TinyASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#include "tinyasr_p4/kernels.h"
#include "tinyasr_p4/fast_math.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifdef ESP_PLATFORM
#include "esp_heap_caps.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#endif

#if defined(__riscv) && defined(ESP_PLATFORM)
extern "C" void pie_unpack_q4_64x16(const uint8_t* src_q4, int8_t* dst_s8);
extern "C" void pie_gemm_s8_16_mf(const int8_t* xq_base, const int8_t* w_s8, int k_chunks16, int x_stride, int n_frames, int32_t* acc_out);
#endif

namespace tinyasr_p4 {

static inline float f16_to_f32_fast(uint16_t h) {
    uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t bits;
    if (__builtin_expect(e != 0 && e != 31, 1)) {
        bits = s | ((e + 112u) << 23) | (m << 13);
    } else if (e == 0) {
        if (m == 0) {
            bits = s;
        } else {
            uint32_t exp = 113u;
            while ((m & 0x400u) == 0) { m <<= 1; --exp; }
            bits = s | (exp << 23) | ((m & 0x3FFu) << 13);
        }
    } else {
        bits = s | (0xFFu << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

float f16_to_f32(uint16_t h) {
    return f16_to_f32_fast(h);
}

void* alloc_aligned(size_t bytes, size_t align, bool prefer_psram) {
    if (bytes == 0) return nullptr;
    size_t sz = (bytes + align - 1) & ~(align - 1);
#ifdef ESP_PLATFORM
    uint32_t caps = MALLOC_CAP_8BIT | (prefer_psram ? MALLOC_CAP_SPIRAM : MALLOC_CAP_INTERNAL);
    void* p = heap_caps_aligned_alloc(align, sz, caps);
    if (!p && !prefer_psram) {
        p = heap_caps_aligned_alloc(align, sz, MALLOC_CAP_8BIT | MALLOC_CAP_SPIRAM);
    }
    return p;
#else
    (void)prefer_psram;
    void* p = nullptr;
    if (posix_memalign(&p, std::max(align, sizeof(void*)), sz) != 0) return nullptr;
    return p;
#endif
}

void free_aligned(void* ptr) {
    if (!ptr) return;
#ifdef ESP_PLATFORM
    heap_caps_free(ptr);
#else
    std::free(ptr);
#endif
}

void parallel_for(int count, const std::function<void(int)>& fn) {
#ifdef ESP_PLATFORM
    // Guard against nested parallel_for (only top-level splits across Core 0 + Core 1)
    static volatile bool s_in_par = false;
    if (count >= 2 && !s_in_par) {
        struct WorkerCtx {
            const std::function<void(int)>* fn;
            int start;
            int end;
        };
        static SemaphoreHandle_t s_start = nullptr;
        static SemaphoreHandle_t s_done = nullptr;
        static WorkerCtx s_ctx{};
        if (!s_start) {
            s_start = xSemaphoreCreateBinary();
            s_done = xSemaphoreCreateBinary();
            xTaskCreatePinnedToCore(
                [](void*) {
                    for (;;) {
                        xSemaphoreTake(s_start, portMAX_DELAY);
                        for (int i = s_ctx.start; i < s_ctx.end; ++i) {
                            (*s_ctx.fn)(i);
                        }
                        xSemaphoreGive(s_done);
                    }
                },
                "asr_w1", 16384, nullptr, 5, nullptr, 1);
        }
        s_in_par = true;
        int mid = count / 2;
        s_ctx = {&fn, mid, count};
        xSemaphoreGive(s_start);
        for (int i = 0; i < mid; ++i) fn(i);
        xSemaphoreTake(s_done, portMAX_DELAY);
        s_in_par = false;
        return;
    }
#endif
    for (int i = 0; i < count; ++i) {
        fn(i);
    }
}

static void dot64_q4_s8_16_ref(const int8_t* xq, const uint8_t* w_packed, int32_t* acc16) {
    for (int l = 0; l < 16; ++l) acc16[l] = 0;
    for (int p = 0; p < 32; ++p) {
        int32_t x0 = xq[2 * p];
        int32_t x1 = xq[2 * p + 1];
        const uint8_t* wp = w_packed + p * 16;
        for (int l = 0; l < 16; ++l) {
            uint8_t b = wp[l];
            int32_t w0 = static_cast<int32_t>(b & 0x0Fu) - 8;
            int32_t w1 = static_cast<int32_t>(b >> 4) - 8;
            acc16[l] += x0 * w0 + x1 * w1;
        }
    }
}

bool kernels_selftest() {
#if defined(__riscv) && defined(ESP_PLATFORM)
    alignas(16) int8_t xq[2 * 64];
    alignas(16) uint8_t wp[32 * 16];
    alignas(16) int8_t w_s8[64 * 16];
    alignas(16) int32_t ref[16];
    alignas(16) int32_t pie[2 * 16];
    uint32_t s = 0x12345678u;
    auto rnd = [&]() { s = s * 1664525u + 1013904223u; return s; };
    int32_t x_sum[2] = {0, 0};
    for (int f = 0; f < 2; ++f) {
        for (int i = 0; i < 64; ++i) {
            int8_t v = static_cast<int8_t>((rnd() % 255) - 127);
            xq[f * 64 + i] = v;
            x_sum[f] += v;
        }
    }
    for (int i = 0; i < 32 * 16; ++i) {
        uint8_t lo = static_cast<uint8_t>((rnd() % 15) + 1);
        uint8_t hi = static_cast<uint8_t>((rnd() % 15) + 1);
        wp[i] = static_cast<uint8_t>(lo | (hi << 4));
    }
    pie_unpack_q4_64x16(wp, w_s8);
    pie_gemm_s8_16_mf(xq, w_s8, 4, 64, 2, pie);
    for (int f = 0; f < 2; ++f) {
        dot64_q4_s8_16_ref(xq + f * 64, wp, ref);
        for (int l = 0; l < 16; ++l) {
            if (ref[l] != pie[f * 16 + l]) return false;
        }
    }
    (void)x_sum;
#endif
    return true;
}

void matmul_q4_g64(const float* x, int m, const Q4G64View& w, const float* bias, float* y) {
    const int n = w.rows;
    const int k = w.cols;
    const int np_blocks = w.rows_pad / 16;
    const int ng = w.cols_pad / 64;

    size_t xq_bytes = static_cast<size_t>(m) * w.cols_pad;
    int8_t* xq = static_cast<int8_t*>(alloc_aligned(xq_bytes, 16, false));
    std::vector<float> xs(static_cast<size_t>(m) * ng, 0.0f);

    auto quant_row = [&](int i) {
        const float* xr = x + static_cast<size_t>(i) * k;
        int8_t* xqr = xq + static_cast<size_t>(i) * w.cols_pad;
        float* xsr = xs.data() + static_cast<size_t>(i) * ng;
        for (int g = 0; g < ng; ++g) {
            int c0 = g * 64;
            int c1 = std::min(c0 + 64, k);
            float amax = 0.0f;
            for (int c = c0; c < c1; ++c) {
                float a = std::fabs(xr[c]);
                if (a > amax) amax = a;
            }
            if (amax <= 1e-12f) {
                xsr[g] = 0.0f;
                std::memset(xqr + c0, 0, 64);
            } else {
                float sc = amax / 127.0f;
                float inv = 127.0f / amax;
                xsr[g] = sc;
                for (int c = c0; c < c1; ++c) {
                    int v = static_cast<int>(std::lrintf(xr[c] * inv));
                    if (v > 127) v = 127;
                    if (v < -127) v = -127;
                    xqr[c] = static_cast<int8_t>(v);
                }
                for (int c = c1; c < c0 + 64; ++c) xqr[c] = 0;
            }
        }
    };

    if (m >= 8) parallel_for(m, quant_row);
    else for (int i = 0; i < m; ++i) quant_row(i);

    constexpr int kTileM = 32;
    parallel_for(np_blocks, [&](int nb) {
        const int j0 = nb * 16;
        const int cols_out = std::min(16, n - j0);
        const uint8_t* w_blk = w.codes + static_cast<size_t>(nb) * ng * 32 * 16;
        const uint16_t* s_blk = w.scales + static_cast<size_t>(nb) * ng * 16;

#if defined(__riscv) && defined(ESP_PLATFORM)
        alignas(16) int8_t w_s8[64 * 16];
        alignas(16) int32_t acc_tile[kTileM * 16];
        float acc_f[kTileM * 16];
        float w_sc[16];

        for (int i0 = 0; i0 < m; i0 += kTileM) {
            int nm = std::min(kTileM, m - i0);
            if (bias) {
                for (int ii = 0; ii < nm; ++ii) {
                    for (int l = 0; l < cols_out; ++l) acc_f[ii * 16 + l] = bias[j0 + l];
                }
            } else {
                std::memset(acc_f, 0, static_cast<size_t>(nm) * 16 * sizeof(float));
            }

            for (int g = 0; g < ng; ++g) {
                const uint8_t* wp = w_blk + static_cast<size_t>(g) * 32 * 16;
                const uint16_t* sp = s_blk + static_cast<size_t>(g) * 16;
                pie_unpack_q4_64x16(wp, w_s8);
                for (int l = 0; l < cols_out; ++l) w_sc[l] = f16_to_f32_fast(sp[l]);

                pie_gemm_s8_16_mf(xq + static_cast<size_t>(i0) * w.cols_pad + g * 64,
                                  w_s8, 4, w.cols_pad, nm, acc_tile);

                if (cols_out == 16) {
                    for (int ii = 0; ii < nm; ++ii) {
                        float x_scale = xs[static_cast<size_t>(i0 + ii) * ng + g];
                        if (x_scale == 0.0f) continue;
                        const int32_t* ai = acc_tile + ii * 16;
                        float* af = acc_f + ii * 16;
                        af[ 0] += static_cast<float>(ai[ 0]) * (x_scale * w_sc[ 0]);
                        af[ 1] += static_cast<float>(ai[ 1]) * (x_scale * w_sc[ 1]);
                        af[ 2] += static_cast<float>(ai[ 2]) * (x_scale * w_sc[ 2]);
                        af[ 3] += static_cast<float>(ai[ 3]) * (x_scale * w_sc[ 3]);
                        af[ 4] += static_cast<float>(ai[ 4]) * (x_scale * w_sc[ 4]);
                        af[ 5] += static_cast<float>(ai[ 5]) * (x_scale * w_sc[ 5]);
                        af[ 6] += static_cast<float>(ai[ 6]) * (x_scale * w_sc[ 6]);
                        af[ 7] += static_cast<float>(ai[ 7]) * (x_scale * w_sc[ 7]);
                        af[ 8] += static_cast<float>(ai[ 8]) * (x_scale * w_sc[ 8]);
                        af[ 9] += static_cast<float>(ai[ 9]) * (x_scale * w_sc[ 9]);
                        af[10] += static_cast<float>(ai[10]) * (x_scale * w_sc[10]);
                        af[11] += static_cast<float>(ai[11]) * (x_scale * w_sc[11]);
                        af[12] += static_cast<float>(ai[12]) * (x_scale * w_sc[12]);
                        af[13] += static_cast<float>(ai[13]) * (x_scale * w_sc[13]);
                        af[14] += static_cast<float>(ai[14]) * (x_scale * w_sc[14]);
                        af[15] += static_cast<float>(ai[15]) * (x_scale * w_sc[15]);
                    }
                } else {
                    for (int ii = 0; ii < nm; ++ii) {
                        float x_scale = xs[static_cast<size_t>(i0 + ii) * ng + g];
                        if (x_scale == 0.0f) continue;
                        const int32_t* ai = acc_tile + ii * 16;
                        float* af = acc_f + ii * 16;
                        for (int l = 0; l < cols_out; ++l) {
                            af[l] += static_cast<float>(ai[l]) * (x_scale * w_sc[l]);
                        }
                    }
                }
            }

            for (int ii = 0; ii < nm; ++ii) {
                float* yr = y + static_cast<size_t>(i0 + ii) * n + j0;
                const float* af = acc_f + ii * 16;
                std::memcpy(yr, af, static_cast<size_t>(cols_out) * sizeof(float));
            }
        }
#else
        for (int i = 0; i < m; ++i) {
            float* yr = y + static_cast<size_t>(i) * n + j0;
            if (bias) {
                for (int l = 0; l < cols_out; ++l) yr[l] = bias[j0 + l];
            } else {
                for (int l = 0; l < cols_out; ++l) yr[l] = 0.0f;
            }
        }
        alignas(16) int32_t acc_i32[16];
        for (int g = 0; g < ng; ++g) {
            const uint8_t* wp = w_blk + static_cast<size_t>(g) * 32 * 16;
            const uint16_t* sp = s_blk + static_cast<size_t>(g) * 16;
            float w_sc[16];
            for (int l = 0; l < cols_out; ++l) w_sc[l] = f16_to_f32(sp[l]);
            for (int i = 0; i < m; ++i) {
                float x_scale = xs[static_cast<size_t>(i) * ng + g];
                if (x_scale == 0.0f) continue;
                dot64_q4_s8_16_ref(xq + static_cast<size_t>(i) * w.cols_pad + g * 64, wp, acc_i32);
                float* yr = y + static_cast<size_t>(i) * n + j0;
                for (int l = 0; l < cols_out; ++l) {
                    yr[l] += static_cast<float>(acc_i32[l]) * (x_scale * w_sc[l]);
                }
            }
        }
        (void)kTileM;
#endif
    });

    free_aligned(xq);
}

void matmul_f32(const float* x, int m, const F32View& w, const float* bias, float* y) {
    const int n = w.rows;
    const int k = w.cols;
    auto do_row = [&](int i) {
        const float* xr = x + static_cast<size_t>(i) * k;
        float* yr = y + static_cast<size_t>(i) * n;
        for (int j = 0; j < n; ++j) {
            const float* wr = w.data + static_cast<size_t>(j) * k;
            float acc = bias ? bias[j] : 0.0f;
            for (int p = 0; p < k; ++p) acc += xr[p] * wr[p];
            yr[j] = acc;
        }
    };
    if (m >= 16) parallel_for(m, do_row);
    else for (int i = 0; i < m; ++i) do_row(i);
}

void lookup_q4_g64(const Q4G64View& w, int row_idx, float* out) {
    const int nb = row_idx / 16;
    const int l = row_idx % 16;
    const int ng = w.cols_pad / 64;
    const uint8_t* w_blk = w.codes + static_cast<size_t>(nb) * ng * 32 * 16;
    const uint16_t* s_blk = w.scales + static_cast<size_t>(nb) * ng * 16;

    for (int g = 0; g < ng; ++g) {
        float sc = f16_to_f32(s_blk[g * 16 + l]);
        const uint8_t* wp = w_blk + static_cast<size_t>(g) * 32 * 16;
        int c0 = g * 64;
        for (int p = 0; p < 32; ++p) {
            uint8_t b = wp[p * 16 + l];
            int c_even = c0 + 2 * p;
            int c_odd = c_even + 1;
            if (c_even < w.cols) out[c_even] = static_cast<float>(static_cast<int>(b & 0x0Fu) - 8) * sc;
            if (c_odd < w.cols) out[c_odd] = static_cast<float>(static_cast<int>(b >> 4) - 8) * sc;
        }
    }
}

// PIE SIMD accelerated Attention Q@K^T: scores[T, T] = Q[T, qd] @ K[T, k_stride, k_col_off]^T
void gemm_attn_qk(const float* q, int t, const float* k_base, int qd, int k_stride, int k_col_off, float* scores) {
#if defined(__riscv) && defined(ESP_PLATFORM)
    if ((qd & 15) == 0 && t >= 16) {
        const int t_pad = (t + 15) & ~15;
        const int n_blk = t_pad / 16;
        const int k_chunks16 = qd / 16;

        int8_t* qq = static_cast<int8_t*>(alloc_aligned(static_cast<size_t>(t) * qd, 16, false));
        std::vector<float> qs(t, 0.0f);
        for (int i = 0; i < t; ++i) {
            const float* qr = q + static_cast<size_t>(i) * qd;
            int8_t* dst = qq + static_cast<size_t>(i) * qd;
            float amax = 0.0f;
            for (int c = 0; c < qd; ++c) { float a = std::fabs(qr[c]); if (a > amax) amax = a; }
            if (amax <= 1e-12f) { std::memset(dst, 0, qd); continue; }
            qs[i] = amax / 127.0f;
            float inv = 127.0f / amax;
            for (int c = 0; c < qd; ++c) {
                int v = static_cast<int>(std::lrintf(qr[c] * inv));
                dst[c] = static_cast<int8_t>(std::max(-127, std::min(127, v)));
            }
        }

        // Pack 16 K rows at a time into L1-resident [qd, 16] and run PIE multi-frame GEMM
        int8_t* k_blk = static_cast<int8_t*>(alloc_aligned(static_cast<size_t>(qd) * 16, 16, false));
        int32_t* acc = static_cast<int32_t*>(alloc_aligned(static_cast<size_t>(t) * 16 * sizeof(int32_t), 16, false));
        float ks[16];

        for (int nb = 0; nb < n_blk; ++nb) {
            int j0 = nb * 16;
            int cols = std::min(16, t - j0);
            std::memset(k_blk, 0, static_cast<size_t>(qd) * 16);
            for (int l = 0; l < cols; ++l) {
                const float* kr = k_base + static_cast<size_t>(j0 + l) * k_stride + k_col_off;
                float amax = 0.0f;
                for (int c = 0; c < qd; ++c) { float a = std::fabs(kr[c]); if (a > amax) amax = a; }
                if (amax <= 1e-12f) { ks[l] = 0.0f; continue; }
                ks[l] = amax / 127.0f;
                float inv = 127.0f / amax;
                for (int c = 0; c < qd; ++c) {
                    int v = static_cast<int>(std::lrintf(kr[c] * inv));
                    k_blk[c * 16 + l] = static_cast<int8_t>(std::max(-127, std::min(127, v)));
                }
            }
            for (int l = cols; l < 16; ++l) ks[l] = 0.0f;

            pie_gemm_s8_16_mf(qq, k_blk, k_chunks16, qd, t, acc);

            for (int i = 0; i < t; ++i) {
                float qsi = qs[i];
                const int32_t* ai = acc + static_cast<size_t>(i) * 16;
                float* si = scores + static_cast<size_t>(i) * t + j0;
                for (int l = 0; l < cols; ++l) {
                    si[l] = static_cast<float>(ai[l]) * (qsi * ks[l]);
                }
            }
        }
        free_aligned(acc);
        free_aligned(k_blk);
        free_aligned(qq);
        return;
    }
#endif
    for (int i = 0; i < t; ++i) {
        const float* qi = q + static_cast<size_t>(i) * qd;
        float* si = scores + static_cast<size_t>(i) * t;
        for (int j = 0; j < t; ++j) {
            const float* kj = k_base + static_cast<size_t>(j) * k_stride + k_col_off;
            float acc = 0.0f;
            for (int c = 0; c < qd; ++c) acc += qi[c] * kj[c];
            si[j] = acc;
        }
    }
}

// PIE SIMD accelerated Attention P@V: out[T, vd] = W[T, T] @ V[T, v_stride, v_col_off]
void gemm_attn_wv(const float* wts, int t, const float* v_base, int vd, int v_stride, int v_col_off, float* out) {
#if defined(__riscv) && defined(ESP_PLATFORM)
    if ((vd & 15) == 0 && t >= 16) {
        const int t_pad = (t + 15) & ~15;
        const int k_chunks16 = t_pad / 16;
        const int n_blk = vd / 16;

        // Quantize softmax weights W[T, T] in [0, 1] -> int8[T, t_pad] with fixed scale 1/127
        int8_t* wq = static_cast<int8_t*>(alloc_aligned(static_cast<size_t>(t) * t_pad, 16, false));
        for (int i = 0; i < t; ++i) {
            const float* wr = wts + static_cast<size_t>(i) * t;
            int8_t* dst = wq + static_cast<size_t>(i) * t_pad;
            for (int j = 0; j < t; ++j) {
                int v = static_cast<int>(std::lrintf(wr[j] * 127.0f));
                dst[j] = static_cast<int8_t>(std::max(0, std::min(127, v)));
            }
            for (int j = t; j < t_pad; ++j) dst[j] = 0;
        }

        int8_t* v_blk = static_cast<int8_t*>(alloc_aligned(static_cast<size_t>(t_pad) * 16, 16, false));
        int32_t* acc = static_cast<int32_t*>(alloc_aligned(static_cast<size_t>(t) * 16 * sizeof(int32_t), 16, false));
        float vs[16];
        constexpr float kInv127 = 1.0f / 127.0f;

        for (int nb = 0; nb < n_blk; ++nb) {
            int c0 = nb * 16;
            std::memset(v_blk, 0, static_cast<size_t>(t_pad) * 16);
            for (int l = 0; l < 16; ++l) {
                float amax = 0.0f;
                for (int j = 0; j < t; ++j) {
                    float a = std::fabs(v_base[static_cast<size_t>(j) * v_stride + v_col_off + c0 + l]);
                    if (a > amax) amax = a;
                }
                if (amax <= 1e-12f) { vs[l] = 0.0f; continue; }
                vs[l] = (amax / 127.0f) * kInv127;
                float inv = 127.0f / amax;
                for (int j = 0; j < t; ++j) {
                    float val = v_base[static_cast<size_t>(j) * v_stride + v_col_off + c0 + l];
                    int v = static_cast<int>(std::lrintf(val * inv));
                    v_blk[j * 16 + l] = static_cast<int8_t>(std::max(-127, std::min(127, v)));
                }
            }

            pie_gemm_s8_16_mf(wq, v_blk, k_chunks16, t_pad, t, acc);

            for (int i = 0; i < t; ++i) {
                const int32_t* ai = acc + static_cast<size_t>(i) * 16;
                float* oi = out + static_cast<size_t>(i) * vd + c0;
                for (int l = 0; l < 16; ++l) {
                    oi[l] = static_cast<float>(ai[l]) * vs[l];
                }
            }
        }
        free_aligned(acc);
        free_aligned(v_blk);
        free_aligned(wq);
        return;
    }
#endif
    std::memset(out, 0, static_cast<size_t>(t) * vd * sizeof(float));
    for (int i = 0; i < t; ++i) {
        const float* wi = wts + static_cast<size_t>(i) * t;
        float* oi = out + static_cast<size_t>(i) * vd;
        for (int j = 0; j < t; ++j) {
            float w = wi[j];
            if (w == 0.0f) continue;
            const float* vj = v_base + static_cast<size_t>(j) * v_stride + v_col_off;
            for (int c = 0; c < vd; ++c) oi[c] += w * vj[c];
        }
    }
}

void softmax_inplace(float* x, int n) {
    if (n <= 0) return;
    float m = x[0];
    for (int i = 1; i < n; ++i) {
        if (x[i] > m) m = x[i];
    }
    const auto& fm = FastMath::get();
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        x[i] = fm.exp_neg(x[i] - m);
        sum += x[i];
    }
    float inv = 1.0f / sum;
    for (int i = 0; i < n; ++i) x[i] *= inv;
}

} // namespace tinyasr_p4
