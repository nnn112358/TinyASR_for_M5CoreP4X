// Author: @nnn112358 (https://github.com/nnn112358)
// TinyASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>

namespace tinyasr_p4 {

struct Q4G64View {
    const uint8_t* codes = nullptr;  // [rows_pad/16, cols_pad/64, 32, 16]
    const uint16_t* scales = nullptr;// [rows_pad/16, cols_pad/64, 16] fp16
    int rows = 0;
    int cols = 0;
    int rows_pad = 0;
    int cols_pad = 0;
};

struct F32View {
    const float* data = nullptr;
    int rows = 0;
    int cols = 0;
};

// IEEE 754 binary16 -> binary32
float f16_to_f32(uint16_t h);

// Aligned allocation (uses SPIRAM on ESP32-P4 when prefer_psram is true)
void* alloc_aligned(size_t bytes, size_t align = 16, bool prefer_psram = true);
void free_aligned(void* ptr);

// Parallel for over [0, count)
void parallel_for(int count, const std::function<void(int)>& fn);

// Matrix multiply: Y[M, N] = X[M, K] @ W[N, K]^T + bias[N] (bias may be nullptr)
// W is Q4_G64 packed: codes[N_pad/16, K_pad/64, 32, 16] (nibble = q + 8, q in -7..+7),
// scales[N_pad/16, K_pad/64, 16] (fp16).
void matmul_q4_g64(const float* x, int m, const Q4G64View& w, const float* bias, float* y);

// Small F32 matrix multiply: Y[M, N] = X[M, K] @ W[N, K]^T + bias[N]
void matmul_f32(const float* x, int m, const F32View& w, const float* bias, float* y);

// Lookup one row `row_idx` from a Q4_G64 matrix into `out[cols]`
void lookup_q4_g64(const Q4G64View& w, int row_idx, float* out);

// Attention GEMMs:
// scores[T, T] = Q[T, qd] @ K[T, stride_k, col_off]^T
void gemm_attn_qk(const float* q, int t, const float* k_base, int qd, int k_stride, int k_col_off, float* scores);

// out[T, vd] = W[T, T] @ V[T, stride_v, col_off]
void gemm_attn_wv(const float* wts, int t, const float* v_base, int vd, int v_stride, int v_col_off, float* out);

// Softmax in-place over `n` elements
void softmax_inplace(float* x, int n);

// Self-test PIE SIMD kernel against C reference on startup (returns true on match)
bool kernels_selftest();

} // namespace tinyasr_p4
