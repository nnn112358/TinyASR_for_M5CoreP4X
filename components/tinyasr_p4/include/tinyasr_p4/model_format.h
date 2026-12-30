// Author: @nnn112358 (https://github.com/nnn112358)
// TinyASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

namespace tinyasr_p4 {

static constexpr uint32_t TZA_MAGIC = 0x31415A54u; // "TZA1"
static constexpr uint32_t TZA_VERSION = 1;

static constexpr uint32_t TZA_DTYPE_F32 = 0;    // stored as FP16 byte-planes -> unpacked to float32
static constexpr uint32_t TZA_DTYPE_Q4_G64 = 1; // symmetric group=64 Q4 packed [N/16, K/64, 32, 16] + fp16 scale [N/16, K/64, 16]

struct TzaHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t num_pages;
    uint32_t num_tensors;
    uint32_t vocab_size;
    uint32_t vocab_offset;
    uint32_t vocab_bytes;
    uint32_t config_offset;
    uint32_t config_bytes;
    uint32_t toc_offset;
    uint32_t pages_offset;
    uint32_t total_bytes;
    uint32_t max_layer_codes_bytes;
    uint32_t max_layer_scales_bytes;
    uint32_t max_layer_f32_bytes;
    uint32_t crc32;
};
static_assert(sizeof(TzaHeader) == 64, "TzaHeader must be 64 bytes");

struct TzaPageDesc {
    uint32_t file_offset;       // offset in .tza file to packed streams
    uint32_t packed_bytes;      // total packed bytes of the 5 streams
    uint32_t codes_rans_bytes;  // stream 0: Q4 codes
    uint32_t sclo_rans_bytes;   // stream 1: FP16 scales low byte
    uint32_t schi_rans_bytes;   // stream 2: FP16 scales high byte
    uint32_t f16lo_rans_bytes;  // stream 3: FP16 f32-tensors low byte
    uint32_t f16hi_rans_bytes;  // stream 4: FP16 f32-tensors high byte
    uint32_t codes_raw_bytes;   // unpacked bytes for codes arena
    uint32_t scales_raw_bytes;  // unpacked bytes for fp16 scales arena
    uint32_t f32_raw_bytes;     // unpacked bytes for float32 arena (2x f16 raw bytes)
};
static_assert(sizeof(TzaPageDesc) == 40, "TzaPageDesc must be 40 bytes");

struct TzaTensorDesc {
    char name[64];
    uint32_t page_idx;
    uint32_t dtype;       // TZA_DTYPE_F32 or TZA_DTYPE_Q4_G64
    uint32_t rows;
    uint32_t cols;
    uint32_t rows_pad;    // multiple of 16 for Q4
    uint32_t cols_pad;    // multiple of 64 for Q4
    uint32_t data_offset; // byte offset into page's codes (Q4) or f32 (F32) arena
    uint32_t scale_offset;// byte offset into page's fp16 scales arena (Q4 only)
};
static_assert(sizeof(TzaTensorDesc) == 96, "TzaTensorDesc must be 96 bytes");

} // namespace tinyasr_p4
