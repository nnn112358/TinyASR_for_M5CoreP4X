// Author: @nnn112358 (https://github.com/nnn112358)
// TinyASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstddef>
#include <cstdint>

namespace tinyasr_p4 {

// Decode a single 11-bit rANS stream produced by tools/rans_enc.cpp.
// Input buffer starts with [u32 raw_len][u16 freq[256]][u32 init_state][bitstream...].
// Returns raw_len on success, or 0 on error (or if dst_cap < raw_len).
size_t rans_decode(const uint8_t* src, size_t src_len, uint8_t* dst, size_t dst_cap);

} // namespace tinyasr_p4
