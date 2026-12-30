// Author: @nnn112358 (https://github.com/nnn112358)
// TinyASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#include "tinyasr_p4/rans.h"
#include <cstring>

#ifdef ESP_PLATFORM
#include "esp_attr.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#else
#define IRAM_ATTR
#endif

namespace tinyasr_p4 {

static inline uint32_t rd_u32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

static inline uint16_t rd_u16(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

// Per-core packed LUT in DRAM (zero stack usage, dual-core safe):
//   bits [31:20] = freq (1..2048)
//   bits [19:8]  = slot - cum[sym] (0..2047)
//   bits [7:0]   = sym (0..255)
static uint32_t s_lut[2048];

IRAM_ATTR size_t rans_decode(const uint8_t* src, size_t src_len, uint8_t* dst, size_t dst_cap) {
    if (src_len == 0) return 0;
    if (src_len < 4 + 512 + 4) return 0;

    uint32_t raw_len = rd_u32(src);
    if (raw_len == 0 || raw_len > dst_cap) return 0;

    uint32_t* lut = s_lut;

    uint32_t sum = 0;
    for (int i = 0; i < 256; ++i) {
        uint32_t f = rd_u16(src + 4 + i * 2);
        if (sum + f > 2048u) return 0;
        uint32_t base = (f << 20) | static_cast<uint32_t>(i);
        for (uint32_t j = 0; j < f; ++j) {
            lut[sum + j] = base | (j << 8);
        }
        sum += f;
    }
    if (sum != 2048u) return 0;

    uint32_t x = rd_u32(src + 4 + 512);
    const uint8_t* ptr = src + 4 + 512 + 4;
    const uint8_t* end = src + src_len;

    uint32_t i = 0;
    while (i + 4 <= raw_len && ptr + 8 <= end) {
        #define RANS_STEP(idx) do {                                   \
            uint32_t e = lut[x & 2047u];                              \
            dst[i + (idx)] = static_cast<uint8_t>(e);                 \
            x = (e >> 20) * (x >> 11) + ((e >> 8) & 2047u);           \
            if (x < (1u << 23)) {                                     \
                x = (x << 8) | (*ptr++);                              \
                if (x < (1u << 23)) x = (x << 8) | (*ptr++);          \
            }                                                         \
        } while (0)
        RANS_STEP(0);
        RANS_STEP(1);
        RANS_STEP(2);
        RANS_STEP(3);
        #undef RANS_STEP
        i += 4;
    }

    for (; i < raw_len; ++i) {
        uint32_t e = lut[x & 2047u];
        dst[i] = static_cast<uint8_t>(e);
        x = (e >> 20) * (x >> 11) + ((e >> 8) & 2047u);
        while (x < (1u << 23) && ptr < end) {
            x = (x << 8) | (*ptr++);
        }
    }
    return raw_len;
}

} // namespace tinyasr_p4
