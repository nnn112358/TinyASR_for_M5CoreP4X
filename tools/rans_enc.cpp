// Author: @nnn112358 (https://github.com/nnn112358)
// TinyASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
// 11-bit rANS encoder tool (reads [u32 len][bytes] stream from stdin, writes [u32 out_len][u32 raw_len][u16 freq[256]][u32 state][bytes] to stdout)
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

int main() {
    uint32_t n = 0;
    while (std::fread(&n, 4, 1, stdin) == 1) {
        std::vector<uint8_t> raw(n);
        if (n > 0) {
            size_t got = std::fread(raw.data(), 1, n, stdin);
            assert(got == n);
        }
        if (n == 0) {
            uint32_t zero = 0;
            std::fwrite(&zero, 4, 1, stdout);
            continue;
        }
        uint32_t count[256] = {};
        for (uint8_t c : raw) ++count[c];

        uint16_t freq[256] = {};
        int sum = 0;
        for (int i = 0; i < 256; ++i) {
            if (count[i]) {
                uint32_t f = static_cast<uint32_t>((static_cast<uint64_t>(count[i]) * 2048u + n / 2) / n);
                freq[i] = static_cast<uint16_t>(f > 0 ? f : 1u);
                sum += freq[i];
            }
        }
        while (sum != 2048) {
            int best = -1;
            double priority = -1e30;
            for (int c = 0; c < 256; ++c) {
                if (count[c] && (sum < 2048 || freq[c] > 1)) {
                    double score = static_cast<double>(count[c]) * 2048.0 / static_cast<double>(n) - freq[c];
                    if (sum > 2048) score = -score;
                    if (score > priority) {
                        priority = score;
                        best = c;
                    }
                }
            }
            assert(best >= 0);
            int d = (sum < 2048) ? 1 : -1;
            freq[best] = static_cast<uint16_t>(freq[best] + d);
            sum += d;
        }

        uint32_t cum[256];
        uint32_t s = 0;
        for (int i = 0; i < 256; ++i) {
            cum[i] = s;
            s += freq[i];
        }

        std::vector<uint8_t> out;
        out.reserve(n);
        uint32_t x = 1u << 23;
        for (auto it = raw.rbegin(); it != raw.rend(); ++it) {
            uint8_t c = *it;
            uint32_t f = freq[c];
            while (x >= f * (1u << 20)) {
                out.push_back(static_cast<uint8_t>(x & 0xFFu));
                x >>= 8;
            }
            x = ((x / f) << 11) + (x % f) + cum[c];
        }
        std::reverse(out.begin(), out.end());

        uint32_t payload_size = static_cast<uint32_t>(4 + 512 + 4 + out.size());
        std::fwrite(&payload_size, 4, 1, stdout);
        std::fwrite(&n, 4, 1, stdout);
        std::fwrite(freq, 2, 256, stdout);
        std::fwrite(&x, 4, 1, stdout);
        if (!out.empty()) {
            std::fwrite(out.data(), 1, out.size(), stdout);
        }
    }
    return 0;
}
