// Author: @nnn112358 (https://github.com/nnn112358)
// TinyASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#include "tinyasr_p4/tinyasr_p4.h"
#include "tinyasr_p4/kernels.h"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static bool read_wav_16k(const char* path, std::vector<float>& out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    std::vector<uint8_t> data((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    if (data.size() < 44 || std::memcmp(data.data(), "RIFF", 4) != 0 || std::memcmp(data.data() + 8, "WAVE", 4) != 0)
        return false;
    size_t pos = 12;
    uint32_t sr = 0;
    uint16_t ch = 0, bits = 0;
    const uint8_t* pcm = nullptr;
    size_t pcm_len = 0;
    while (pos + 8 <= data.size()) {
        uint32_t sz;
        std::memcpy(&sz, data.data() + pos + 4, 4);
        size_t body = pos + 8;
        if (body + sz > data.size()) break;
        if (std::memcmp(data.data() + pos, "fmt ", 4) == 0 && sz >= 16) {
            std::memcpy(&ch, data.data() + body + 2, 2);
            std::memcpy(&sr, data.data() + body + 4, 4);
            std::memcpy(&bits, data.data() + body + 14, 2);
        } else if (std::memcmp(data.data() + pos, "data", 4) == 0) {
            pcm = data.data() + body;
            pcm_len = sz;
            break;
        }
        pos = body + sz + (sz & 1u);
    }
    if (!pcm || sr != 16000 || ch != 1 || bits != 16) return false;
    size_t ns = pcm_len / 2;
    out.resize(ns);
    for (size_t i = 0; i < ns; ++i) {
        int16_t s;
        std::memcpy(&s, pcm + i * 2, 2);
        out[i] = static_cast<float>(s) / 32768.0f;
    }
    return true;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <model.tza> <wav1> [wav2 ...] [--greedy]\n", argv[0]);
        return 1;
    }
    int beam = 4;
    std::vector<const char*> wavs;
    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--greedy") == 0) beam = 1;
        else wavs.push_back(argv[i]);
    }

    tinyasr_p4::Recognizer rec;
    std::string err;
    if (!rec.load_file(argv[1], &err)) {
        std::fprintf(stderr, "Load failed: %s\n", err.c_str());
        return 1;
    }
    std::fprintf(stderr, "Loaded %s: static=%.2f MiB, enc_packed=%.2f MiB, scratch=%.2f MiB (total=%.2f MiB)\n",
                 argv[1],
                 rec.static_unpacked_bytes() / 1048576.0,
                 rec.layers_packed_bytes() / 1048576.0,
                 rec.layer_scratch_bytes() / 1048576.0,
                 (rec.static_unpacked_bytes() + rec.layers_packed_bytes() + rec.layer_scratch_bytes()) / 1048576.0);

    tinyasr_p4::RecognizeOptions opt;
    opt.beam = beam;

    for (const char* wp : wavs) {
        std::vector<float> pcm;
        if (!read_wav_16k(wp, pcm)) {
            std::fprintf(stderr, "Failed to read WAV: %s\n", wp);
            continue;
        }
        auto res = rec.recognize(pcm.data(), pcm.size(), opt);
        const char* base = std::strrchr(wp, '/');
        base = base ? base + 1 : wp;
        std::printf("%s\t%.1fms (fbank=%.1f emb=%.1f rans=%.1f enc=%.1f dec=%.1f)\t%s\n",
                    base, res.timings.total_ms, res.timings.fbank_ms, res.timings.embed_ms,
                    res.timings.rans_ms, res.timings.encoder_ms, res.timings.decode_ms,
                    res.text.c_str());
    }
    return 0;
}
