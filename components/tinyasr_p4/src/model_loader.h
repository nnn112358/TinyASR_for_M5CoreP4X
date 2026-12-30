// Author: @nnn112358 (https://github.com/nnn112358)
// TinyASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "tinyasr_p4/kernels.h"
#include "tinyasr_p4/model_format.h"
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace tinyasr_p4 {

struct PageArena {
    uint8_t* codes = nullptr;
    uint16_t* scales = nullptr;
    float* f32 = nullptr;
    size_t codes_cap = 0;
    size_t scales_cap = 0;
    size_t f32_cap = 0;

    ~PageArena();
    bool alloc(size_t c_bytes, size_t s_bytes, size_t f_bytes);
    void release();
};

class TzaModel {
public:
    TzaModel() = default;
    ~TzaModel();

    TzaModel(const TzaModel&) = delete;
    TzaModel& operator=(const TzaModel&) = delete;

    bool load_file(const char* path, std::string* err = nullptr);

    // Unpack encoder layer page (page_idx >= 1) into reusable layer_arena_.
    bool unpack_layer(uint32_t page_idx);

    Q4G64View get_q4(const std::string& name) const;
    F32View get_f32(const std::string& name) const;
    const float* get_f32_ptr(const std::string& name) const { return get_f32(name).data; }
    float get_scalar(const std::string& name) const { return get_f32(name).data[0]; }
    int cfg_int(const std::string& key, int def = 0) const;

    const std::vector<std::string>& pieces() const { return pieces_; }
    uint32_t num_pages() const { return header_.num_pages; }

    size_t static_unpacked_bytes() const {
        return static_arena_.codes_cap + static_arena_.scales_cap + static_arena_.f32_cap;
    }
    size_t layers_packed_bytes() const { return layers_packed_size_; }
    size_t layer_scratch_bytes() const {
        return layer_arena_.codes_cap + layer_arena_.scales_cap + layer_arena_.f32_cap + tmp_plane_cap_;
    }
    bool is_loaded() const { return loaded_; }

private:
    bool unpack_page_blob(const uint8_t* blob, const TzaPageDesc& pd, PageArena& arena);

    TzaHeader header_{};
    std::vector<TzaPageDesc> pages_;
    std::unordered_map<std::string, TzaTensorDesc> toc_;
    std::unordered_map<std::string, int> cfg_;
    std::vector<std::string> pieces_;

    // Page 0 unpacked permanently
    PageArena static_arena_;

    // Pages 1..N-1 kept rANS-compressed in PSRAM
    uint8_t* layers_packed_ = nullptr;
    size_t layers_packed_size_ = 0;
    std::vector<size_t> layer_packed_offsets_; // relative to layers_packed_, indexed by page_idx

    // Single reusable scratch arena for currently active encoder layer
    PageArena layer_arena_;
    uint8_t* tmp_plane_ = nullptr; // temp buffer for byte-plane de-interleaving
    size_t tmp_plane_cap_ = 0;
    uint32_t loaded_layer_page_ = 0;
    bool loaded_ = false;
};

} // namespace tinyasr_p4
