// Author: @nnn112358 (https://github.com/nnn112358)
// TinyASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#include "model_loader.h"
#include "tinyasr_p4/rans.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>

static bool read_all_fd(int fd, uint8_t* dst, size_t len) {
    size_t got = 0;
    while (got < len) {
        size_t chunk = std::min<size_t>(65536, len - got);
        ssize_t r = ::read(fd, dst + got, chunk);
        if (r <= 0) return false;
        got += static_cast<size_t>(r);
    }
    return true;
}

namespace tinyasr_p4 {

PageArena::~PageArena() { release(); }

bool PageArena::alloc(size_t c_bytes, size_t s_bytes, size_t f_bytes) {
    release();
    if (c_bytes > 0) {
        codes = static_cast<uint8_t*>(alloc_aligned(c_bytes, 16, true));
        if (!codes) return false;
        codes_cap = c_bytes;
    }
    if (s_bytes > 0) {
        scales = static_cast<uint16_t*>(alloc_aligned(s_bytes, 16, true));
        if (!scales) { release(); return false; }
        scales_cap = s_bytes;
    }
    if (f_bytes > 0) {
        f32 = static_cast<float*>(alloc_aligned(f_bytes, 16, true));
        if (!f32) { release(); return false; }
        f32_cap = f_bytes;
    }
    return true;
}

void PageArena::release() {
    free_aligned(codes); codes = nullptr; codes_cap = 0;
    free_aligned(scales); scales = nullptr; scales_cap = 0;
    free_aligned(f32); f32 = nullptr; f32_cap = 0;
}

TzaModel::~TzaModel() {
    free_aligned(layers_packed_);
    free_aligned(tmp_plane_);
}

bool TzaModel::unpack_page_blob(const uint8_t* blob, const TzaPageDesc& pd, PageArena& arena) {
    size_t off = 0;
    if (pd.codes_rans_bytes > 0) {
        size_t got = rans_decode(blob + off, pd.codes_rans_bytes, arena.codes, arena.codes_cap);
        if (got != pd.codes_raw_bytes) return false;
        off += pd.codes_rans_bytes;
    }
    if (pd.sclo_rans_bytes > 0 && pd.schi_rans_bytes > 0) {
        size_t n_u16 = pd.scales_raw_bytes / 2;
        uint8_t* lo = tmp_plane_;
        uint8_t* hi = tmp_plane_ + n_u16;
        if (rans_decode(blob + off, pd.sclo_rans_bytes, lo, n_u16) != n_u16) return false;
        off += pd.sclo_rans_bytes;
        if (rans_decode(blob + off, pd.schi_rans_bytes, hi, n_u16) != n_u16) return false;
        off += pd.schi_rans_bytes;
        for (size_t i = 0; i < n_u16; ++i) {
            arena.scales[i] = static_cast<uint16_t>(lo[i]) | (static_cast<uint16_t>(hi[i]) << 8);
        }
    }
    if (pd.f16lo_rans_bytes > 0 && pd.f16hi_rans_bytes > 0) {
        size_t n_f32 = pd.f32_raw_bytes / 4;
        uint8_t* lo = tmp_plane_;
        uint8_t* hi = tmp_plane_ + n_f32;
        if (rans_decode(blob + off, pd.f16lo_rans_bytes, lo, n_f32) != n_f32) return false;
        off += pd.f16lo_rans_bytes;
        if (rans_decode(blob + off, pd.f16hi_rans_bytes, hi, n_f32) != n_f32) return false;
        off += pd.f16hi_rans_bytes;
        for (size_t i = 0; i < n_f32; ++i) {
            uint16_t h = static_cast<uint16_t>(lo[i]) | (static_cast<uint16_t>(hi[i]) << 8);
            arena.f32[i] = f16_to_f32(h);
        }
    }
    return true;
}

bool TzaModel::load_file(const char* path, std::string* err) {
    auto fail = [&](const char* msg) {
        if (err) *err = msg;
        return false;
    };

    int fd = ::open(path, O_RDONLY);
    if (fd < 0) return fail("cannot open .tza model file");
    auto close_fail = [&](const char* msg) {
        ::close(fd);
        return fail(msg);
    };

    if (!read_all_fd(fd, reinterpret_cast<uint8_t*>(&header_), sizeof(TzaHeader))) {
        return close_fail("truncated header");
    }
    if (header_.magic != TZA_MAGIC || header_.version != TZA_VERSION) {
        return close_fail("bad TZA magic or version");
    }

    // Read TOC
    std::vector<TzaTensorDesc> toc_vec(header_.num_tensors);
    if (::lseek(fd, static_cast<off_t>(header_.toc_offset), SEEK_SET) < 0 ||
        !read_all_fd(fd, reinterpret_cast<uint8_t*>(toc_vec.data()), sizeof(TzaTensorDesc) * header_.num_tensors)) {
        return close_fail("failed to read TOC");
    }
    toc_.clear();
    toc_.reserve(header_.num_tensors * 2);
    for (const auto& td : toc_vec) {
        std::string nm(td.name, strnlen(td.name, sizeof(td.name)));
        toc_[nm] = td;
    }

    // Read page descriptors
    pages_.resize(header_.num_pages);
    if (::lseek(fd, static_cast<off_t>(header_.pages_offset), SEEK_SET) < 0 ||
        !read_all_fd(fd, reinterpret_cast<uint8_t*>(pages_.data()), sizeof(TzaPageDesc) * header_.num_pages)) {
        return close_fail("failed to read page table");
    }

    // Read config TSV
    std::string cfg_str(header_.config_bytes, '\0');
    if (::lseek(fd, static_cast<off_t>(header_.config_offset), SEEK_SET) < 0 ||
        !read_all_fd(fd, reinterpret_cast<uint8_t*>(cfg_str.data()), header_.config_bytes)) {
        return close_fail("failed to read config");
    }
    cfg_.clear();
    size_t pos = 0;
    while (pos < cfg_str.size()) {
        size_t nl = cfg_str.find('\n', pos);
        if (nl == std::string::npos) nl = cfg_str.size();
        size_t tab = cfg_str.find('\t', pos);
        if (tab != std::string::npos && tab < nl) {
            std::string k = cfg_str.substr(pos, tab - pos);
            int v = std::atoi(cfg_str.substr(tab + 1, nl - tab - 1).c_str());
            cfg_[k] = v;
        }
        pos = nl + 1;
    }

    // Read vocab
    std::vector<char> vbuf(header_.vocab_bytes);
    if (::lseek(fd, static_cast<off_t>(header_.vocab_offset), SEEK_SET) < 0 ||
        !read_all_fd(fd, reinterpret_cast<uint8_t*>(vbuf.data()), header_.vocab_bytes)) {
        return close_fail("failed to read vocab");
    }
    pieces_.clear();
    pieces_.reserve(header_.vocab_size);
    size_t vp = 0;
    for (uint32_t i = 0; i < header_.vocab_size && vp < vbuf.size(); ++i) {
        size_t end = vp;
        while (end < vbuf.size() && vbuf[end] != '\0') ++end;
        pieces_.emplace_back(vbuf.data() + vp, end - vp);
        vp = end + 1;
    }

    // Allocate temp byte-plane buffer large enough for any page's scales or f16
    size_t max_plane = 0;
    for (const auto& pd : pages_) {
        max_plane = std::max(max_plane, static_cast<size_t>(pd.scales_raw_bytes));
        max_plane = std::max(max_plane, static_cast<size_t>(pd.f32_raw_bytes / 2));
    }
    tmp_plane_cap_ = max_plane;
    tmp_plane_ = static_cast<uint8_t*>(alloc_aligned(tmp_plane_cap_, 16, true));
    if (!tmp_plane_) {
        return close_fail("OOM for tmp_plane");
    }

    // Load & permanently unpack Page 0 (static: embed, decoder, joiner, stack projs)
    {
        const auto& p0 = pages_[0];
        std::fprintf(stderr, "[tza] Page 0: packed=%u raw=(%u,%u,%u)\n",
                     (unsigned)p0.packed_bytes, (unsigned)p0.codes_raw_bytes,
                     (unsigned)p0.scales_raw_bytes, (unsigned)p0.f32_raw_bytes);
        if (!static_arena_.alloc(p0.codes_raw_bytes, p0.scales_raw_bytes, p0.f32_raw_bytes)) {
            return close_fail("OOM for Page 0 static arena");
        }
        uint8_t* p0_blob = static_cast<uint8_t*>(alloc_aligned(p0.packed_bytes, 16, true));
        if (!p0_blob) {
            return close_fail("OOM for Page 0 blob");
        }
        bool ok = (::lseek(fd, static_cast<off_t>(p0.file_offset), SEEK_SET) >= 0 &&
                   read_all_fd(fd, p0_blob, p0.packed_bytes));
        std::fprintf(stderr, "[tza] Page 0 read ok=%d, unpacking...\n", ok ? 1 : 0);
        if (ok) ok = unpack_page_blob(p0_blob, p0, static_arena_);
        free_aligned(p0_blob);
        std::fprintf(stderr, "[tza] Page 0 unpack ok=%d\n", ok ? 1 : 0);
        if (!ok) {
            return close_fail("failed to unpack Page 0");
        }
    }

    // Load Pages 1..N-1 compressed into one contiguous PSRAM buffer
    layers_packed_size_ = 0;
    layer_packed_offsets_.assign(header_.num_pages, 0);
    for (uint32_t pi = 1; pi < header_.num_pages; ++pi) {
        layer_packed_offsets_[pi] = layers_packed_size_;
        layers_packed_size_ += pages_[pi].packed_bytes;
    }
    std::fprintf(stderr, "[tza] Reading %u compressed layers (%zu bytes)...\n",
                 (unsigned)(header_.num_pages - 1), layers_packed_size_);
    layers_packed_ = static_cast<uint8_t*>(alloc_aligned(layers_packed_size_, 16, true));
    if (!layers_packed_) {
        return close_fail("OOM for compressed encoder layers");
    }
    for (uint32_t pi = 1; pi < header_.num_pages; ++pi) {
        const auto& pd = pages_[pi];
        if (::lseek(fd, static_cast<off_t>(pd.file_offset), SEEK_SET) < 0 ||
            !read_all_fd(fd, layers_packed_ + layer_packed_offsets_[pi], pd.packed_bytes)) {
            return close_fail("failed to read compressed layer page");
        }
        if ((pi % 5) == 0 || pi == header_.num_pages - 1) {
            std::fprintf(stderr, "[tza]  layer %u/%u read\n", (unsigned)pi, (unsigned)(header_.num_pages - 1));
        }
    }
    std::fprintf(stderr, "[tza] All layers read OK!\n");
    ::close(fd);

    // Allocate single reusable scratch arena for the largest encoder layer
    if (!layer_arena_.alloc(header_.max_layer_codes_bytes, header_.max_layer_scales_bytes, header_.max_layer_f32_bytes)) {
        return fail("OOM for layer scratch arena");
    }
    loaded_layer_page_ = 0;
    loaded_ = true;
    return true;
}

bool TzaModel::unpack_layer(uint32_t page_idx) {
    if (page_idx == 0 || page_idx >= header_.num_pages) return false;
    if (loaded_layer_page_ == page_idx) return true;
    const auto& pd = pages_[page_idx];
    const uint8_t* blob = layers_packed_ + layer_packed_offsets_[page_idx];
    if (!unpack_page_blob(blob, pd, layer_arena_)) return false;
    loaded_layer_page_ = page_idx;
    return true;
}

Q4G64View TzaModel::get_q4(const std::string& name) const {
    auto it = toc_.find(name);
    if (it == toc_.end()) {
        std::fprintf(stderr, "FATAL: missing Q4 tensor: %s\n", name.c_str());
        std::abort();
    }
    const auto& td = it->second;
    const PageArena& arena = (td.page_idx == 0) ? static_arena_ : layer_arena_;
    return Q4G64View{
        arena.codes + td.data_offset,
        reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(arena.scales) + td.scale_offset),
        static_cast<int>(td.rows),
        static_cast<int>(td.cols),
        static_cast<int>(td.rows_pad),
        static_cast<int>(td.cols_pad),
    };
}

F32View TzaModel::get_f32(const std::string& name) const {
    auto it = toc_.find(name);
    if (it == toc_.end()) {
        std::fprintf(stderr, "FATAL: missing F32 tensor: %s\n", name.c_str());
        std::abort();
    }
    const auto& td = it->second;
    const PageArena& arena = (td.page_idx == 0) ? static_arena_ : layer_arena_;
    return F32View{
        reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(arena.f32) + td.data_offset),
        static_cast<int>(td.rows),
        static_cast<int>(td.cols),
    };
}

int TzaModel::cfg_int(const std::string& key, int def) const {
    auto it = cfg_.find(key);
    return (it == cfg_.end()) ? def : it->second;
}

} // namespace tinyasr_p4
