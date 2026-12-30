// Author: @nnn112358 (https://github.com/nnn112358)
// TinyASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#include "tinyasr_p4/tinyasr_p4.h"
#include "tinyasr_p4/kernels.h"
#include "tinyasr_p4/fast_math.h"
#include "fbank.h"
#include "model_loader.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace tinyasr_p4 {

namespace {

constexpr int kFW = 19;
constexpr int kC3 = 128;
constexpr int kNumFreqs = 64;
constexpr int kTdtMaxSym = 10;

inline float now_ms(const std::chrono::steady_clock::time_point& t0) {
    auto dt = std::chrono::steady_clock::now() - t0;
    return std::chrono::duration<float, std::milli>(dt).count();
}

inline float sigmoid_f(float x) {
    return FastMath::get().sigmoid(x);
}

inline void swash_inplace(float* x, size_t n) {
    const auto& fm = FastMath::get();
    for (size_t i = 0; i < n; ++i) x[i] = fm.swash(x[i]);
}

inline void silu_inplace(float* x, size_t n) {
    const auto& fm = FastMath::get();
    for (size_t i = 0; i < n; ++i) x[i] = fm.silu(x[i]);
}

inline void apply_rms_norm(float* x, int t, int d, float scale, float eps) {
    float eps2 = std::max(eps * eps, 1e-12f);
    float inv_d = 1.0f / static_cast<float>(d);
    for (int i = 0; i < t; ++i) {
        float* row = x + static_cast<size_t>(i) * d;
        float s = 0.0f;
        for (int c = 0; c < d; ++c) s += row[c] * row[c];
        float mult = scale / std::sqrt(s * inv_d + eps2);
        for (int c = 0; c < d; ++c) row[c] *= mult;
    }
}

inline void apply_causal_seq_norm(float* x, int t, int d, float scale, float offset, float ballast_rms, float bf_raw) {
    float inv_d = 1.0f / static_cast<float>(d);
    float bf = 100.0f * std::fabs(bf_raw);
    float run = bf * ballast_rms * ballast_rms;
    for (int i = 0; i < t; ++i) {
        float* row = x + static_cast<size_t>(i) * d;
        float s = 0.0f;
        for (int c = 0; c < d; ++c) s += row[c] * row[c];
        run += s * inv_d;
        float len = bf + static_cast<float>(i + 1);
        float mult = scale * std::sqrt(len / std::max(run, 1e-12f)) + offset;
        for (int c = 0; c < d; ++c) row[c] *= mult;
    }
}

// Triangular angular-frequency basis for relative lags -(t-1)..=(t-1): (2*t - 1) x 128
std::vector<float> angular_freq_basis(int t) {
    constexpr double low = 0.001;
    const double lo = std::log(low);
    const double hi = std::log(1.0 + low);
    constexpr double pi = 3.14159265358979323846;

    double freqs[kNumFreqs] = {};
    for (int k = 1; k < kNumFreqs; ++k) {
        double a = lo + (hi - lo) * static_cast<double>(k) / static_cast<double>(kNumFreqs - 1);
        freqs[k] = pi * (std::exp(a) - low);
    }
    double wl[kNumFreqs], wr[kNumFreqs], sf[kNumFreqs];
    for (int k = 0; k < kNumFreqs; ++k) {
        wl[k] = (k == 0) ? (freqs[1] - freqs[0]) : (freqs[k] - freqs[k - 1]);
        wr[k] = (k + 1 == kNumFreqs) ? (freqs[kNumFreqs - 1] - freqs[kNumFreqs - 2]) : (freqs[k + 1] - freqs[k]);
        sf[k] = 0.5 * (wl[k] + wr[k]);
    }

    int n_lags = 2 * t - 1;
    int nf2 = 2 * kNumFreqs;
    std::vector<float> basis(static_cast<size_t>(n_lags) * nf2, 0.0f);
    int zero_idx = t - 1;
    for (int k = 0; k < kNumFreqs; ++k) {
        basis[static_cast<size_t>(zero_idx) * nf2 + k] = 1.0f;
    }
    for (int d = 1; d < t; ++d) {
        double dt = static_cast<double>(d);
        double t2 = dt * dt;
        size_t pos_off = static_cast<size_t>(zero_idx + d) * nf2;
        size_t neg_off = static_cast<size_t>(zero_idx - d) * nf2;
        for (int k = 0; k < kNumFreqs; ++k) {
            double c = freqs[k];
            double ang = c * dt;
            double ang_r = (c - wr[k]) * dt;
            double ang_l = (c + wl[k]) * dt;
            double inv_sf = 1.0 / sf[k];
            float re = static_cast<float>(((std::cos(ang) - std::cos(ang_r)) / (wr[k] * t2) +
                                           (std::cos(ang) - std::cos(ang_l)) / (wl[k] * t2)) * inv_sf);
            float im = static_cast<float>(((std::sin(ang) - std::sin(ang_r)) / (wr[k] * t2) +
                                           (std::sin(ang) - std::sin(ang_l)) / (wl[k] * t2)) * inv_sf);
            basis[pos_off + k] = re;
            basis[pos_off + kNumFreqs + k] = im;
            basis[neg_off + k] = re;
            basis[neg_off + kNumFreqs + k] = -im;
        }
    }
    return basis;
}

float log_sum_exp(const float* v, int n, float m) {
    const auto& fm = FastMath::get();
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) sum += fm.exp_neg(v[i] - m);
    return m + std::log(sum);
}

std::string decode_pieces_ja(const std::vector<std::string>& pieces, const std::vector<uint32_t>& ids) {
    std::string raw;
    for (uint32_t id : ids) {
        if (id < pieces.size()) raw += pieces[id];
    }
    // Strip SentencePiece U+2581 (\xE2\x96\x81) for Japanese
    std::string out;
    out.reserve(raw.size());
    for (size_t i = 0; i < raw.size(); ) {
        if (i + 2 < raw.size() &&
            static_cast<uint8_t>(raw[i]) == 0xE2 &&
            static_cast<uint8_t>(raw[i + 1]) == 0x96 &&
            static_cast<uint8_t>(raw[i + 2]) == 0x81) {
            i += 3;
        } else {
            out.push_back(raw[i++]);
        }
    }
    return out;
}

} // namespace

struct Recognizer::Impl {
    Fbank fbank;
    TzaModel model;

    int n_stacks = 0;
    int d0 = 256;
    int out_ds = 2;
    int enc_dim = 512;
    int ds_max = 4;
    int context = 6;
    int dec_conv2_k = 4;
    int dec_dim = 512;
    int joiner_dim = 512;
    int vocab_size = 4128;

    struct StackCfg {
        int dim;
        int nl;
        int ds;
        int heads;
        int qd;
        int vd;
        int pd;
        int kernel;
        uint32_t first_page;
    };
    std::vector<StackCfg> stacks;

    bool init_cfg() {
        n_stacks = model.cfg_int("n_stacks", 4);
        d0 = model.cfg_int("encoder_dim.0", 256);
        out_ds = model.cfg_int("output_downsampling_factor", 2);
        enc_dim = d0 * out_ds;
        context = model.cfg_int("context", 6);
        dec_conv2_k = model.cfg_int("dec_conv2_k", 4);
        vocab_size = static_cast<int>(model.pieces().size());

        stacks.clear();
        ds_max = 1;
        uint32_t page = 1;
        for (int s = 0; s < n_stacks; ++s) {
            auto key = [&](const char* k) { return std::string(k) + "." + std::to_string(s); };
            StackCfg sc;
            sc.dim = model.cfg_int(key("encoder_dim"), 256);
            sc.nl = model.cfg_int(key("num_encoder_layers"), 1);
            sc.ds = model.cfg_int(key("downsampling_factor"), 1);
            sc.heads = model.cfg_int(key("num_heads"), 4);
            sc.qd = model.cfg_int(key("query_head_dim"), 48);
            sc.vd = model.cfg_int(key("value_head_dim"), 64);
            sc.pd = model.cfg_int(key("pos_head_dim"), 4);
            sc.kernel = model.cfg_int(key("cnn_module_kernel"), 0);
            sc.first_page = page;
            page += static_cast<uint32_t>(sc.nl);
            ds_max = std::max(ds_max, sc.ds);
            stacks.push_back(sc);
        }
        return true;
    }

    // Conv2d 3x3 + swash, with optional Q4 or F32 linear
    void run_conv3_swash(const float* x, int t, int f, int cin, int cout,
                         const char* wname, const char* bname, bool is_q4,
                         int st, int sf, int pf, int pad_t,
                         std::vector<float>& y, int& to, int& fo) {
        to = (t - 3) / st + 1;
        fo = (f + 2 * pf - 3) / sf + 1;
        y.assign(static_cast<size_t>(to + 2 * pad_t) * fo * cout, 0.0f);

        const float* bias = model.get_f32_ptr(bname);
        Q4G64View wq;
        F32View wf;
        if (is_q4) wq = model.get_q4(wname);
        else wf = model.get_f32(wname);

        // Tile over time to keep im2col small
        int tb = std::max(1, 256 / fo);
        std::vector<float> col(static_cast<size_t>(tb) * fo * 9 * cin);
        for (int i0 = 0; i0 < to; i0 += tb) {
            int nb = std::min(tb, to - i0);
            for (int ii = 0; ii < nb; ++ii) {
                int i = i0 + ii;
                for (int j = 0; j < fo; ++j) {
                    float* dst = col.data() + static_cast<size_t>(ii * fo + j) * 9 * cin;
                    for (int a = 0; a < 3; ++a) {
                        for (int b = 0; b < 3; ++b) {
                            int tt = i * st + a;
                            int ff = j * sf + b - pf;
                            float* d = dst + (a * 3 + b) * cin;
                            if (ff >= 0 && ff < f) {
                                std::memcpy(d, x + static_cast<size_t>(tt * f + ff) * cin, cin * sizeof(float));
                            } else {
                                std::memset(d, 0, cin * sizeof(float));
                            }
                        }
                    }
                }
            }
            float* yo = y.data() + static_cast<size_t>((pad_t + i0) * fo) * cout;
            if (is_q4) matmul_q4_g64(col.data(), nb * fo, wq, bias, yo);
            else matmul_f32(col.data(), nb * fo, wf, bias, yo);
            swash_inplace(yo, static_cast<size_t>(nb) * fo * cout);
        }
    }

    // Tiled Frontend ZapEmbed: feats[t, 80] -> out[tc, d0] with constant ~1 MiB peak RAM
    int run_embed(const float* feats, int t, std::vector<float>& out) {
        if (t < 7) return 0;
        const int t0_all = t - 2;
        const int t1_all = (t0_all - 3) / 2 + 1;
        const int tc = t1_all - 2;
        if (tc <= 0) return 0;

        const float* dw_w = model.get_f32_ptr("encoder_embed.convnext.depthwise_conv.weight"); // [49, 128]
        const float* dw_b = model.get_f32_ptr("encoder_embed.convnext.depthwise_conv.bias");
        Q4G64View pw1 = model.get_q4("encoder_embed.convnext.pointwise_conv1.weight");
        const float* pw1_b = model.get_f32_ptr("encoder_embed.convnext.pointwise_conv1.bias");
        Q4G64View pw2 = model.get_q4("encoder_embed.convnext.pointwise_conv2.weight");
        const float* pw2_b = model.get_f32_ptr("encoder_embed.convnext.pointwise_conv2.bias");
        Q4G64View out_w = model.get_q4("encoder_embed.out.weight");
        const float* out_b = model.get_f32_ptr("encoder_embed.out.bias");

        const int row_sz = kFW * kC3;
        out.resize(static_cast<size_t>(tc) * d0);
        constexpr int kTileTc = 16;
        std::vector<float> y_tile(static_cast<size_t>(kTileTc) * row_sz);
        std::vector<float> h_tile(static_cast<size_t>(kTileTc) * kFW * pw1.rows);
        std::vector<float> zb_tile(static_cast<size_t>(kTileTc) * row_sz);
        std::vector<float> x0, x1, rows;

        for (int i0 = 0; i0 < tc; i0 += kTileTc) {
            int nb = std::min(kTileTc, tc - i0);
            int c_lo = std::max(0, i0 - 3);
            int c_hi = std::min(tc, i0 + nb + 3);
            int pad_l = 3 - (i0 - c_lo);
            int c_len = c_hi - c_lo;

            int mel_lo = 2 * c_lo;
            int mel_len = 2 * c_len + 7;
            int t0, f0, t1, f1, tc_sub, f2;
            run_conv3_swash(feats + static_cast<size_t>(mel_lo) * 80, mel_len, 80, 1, 16,
                            "encoder_embed.conv.0.weight", "encoder_embed.conv.0.bias", false, 1, 1, 1, 0, x0, t0, f0);
            run_conv3_swash(x0.data(), t0, f0, 16, 64,
                            "encoder_embed.conv.3.weight", "encoder_embed.conv.3.bias", true, 2, 2, 0, 0, x1, t1, f1);
            x0.clear(); x0.shrink_to_fit();
            run_conv3_swash(x1.data(), t1, f1, 64, kC3,
                            "encoder_embed.conv.5.weight", "encoder_embed.conv.5.bias", true, 1, 2, 0, 0, rows, tc_sub, f2);
            x1.clear(); x1.shrink_to_fit();

            std::vector<float> win(static_cast<size_t>(nb + 6) * row_sz, 0.0f);
            std::memcpy(win.data() + static_cast<size_t>(pad_l) * row_sz,
                        rows.data(), static_cast<size_t>(c_len) * row_sz * sizeof(float));
            rows.clear(); rows.shrink_to_fit();

            // Depthwise 7x7 over the whole tile (2-core parallel over frames)
            parallel_for(nb, [&](int ii) {
                for (int f = 0; f < kFW; ++f) {
                    float* a = y_tile.data() + static_cast<size_t>(ii) * row_sz + f * kC3;
                    std::memcpy(a, dw_b, kC3 * sizeof(float));
                    int f_lo = std::max(0, 3 - f);
                    int f_hi = std::min(7, kFW + 3 - f);
                    for (int dt = 0; dt < 7; ++dt) {
                        const float* rbase = win.data() + static_cast<size_t>(ii + dt) * row_sz;
                        for (int df = f_lo; df < f_hi; ++df) {
                            int ff = f + df - 3;
                            const float* ww = dw_w + (dt * 7 + df) * kC3;
                            const float* xx = rbase + ff * kC3;
                            for (int c = 0; c < kC3; ++c) a[c] += ww[c] * xx[c];
                        }
                    }
                }
            });

            // Batched pointwise conv1, swash, pointwise conv2, residual, and out projection!
            matmul_q4_g64(y_tile.data(), nb * kFW, pw1, pw1_b, h_tile.data());
            swash_inplace(h_tile.data(), static_cast<size_t>(nb) * kFW * pw1.rows);
            matmul_q4_g64(h_tile.data(), nb * kFW, pw2, pw2_b, zb_tile.data());
            const float* res_base = win.data() + static_cast<size_t>(3) * row_sz;
            size_t tile_elems = static_cast<size_t>(nb) * row_sz;
            for (size_t j = 0; j < tile_elems; ++j) zb_tile[j] += res_base[j];

            float* out_tile = out.data() + static_cast<size_t>(i0) * d0;
            matmul_q4_g64(zb_tile.data(), nb, out_w, out_b, out_tile);
            for (size_t j = 0; j < static_cast<size_t>(nb) * d0; ++j) out_tile[j] *= 0.15f;
        }
        return tc;
    }

    void run_ffn(const std::string& p, const float* x, int t, int dim, std::vector<float>& out) {
        Q4G64View inp = model.get_q4(p + ".in_proj.weight");
        const float* inb = model.get_f32_ptr(p + ".in_proj.bias");
        Q4G64View outp = model.get_q4(p + ".out_proj.weight");
        const float* outb = model.get_f32_ptr(p + ".out_proj.bias");

        std::vector<float> h(static_cast<size_t>(t) * inp.rows);
        matmul_q4_g64(x, t, inp, inb, h.data());
        silu_inplace(h.data(), h.size());
        out.resize(static_cast<size_t>(t) * dim);
        matmul_q4_g64(h.data(), t, outp, outb, out.data());
    }

    void run_conv(const std::string& p, const float* x, int t, int dim, int kernel, std::vector<float>& out) {
        Q4G64View inp = model.get_q4(p + ".in_proj.weight");
        const float* inb = model.get_f32_ptr(p + ".in_proj.bias");
        const float* dw_w = model.get_f32_ptr(p + ".depthwise_conv.weight"); // [kernel, dim]
        const float* wm_w = model.get_f32_ptr(p + ".weighted_mean.weights");
        Q4G64View outp = model.get_q4(p + ".out_proj.weight");
        const float* outb = model.get_f32_ptr(p + ".out_proj.bias");

        std::vector<float> xs(static_cast<size_t>(t) * dim);
        for (size_t i = 0; i < xs.size(); ++i) xs[i] = x[i] * 3.0f;

        std::vector<float> xy(static_cast<size_t>(t) * 2 * dim);
        matmul_q4_g64(xs.data(), t, inp, inb, xy.data());
        xs.clear();

        std::vector<float> x_part(static_cast<size_t>(t) * dim);
        std::vector<float> y_gate(static_cast<size_t>(t) * dim);
        for (int i = 0; i < t; ++i) {
            const float* src = xy.data() + static_cast<size_t>(i) * 2 * dim;
            std::memcpy(x_part.data() + static_cast<size_t>(i) * dim, src, dim * sizeof(float));
            float* yg = y_gate.data() + static_cast<size_t>(i) * dim;
            for (int c = 0; c < dim; ++c) yg[c] = sigmoid_f(src[dim + c]);
        }
        xy.clear();

        std::vector<float> h(static_cast<size_t>(t) * dim);
        std::vector<float> wm(static_cast<size_t>(t) * dim);
        std::vector<float> cumsum(dim, 0.0f);
        for (int i = 0; i < t; ++i) {
            const float* cur = x_part.data() + static_cast<size_t>(i) * dim;
            float* wmr = wm.data() + static_cast<size_t>(i) * dim;
            float inv_n = 1.0f / static_cast<float>(i + 1);
            for (int c = 0; c < dim; ++c) {
                cumsum[c] += cur[c];
                wmr[c] = cumsum[c] * inv_n * wm_w[c];
            }
        }
        int left_pad = kernel - 1;
        parallel_for(t, [&](int i) {
            float* dst = h.data() + static_cast<size_t>(i) * dim;
            std::memcpy(dst, wm.data() + static_cast<size_t>(i) * dim, dim * sizeof(float));
            int j0 = std::max(0, left_pad - i);
            for (int j = j0; j < kernel; ++j) {
                int ti = i + j - left_pad;
                const float* ww = dw_w + static_cast<size_t>(j) * dim;
                const float* xx = x_part.data() + static_cast<size_t>(ti) * dim;
                for (int c = 0; c < dim; ++c) dst[c] += ww[c] * xx[c];
            }
            const float* yg = y_gate.data() + static_cast<size_t>(i) * dim;
            const auto& fm = FastMath::get();
            for (int c = 0; c < dim; ++c) {
                dst[c] = fm.silu(dst[c] * yg[c]);
            }
        });
        out.resize(static_cast<size_t>(t) * dim);
        matmul_q4_g64(h.data(), t, outp, outb, out.data());
    }

    void run_attn(const std::string& p, const float* x_qkp, const float* x_vg, int t,
                  const StackCfg& sc, const std::vector<float>& basis,
                  int chunk_s, int left_chunks, std::vector<float>& out) {
        int dim = sc.dim, h = sc.heads, qd = sc.qd, pd = sc.pd, vd = sc.vd;
        int qdim = h * qd;
        int vdim = h * vd;
        int qkp_dim = 2 * qdim + h * pd;
        int n_lags = 2 * t - 1;

        std::vector<float> xq(x_qkp, x_qkp + static_cast<size_t>(t) * dim);
        apply_rms_norm(xq.data(), t, dim, model.get_scalar(p + ".in_norm.scale"), model.get_scalar(p + ".in_norm.eps"));

        std::vector<float> qkp(static_cast<size_t>(t) * qkp_dim);
        matmul_q4_g64(xq.data(), t, model.get_q4(p + ".qkp_in_proj.weight"), model.get_f32_ptr(p + ".qkp_in_proj.bias"), qkp.data());
        xq.clear();

        // rwb = rel_w (h*pd x 128) @ basis (n_lags x 128)^T -> (h*pd x n_lags)
        F32View rel_w = model.get_f32(p + ".rel_pos.weight");
        F32View basis_v{basis.data(), n_lags, 2 * kNumFreqs};
        std::vector<float> rwb(static_cast<size_t>(h * pd) * n_lags);
        matmul_f32(rel_w.data, h * pd, basis_v, nullptr, rwb.data());

        // vg_in_proj
        std::vector<float> vg(static_cast<size_t>(t) * 3 * vdim);
        matmul_q4_g64(x_vg, t, model.get_q4(p + ".vg_in_proj.weight"), model.get_f32_ptr(p + ".vg_in_proj.bias"), vg.data());

        std::vector<float> v_all(static_cast<size_t>(t) * vdim);
        std::vector<float> g_out(static_cast<size_t>(t) * vdim);
        for (int i = 0; i < t; ++i) {
            const float* src = vg.data() + static_cast<size_t>(i) * 3 * vdim;
            float* vd_dst = v_all.data() + static_cast<size_t>(i) * vdim;
            float* go_dst = g_out.data() + static_cast<size_t>(i) * vdim;
            for (int c = 0; c < vdim; ++c) {
                vd_dst[c] = src[c] * sigmoid_f(src[vdim + c]);
                go_dst[c] = sigmoid_f(src[2 * vdim + c]);
            }
        }
        vg.clear();

        // Causal weighted mean
        const float* wm_w = model.get_f32_ptr(p + ".weighted_mean.weights");
        std::vector<float> wm(static_cast<size_t>(t) * vdim);
        std::vector<float> cumsum(vdim, 0.0f);
        for (int i = 0; i < t; ++i) {
            const float* vr = v_all.data() + static_cast<size_t>(i) * vdim;
            float* wr = wm.data() + static_cast<size_t>(i) * vdim;
            float inv_n = 1.0f / static_cast<float>(i + 1);
            for (int c = 0; c < vdim; ++c) {
                cumsum[c] += vr[c];
                wr[c] = cumsum[c] * inv_n * wm_w[c];
            }
        }

        float k_scale = 1.0f / std::sqrt(static_cast<float>(qd));
        std::vector<float> out_v(static_cast<size_t>(t) * vdim);

        parallel_for(h, [&](int hi) {
            std::vector<float> qh(static_cast<size_t>(t) * qd);
            std::vector<float> ph(static_cast<size_t>(t) * pd);
            std::vector<float> scores(static_cast<size_t>(t) * t);
            std::vector<float> oh(static_cast<size_t>(t) * vd);

            for (int i = 0; i < t; ++i) {
                const float* row = qkp.data() + static_cast<size_t>(i) * qkp_dim;
                float* qdst = qh.data() + static_cast<size_t>(i) * qd;
                for (int c = 0; c < qd; ++c) qdst[c] = row[hi * qd + c] * k_scale;
                std::memcpy(ph.data() + static_cast<size_t>(i) * pd, row + 2 * qdim + hi * pd, pd * sizeof(float));
            }
            gemm_attn_qk(qh.data(), t, qkp.data(), qd, qkp_dim, qdim + hi * qd, scores.data());

            const float* rwb_h = rwb.data() + static_cast<size_t>(hi * pd) * n_lags;
            for (int i = 0; i < t; ++i) {
                float* srow = scores.data() + static_cast<size_t>(i) * t;
                const float* pi_row = ph.data() + static_cast<size_t>(i) * pd;
                int lo_j = 0, hi_j = t;
                if (chunk_s > 0) {
                    int tc = i / chunk_s;
                    lo_j = std::max(0, tc - left_chunks) * chunk_s;
                    hi_j = std::min(t, (tc + 1) * chunk_s);
                }
                int base_lag = t - 1 - i;
                for (int j = 0; j < t; ++j) {
                    if (j < lo_j || j >= hi_j) {
                        srow[j] = -1000.0f;
                    } else {
                        float pos_s = 0.0f;
                        int lag = base_lag + j;
                        for (int c = 0; c < pd; ++c) pos_s += pi_row[c] * rwb_h[static_cast<size_t>(c) * n_lags + lag];
                        srow[j] += pos_s;
                    }
                }
                softmax_inplace(srow, t);
            }

            gemm_attn_wv(scores.data(), t, v_all.data(), vd, vdim, hi * vd, oh.data());
            for (int i = 0; i < t; ++i) {
                std::memcpy(out_v.data() + static_cast<size_t>(i) * vdim + hi * vd, oh.data() + static_cast<size_t>(i) * vd, vd * sizeof(float));
            }
        });

        for (size_t i = 0; i < out_v.size(); ++i) {
            out_v[i] = (out_v[i] + wm[i]) * g_out[i];
        }
        out.resize(static_cast<size_t>(t) * dim);
        matmul_q4_g64(out_v.data(), t, model.get_q4(p + ".out_proj.weight"), model.get_f32_ptr(p + ".out_proj.bias"), out.data());
    }

    // Decoder output (dec_dim -> joiner_dim) for a context of `context` tokens
    void compute_decoder_out(const std::vector<uint32_t>& ctx, int lang_idx, std::vector<float>& dec_out) {
        int d = dec_dim;
        int c = context;
        int k2 = dec_conv2_k;
        int k1 = c + 1 - k2;

        Q4G64View emb = model.get_q4("decoder.embedding.weight");
        std::vector<float> rows(static_cast<size_t>(c) * d);
        for (int idx = 0; idx < c; ++idx) {
            uint32_t tok = ctx[ctx.size() - c + idx];
            lookup_q4_g64(emb, static_cast<int>(tok), rows.data() + static_cast<size_t>(idx) * d);
        }

        const float* dec_conv = model.get_f32_ptr("decoder.conv.weight"); // [d, 4, k1]
        std::vector<float> h1(static_cast<size_t>(k2) * d);
        for (int t = 0; t < k2; ++t) {
            float* h1_t = h1.data() + static_cast<size_t>(t) * d;
            for (int o = 0; o < d; ++o) {
                int g = o / 4;
                float a = 0.0f;
                for (int i = 0; i < 4; ++i) {
                    for (int k = 0; k < k1; ++k) {
                        a += dec_conv[(o * 4 + i) * k1 + k] * rows[static_cast<size_t>(t + k) * d + g * 4 + i];
                    }
                }
                h1_t[o] = std::max(a, 0.0f);
            }
        }

        const float* dw_w = model.get_f32_ptr("decoder.conv2_dw.weight"); // [d, k2]
        const float* dw_b = model.get_f32_ptr("decoder.conv2_dw.bias");
        std::vector<float> dw(d);
        for (int o = 0; o < d; ++o) {
            float a = dw_b[o];
            for (int t = 0; t < k2; ++t) a += dw_w[o * k2 + t] * h1[static_cast<size_t>(t) * d + o];
            dw[o] = a;
        }

        std::vector<float> vg(d);
        matmul_q4_g64(dw.data(), 1, model.get_q4("decoder.conv2_in.weight"), model.get_f32_ptr("decoder.conv2_in.bias"), vg.data());
        int half = d / 2;
        std::vector<float> mid(half);
        for (int j = 0; j < half; ++j) {
            float g = vg[half + j];
            mid[j] = vg[j] * (g * sigmoid_f(g));
        }
        std::vector<float> res(d);
        matmul_q4_g64(mid.data(), 1, model.get_q4("decoder.conv2_out.weight"), nullptr, res.data());

        float gate = model.get_scalar("decoder.conv2_gate.g");
        const float* lang_dec = model.get_f32_ptr("lang_dec.weight") + static_cast<size_t>(lang_idx) * d;
        std::vector<float> y(d);
        const float* last_h1 = h1.data() + static_cast<size_t>(k2 - 1) * d;
        for (int o = 0; o < d; ++o) {
            y[o] = last_h1[o] + gate * res[o] + lang_dec[o];
        }

        dec_out.resize(joiner_dim);
        matmul_q4_g64(y.data(), 1, model.get_q4("joiner.decoder_proj.weight"), model.get_f32_ptr("joiner.decoder_proj.bias"), dec_out.data());
    }

    std::vector<uint32_t> greedy_tdt(const float* enc, int te, int lang_idx) {
        std::vector<float> ep(static_cast<size_t>(te) * joiner_dim);
        matmul_q4_g64(enc, te, model.get_q4("joiner.encoder_proj.weight"), model.get_f32_ptr("joiner.encoder_proj.bias"), ep.data());

        Q4G64View out_w = model.get_q4("joiner.output_linear.weight");
        const float* out_b = model.get_f32_ptr("joiner.output_linear.bias");
        F32View dur_w = model.get_f32("joiner.duration_linear.weight");
        const float* dur_b = model.get_f32_ptr("joiner.duration_linear.bias");

        std::vector<uint32_t> ctx(context, 0);
        std::vector<float> dec_out;
        compute_decoder_out(ctx, lang_idx, dec_out);

        std::vector<uint32_t> toks;
        std::vector<float> h(joiner_dim);
        std::vector<float> logits(vocab_size);
        float dl[5];

        int i = 0;
        int run = 0;
        while (i < te) {
            const float* e = ep.data() + static_cast<size_t>(i) * joiner_dim;
            for (int c = 0; c < joiner_dim; ++c) h[c] = std::tanh(e[c] + dec_out[c]);

            matmul_q4_g64(h.data(), 1, out_w, out_b, logits.data());
            matmul_f32(h.data(), 1, dur_w, dur_b, dl);

            int best = 0;
            for (int k = 1; k < vocab_size; ++k) {
                if (logits[k] > logits[best]) best = k;
            }
            int d = 0;
            if (best == 0) {
                d = 1;
                for (int k = 2; k < 5; ++k) if (dl[k] > dl[d]) d = k;
                run = 0;
            } else {
                d = 0;
                for (int k = 1; k < 5; ++k) if (dl[k] > dl[d]) d = k;
                toks.push_back(static_cast<uint32_t>(best));
                ctx.push_back(static_cast<uint32_t>(best));
                compute_decoder_out(ctx, lang_idx, dec_out);
                run = (d == 0) ? (run + 1) : 0;
                if (run >= kTdtMaxSym) {
                    d = 1;
                    run = 0;
                }
            }
            i += d;
        }
        return toks;
    }

    std::vector<uint32_t> beam_tdt(const float* enc, int te, int lang_idx, int beam) {
        if (te <= 0) return {};
        std::vector<float> ep(static_cast<size_t>(te) * joiner_dim);
        matmul_q4_g64(enc, te, model.get_q4("joiner.encoder_proj.weight"), model.get_f32_ptr("joiner.encoder_proj.bias"), ep.data());

        Q4G64View out_w = model.get_q4("joiner.output_linear.weight");
        const float* out_b = model.get_f32_ptr("joiner.output_linear.bias");
        F32View dur_w = model.get_f32("joiner.duration_linear.weight");
        const float* dur_b = model.get_f32_ptr("joiner.duration_linear.bias");

        struct Hyp {
            std::vector<uint32_t> ctx;
            std::vector<uint32_t> toks;
            std::vector<float> dec_out;
            float logp = 0.0f;
            bool pending = false;
        };

        auto push_merge = [](std::vector<Hyp>& list, Hyp&& hy) {
            for (auto& o : list) {
                if (o.toks == hy.toks) {
                    float a = std::max(o.logp, hy.logp);
                    float b = std::min(o.logp, hy.logp);
                    o.logp = a + std::log(1.0f + std::exp(b - a));
                    return;
                }
            }
            list.push_back(std::move(hy));
        };

        std::vector<std::vector<Hyp>> buckets(te);
        std::vector<Hyp> done;
        Hyp init;
        init.ctx.assign(context, 0);
        compute_decoder_out(init.ctx, lang_idx, init.dec_out);
        buckets[0].push_back(std::move(init));

        std::vector<float> hrows;
        std::vector<float> lgall;
        std::vector<float> ldall;
        std::vector<float> lt(vocab_size);
        float ld[5];

        for (int i = 0; i < te; ++i) {
            std::vector<Hyp> cur = std::move(buckets[i]);
            for (int round = 0; round <= kTdtMaxSym; ++round) {
                if (cur.empty()) break;
                if (static_cast<int>(cur.size()) > beam) {
                    std::partial_sort(cur.begin(), cur.begin() + beam, cur.end(),
                                      [](const Hyp& a, const Hyp& b) { return a.logp > b.logp; });
                    cur.resize(beam);
                }
                for (auto& hy : cur) {
                    if (hy.pending) {
                        hy.ctx.push_back(hy.toks.back());
                        compute_decoder_out(hy.ctx, lang_idx, hy.dec_out);
                        hy.pending = false;
                    }
                }
                int nh = static_cast<int>(cur.size());
                hrows.resize(static_cast<size_t>(nh) * joiner_dim);
                const float* e = ep.data() + static_cast<size_t>(i) * joiner_dim;
                for (int hi = 0; hi < nh; ++hi) {
                    float* hr = hrows.data() + static_cast<size_t>(hi) * joiner_dim;
                    for (int c = 0; c < joiner_dim; ++c) hr[c] = std::tanh(e[c] + cur[hi].dec_out[c]);
                }
                lgall.resize(static_cast<size_t>(nh) * vocab_size);
                ldall.resize(static_cast<size_t>(nh) * 5);
                matmul_q4_g64(hrows.data(), nh, out_w, out_b, lgall.data());
                matmul_f32(hrows.data(), nh, dur_w, dur_b, ldall.data());

                std::vector<Hyp> stay;
                for (int hi = 0; hi < nh; ++hi) {
                    const float* lg = lgall.data() + static_cast<size_t>(hi) * vocab_size;
                    float m = lg[0];
                    for (int k = 1; k < vocab_size; ++k) if (lg[k] > m) m = lg[k];
                    float lse = log_sum_exp(lg, vocab_size, m);
                    for (int k = 0; k < vocab_size; ++k) lt[k] = lg[k] - lse;

                    const float* dlog = ldall.data() + static_cast<size_t>(hi) * 5;
                    float dm = dlog[0];
                    for (int k = 1; k < 5; ++k) if (dlog[k] > dm) dm = dlog[k];
                    float dlse = log_sum_exp(dlog, 5, dm);
                    for (int k = 0; k < 5; ++k) ld[k] = dlog[k] - dlse;

                    // Top `beam` token indices
                    std::vector<std::pair<float, int>> top;
                    top.reserve(beam + 1);
                    for (int k = 0; k < vocab_size; ++k) {
                        float val = lt[k];
                        if (static_cast<int>(top.size()) < beam || val > top.back().first) {
                            auto it = top.begin();
                            while (it != top.end() && it->first >= val) ++it;
                            top.insert(it, {val, k});
                            if (static_cast<int>(top.size()) > beam) top.pop_back();
                        }
                    }

                    struct Cand { float score; int k; int d; };
                    std::vector<Cand> cand;
                    cand.reserve(beam + 1);
                    for (const auto& tk : top) {
                        for (int d = 0; d < 5; ++d) {
                            if (tk.second == 0 && d == 0) continue;
                            float sc = cur[hi].logp + tk.first + ld[d];
                            if (static_cast<int>(cand.size()) < beam || sc > cand.back().score) {
                                auto it = cand.begin();
                                while (it != cand.end() && it->score >= sc) ++it;
                                cand.insert(it, {sc, tk.second, d});
                                if (static_cast<int>(cand.size()) > beam) cand.pop_back();
                            }
                        }
                    }

                    for (const auto& cd : cand) {
                        Hyp nhy = cur[hi];
                        nhy.logp = cd.score;
                        if (cd.k != 0) {
                            nhy.toks.push_back(static_cast<uint32_t>(cd.k));
                            nhy.pending = true;
                        }
                        if (cd.d == 0) push_merge(stay, std::move(nhy));
                        else if (i + cd.d >= te) push_merge(done, std::move(nhy));
                        else push_merge(buckets[i + cd.d], std::move(nhy));
                    }
                }
                cur = std::move(stay);
            }
            for (auto& hy : cur) {
                if (hy.pending) {
                    hy.ctx.push_back(hy.toks.back());
                    compute_decoder_out(hy.ctx, lang_idx, hy.dec_out);
                    hy.pending = false;
                }
                if (i + 1 >= te) push_merge(done, std::move(hy));
                else push_merge(buckets[i + 1], std::move(hy));
            }
        }

        if (done.empty()) return {};
        auto best_it = std::max_element(done.begin(), done.end(),
                                        [](const Hyp& a, const Hyp& b) { return a.logp < b.logp; });
        return best_it->toks;
    }
};

Recognizer::Recognizer() : impl_(std::make_unique<Impl>()) {}
Recognizer::~Recognizer() = default;

bool Recognizer::load_file(const char* path, std::string* err) {
    if (!impl_->model.load_file(path, err)) return false;
    return impl_->init_cfg();
}

Result Recognizer::recognize(const float* pcm, size_t n_samples, const RecognizeOptions& opt) {
    Result res;
    if (!impl_->model.is_loaded() || n_samples == 0) return res;

    auto t_total = std::chrono::steady_clock::now();
    res.timings.audio_sec = static_cast<float>(n_samples) / 16000.0f;

    // 1. Fbank
    auto t0 = std::chrono::steady_clock::now();
    int tf = static_cast<int>(Fbank::num_frames(n_samples));
    if (tf < 16) return res;
    std::vector<float> feats = impl_->fbank.compute(pcm, n_samples);
    res.timings.fbank_ms = now_ms(t0);

    // 2. Embed + lang_embed + pad to ds_max
    t0 = std::chrono::steady_clock::now();
    std::vector<float> e;
    int tc = impl_->run_embed(feats.data(), tf, e);
    feats.clear(); feats.shrink_to_fit();
    if (tc <= 0) return res;

    const float* lvec = impl_->model.get_f32_ptr("lang_embed.weight") + static_cast<size_t>(opt.lang_idx) * impl_->d0;
    for (int i = 0; i < tc; ++i) {
        float* r = e.data() + static_cast<size_t>(i) * impl_->d0;
        for (int c = 0; c < impl_->d0; ++c) r[c] += lvec[c];
    }
    int t_pad = ((tc + impl_->ds_max - 1) / impl_->ds_max) * impl_->ds_max;
    if (t_pad > tc) {
        e.resize(static_cast<size_t>(t_pad) * impl_->d0);
        const float* last = e.data() + static_cast<size_t>(tc - 1) * impl_->d0;
        for (int i = tc; i < t_pad; ++i) {
            std::memcpy(e.data() + static_cast<size_t>(i) * impl_->d0, last, impl_->d0 * sizeof(float));
        }
    }
    res.timings.embed_ms = now_ms(t0);

    // 3. Zapformer 4-stack 23-layer Encoder (with 1-layer on-the-fly rANS unpack)
    auto t_enc = std::chrono::steady_clock::now();
    float rans_ms = 0.0f;
    int left_chunks = (opt.chunk_size > 0) ? (opt.left_frames / opt.chunk_size) : 0;

    for (int s = 0; s < impl_->n_stacks; ++s) {
        const auto& sc = impl_->stacks[s];
        int t = t_pad / sc.ds;
        int dim = sc.dim;
        int chunk_s = (opt.chunk_size >= sc.ds) ? (opt.chunk_size / sc.ds) : 0;
        std::string sbase = "encoder.encoders." + std::to_string(s);

        Q4G64View proj = impl_->model.get_q4(sbase + ".proj.weight");
        Q4G64View proj_t = impl_->model.get_q4(sbase + ".proj_t.weight");
        float isc = impl_->model.get_scalar(sbase + ".input_scale");
        const float* rscales = impl_->model.get_f32_ptr(sbase + ".residual_scales");

        std::vector<float> src(static_cast<size_t>(t) * dim);
        matmul_q4_g64(e.data(), t, proj, nullptr, src.data());

        std::vector<float> bypass(static_cast<size_t>(t) * dim);
        for (size_t i = 0; i < src.size(); ++i) {
            bypass[i] = rscales[0] * src[i];
            src[i] *= isc;
        }

        std::vector<float> basis = angular_freq_basis(t);
        std::vector<float> src_orig(src.size());
        std::vector<float> tmp;

        for (int l = 0; l < sc.nl; ++l) {
            auto tr = std::chrono::steady_clock::now();
            impl_->model.unpack_layer(sc.first_page + static_cast<uint32_t>(l));
            rans_ms += now_ms(tr);

            std::string lp = sbase + ".layers." + std::to_string(l);
            std::memcpy(src_orig.data(), src.data(), src.size() * sizeof(float));

            // ff1
            impl_->run_ffn(lp + ".feed_forward1", src.data(), t, dim, tmp);
            for (size_t i = 0; i < src.size(); ++i) src[i] += tmp[i];

            // self_attn
            impl_->run_attn(lp + ".self_attn", src_orig.data(), src.data(), t, sc, basis, chunk_s, left_chunks, tmp);
            for (size_t i = 0; i < src.size(); ++i) src[i] += tmp[i];

            // optional conv + ff2
            if (sc.kernel > 0) {
                impl_->run_conv(lp + ".conv_module", src.data(), t, dim, sc.kernel, tmp);
                for (size_t i = 0; i < src.size(); ++i) src[i] += tmp[i];

                impl_->run_ffn(lp + ".feed_forward2", src.data(), t, dim, tmp);
                for (size_t i = 0; i < src.size(); ++i) src[i] += tmp[i];
            }

            // residual bypass + CausalSeqNorm + clamp(-5, 5)
            for (size_t i = 0; i < src.size(); ++i) {
                src[i] = src_orig[i] + 0.25f * (src[i] - src_orig[i]);
            }
            apply_causal_seq_norm(src.data(), t, dim,
                                  impl_->model.get_scalar(lp + ".norm.scale"),
                                  impl_->model.get_scalar(lp + ".norm.offset"),
                                  impl_->model.get_scalar(lp + ".norm.ballast_rms"),
                                  impl_->model.get_scalar(lp + ".norm.ballast_frames"));
            for (float& v : src) v = std::max(-5.0f, std::min(5.0f, v));

            float rl = rscales[l + 1];
            for (size_t i = 0; i < bypass.size(); ++i) bypass[i] += rl * src[i];
        }

        std::vector<float> delta(e.size());
        matmul_q4_g64(bypass.data(), t, proj_t, nullptr, delta.data());
        for (size_t i = 0; i < e.size(); ++i) e[i] += delta[i];
    }

    int t_out = (tc + impl_->out_ds - 1) / impl_->out_ds;
    e.resize(static_cast<size_t>(t_out) * impl_->enc_dim);
    apply_rms_norm(e.data(), t_out, impl_->enc_dim,
                   impl_->model.get_scalar("encoder.out_norm.scale"),
                   impl_->model.get_scalar("encoder.out_norm.eps"));
    res.timings.rans_ms = rans_ms;
    res.timings.encoder_ms = now_ms(t_enc) - rans_ms;

    // 4. TDT Decode
    t0 = std::chrono::steady_clock::now();
    if (opt.beam <= 1) {
        res.token_ids = impl_->greedy_tdt(e.data(), t_out, opt.lang_idx);
    } else {
        res.token_ids = impl_->beam_tdt(e.data(), t_out, opt.lang_idx, opt.beam);
    }
    res.text = decode_pieces_ja(impl_->model.pieces(), res.token_ids);
    res.timings.decode_ms = now_ms(t0);
    res.timings.total_ms = now_ms(t_total);
    return res;
}

size_t Recognizer::static_unpacked_bytes() const { return impl_->model.static_unpacked_bytes(); }
size_t Recognizer::layers_packed_bytes() const { return impl_->model.layers_packed_bytes(); }
size_t Recognizer::layer_scratch_bytes() const { return impl_->model.layer_scratch_bytes(); }
bool Recognizer::is_loaded() const { return impl_->model.is_loaded(); }

} // namespace tinyasr_p4
