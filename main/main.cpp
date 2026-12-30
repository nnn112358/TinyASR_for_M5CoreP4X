// Author: @nnn112358 (https://github.com/nnn112358)
// TinyASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#include "tinyasr_p4/tinyasr_p4.h"
#include "tinyasr_p4/kernels.h"
#include "net.h"

#include <M5Unified.h>
#include <utility/M5IOE1_Class.hpp>
#include "driver/sdspi_host.h"
#include "driver/spi_common.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "esp_vfs_fat.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "sdmmc_cmd.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

static const char* TAG = "tinyasr_p4";

// CoreP4X microSD SPI pins (SCK=10, MOSI=7, MISO=8, CS=50)
static constexpr gpio_num_t kSdSck  = GPIO_NUM_10;
static constexpr gpio_num_t kSdMosi = GPIO_NUM_7;
static constexpr gpio_num_t kSdMiso = GPIO_NUM_8;
static constexpr gpio_num_t kSdCs   = GPIO_NUM_50;
static constexpr const char* kMountPoint = "/sdcard";
static constexpr const char* kModelPath  = "/sdcard/ja_p4.tza";

static constexpr int kSampleRate = 16000;
static constexpr int kMaxRecSec  = 15;
static constexpr size_t kMaxSamples = kSampleRate * kMaxRecSec;
static constexpr size_t kChunkSamples = 1600; // 0.1s

struct AppCtx {
    std::mutex mtx;
    std::unique_ptr<tinyasr_p4::Recognizer> rec;
    int16_t* rec_buf = nullptr;
    size_t rec_len = 0;
    bool sd_mounted = false;
    bool pie_ok = false;
    bool recording = false;
    bool busy = false;
    bool agc = true;
    int beam = 4;
    float mic_rms = 0.0f;
    std::string lan_ip = "-";
    std::string status = "初期化中...";
    std::string text;
    std::string timing_line;
    std::string mem_line;
    bool ui_dirty = true;
};

static AppCtx g_app;

static void enable_l3b_rail() {
    // M5IOE1 gpio12 enables the L3B 3.3V rail feeding Ethernet PHY and microSD slot
    auto& ioe = M5.getIOExpander(0);
    ioe.setHighImpedance(m5::M5IOE1_Class::gpio12, false);
    ioe.setDirection(m5::M5IOE1_Class::gpio12, true);
    ioe.digitalWrite(m5::M5IOE1_Class::gpio12, true);
    vTaskDelay(pdMS_TO_TICKS(50));
}

static bool mount_sdcard() {
    sdmmc_host_t host = SDSPI_HOST_DEFAULT();
    host.max_freq_khz = 20000;

    spi_bus_config_t bus_cfg = {};
    bus_cfg.mosi_io_num = kSdMosi;
    bus_cfg.miso_io_num = kSdMiso;
    bus_cfg.sclk_io_num = kSdSck;
    bus_cfg.quadwp_io_num = -1;
    bus_cfg.quadhd_io_num = -1;
    bus_cfg.max_transfer_sz = 16384;

    esp_err_t ret = spi_bus_initialize(static_cast<spi_host_device_t>(host.slot), &bus_cfg, SDSPI_DEFAULT_DMA);
    if (ret != ESP_OK && ret != ESP_ERR_INVALID_STATE) {
        ESP_LOGE(TAG, "spi_bus_initialize failed: %s", esp_err_to_name(ret));
        return false;
    }

    sdspi_device_config_t slot_cfg = SDSPI_DEVICE_CONFIG_DEFAULT();
    slot_cfg.gpio_cs = kSdCs;
    slot_cfg.host_id = static_cast<spi_host_device_t>(host.slot);

    esp_vfs_fat_sdmmc_mount_config_t mount_cfg = {};
    mount_cfg.format_if_mount_failed = false;
    mount_cfg.max_files = 4;
    mount_cfg.allocation_unit_size = 16 * 1024;

    sdmmc_card_t* card = nullptr;
    ret = esp_vfs_fat_sdspi_mount(kMountPoint, &host, &slot_cfg, &mount_cfg, &card);
    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "SD mount failed: %s", esp_err_to_name(ret));
        return false;
    }
    ESP_LOGI(TAG, "microSD mounted at %s", kMountPoint);
    return true;
}

static void update_mem_line_locked() {
    size_t free_psram = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
    size_t free_int = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    char buf[160];
    std::snprintf(buf, sizeof(buf), "Free PSRAM: %.2f MiB | SRAM: %.0f KiB | LAN: %s",
                  free_psram / 1048576.0, free_int / 1024.0, g_app.lan_ip.c_str());
    g_app.mem_line = buf;
}

static void draw_ui() {
    std::string status, text, timing_line, mem_line;
    int beam;
    bool agc, recording, busy;
    float rms;
    {
        std::lock_guard<std::mutex> lk(g_app.mtx);
        update_mem_line_locked();
        status = g_app.status;
        text = g_app.text;
        timing_line = g_app.timing_line;
        mem_line = g_app.mem_line;
        beam = g_app.beam;
        agc = g_app.agc;
        recording = g_app.recording;
        busy = g_app.busy;
        rms = g_app.mic_rms;
        g_app.ui_dirty = false;
    }

    auto& d = M5.Display;
    d.startWrite();
    d.fillScreen(TFT_BLACK);

    d.fillRect(0, 0, 480, 56, 0x18E3);
    d.setFont(&fonts::lgfxJapanGothic_24);
    d.setTextColor(TFT_WHITE, 0x18E3);
    d.setCursor(14, 16);
    d.print("tinyasr-ja (P4)");

    d.fillRoundRect(250, 8, 106, 40, 8, beam > 1 ? TFT_DARKGREEN : TFT_NAVY);
    d.setTextColor(TFT_WHITE);
    d.setCursor(264, 16);
    d.print(beam > 1 ? "BEAM4" : "GREEDY");

    d.fillRoundRect(366, 8, 104, 40, 8, agc ? TFT_DARKGREEN : TFT_DARKGREY);
    d.setCursor(378, 16);
    d.print(agc ? "AGC ON" : "AGC OFF");

    d.setFont(&fonts::lgfxJapanGothic_20);
    d.setTextColor(TFT_CYAN, TFT_BLACK);
    d.setCursor(14, 68);
    d.print(status.c_str());

    d.drawRect(14, 98, 452, 16, TFT_DARKGREY);
    int bar_w = static_cast<int>(std::min(1.0f, rms * 4.0f) * 448.0f);
    if (bar_w > 0) d.fillRect(16, 100, bar_w, 12, recording ? TFT_RED : TFT_GREEN);

    d.drawRoundRect(12, 126, 456, 196, 8, TFT_DARKGREY);
    d.setFont(&fonts::lgfxJapanGothic_28);
    d.setTextColor(TFT_WHITE, TFT_BLACK);
    d.setTextWrap(true, true);
    d.setCursor(22, 138);
    if (!text.empty()) {
        d.print(text.c_str());
    } else {
        d.setTextColor(TFT_DARKGREY, TFT_BLACK);
        d.print("(ここに認識結果が表示されます)");
    }

    d.setFont(&fonts::lgfxJapanGothic_16);
    d.setTextColor(TFT_LIGHTGREY, TFT_BLACK);
    d.setCursor(14, 334);
    d.print(timing_line.c_str());
    d.setCursor(14, 360);
    d.print(mem_line.c_str());

    uint16_t btn_col = busy ? TFT_DARKGREY : (recording ? TFT_RED : 0x04A0);
    d.fillRoundRect(20, 396, 440, 70, 14, btn_col);
    d.setFont(&fonts::lgfxJapanGothic_28);
    d.setTextColor(TFT_WHITE, btn_col);
    d.setCursor(118, 418);
    if (busy) d.print("認識処理中...");
    else if (recording) d.print("■ 停止して認識");
    else d.print("● 録音開始");

    d.endWrite();
}

static bool load_model_internal(std::string* out_msg) {
    {
        std::lock_guard<std::mutex> lk(g_app.mtx);
        g_app.rec.reset(); // free previous model first so PSRAM is available
    }
    auto nr = std::make_unique<tinyasr_p4::Recognizer>();
    int64_t t0 = esp_timer_get_time();
    std::string err;
    if (!nr->load_file(kModelPath, &err)) {
        std::lock_guard<std::mutex> lk(g_app.mtx);
        g_app.status = "モデル未読込 (" + err + ")";
        g_app.ui_dirty = true;
        if (out_msg) *out_msg = "LOAD_FAIL: " + err + "\n";
        ESP_LOGE(TAG, "Load failed: %s", err.c_str());
        return false;
    }
    float sec = (esp_timer_get_time() - t0) / 1e6f;
    double tot_mib = (nr->static_unpacked_bytes() + nr->layers_packed_bytes() + nr->layer_scratch_bytes()) / 1048576.0;
    char sbuf[128];
    std::snprintf(sbuf, sizeof(sbuf), "待機中 (ロード %.1fs / %.2f MiB)", sec, tot_mib);
    {
        std::lock_guard<std::mutex> lk(g_app.mtx);
        g_app.rec = std::move(nr);
        g_app.status = sbuf;
        g_app.ui_dirty = true;
    }
    if (out_msg) *out_msg = std::string("OK: ") + sbuf + "\n";
    ESP_LOGI(TAG, "%s", sbuf);
    return true;
}

static bool parse_wav_16k(const uint8_t* data, size_t len, std::vector<float>& out, std::string* err) {
    if (len < 44 || std::memcmp(data, "RIFF", 4) != 0 || std::memcmp(data + 8, "WAVE", 4) != 0) {
        if (err) *err = "not a WAV file";
        return false;
    }
    size_t pos = 12;
    uint32_t sr = 0;
    uint16_t ch = 0, bits = 0;
    const uint8_t* pcm = nullptr;
    size_t pcm_len = 0;
    while (pos + 8 <= len) {
        uint32_t sz;
        std::memcpy(&sz, data + pos + 4, 4);
        size_t body = pos + 8;
        if (body + sz > len) break;
        if (std::memcmp(data + pos, "fmt ", 4) == 0 && sz >= 16) {
            std::memcpy(&ch, data + body + 2, 2);
            std::memcpy(&sr, data + body + 4, 4);
            std::memcpy(&bits, data + body + 14, 2);
        } else if (std::memcmp(data + pos, "data", 4) == 0) {
            pcm = data + body;
            pcm_len = sz;
            break;
        }
        pos = body + sz + (sz & 1u);
    }
    if (!pcm || sr != 16000 || ch != 1 || bits != 16) {
        if (err) *err = "expected 16kHz mono 16-bit PCM WAV";
        return false;
    }
    size_t ns = pcm_len / 2;
    out.resize(ns);
    for (size_t i = 0; i < ns; ++i) {
        int16_t s;
        std::memcpy(&s, pcm + i * 2, 2);
        out[i] = static_cast<float>(s) / 32768.0f;
    }
    return true;
}

namespace app {

std::string api_info() {
    std::lock_guard<std::mutex> lk(g_app.mtx);
    size_t free_psram = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
    size_t total_psram = heap_caps_get_total_size(MALLOC_CAP_SPIRAM);
    size_t free_int = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    char buf[512];
    double st = g_app.rec ? g_app.rec->static_unpacked_bytes() / 1048576.0 : 0.0;
    double pk = g_app.rec ? g_app.rec->layers_packed_bytes() / 1048576.0 : 0.0;
    double sc = g_app.rec ? g_app.rec->layer_scratch_bytes() / 1048576.0 : 0.0;
    std::snprintf(buf, sizeof(buf),
                  "board=M5CoreP4X\n"
                  "pie_selftest=%s\n"
                  "sd_mounted=%s\n"
                  "model_loaded=%s\n"
                  "model_static_mib=%.2f\n"
                  "model_enc_packed_mib=%.2f\n"
                  "model_scratch_mib=%.2f\n"
                  "psram_free_mib=%.2f\n"
                  "psram_total_mib=%.2f\n"
                  "sram_free_kib=%.1f\n"
                  "lan_ip=%s\n",
                  g_app.pie_ok ? "PASS" : "FAIL",
                  g_app.sd_mounted ? "true" : "false",
                  (g_app.rec && g_app.rec->is_loaded()) ? "true" : "false",
                  st, pk, sc,
                  free_psram / 1048576.0, total_psram / 1048576.0,
                  free_int / 1024.0, g_app.lan_ip.c_str());
    return buf;
}

std::string api_last() {
    std::lock_guard<std::mutex> lk(g_app.mtx);
    return "@STATUS " + g_app.status + "\n@RESULT " + g_app.text + "\n@TIME " + g_app.timing_line + "\n";
}

std::string api_recognize_wav(const uint8_t* wav_data, size_t wav_len, int beam) {
    std::vector<float> pcm;
    std::string err;
    if (!parse_wav_16k(wav_data, wav_len, pcm, &err)) {
        return "@ERROR " + err + "\n";
    }
    std::lock_guard<std::mutex> lk(g_app.mtx);
    if (!g_app.rec || !g_app.rec->is_loaded()) {
        return "@ERROR model not loaded\n";
    }
    g_app.busy = true;
    tinyasr_p4::RecognizeOptions opt;
    opt.beam = (beam <= 1) ? 1 : beam;
    opt.lang_idx = 0;

    auto res = g_app.rec->recognize(pcm.data(), pcm.size(), opt);
    float rtf = (res.timings.audio_sec > 0.0f) ? (res.timings.total_ms / 1000.0f / res.timings.audio_sec) : 0.0f;
    char tbuf[192];
    std::snprintf(tbuf, sizeof(tbuf),
                  "total=%.1fms audio=%.2fs rtf=%.2f fbank=%.1fms emb=%.1fms rans=%.1fms enc=%.1fms dec=%.1fms",
                  res.timings.total_ms, res.timings.audio_sec, rtf,
                  res.timings.fbank_ms, res.timings.embed_ms, res.timings.rans_ms,
                  res.timings.encoder_ms, res.timings.decode_ms);
    g_app.text = res.text;
    g_app.timing_line = tbuf;
    g_app.status = "HTTP 認識完了";
    g_app.busy = false;
    g_app.ui_dirty = true;

    ESP_LOGI(TAG, "HTTP Result: %s | %s", res.text.c_str(), tbuf);
    return "@RESULT " + res.text + "\n@TIME " + tbuf + "\n";
}

bool api_reload_model(std::string* out_msg) {
    return load_model_internal(out_msg);
}

void api_set_lan_ip(const std::string& ip) {
    std::lock_guard<std::mutex> lk(g_app.mtx);
    g_app.lan_ip = ip;
    g_app.ui_dirty = true;
}

bool api_is_sd_mounted() {
    std::lock_guard<std::mutex> lk(g_app.mtx);
    return g_app.sd_mounted;
}

} // namespace app

static void run_mic_recognition() {
    if (g_app.rec_len < 1600) {
        std::lock_guard<std::mutex> lk(g_app.mtx);
        g_app.status = "録音が短すぎます";
        g_app.ui_dirty = true;
        return;
    }
    {
        std::lock_guard<std::mutex> lk(g_app.mtx);
        g_app.busy = true;
        g_app.status = "認識中...";
    }
    draw_ui();

    constexpr size_t kPad = kSampleRate * 4 / 10;
    std::vector<float> pcm(g_app.rec_len + 2 * kPad, 0.0f);
    float peak = 0.0f;
    for (size_t i = 0; i < g_app.rec_len; ++i) {
        float v = static_cast<float>(g_app.rec_buf[i]) / 32768.0f;
        pcm[kPad + i] = v;
        float a = std::fabs(v);
        if (a > peak) peak = a;
    }
    if (g_app.agc && peak > 1e-4f) {
        float gain = std::min(32.0f, 0.7f / peak);
        for (size_t i = 0; i < g_app.rec_len; ++i) {
            pcm[kPad + i] = std::max(-1.0f, std::min(1.0f, pcm[kPad + i] * gain));
        }
    }

    std::lock_guard<std::mutex> lk(g_app.mtx);
    tinyasr_p4::RecognizeOptions opt;
    opt.beam = g_app.beam;
    opt.lang_idx = 0;
    auto res = g_app.rec->recognize(pcm.data(), pcm.size(), opt);
    g_app.text = res.text;
    float rtf = (res.timings.audio_sec > 0.0f) ? (res.timings.total_ms / 1000.0f / res.timings.audio_sec) : 0.0f;
    char tbuf[192];
    std::snprintf(tbuf, sizeof(tbuf), "計%.2fs / 音%.1fs (RTF %.2f) rANS %.0fms Enc %.0fms Dec %.0fms",
                  res.timings.total_ms / 1000.0f, res.timings.audio_sec, rtf,
                  res.timings.rans_ms, res.timings.encoder_ms, res.timings.decode_ms);
    g_app.timing_line = tbuf;
    g_app.status = "完了 (タップで再録音)";
    g_app.busy = false;
    g_app.ui_dirty = true;

    ESP_LOGI(TAG, "Mic Result: %s | %s", g_app.text.c_str(), tbuf);
}

extern "C" void app_main(void) {
    auto cfg = M5.config();
    cfg.internal_mic = true;
    cfg.internal_spk = false;
    M5.begin(cfg);
    M5.Display.setRotation(0);

    // Enable L3B rail BEFORE mounting microSD and starting Ethernet PHY
    enable_l3b_rail();

    auto mcfg = M5.Mic.config();
    mcfg.sample_rate = kSampleRate;
    mcfg.task_priority = 7;
    mcfg.dma_buf_len = 256;
    mcfg.dma_buf_count = 16;
    M5.Mic.config(mcfg);

    g_app.rec_buf = static_cast<int16_t*>(
        heap_caps_malloc(kMaxSamples * sizeof(int16_t), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));

    g_app.pie_ok = tinyasr_p4::kernels_selftest();
    ESP_LOGI(TAG, "PIE SIMD self-test: %s", g_app.pie_ok ? "PASS" : "FAIL");

    // Start Ethernet + HTTP server early so /info and /upload_model work even before model is loaded
    app::net_begin();

    g_app.status = g_app.pie_ok ? "SDカードマウント中..." : "PIE self-test FAILED";
    draw_ui();

    if (g_app.pie_ok) {
        g_app.sd_mounted = mount_sdcard();
        if (!g_app.sd_mounted) {
            g_app.status = "SDカード認識エラー (/sdcard)";
        } else {
            g_app.status = "ja_p4.tza ロード中...";
            draw_ui();
            load_model_internal(nullptr);
        }
    }
    g_app.ui_dirty = true;
    draw_ui();

    while (true) {
        M5.update();
        if (g_app.ui_dirty) draw_ui();

        if (M5.Touch.getCount() > 0) {
            auto t = M5.Touch.getDetail(0);
            if (t.wasPressed() && !g_app.busy) {
                if (t.y < 56) {
                    if (t.x >= 250 && t.x < 360) {
                        g_app.beam = (g_app.beam > 1) ? 1 : 4;
                        g_app.ui_dirty = true;
                    } else if (t.x >= 366) {
                        g_app.agc = !g_app.agc;
                        g_app.ui_dirty = true;
                    }
                } else if (t.y >= 390 && g_app.rec && g_app.rec->is_loaded()) {
                    if (!g_app.recording) {
                        g_app.rec_len = 0;
                        g_app.recording = true;
                        g_app.status = "録音中... (もう一度押すと認識)";
                        g_app.ui_dirty = true;
                    } else {
                        g_app.recording = false;
                        run_mic_recognition();
                    }
                }
            }
        }

        if (g_app.recording && g_app.rec_buf) {
            if (g_app.rec_len + kChunkSamples <= kMaxSamples) {
                if (M5.Mic.record(g_app.rec_buf + g_app.rec_len, kChunkSamples, kSampleRate)) {
                    double sq = 0.0;
                    for (size_t i = 0; i < kChunkSamples; ++i) {
                        float v = g_app.rec_buf[g_app.rec_len + i] / 32768.0f;
                        sq += v * v;
                    }
                    g_app.mic_rms = static_cast<float>(std::sqrt(sq / kChunkSamples));
                    g_app.rec_len += kChunkSamples;
                    int bar_w = static_cast<int>(std::min(1.0f, g_app.mic_rms * 4.0f) * 448.0f);
                    M5.Display.fillRect(16, 100, 448, 12, TFT_BLACK);
                    if (bar_w > 0) M5.Display.fillRect(16, 100, bar_w, 12, TFT_RED);
                }
            } else {
                g_app.recording = false;
                run_mic_recognition();
            }
        } else {
            vTaskDelay(pdMS_TO_TICKS(20));
        }
    }
}
