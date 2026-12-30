// Author: @nnn112358 (https://github.com/nnn112358)
// TinyASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#include "net.h"

#include <driver/gpio.h>
#include <esp_eth.h>
#include <esp_event.h>
#include <esp_heap_caps.h>
#include <esp_http_server.h>
#include <esp_log.h>
#include <esp_netif.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace app {

namespace {

const char* TAG = "net";

// CoreP4X Ethernet (IP101GRI) wiring
constexpr int PIN_MDC = 31, PIN_MDIO = 36, PIN_REF_CLK = 32;
constexpr int PIN_CRS_DV = 28, PIN_RXD0 = 29, PIN_RXD1 = 30;
constexpr int PIN_TX_EN = 33, PIN_TXD0 = 41, PIN_TXD1 = 35;
constexpr int PIN_PHY_RST = 52;

std::mutex g_ip_mtx;
std::string g_ip = "-";

void on_got_ip(void*, esp_event_base_t, int32_t, void* data) {
    const auto* ev = static_cast<ip_event_got_ip_t*>(data);
    char buf[32];
    std::snprintf(buf, sizeof(buf), IPSTR, IP2STR(&ev->ip_info.ip));
    {
        std::lock_guard<std::mutex> lk(g_ip_mtx);
        g_ip = buf;
    }
    ESP_LOGI(TAG, "LAN ready: http://%s/", buf);
    api_set_lan_ip(buf);
}

void on_eth_event(void*, esp_event_base_t, int32_t id, void*) {
    if (id == ETHERNET_EVENT_DISCONNECTED) {
        std::lock_guard<std::mutex> lk(g_ip_mtx);
        g_ip = "-";
        api_set_lan_ip("-");
        ESP_LOGW(TAG, "Ethernet link down");
    }
}

int query_int(httpd_req_t* req, const char* key, int def) {
    char q[96], v[16];
    if (httpd_req_get_url_query_str(req, q, sizeof(q)) != ESP_OK) return def;
    if (httpd_query_key_value(q, key, v, sizeof(v)) != ESP_OK) return def;
    return std::atoi(v);
}

esp_err_t h_index(httpd_req_t* req) {
    static const char* msg =
        "tinyasr-ja for M5Stack CoreP4X\n"
        "  GET  /info\n"
        "  GET  /last\n"
        "  POST /recognize?beam=4|1  (16kHz mono 16-bit WAV)\n"
        "  POST /upload_model        (stream ja_p4.tza to /sdcard/ja_p4.tza)\n";
    httpd_resp_set_type(req, "text/plain; charset=utf-8");
    return httpd_resp_send(req, msg, HTTPD_RESP_USE_STRLEN);
}

esp_err_t h_info(httpd_req_t* req) {
    std::string body = api_info();
    httpd_resp_set_type(req, "text/plain; charset=utf-8");
    return httpd_resp_send(req, body.data(), body.size());
}

esp_err_t h_last(httpd_req_t* req) {
    std::string body = api_last();
    httpd_resp_set_type(req, "text/plain; charset=utf-8");
    return httpd_resp_send(req, body.data(), body.size());
}

esp_err_t h_recognize(httpd_req_t* req) {
    int beam = query_int(req, "beam", 4);
    size_t total = req->content_len;
    if (total < 44 || total > 1024 * 1024) {
        httpd_resp_set_status(req, "400 Bad Request");
        return httpd_resp_send(req, "WAV size must be 44B..1MiB\n", HTTPD_RESP_USE_STRLEN);
    }
    uint8_t* buf = static_cast<uint8_t*>(heap_caps_malloc(total, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
    if (!buf) {
        httpd_resp_set_status(req, "500 Internal Server Error");
        return httpd_resp_send(req, "OOM\n", HTTPD_RESP_USE_STRLEN);
    }
    size_t recvd = 0;
    while (recvd < total) {
        int r = httpd_req_recv(req, reinterpret_cast<char*>(buf + recvd), total - recvd);
        if (r <= 0) {
            if (r == HTTPD_SOCK_ERR_TIMEOUT) continue;
            heap_caps_free(buf);
            return ESP_FAIL;
        }
        recvd += static_cast<size_t>(r);
    }
    std::string out = api_recognize_wav(buf, total, beam);
    heap_caps_free(buf);
    httpd_resp_set_type(req, "text/plain; charset=utf-8");
    return httpd_resp_send(req, out.data(), out.size());
}

esp_err_t h_upload_model(httpd_req_t* req) {
    if (!api_is_sd_mounted()) {
        httpd_resp_set_status(req, "503 Service Unavailable");
        return httpd_resp_send(req, "SD card not mounted\n", HTTPD_RESP_USE_STRLEN);
    }
    size_t total = req->content_len;
    if (total < 1024) {
        httpd_resp_set_status(req, "400 Bad Request");
        return httpd_resp_send(req, "Empty body\n", HTTPD_RESP_USE_STRLEN);
    }
    FILE* fp = std::fopen("/sdcard/ja_p4.tza.tmp", "wb");
    if (!fp) {
        httpd_resp_set_status(req, "500 Internal Server Error");
        return httpd_resp_send(req, "Cannot open /sdcard/ja_p4.tza.tmp\n", HTTPD_RESP_USE_STRLEN);
    }
    std::vector<uint8_t> chunk(16384);
    size_t recvd = 0;
    while (recvd < total) {
        size_t want = std::min(chunk.size(), total - recvd);
        int r = httpd_req_recv(req, reinterpret_cast<char*>(chunk.data()), want);
        if (r <= 0) {
            if (r == HTTPD_SOCK_ERR_TIMEOUT) continue;
            std::fclose(fp);
            return ESP_FAIL;
        }
        if (std::fwrite(chunk.data(), 1, static_cast<size_t>(r), fp) != static_cast<size_t>(r)) {
            std::fclose(fp);
            httpd_resp_set_status(req, "500 Internal Server Error");
            return httpd_resp_send(req, "SD write failed\n", HTTPD_RESP_USE_STRLEN);
        }
        recvd += static_cast<size_t>(r);
    }
    std::fclose(fp);
    std::remove("/sdcard/ja_p4.tza");
    std::rename("/sdcard/ja_p4.tza.tmp", "/sdcard/ja_p4.tza");

    std::string msg;
    bool ok = api_reload_model(&msg);
    httpd_resp_set_status(req, ok ? "200 OK" : "500 Internal Server Error");
    httpd_resp_set_type(req, "text/plain; charset=utf-8");
    return httpd_resp_send(req, msg.data(), msg.size());
}

void start_http() {
    httpd_config_t cfg = HTTPD_DEFAULT_CONFIG();
    cfg.stack_size = 20480;
    cfg.core_id = 0;
    cfg.max_uri_handlers = 8;
    cfg.recv_wait_timeout = 60;
    cfg.send_wait_timeout = 60;
    httpd_handle_t srv = nullptr;
    ESP_ERROR_CHECK(httpd_start(&srv, &cfg));
    const httpd_uri_t uris[] = {
        {"/", HTTP_GET, h_index, nullptr},
        {"/info", HTTP_GET, h_info, nullptr},
        {"/last", HTTP_GET, h_last, nullptr},
        {"/recognize", HTTP_POST, h_recognize, nullptr},
        {"/upload_model", HTTP_POST, h_upload_model, nullptr},
    };
    for (const auto& u : uris) ESP_ERROR_CHECK(httpd_register_uri_handler(srv, &u));
}

} // namespace

std::string net_ip() {
    std::lock_guard<std::mutex> lk(g_ip_mtx);
    return g_ip;
}

void net_begin() {
    gpio_config_t io = {};
    io.pin_bit_mask = 1ULL << PIN_PHY_RST;
    io.mode = GPIO_MODE_OUTPUT;
    ESP_ERROR_CHECK(gpio_config(&io));
    gpio_set_level(static_cast<gpio_num_t>(PIN_PHY_RST), 0);
    vTaskDelay(pdMS_TO_TICKS(10));
    gpio_set_level(static_cast<gpio_num_t>(PIN_PHY_RST), 1);
    vTaskDelay(pdMS_TO_TICKS(50));

    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    esp_netif_config_t ncfg = ESP_NETIF_DEFAULT_ETH();
    esp_netif_t* netif = esp_netif_new(&ncfg);

    eth_mac_config_t mac_cfg = ETH_MAC_DEFAULT_CONFIG();
    eth_esp32_emac_config_t emac = ETH_ESP32_EMAC_DEFAULT_CONFIG();
    emac.smi_gpio.mdc_num = PIN_MDC;
    emac.smi_gpio.mdio_num = PIN_MDIO;
    emac.clock_config.rmii.clock_mode = EMAC_CLK_EXT_IN;
    emac.clock_config.rmii.clock_gpio = static_cast<emac_rmii_clock_gpio_t>(PIN_REF_CLK);
    emac.emac_dataif_gpio.rmii.tx_en_num = PIN_TX_EN;
    emac.emac_dataif_gpio.rmii.txd0_num = PIN_TXD0;
    emac.emac_dataif_gpio.rmii.txd1_num = PIN_TXD1;
    emac.emac_dataif_gpio.rmii.crs_dv_num = PIN_CRS_DV;
    emac.emac_dataif_gpio.rmii.rxd0_num = PIN_RXD0;
    emac.emac_dataif_gpio.rmii.rxd1_num = PIN_RXD1;
    esp_eth_mac_t* mac = esp_eth_mac_new_esp32(&emac, &mac_cfg);

    eth_phy_config_t phy_cfg = ETH_PHY_DEFAULT_CONFIG();
    phy_cfg.phy_addr = ESP_ETH_PHY_ADDR_AUTO;
    phy_cfg.reset_gpio_num = -1;
    esp_eth_phy_t* phy = esp_eth_phy_new_ip101(&phy_cfg);

    esp_eth_config_t cfg = ETH_DEFAULT_CONFIG(mac, phy);
    esp_eth_handle_t eth = nullptr;
    if (!mac || !phy || esp_eth_driver_install(&cfg, &eth) != ESP_OK) {
        ESP_LOGE(TAG, "Ethernet driver install failed");
        return;
    }
    ESP_ERROR_CHECK(esp_netif_attach(netif, esp_eth_new_netif_glue(eth)));
    ESP_ERROR_CHECK(esp_event_handler_register(ETH_EVENT, ESP_EVENT_ANY_ID, on_eth_event, nullptr));
    ESP_ERROR_CHECK(esp_event_handler_register(IP_EVENT, IP_EVENT_ETH_GOT_IP, on_got_ip, nullptr));
    ESP_ERROR_CHECK(esp_eth_start(eth));
    start_http();
}

} // namespace app
