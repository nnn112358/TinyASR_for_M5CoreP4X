// Author: @nnn112358 (https://github.com/nnn112358)
// TinyASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <string>

namespace app {

// Callbacks implemented in main.cpp
std::string api_info();
std::string api_last();
std::string api_recognize_wav(const uint8_t* wav_data, size_t wav_len, int beam);
bool api_reload_model(std::string* out_msg);
void api_set_lan_ip(const std::string& ip);
bool api_is_sd_mounted();

void net_begin();
std::string net_ip();

} // namespace app
