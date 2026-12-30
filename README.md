# tinyasr for M5Stack CoreP4X (Japanese)

[dkaraush/tinyasr](https://github.com/dkaraush/tinyasr) の日本語モデル `ja.tzf`（Zapformer `arch=1` + 2-layer Causal Gated Conv1d TDT Decoder/Joiner、**66.50M パラメータ**）を、再学習なしで **M5Stack CoreP4X（ESP32-P4, 32 MiB PSRAM）** 上で動作させたスタンドアロン日本語音声認識プロジェクトです。

内蔵マイク（ES7210, 16 kHz）での録音・文字起こしを 480×480 タッチ液晶に表示できるほか、有線 LAN（Ethernet）経由の HTTP API で WAV ファイル認識やモデル更新が行えます。

---

## メモリ収容と高速化の仕組み

元の `ja.tzf`（非圧縮 41.30 MiB）はそのままでは CoreP4X の 32 MiB PSRAM に収まらないため、[Chibi-ASR_for_M5CoreP4X](https://github.com/nnn112358/Chibi-ASR_for_M5CoreP4X) の PIE SIMD 設計と [Corvelis/chibi-asr-tts-esp32](https://github.com/Corvelis/chibi-asr-tts-esp32) の層単位 rANS 圧縮を組み合わせて収容しています。

1. **低エントロピー対称 `group=64` Q4 量子化 + 層単位 rANS 圧縮（`.tza` 形式）**
   - Encoder 23 層の線形重みを `group=64` 対称 9 段階（`-4..+4`）、Embed / Decoder / Joiner / Stack Proj を 15 段階（`-7..+7`）に再量子化し、16 列 PIE パック配置のまま 11-bit rANS で層ごとに可逆圧縮（**41.30 MiB → 24.67 MiB**）。
   - 起動時に microSD（`/sdcard/ja_p4.tza`）から PSRAM へロード（約 20 秒）。Page 0（Embed / Decoder / Joiner / Proj）は展開常駐（4.11 MiB）、Encoder 23 層は rANS 圧縮のまま保持（21.04 MiB）し、推論時に 1 層ずつスクラッチ（2.01 MiB）へオンザフライ展開します。
2. **ESP32-P4 PIE SIMD (`xespv`) + 2 コア並列**
   - `pie_unpack_q4_64x16`（`esp.vsub.s8` による符号付き int8 展開）＋ `pie_gemm_s8_16_mf`（マルチフレーム積和）を `.iram1` に配置（`q3`・`esp.lp.setup` 不使用）。
   - Attention の `Q@K^T` / `P@V` も INT8 PIE SIMD 化＋4 ヘッド 2 コア並列実行。
   - `ZapEmbed` は 16 フレーム単位で時間方向タイル化＋バッチ投影化し、長めの発話でもワークメモリを定数に抑制。
   - SiLU / Sigmoid / Swash / Softmax `exp` は 2048 点 LUT（`fast_math.h`）で高速化。
3. **PC / ESP32-P4 完全共用エンジン**
   - `components/tinyasr_p4/` を PC 版（`host/`）と実機で共用しており、起動時の PIE 自己テストおよび PC 版との認識結果 100% 一致を確認しています。

---

## 実機実測値（M5Stack CoreP4X / ESP32-P4 rev v3.2, 400 MHz × 2）

### メモリ使用量（`GET /info` 実測）

| 項目 | サイズ |
|---|---:|
| 変換後モデルファイル (`ja_p4.tza`) | 24.67 MiB |
| Page 0 常駐展開（Embed / Decoder / Joiner / Proj） | 4.11 MiB |
| Pages 1..23 rANS 圧縮保持（Encoder 23 層） | 21.04 MiB |
| 1 層オンザフライ展開スクラッチ | 2.01 MiB |
| **モデルロード後 空き PSRAM / 内部 SRAM** | **3.80 MiB / 179 KiB**（PSRAM 合計 32.00 MiB） |
| ファームウェア (`tinyasr_corep4x.bin`) | 1.92 MiB（`factory` 3.00 MiB 中 36% 空き） |

### 認識速度ベンチマーク（`POST /recognize` 実測）

| 音声 (長さ) | モード | 初期実装 | **最適化後** | 高速化 | 実機認識結果（PC 版と完全一致） |
|---|---|---:|---:|---:|---|
| `piper_01_greeting.wav` (1.89s) | `beam=1` | 9.29s (RTF 4.91) | **5.89s (RTF 3.11)** | 1.58× | `今日は天気ですね。` |
| `piper_01_greeting.wav` (1.89s) | `beam=4` | 11.01s (RTF 5.82) | **6.99s (RTF 3.69)** | 1.58× | `今日はよい天気ですね。` |
| `jsut_BASIC5000_0001.wav` (3.19s) | `beam=1` | — | **8.87s (RTF 2.78)** | — | `水をマレーシアから変わなくてはならないのです。` |
| `jsut_BASIC5000_0001.wav` (3.19s) | `beam=4` | 18.31s (RTF 5.74) | **10.51s (RTF 3.29)** | 1.74× | `水をマレーシアから買わなくてはならないのです。` |
| `piper_06_question.wav` (3.26s) | `beam=4` | 18.36s (RTF 5.63) | **10.36s (RTF 3.18)** | 1.77× | `すみません、それは本当ですか?` |

※ 内訳例（`jsut_BASIC5000_0001.wav` 3.19s, `beam=4`）：`fbank 68ms` / `emb 1,563ms` / `rans ~1,740ms` / `enc 4,975ms` / `dec 1,893ms`（`beam=1` 時は `dec 243ms`）。  
※ 安定動作する発話長の目安は **約 4〜5 秒以内** です（空き PSRAM 3.80 MiB 制約）。

---

## ディレクトリ構成

```text
.
├── .gitignore                  # ビルド生成物・モデル作業領域を除外
├── CMakeLists.txt              # ESP-IDF プロジェクト定義
├── dependencies.lock           # IDF Component Manager ロックファイル
├── partitions.csv              # 16 MB Flash パーティション (factory 3MB)
├── sdkconfig.defaults          # ESP32-P4 rev3.2 / 400MHz / 32MB HEX PSRAM / Ethernet
├── README.md
├── components/tinyasr_p4/      # PC・ESP32-P4 共用 C++17 推論エンジン
│   ├── CMakeLists.txt
│   ├── include/tinyasr_p4/     # tinyasr_p4.h, model_format.h, kernels.h, rans.h, fast_math.h
│   └── src/                    # rans.cpp, fbank.cpp, model_loader.cpp, zapformer.cpp, kernels_ref.cpp, kernels_pie.S
├── main/                       # CoreP4X アプリ (M5Unified タッチ UI, ES7210 マイク, microSD, Ethernet HTTP)
│   ├── CMakeLists.txt
│   ├── idf_component.yml
│   ├── main.cpp
│   └── net.cpp / net.h
├── host/                       # PC 版 CLI (tinyasr_p4_host)
│   ├── CMakeLists.txt
│   └── main.cpp
└── tools/                      # モデル変換ツール
    ├── rans_enc.cpp            # 11-bit rANS エンコーダ
    ├── convert_tza.py          # ja.tzf -> ja_p4.tza 変換器
    └── experiments/            # 量子化・CER 検証用スクリプト (quant_experiment.py, run_bench.py)
```

※ `work/`（変換済みモデル `ja_p4.tza` やテスト音声）・`ref/`（参照用 `tinyasr`）・`build/`・`managed_components/` は `.gitignore` で除外しています。

---

## ビルドと使い方

### 1. モデル変換（`ja.tzf` → `ja_p4.tza`）

```sh
# 1. tinyasr 公式の日本語モデルを取得・展開
mkdir -p work
curl -sL https://raw.githubusercontent.com/dkaraush/tinyasr/main/models/ja.tzf.gz -o work/ja.tzf.gz
gzip -dkf work/ja.tzf.gz

# 2. rANS エンコーダをビルドし、ja_p4.tza (24.67 MiB) を生成
c++ -O3 -std=c++17 tools/rans_enc.cpp -o work/rans_enc
uv run --no-project --with numpy python3 tools/convert_tza.py \
    --in-tzf work/ja.tzf --out-tza work/ja_p4.tza --rans-bin work/rans_enc \
    --enc-max-q 4 --other-max-q 7
```

### 2. ファームウェアのビルドと書き込み（ESP-IDF v5.5.x）

```sh
. ~/esp/esp-idf/export.sh
idf.py set-target esp32p4
idf.py build
idf.py -p /dev/ttyACM0 flash monitor
```

### 3. モデルの配置（microSD または LAN 経由アップロード）

* **microSD に直接コピーする場合:** FAT32 フォーマット済み microSD カードのルートに `ja_p4.tza` を配置して CoreP4X に挿入します。
* **LAN 経由で転送する場合:** microSD を挿した状態で LAN ケーブルを接続し、画面に表示された IP へ送信します（送信後に自動でロードされます）。

```sh
curl -X POST --data-binary @work/ja_p4.tza http://<IP>/upload_model
```

### 4. 操作方法

* **タッチ UI:** 画面下の **「● 録音開始」** で録音し、**「■ 停止して認識」** で認識結果を表示します。上部ボタンで `BEAM4 / GREEDY` と `AGC ON / OFF` を切り替えられます。
* **LAN HTTP API:**
  * `GET http://<IP>/info` — PIE 自己テスト結果、モデル状態、空き PSRAM/SRAM
  * `GET http://<IP>/last` — 最新の認識結果と処理時間
  * `POST http://<IP>/recognize?beam=4|1` — 16 kHz モノラル 16-bit PCM WAV を認識
  * `POST http://<IP>/upload_model` — `/sdcard/ja_p4.tza` を更新して再ロード

```sh
curl http://<IP>/info
curl -X POST --data-binary @sample_16k.wav "http://<IP>/recognize?beam=4"
```

### 5. PC ホスト版 CLI

```sh
cmake -S host -B host/build -DCMAKE_BUILD_TYPE=Release && cmake --build host/build -j
host/build/tinyasr_p4_host work/ja_p4.tza sample_16k.wav [--greedy]
```

---

## ライセンス・謝辞

* コードおよび `tinyasr` モデルは Apache License 2.0 に準拠します。
* 推論モデル・参照実装: [dkaraush/tinyasr](https://github.com/dkaraush/tinyasr)
* ESP32-P4 PIE SIMD・CoreP4X 設計参考: [Chibi-ASR_for_M5CoreP4X](https://github.com/nnn112358/Chibi-ASR_for_M5CoreP4X)
* 低エントロピー量子化・rANS 層展開参考: [Corvelis/chibi-asr-tts-esp32](https://github.com/Corvelis/chibi-asr-tts-esp32)
* ボードライブラリ: M5Unified / M5GFX (MIT)
