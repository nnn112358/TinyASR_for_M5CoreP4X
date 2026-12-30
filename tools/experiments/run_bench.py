#!/usr/bin/env python3
# Author: @nnn112358 (https://github.com/nnn112358)
# TinyASR for M5Stack CoreP4X (ESP32-P4)
# SPDX-License-Identifier: Apache-2.0
"""Run Corvelis low-entropy quantization sweep on tinyasr ja.tzf and compute CER vs original."""
import glob
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "ref/tinyasr/target/release/examples/bench_wav"
ORIG_TZF = ROOT / "work/ja.tzf"
VAD = ROOT / "work/silero_vad.onnx"
WAVS = sorted(glob.glob(str(ROOT / "work/samples16k/*.wav")))
QUANT_PY = ROOT / "tools/experiments/quant_experiment.py"


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[-1]


def run_asr(tzf_path: Path) -> dict[str, str]:
    res = subprocess.run(
        [str(BENCH), str(tzf_path), str(VAD), *WAVS],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )
    out = {}
    for line in res.stdout.strip().splitlines():
        parts = line.split("\t")
        if len(parts) >= 3:
            out[parts[0]] = parts[2]
        elif len(parts) == 2:
            out[parts[0]] = ""
    return out


def compute_cer(ref: dict[str, str], hyp: dict[str, str]):
    tot_err = 0
    tot_len = 0
    exact = 0
    diffs = []
    for k in sorted(ref.keys()):
        r = ref[k].replace(" ", "")
        h = hyp.get(k, "").replace(" ", "")
        d = levenshtein(r, h)
        tot_err += d
        tot_len += max(1, len(r))
        if d == 0:
            exact += 1
        else:
            diffs.append((k, r, h, d))
    return 100.0 * tot_err / max(1, tot_len), exact, len(ref), diffs


def main():
    print("=== Baseline (original ja.tzf) ===")
    base = run_asr(ORIG_TZF)
    for k, v in sorted(base.items()):
        print(f"  {k:28s}: {v}")

    configs = [
        ("uniform:15.0", 0, 0.0),
        ("uniform:11.0", 0, 0.0),
        ("uniform:9.0", 0, 0.0),
        ("uniform:7.0", 0, 0.0),
        ("uniform:5.0", 0, 0.0),
        ("mix_a", 0, 0.0),
        ("mix_b", 0, 0.0),
        ("mix_c", 0, 0.0),
        ("uniform:9.0", 0, 3.0),
        ("uniform:7.0", 0, 3.0),
        ("mix_b", 0, 3.0),
    ]

    tmp_tzf = ROOT / "work/tmp_eval.tzf"
    print("\n=== Sweep Results ===")
    for mode, grp, clip in configs:
        cmd = [
            sys.executable,
            str(QUANT_PY),
            "--in-tzf",
            str(ORIG_TZF),
            "--out-tzf",
            str(tmp_tzf),
            "--mode",
            mode,
            "--group",
            str(grp),
            "--clip-sigma",
            str(clip),
        ]
        qres = subprocess.run(cmd, stdout=subprocess.PIPE, text=True, check=True)
        qline = qres.stdout.strip()
        hyp = run_asr(tmp_tzf)
        cer, exact, total, diffs = compute_cer(base, hyp)
        print(f"{qline} | CER={cer:5.2f}% ({exact}/{total} exact)")
        for k, r, h, d in diffs[:3]:
            print(f"    DIFF {k} (d={d}): REF=[{r}] -> HYP=[{h}]")
    if tmp_tzf.exists():
        tmp_tzf.unlink()


if __name__ == "__main__":
    main()
