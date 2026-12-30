#!/usr/bin/env python3
# Author: @nnn112358 (https://github.com/nnn112358)
# TinyASR for M5Stack CoreP4X (ESP32-P4)
# SPDX-License-Identifier: Apache-2.0
"""
Simulate Corvelis-style low-entropy Q4_1 per-row quantization + rANS compression on tinyasr ja.tzf.
Writes reconstructed .tzf files (F32 weights for exact evaluation in tinyasr) and prints exact
compressed size estimates (rANS byte-pair entropy + 520B table per tensor).
"""
import argparse
import math
import struct
from pathlib import Path
import numpy as np


def rans_estimate_bytes(arr_u8: np.ndarray) -> int:
    if arr_u8.size == 0:
        return 0
    cnt = np.bincount(arr_u8, minlength=256)
    nz = cnt[cnt > 0]
    probs = nz / arr_u8.size
    h = -float(np.sum(probs * np.log2(probs)))
    # rANS with 11-bit precision is typically within ~0.3-0.5% of Shannon bound + 520B header
    return int(math.ceil(arr_u8.size * h / 8.0 * 1.005)) + 520


def parse_tzf(path: Path):
    raw = path.read_bytes()
    p = 0
    magic = raw[p : p + 4]
    p += 4

    def u8():
        nonlocal p
        v = raw[p]
        p += 1
        return v

    def u16():
        nonlocal p
        v = struct.unpack_from("<H", raw, p)[0]
        p += 2
        return v

    def u32():
        nonlocal p
        v = struct.unpack_from("<I", raw, p)[0]
        p += 4
        return v

    def i32():
        nonlocal p
        v = struct.unpack_from("<i", raw, p)[0]
        p += 4
        return v

    def s():
        nonlocal p
        n = u16()
        v = raw[p : p + n].decode("utf-8")
        p += n
        return v

    def align4():
        nonlocal p
        p = (p + 3) & ~3

    cfg = []
    for _ in range(u32()):
        cfg.append((s(), i32()))
    text = []
    if magic in (b"TZF3", b"TZF4", b"TZF5", b"TZF6", b"TZF7"):
        for _ in range(u32()):
            text.append((s(), s()))

    tensors = []
    for _ in range(u32()):
        k = s()
        integer = (magic != b"TZF1") and (u8() == 1)
        nd = u8()
        dims = [u32() for _ in range(nd)]
        n = 1
        for d in dims:
            n *= d
        if not integer:
            align4()
            w = np.frombuffer(raw, "<f4", n, p).copy()
            p += n * 4
            tensors.append((k, dims, w, False))
        else:
            bits = u8()
            group = u32()
            st = u8()
            align4()
            rows = dims[0]
            kk = n // rows
            row = ((kk + group - 1) // group) * group
            total = rows * row
            raw_len = total if bits == 8 else (total + 1) // 2
            qbytes = np.frombuffer(raw, "u1", raw_len, p).copy()
            p += raw_len
            align4()
            ns = total // group
            slen = ns * (2 if st == 1 else 4)
            sc = np.frombuffer(raw, "<f2" if st == 1 else "<f4", ns, p).astype("<f4").copy()
            p += slen
            if bits == 4:
                nibs = np.empty(raw_len * 2, dtype="u1")
                nibs[0::2] = qbytes & 15
                nibs[1::2] = qbytes >> 4
                codes = nibs[:total].astype(np.int8) - 8
            else:
                codes = qbytes.view(np.int8)
            w2 = (
                codes.reshape(rows, row // group, group)
                * sc.reshape(rows, row // group, 1)
            ).reshape(rows, row)[:, :kk]
            tensors.append((k, dims, np.ascontiguousarray(w2.reshape(-1), dtype="<f4"), True))

    pieces = [s() for _ in range(u32())]
    return magic, cfg, text, tensors, pieces


def write_tzf_f32(out_path: Path, magic, cfg, text, tensors, pieces):
    buf = bytearray()
    buf.extend(magic)

    def put_str(val: str):
        b = val.encode("utf-8")
        buf.extend(struct.pack("<H", len(b)))
        buf.extend(b)

    def align4():
        pad = (-len(buf)) & 3
        if pad:
            buf.extend(bytes(pad))

    buf.extend(struct.pack("<I", len(cfg)))
    for k, v in cfg:
        put_str(k)
        buf.extend(struct.pack("<i", v))

    if magic in (b"TZF3", b"TZF4", b"TZF5", b"TZF6", b"TZF7"):
        buf.extend(struct.pack("<I", len(text)))
        for k, v in text:
            put_str(k)
            put_str(v)

    buf.extend(struct.pack("<I", len(tensors)))
    for k, dims, w in tensors:
        put_str(k)
        if magic != b"TZF1":
            buf.append(0)  # F32
        buf.append(len(dims))
        for d in dims:
            buf.extend(struct.pack("<I", d))
        align4()
        buf.extend(np.ascontiguousarray(w, dtype="<f4").tobytes())

    buf.extend(struct.pack("<I", len(pieces)))
    for pc in pieces:
        put_str(pc)

    out_path.write_bytes(buf)


def quantize_corvelis_row(w2: np.ndarray, density: float, clip_sigma: float = 0.0):
    """Per-row mean/std-preserving low-entropy quantization into 0..15 (Corvelis style)."""
    mu = w2.mean(axis=1, keepdims=True)
    std = w2.std(axis=1, keepdims=True)
    if clip_sigma > 0.0:
        lo = np.maximum(w2.min(axis=1, keepdims=True), mu - clip_sigma * std)
        hi = np.minimum(w2.max(axis=1, keepdims=True), mu + clip_sigma * std)
    else:
        lo = w2.min(axis=1, keepdims=True)
        hi = w2.max(axis=1, keepdims=True)
    step = np.maximum((hi - lo) / density, 1e-10)
    q = np.clip(np.rint((w2 - lo) / step), 0, 15).astype("u1")
    qf = q.astype("f4")
    scale = std / np.maximum(qf.std(axis=1, keepdims=True), 1e-9)
    off = mu - scale * qf.mean(axis=1, keepdims=True)
    # Match fp16 storage of scale/offset (4 bytes/row)
    scale_h = scale.astype("<f2").astype("<f4")
    off_h = off.astype("<f2").astype("<f4")
    w_rec = qf * scale_h + off_h
    return q, w_rec


def quantize_corvelis_group(w2: np.ndarray, density: float, group: int, clip_sigma: float = 0.0):
    """Group-wise mean/std-preserving low-entropy quantization into 0..15."""
    rows, kk = w2.shape
    kpad = ((kk + group - 1) // group) * group
    if kpad != kk:
        wp = np.zeros((rows, kpad), dtype="<f4")
        wp[:, :kk] = w2
    else:
        wp = w2
    wb = wp.reshape(rows * (kpad // group), group)
    q_blk, w_rec_blk = quantize_corvelis_row(wb, density, clip_sigma)
    q = q_blk.reshape(rows, kpad)[:, :kk]
    w_rec = w_rec_blk.reshape(rows, kpad)[:, :kk]
    n_groups = rows * (kpad // group)
    return q, w_rec, n_groups * 4  # fp16 scale + fp16 off per group


def get_density_for_tensor(name: str, mode: str) -> float:
    if mode.startswith("uniform:"):
        return float(mode.split(":")[1])
    if mode == "mix_a":
        # Keep decoder/joiner/embed/stack0/proj higher, compress stack2 (12 layers) harder
        if name.startswith("encoder.encoders.2.") and ".proj." not in name:
            return 7.0
        if name.startswith("encoder.encoders.") and ".proj." not in name:
            return 9.0
        return 13.0
    if mode == "mix_b":
        # Even tighter: stack2=6.0, stack1/3=8.0, rest=11.0
        if name.startswith("encoder.encoders.2.") and ".proj." not in name:
            return 6.0
        if (name.startswith("encoder.encoders.1.") or name.startswith("encoder.encoders.3.")) and ".proj." not in name:
            return 8.0
        return 11.0
    if mode == "mix_c":
        # Preserve decoder/joiner/embed at 15, stack0=11, stack1/3=7.5, stack2=6.5
        if name.startswith("encoder.encoders.2.") and ".proj." not in name:
            return 6.5
        if (name.startswith("encoder.encoders.1.") or name.startswith("encoder.encoders.3.")) and ".proj." not in name:
            return 7.5
        if name.startswith("encoder.encoders.0.") and ".proj." not in name:
            return 11.0
        return 15.0
    raise ValueError(f"unknown mode: {mode}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-tzf", required=True)
    ap.add_argument("--out-tzf", required=True)
    ap.add_argument("--mode", required=True, help="uniform:<density> or mix_a / mix_b / mix_c")
    ap.add_argument("--group", type=int, default=0, help="0=per-row, or group size e.g. 64/128")
    ap.add_argument("--clip-sigma", type=float, default=0.0, help="optional outlier clipping in sigmas")
    args = ap.parse_args()

    magic, cfg, text, tensors, pieces = parse_tzf(Path(args.in_tzf))

    out_tensors = []
    rans_bytes = 0
    f32_bytes = 0
    scale_bytes = 0
    snr_num = 0.0
    snr_den = 0.0

    for k, dims, w, was_int in tensors:
        n = w.size
        is_1d = (len(dims) == 1) or (n < 4096) or ("depthwise" in k) or ("conv.0." in k) or ("conv.2." in k)
        if is_1d:
            f32_bytes += n * 4
            out_tensors.append((k, dims, w))
            continue

        rows = dims[0]
        kk = n // rows
        w2 = w.reshape(rows, kk)
        dens = get_density_for_tensor(k, args.mode)

        if args.group > 0:
            q, w_rec, sb = quantize_corvelis_group(w2, dens, args.group, args.clip_sigma)
            scale_bytes += sb
        else:
            q, w_rec = quantize_corvelis_row(w2, dens, args.clip_sigma)
            scale_bytes += rows * 4

        w_norm2 = float(np.sum(w2 * w2)) + 1e-12
        err = float(np.sum((w2 - w_rec) ** 2))
        snr = 10.0 * math.log10(w_norm2 / (err + 1e-12))
        snr_num += n * snr
        snr_den += n

        if kk % 2 == 1:
            q = np.pad(q, ((0, 0), (0, 1)))
        packed = (q[:, 0::2] | (q[:, 1::2] << 4)).ravel()
        rans_bytes += rans_estimate_bytes(packed)
        out_tensors.append((k, dims, w_rec.reshape(-1)))

    write_tzf_f32(Path(args.out_tzf), magic, cfg, text, out_tensors, pieces)
    tot = rans_bytes + f32_bytes + scale_bytes
    print(
        f"mode={args.mode:12s} g={args.group:<3d} clip={args.clip_sigma:.1f} | "
        f"rANS={rans_bytes/1048576:5.2f} + F32={f32_bytes/1048576:4.2f} + sc={scale_bytes/1048576:4.2f} = "
        f"{tot/1048576:5.2f} MiB | SQNR={snr_num/snr_den:5.2f} dB"
    )


if __name__ == "__main__":
    main()
