#!/usr/bin/env python3
# Author: @nnn112358 (https://github.com/nnn112358)
# TinyASR for M5Stack CoreP4X (ESP32-P4)
# SPDX-License-Identifier: Apache-2.0
"""
Convert tinyasr ja.tzf (Zapformer arch=1) -> ja_p4.tza (layer-wise rANS compressed Q4 group=64).
"""
import argparse
import re
import struct
import subprocess
import zlib
from pathlib import Path
import numpy as np

TZA_MAGIC = 0x31415A54  # "TZA1"
TZA_VERSION = 1
DTYPE_F32 = 0
DTYPE_Q4_G64 = 1


def align(n: int, a: int) -> int:
    return (n + a - 1) & ~(a - 1)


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

    cfg = {}
    for _ in range(u32()):
        k = s()
        cfg[k] = i32()
    text = {}
    if magic in (b"TZF3", b"TZF4", b"TZF5", b"TZF6", b"TZF7"):
        for _ in range(u32()):
            k = s()
            text[k] = s()

    tensors = {}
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
            w = np.frombuffer(raw, "<f4", n, p).copy().reshape(dims)
            p += n * 4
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
            w = (
                codes.reshape(rows, row // group, group)
                * sc.reshape(rows, row // group, 1)
            ).reshape(rows, row)[:, :kk].reshape(dims).astype("<f4")
        tensors[k] = w

    pieces = [s() for _ in range(u32())]
    return cfg, text, tensors, pieces


def rans_compress(rans_bin: Path, data: bytes) -> bytes:
    if not data:
        return b""
    inp = struct.pack("<I", len(data)) + data
    out = subprocess.run([str(rans_bin)], input=inp, stdout=subprocess.PIPE, check=True).stdout
    sz = struct.unpack_from("<I", out, 0)[0]
    assert len(out) == 4 + sz
    return out[4:]


def quantize_q4_g64_pie(w2: np.ndarray, max_q: int):
    """
    Symmetric group=64 quantization packed for ESP32-P4 PIE 16-column kernel:
      codes:  uint8[rows_pad/16, cols_pad/64, 32, 16] (nibble = code + 8, lo=even k, hi=odd k)
      scales: uint16(fp16)[rows_pad/16, cols_pad/64, 16]
    """
    rows, cols = w2.shape
    rpad = align(rows, 16)
    cpad = align(cols, 64)
    ng = cpad // 64
    wp = np.zeros((rpad, cpad), dtype="<f4")
    wp[:rows, :cols] = w2

    wb = wp.reshape(rpad, ng, 64)
    sc = np.maximum(np.max(np.abs(wb), axis=2, keepdims=True), 1e-10) / float(max_q)
    for _ in range(2):
        q = np.clip(np.rint(wb / sc), -max_q, max_q)
        num = np.sum(q * wb, axis=2, keepdims=True)
        den = np.sum(q * q, axis=2, keepdims=True)
        sc = np.where(den > 0, num / np.maximum(den, 1e-12), sc)
    sc_f16 = sc.squeeze(2).astype("<f2")
    sc_h = sc_f16.astype("<f4")[:, :, None]
    q = np.clip(np.rint(wb / np.maximum(sc_h, 1e-10)), -max_q, max_q).astype(np.int8)
    # Offset by +8 into 0..15
    qu = (q + 8).astype("u1")
    # Reshape to [rpad/16, 16, ng, 32, 2] -> pack pair -> [rpad/16, ng, 32, 16]
    q5 = qu.reshape(rpad // 16, 16, ng, 32, 2)
    packed = np.ascontiguousarray((q5[..., 0] | (q5[..., 1] << 4)).transpose(0, 2, 3, 1))
    # Scales: [rpad/16, 16, ng] -> [rpad/16, ng, 16]
    sc_packed = np.ascontiguousarray(sc_f16.reshape(rpad // 16, 16, ng).transpose(0, 2, 1)).view("<u2")
    return packed, sc_packed, rpad, cpad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-tzf", required=True)
    ap.add_argument("--out-tza", required=True)
    ap.add_argument("--rans-bin", required=True)
    ap.add_argument("--enc-max-q", type=int, default=4, help="4 => 9 levels (-4..+4)")
    ap.add_argument("--other-max-q", type=int, default=7, help="7 => 15 levels (-7..+7)")
    args = ap.parse_args()

    cfg, text, tensors, pieces = parse_tzf(Path(args.in_tzf))
    n_stacks = cfg["n_stacks"]
    layer_counts = [cfg[f"num_encoder_layers.{s}"] for s in range(n_stacks)]
    # Page 0: static, Pages 1..sum(layer_counts): encoder layers in order
    layer_page_map = {}
    cur_p = 1
    for s in range(n_stacks):
        for l in range(layer_counts[s]):
            layer_page_map[(s, l)] = cur_p
            cur_p += 1
    num_pages = cur_p

    # Pre-transform special tensors so C++ runtime needs zero load-time permutation
    prepared = []  # (page_idx, name, is_q4, max_q, arr_2d_or_1d)

    for k in sorted(tensors.keys()):
        w = tensors[k]
        m = re.match(r"encoder\.encoders\.(\d+)\.layers\.(\d+)\.(.+)", k)
        if m:
            s_idx, l_idx = int(m.group(1)), int(m.group(2))
            page_idx = layer_page_map[(s_idx, l_idx)]
        else:
            page_idx = 0

        # Special reshapes/transposes matching tinyasr zapformer.rs & model.rs
        if k == "encoder_embed.conv.0.weight":
            # [16, 1, 3, 3] -> [16, 9] (kh, kw, cin=1) F32
            w2 = np.ascontiguousarray(w.reshape(16, 9), dtype="<f4")
            prepared.append((page_idx, k, False, 0, w2))
            continue
        if k == "encoder_embed.conv.3.weight":
            # [64, 16, 3, 3] -> [64, 144] (kh, kw, cin) Q4
            w2 = np.ascontiguousarray(w.transpose(0, 2, 3, 1).reshape(64, 144), dtype="<f4")
            prepared.append((page_idx, k, True, args.other_max_q, w2))
            continue
        if k == "encoder_embed.conv.5.weight":
            # [128, 64, 3, 3] -> [128, 576] (kh, kw, cin) Q4
            w2 = np.ascontiguousarray(w.transpose(0, 2, 3, 1).reshape(128, 576), dtype="<f4")
            prepared.append((page_idx, k, True, args.other_max_q, w2))
            continue
        if k == "encoder_embed.convnext.depthwise_conv.weight":
            # [128, 1, 7, 7] -> [49, 128] tap-major F32
            w2 = np.ascontiguousarray(w.reshape(128, 49).T, dtype="<f4")
            prepared.append((page_idx, k, False, 0, w2))
            continue
        if k == "encoder_embed.convnext.pointwise_conv1.weight":
            w2 = np.ascontiguousarray(w.reshape(w.shape[0], -1), dtype="<f4")
            prepared.append((page_idx, k, True, args.other_max_q, w2))
            continue
        if k == "encoder_embed.convnext.pointwise_conv2.weight":
            w2 = np.ascontiguousarray(w.reshape(w.shape[0], -1), dtype="<f4")
            prepared.append((page_idx, k, True, args.other_max_q, w2))
            continue
        if k == "encoder_embed.out.weight":
            # PyTorch [d0, 128*19] (c, f) -> [d0, 19*128] (f, c)
            d0 = w.shape[0]
            w2 = np.ascontiguousarray(w.reshape(d0, 128, 19).transpose(0, 2, 1).reshape(d0, 19 * 128), dtype="<f4")
            prepared.append((page_idx, k, True, args.other_max_q, w2))
            continue
        if k.endswith(".conv_module.depthwise_conv.weight"):
            # [dim, 1, K] -> [K, dim] tap-major F32
            dim, _, kk = w.shape
            w2 = np.ascontiguousarray(w.reshape(dim, kk).T, dtype="<f4")
            prepared.append((page_idx, k, False, 0, w2))
            continue
        if re.match(r"encoder\.encoders\.\d+\.proj\.weight$", k):
            # Store both proj [dim, full_dim] and proj_t [full_dim, dim] as Q4
            w2 = np.ascontiguousarray(w, dtype="<f4")
            prepared.append((page_idx, k, True, args.other_max_q, w2))
            k_t = k.replace(".proj.weight", ".proj_t.weight")
            prepared.append((page_idx, k_t, True, args.other_max_q, np.ascontiguousarray(w2.T)))
            continue
        if k == "decoder.conv.weight":
            # [dec_dim, 4, k1] F32 as-is
            w2 = np.ascontiguousarray(w.reshape(w.shape[0], -1), dtype="<f4")
            prepared.append((page_idx, k, False, 0, w2))
            continue
        if k == "decoder.conv2_dw.weight":
            w2 = np.ascontiguousarray(w.reshape(w.shape[0], -1), dtype="<f4")
            prepared.append((page_idx, k, False, 0, w2))
            continue
        if k == "joiner.duration_linear.weight":
            # [5, 512] tiny -> keep F32
            w2 = np.ascontiguousarray(w, dtype="<f4")
            prepared.append((page_idx, k, False, 0, w2))
            continue
        if k in ("lang_embed.weight", "lang_dec.weight"):
            # Only keep lang 0 (ja) or all 3? Keep first 3 rows as F32 (tiny: 3*512*4 = 6KB)
            w2 = np.ascontiguousarray(w[:3], dtype="<f4")
            prepared.append((page_idx, k, False, 0, w2))
            continue
        if k.endswith(".rel_pos.weight"):
            # [heads*pd, 128] tiny (16*128 = 2048 floats = 8KB) -> F32
            w2 = np.ascontiguousarray(w.reshape(w.shape[0], -1), dtype="<f4")
            prepared.append((page_idx, k, False, 0, w2))
            continue

        # Default rule: 1D or small (<4096) -> F32; 2D linear/embedding -> Q4_G64
        if w.ndim == 1 or w.size < 4096:
            w2 = np.ascontiguousarray(w.reshape(-1), dtype="<f4")
            prepared.append((page_idx, k, False, 0, w2))
        else:
            w2 = np.ascontiguousarray(w.reshape(w.shape[0], -1), dtype="<f4")
            mq = args.enc_max_q if page_idx > 0 else args.other_max_q
            prepared.append((page_idx, k, True, mq, w2))

    # Build pages
    pages_codes = [bytearray() for _ in range(num_pages)]
    pages_scales = [bytearray() for _ in range(num_pages)]
    pages_f16 = [bytearray() for _ in range(num_pages)]  # fp16 elements (2 bytes each) -> unpacked to f32 (4 bytes each)
    toc = []

    for page_idx, name, is_q4, mq, arr in prepared:
        assert len(name.encode("utf-8")) < 64, f"Tensor name too long: {name}"
        if is_q4:
            rows, cols = arr.shape
            packed, sc_packed, rpad, cpad = quantize_q4_g64_pie(arr, mq)
            c_buf = pages_codes[page_idx]
            s_buf = pages_scales[page_idx]
            # 16-byte align inside page arenas
            c_buf.extend(bytes((-len(c_buf)) & 15))
            s_buf.extend(bytes((-len(s_buf)) & 15))
            doff = len(c_buf)
            soff = len(s_buf)
            c_buf.extend(packed.tobytes())
            s_buf.extend(sc_packed.tobytes())
            toc.append((name, page_idx, DTYPE_Q4_G64, rows, cols, rpad, cpad, doff, soff))
        else:
            rows = arr.shape[0]
            cols = 1 if arr.ndim == 1 else arr.shape[1]
            f_buf = pages_f16[page_idx]
            # 4-element (8-byte f16 = 16-byte f32) align
            f_buf.extend(bytes((-len(f_buf)) & 7))
            doff_f32 = len(f_buf) * 2
            f16 = np.ascontiguousarray(arr.reshape(-1), dtype="<f2")
            assert np.isfinite(f16).all(), f"Non-finite fp16 in {name}"
            f_buf.extend(f16.tobytes())
            toc.append((name, page_idx, DTYPE_F32, rows, cols, rows, cols, doff_f32, 0))

    # Compress each page with rANS
    rans_bin = Path(args.rans_bin)
    page_blobs = []
    page_descs = []
    max_lc = 0
    max_ls = 0
    max_lf = 0

    for pi in range(num_pages):
        c_raw = bytes(pages_codes[pi])
        s_raw = bytes(pages_scales[pi])
        f_raw = bytes(pages_f16[pi])

        c_rans = rans_compress(rans_bin, c_raw)
        if s_raw:
            su8 = np.frombuffer(s_raw, "u1").reshape(-1, 2)
            s_lo_rans = rans_compress(rans_bin, su8[:, 0].tobytes())
            s_hi_rans = rans_compress(rans_bin, su8[:, 1].tobytes())
        else:
            s_lo_rans = s_hi_rans = b""

        if f_raw:
            fu8 = np.frombuffer(f_raw, "u1").reshape(-1, 2)
            f_lo_rans = rans_compress(rans_bin, fu8[:, 0].tobytes())
            f_hi_rans = rans_compress(rans_bin, fu8[:, 1].tobytes())
        else:
            f_lo_rans = f_hi_rans = b""

        blob = c_rans + s_lo_rans + s_hi_rans + f_lo_rans + f_hi_rans
        page_blobs.append(blob)
        page_descs.append(
            (
                len(c_rans),
                len(s_lo_rans),
                len(s_hi_rans),
                len(f_lo_rans),
                len(f_hi_rans),
                len(c_raw),
                len(s_raw),
                len(f_raw) * 2,
            )
        )
        if pi > 0:
            max_lc = max(max_lc, len(c_raw))
            max_ls = max(max_ls, len(s_raw))
            max_lf = max(max_lf, len(f_raw) * 2)

    # Config TSV + Vocab (\0-separated UTF-8 strings)
    cfg_lines = [f"{k}\t{v}" for k, v in sorted(cfg.items())]
    cfg_bytes = ("\n".join(cfg_lines) + "\n").encode("utf-8")
    vocab_bytes = b"\x00".join(p.encode("utf-8") for p in pieces) + b"\x00"

    # Assemble file
    header_sz = 64
    toc_offset = header_sz
    toc_bytes_len = len(toc) * 96
    pages_offset = align(toc_offset + toc_bytes_len, 16)
    pages_table_len = num_pages * 40
    config_offset = align(pages_offset + pages_table_len, 16)
    vocab_offset = align(config_offset + len(cfg_bytes), 16)
    cur = align(vocab_offset + len(vocab_bytes), 16)

    page_file_offsets = []
    for blob in page_blobs:
        cur = align(cur, 16)
        page_file_offsets.append(cur)
        cur += len(blob)
    total_bytes = align(cur, 16)

    out = bytearray(total_bytes)
    for i, (name, pidx, dtype, rows, cols, rpad, cpad, doff, soff) in enumerate(toc):
        nb = name.encode("utf-8")
        struct.pack_into(
            "<64s8I",
            out,
            toc_offset + i * 96,
            nb.ljust(64, b"\x00"),
            pidx,
            dtype,
            rows,
            cols,
            rpad,
            cpad,
            doff,
            soff,
        )

    for i, (cr, sl, sh, fl, fh, craw, sraw, fraw) in enumerate(page_descs):
        off = page_file_offsets[i]
        blob = page_blobs[i]
        out[off : off + len(blob)] = blob
        struct.pack_into(
            "<10I",
            out,
            pages_offset + i * 40,
            off,
            len(blob),
            cr,
            sl,
            sh,
            fl,
            fh,
            craw,
            sraw,
            fraw,
        )

    out[config_offset : config_offset + len(cfg_bytes)] = cfg_bytes
    out[vocab_offset : vocab_offset + len(vocab_bytes)] = vocab_bytes

    # Fill header (crc32 computed over bytes [64..total_bytes])
    crc = zlib.crc32(out[64:]) & 0xFFFFFFFF
    struct.pack_into(
        "<16I",
        out,
        0,
        TZA_MAGIC,
        TZA_VERSION,
        num_pages,
        len(toc),
        len(pieces),
        vocab_offset,
        len(vocab_bytes),
        config_offset,
        len(cfg_bytes),
        toc_offset,
        pages_offset,
        total_bytes,
        max_lc,
        max_ls,
        max_lf,
        crc,
    )

    Path(args.out_tza).write_bytes(out)
    p0_raw = page_descs[0][5] + page_descs[0][6] + page_descs[0][7]
    layers_packed = sum(len(b) for b in page_blobs[1:])
    max_layer_raw = max_lc + max_ls + max_lf
    print(f"Wrote {args.out_tza}: {total_bytes:,} bytes ({total_bytes/1048576:.2f} MiB)")
    print(f"  Page 0 (static)  packed={len(page_blobs[0])/1048576:.2f} MiB, unpacked={p0_raw/1048576:.2f} MiB")
    print(f"  Pages 1..{num_pages-1} (enc) packed={layers_packed/1048576:.2f} MiB, max layer unpacked={max_layer_raw/1048576:.2f} MiB")
    print(f"  Est PSRAM model footprint (Page0 unpacked + Enc packed + 1-layer scratch): {(p0_raw + layers_packed + max_layer_raw)/1048576:.2f} MiB")


if __name__ == "__main__":
    main()
