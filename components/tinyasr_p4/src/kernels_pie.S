/* TinyASR for M5Stack CoreP4X (ESP32-P4)
 * Author: @nnn112358 (https://github.com/nnn112358)
 * SPDX-License-Identifier: Apache-2.0
 */
/* ESP32-P4 rev v3 (xespv) PIE SIMD kernels for group=64 Q4 x S8 and generic S8 x S8 multi-frame GEMM.
 * IRAM placement (.iram1) to avoid PSRAM XIP icache misses.
 *
 * ESP-IDF v5.5.x workarounds:
 *   1. Never use q3 (not saved by portasm.S). Use only q0, q1, q2, q4, q5, q6, q7.
 *   2. Never use esp.lp.setup (hwlp_restore_if_used bug). Use addi/bnez loops.
 */

    .section .rodata.pie_consts, "a", @progbits
    .balign 16
.Lpie_mask_0f:
    .byte 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f
    .byte 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f
.Lpie_bias_08:
    .byte 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08
    .byte 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08

/* Unpack 1 group of Q4 weights (32 x 16 = 512 bytes) -> 64 x 16 = 1024 signed int8s (q in -7..+7).
 *   a0: const uint8_t* src_q4 (16B aligned, 512 bytes)
 *   a1: int8_t* dst_s8        (16B aligned, 1024 bytes, L1 stack)
 */
    .section .iram1.pie_unpack_q4_64x16, "ax", @progbits
    .option norvc
    .global pie_unpack_q4_64x16
    .type   pie_unpack_q4_64x16, @function
    .balign 4
pie_unpack_q4_64x16:
    li      a3, 4
    esp.movx.w.sar  a3
    la      a3, .Lpie_mask_0f
    esp.vld.128.ip  q7, a3, 0
    la      a3, .Lpie_bias_08
    esp.vld.128.ip  q6, a3, 0
    li      a2, 32
.Luq4_loop:
    esp.vld.128.ip  q1, a0, 16
    esp.andq        q4, q1, q7
    esp.vsr.u32     q5, q1
    esp.andq        q5, q5, q7
    esp.vsub.s8     q4, q4, q6
    esp.vsub.s8     q5, q5, q6
    esp.vst.128.ip  q4, a1, 16
    esp.vst.128.ip  q5, a1, 16
    addi    a2, a2, -1
    bnez    a2, .Luq4_loop
    ret
    .size   pie_unpack_q4_64x16, .-pie_unpack_q4_64x16

/* Generic multi-frame S8 x S8 GEMM over a 16-column packed weight block (K_pad x 16 int8s):
 *   a0: const int8_t* xq_base  (16B aligned, [n_frames, x_stride])
 *   a1: const int8_t* w_s8     (16B aligned, k_chunks16 * 16 * 16 bytes)
 *   a2: int k_chunks16         (K_pad / 16 >= 1)
 *   a3: int x_stride           (byte stride between frames, multiple of 16)
 *   a4: int n_frames           (>= 1)
 *   a5: int32_t* acc_out       (16B aligned, [n_frames, 16] int32s)
 *   Uses q0, q1, q2, q4, q5 (q3 unused, esp.lp.setup unused). Single fence at end.
 */
    .section .iram1.pie_gemm_s8_16_mf, "ax", @progbits
    .option norvc
    .global pie_gemm_s8_16_mf
    .type   pie_gemm_s8_16_mf, @function
    .balign 4
pie_gemm_s8_16_mf:
    blez    a4, .Lg_exit
    blez    a2, .Lg_exit
    mv      t0, a1                      # save w_s8 base
    mv      t2, a0                      # current frame xq pointer
    addi    t3, a2, -1                  # k_chunks16 - 1

.Lg_frame:
    esp.zero.qacc
    mv      a0, t2                      # xq for this frame
    mv      a1, t0                      # w_s8 base
    esp.vld.128.ip  q1, a1, 16          # w[0][0..15]
    esp.vld.128.ip  q2, a1, 16          # w[1][0..15]
    mv      t1, t3
    beqz    t1, .Lg_last

.Lg_chunk:
    esp.vld.128.ip               q0, a0, 16
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 0
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 1
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 2
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 3
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 4
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 5
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 6
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 7
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 8
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 9
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 10
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 11
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 12
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 13
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 14
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 15
    addi    t1, t1, -1
    bnez    t1, .Lg_chunk

.Lg_last:
    esp.vld.128.ip               q0, a0, 16
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 0
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 1
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 2
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 3
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 4
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 5
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 6
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 7
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 8
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 9
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 10
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 11
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 12
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 13
    esp.vsmulas.s8.qacc          q4, q0, 14
    esp.vsmulas.s8.qacc          q5, q0, 15

    esp.st.qacc.l.l.128.ip  a5, 16
    esp.st.qacc.l.h.128.ip  a5, 16
    esp.st.qacc.h.l.128.ip  a5, 16
    esp.st.qacc.h.h.128.ip  a5, 16

    add     t2, t2, a3                  # next frame
    addi    a4, a4, -1
    bnez    a4, .Lg_frame

    fence
.Lg_exit:
    ret
    .size   pie_gemm_s8_16_mf, .-pie_gemm_s8_16_mf
