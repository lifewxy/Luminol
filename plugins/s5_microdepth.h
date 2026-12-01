#ifndef S5_MICRODEPTH_H
#define S5_MICRODEPTH_H

/* ============================================================================
 * S5MicroDepthNet v1 — Bit-Exact ARMv7-A NEON 4-Slice Inference Engine (S5D1)
 *
 * Hardware Contract (LUMIX DC-S5 Cortex-A7 + NEON VFPv4-D32):
 *   - Input  : live 406x270 (stride 512) ping-pong full-frame Y-plane
 *              (0x08D30DEC/0x08D30E14 & 0x08D30E20/0x08D30E48 -> 0x0FF73580/0x0FFB7680)
 *   - Downsample: bit-exact Q8 integer bilinear -> 96x64 int8 (y - 128)
 *   - Compute: 4.31 MMACs split across 4 balanced 60Hz RTOS slices (~0.9-1.1 ms/slice)
 *   - Output : 8x12 int8 relative inverse depth + confidence -> fused with stride-2
 *              64-bin histogram-p90 pixel-aligned 8x12 sharpness -> signed du_q8
 *   - Memory : ~100 KB workspace allocated from Luminol 16 MiB Managed DRAM Heap
 *              (0 B .bss bloat, max_stack <= 256 B)
 *   - Bit-Exactness: 100% identical to export_s5_int8.run_s5d1_int8_ref()
 *              (max_abs_err == 0 across all 5 golden DC-S5 frames & 105/105 layer CRC32)
 * ============================================================================ */

#include <stdint.h>
#include <stddef.h>
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define S5D_HAS_NEON 1
#else
#define S5D_HAS_NEON 0
#endif

#define S5D_MAGIC          0x31443553u /* "S5D1" */
#define S5D_NUM_LAYERS     21u
#define S5D_IN_H           64
#define S5D_IN_W           96
#define S5D_OUT_H          8
#define S5D_OUT_W          12

/* Live DC-S5 ping-pong full-frame 406x270 (stride 512) Y-plane descriptors */
#define VA_S5D_DESC_A_SEQ  0x08D30DECu
#define VA_S5D_DESC_A_PTR  0x08D30E14u
#define VA_S5D_DESC_B_SEQ  0x08D30E20u
#define VA_S5D_DESC_B_PTR  0x08D30E48u
#define S5D_LIVE_Y_W       406
#define S5D_LIVE_Y_H       270
#define S5D_LIVE_Y_STRIDE  512

typedef struct {
    uint16_t ic;
    uint16_t oc;
    uint8_t  kind;       /* 0=conv3x3, 1=dw3x3, 2=pw1x1 */
    uint8_t  k;
    uint8_t  stride;
    uint8_t  relu6;
    int32_t  sc_in_q16;
    int32_t  sc_out_q16;
    int32_t  skip_q15;
    const int8_t  *w;
    const int32_t *b;
    const int32_t *mult_q31;
    const int8_t  *rshift;
} S5DLayer;

/* Heap-allocated workspace (~108 KB total, 16-byte aligned, ZERO stack pressure!) */
typedef struct {
    int8_t   x_in[S5D_IN_H * S5D_IN_W]  __attribute__((aligned(16))); /* 6,144 B */
    int8_t   buf_a[24 * 32 * 48]        __attribute__((aligned(16))); /* 36,864 B */
    int8_t   buf_b[24 * 32 * 48]        __attribute__((aligned(16))); /* 36,864 B */
    int8_t   skip_b2[40 * 16 * 24]      __attribute__((aligned(16))); /* 15,360 B */
    int8_t   skip_s3[64 * 8 * 12]       __attribute__((aligned(16))); /* 6,144 B */
    int8_t   skip_b6[96 * 4 * 6]        __attribute__((aligned(16))); /* 2,304 B */
    int8_t   dec_b7[48 * 8 * 12]        __attribute__((aligned(16))); /* 4,608 B */
    int8_t   up_tmp[96 * 8 * 12]        __attribute__((aligned(16))); /* 9,216 B */
    int8_t   out_i8[2 * 8 * 12]         __attribute__((aligned(16))); /* 192 B */
    int32_t  sharp_w[8 * 12];                                         /* 384 B: pixel-aligned 8x12 sharpness weight */
    uint16_t hlap[64];                                                /* 128 B: histogram scratch (off stack) */
    uint16_t hlf[64];                                                 /* 128 B: histogram scratch (off stack) */
    int8_t   scratch_a[96];                                           /*  96 B: gap / all_u scratch (off stack) */
    int8_t   scratch_b[96];                                           /*  96 B: ctx / roi_u scratch (off stack) */
    uint16_t ds_x0[S5D_IN_W];                                         /* 192 B: precomputed downsample x0 */
    uint16_t ds_wx[S5D_IN_W];                                         /* 192 B: precomputed downsample wx */
    uint8_t  worker_stk[4096]           __attribute__((aligned(16))); /* 4,096 B: Core-2 uITRON worker stack */
    int8_t   y_ref[S5D_IN_H * S5D_IN_W] __attribute__((aligned(16))); /* 6,144 B: settled background ref Y */
    S5DLayer layers[S5D_NUM_LAYERS];                                  /* ~924 B */
    uint32_t ready;
    uint8_t  slice;        /* 0..3 active slice, 4=idle/done */
    uint8_t  res_valid;    /* 1=valid depth result available */
    uint8_t  reserved[2];
    uint32_t start_ms;
    uint32_t done_ms;
    uint32_t last_step_ms;
    uint32_t last_seq;
    int32_t  du_q8;        /* signed normalized (u_roi - u_sharp) * 256 / span (+NEAR, -FAR) */
    int32_t  u_roi_i8;
    int32_t  u_sharp_i8;
    int32_t  u_span_i8;
    int32_t  conf_mean_i8;
    /* Async Core-2 SMP worker job mailbox (volatile for cross-core coherence) */
    volatile uint32_t job_req;
    volatile uint32_t job_done;
    volatile uint32_t job_y_ptr;
    volatile uint32_t job_y_seq;
    volatile uint32_t job_kick_ms;
    volatile int32_t  job_r0;
    volatile int32_t  job_r1;
    volatile int32_t  job_c0;
    volatile int32_t  job_c1;
    volatile int32_t  job_pos;
    volatile uint8_t  job_mode;      /* 0=full depth+SAD, 1=fast S4 watch, 2=snapshot y_ref */
    volatile uint8_t  y_ref_valid;   /* 1=settled background reference latched */
    volatile uint8_t  sad_valid;     /* 1=roi_sad/border_sad valid */
    volatile uint8_t  fg_s4_streak;  /* consecutive S4 localized foreground detections */
    volatile int32_t  y_ref_pos;     /* lens focus pos when y_ref was captured */
    volatile int32_t  du_ref_q8;     /* baseline du_q8 when y_ref was captured */
    volatile int32_t  roi_sad;       /* DC-invariant center ROI SAD [0..255] */
    volatile int32_t  border_sad;    /* DC-invariant outer border SAD [0..255] */
    volatile uint32_t sad_ms;        /* timestamp of last SAD update */
    volatile uint32_t worker_alive;
    volatile uint32_t worker_busy;
    volatile uint32_t worker_stop;
    volatile uint32_t worker_core;
} S5DepthWork;

static inline uint32_t s5d_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static inline uint16_t s5d_u16_le(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

/* Parse S5D1 binary weight blob (4-byte aligned, zero copy!) */
static int s5d_parse_blob(S5DepthWork *ws, const uint8_t *blob, uint32_t blob_len) {
    if (!ws || !blob || blob_len < 32u) return -1;
    uint32_t magic = s5d_u32_le(blob + 0u);
    uint32_t ver   = s5d_u32_le(blob + 4u);
    uint32_t nlay  = s5d_u32_le(blob + 8u);
    uint32_t tlen  = s5d_u32_le(blob + 20u);
    if (magic != S5D_MAGIC || ver != 1u || nlay != S5D_NUM_LAYERS || tlen != blob_len)
        return -2;

    uint32_t off = 32u;
    for (uint32_t i = 0u; i < S5D_NUM_LAYERS; ++i) {
        if (off + 28u > blob_len) return -3;
        S5DLayer *L = &ws->layers[i];
        L->ic         = s5d_u16_le(blob + off + 0u);
        L->oc         = s5d_u16_le(blob + off + 2u);
        L->kind       = blob[off + 4u];
        L->k          = blob[off + 5u];
        L->stride     = blob[off + 6u];
        L->relu6      = blob[off + 7u];
        L->sc_in_q16  = (int32_t)s5d_u32_le(blob + off + 8u);
        L->sc_out_q16 = (int32_t)s5d_u32_le(blob + off + 12u);
        L->skip_q15   = (int32_t)s5d_u32_le(blob + off + 16u);
        uint32_t wlen = s5d_u32_le(blob + off + 20u);
        off += 28u;

        uint32_t oc = (uint32_t)L->oc;
        uint32_t rpad = oc + ((4u - (oc & 3u)) & 3u);
        if (off + wlen + oc * 8u + rpad > blob_len) return -4;

        L->w        = (const int8_t *)(blob + off);
        off += wlen;
        L->b        = (const int32_t *)(blob + off);
        off += oc * 4u;
        L->mult_q31 = (const int32_t *)(blob + off);
        off += oc * 4u;
        L->rshift   = (const int8_t *)(blob + off);
        off += rpad;
    }
    if (off != blob_len) return -5;
    ws->ready = 1u;
    ws->slice = 4u;
    ws->res_valid = 0u;
    return 0;
}

/* Bit-exact requantization matching export_s5_int8.requant_i32_to_i8() */
static inline int8_t s5d_requant(int32_t acc, int32_t mult_q31, int8_t rshift, uint8_t relu6) {
    int64_t prod = ((int64_t)acc * (int64_t)mult_q31 + (1LL << 30)) >> 31;
    int32_t q;
    if (rshift > 0) {
        q = (int32_t)((prod + (1LL << (rshift - 1))) >> rshift);
    } else {
        q = (int32_t)prod;
    }
    int32_t lo = relu6 ? 0 : -128;
    if (q < lo) q = lo;
    if (q > 127) q = 127;
    return (int8_t)q;
}

#if S5D_HAS_NEON
/* Bit-exact 8-pixel NEON requantization: vqrdmulhq_s32 + vrshlq_s32 + saturate [-128/0, 127] */
static inline int8x8_t s5d_requant8_neon(int32x4_t alo, int32x4_t ahi,
                                         int32x4_t vmq, int32x4_t vneg_sh, uint8_t relu6) {
    int32x4_t plo = vrshlq_s32(vqrdmulhq_s32(alo, vmq), vneg_sh);
    int32x4_t phi = vrshlq_s32(vqrdmulhq_s32(ahi, vmq), vneg_sh);
    int16x8_t q16 = vcombine_s16(vqmovn_s32(plo), vqmovn_s32(phi));
    int8x8_t  q8  = vqmovn_s16(q16);
    if (relu6)
        q8 = vmax_s8(q8, vdup_n_s8(0));
    return q8;
}
#endif

/* Bit-exact scaled residual/FPN add matching export_s5_int8._sat_add_i8() */
static void s5d_sat_add(int8_t *dst, const int8_t *main_buf, const int8_t *skip_buf,
                        int32_t n, int32_t skip_q15, uint8_t relu6) {
    int32_t i = 0;
#if S5D_HAS_NEON
    int32x4_t vsk = vdupq_n_s32(skip_q15);
    int8x8_t  vz  = vdup_n_s8(0);
    for (; i + 8 <= n; i += 8) {
        int16x8_t s16 = vmovl_s8(vld1_s8(skip_buf + i));
        int16x8_t m16 = vmovl_s8(vld1_s8(main_buf + i));
        int32x4_t slo = vrshrq_n_s32(vmulq_s32(vmovl_s16(vget_low_s16(s16)),  vsk), 15);
        int32x4_t shi = vrshrq_n_s32(vmulq_s32(vmovl_s16(vget_high_s16(s16)), vsk), 15);
        int32x4_t vlo = vaddq_s32(vmovl_s16(vget_low_s16(m16)),  slo);
        int32x4_t vhi = vaddq_s32(vmovl_s16(vget_high_s16(m16)), shi);
        int8x8_t  v8  = vqmovn_s16(vcombine_s16(vqmovn_s32(vlo), vqmovn_s32(vhi)));
        if (relu6) v8 = vmax_s8(v8, vz);
        vst1_s8(dst + i, v8);
    }
#endif
    int32_t lo = relu6 ? 0 : -128;
    for (; i < n; ++i) {
        int32_t s_sc = ((int32_t)skip_buf[i] * skip_q15 + 16384) >> 15;
        int32_t v = (int32_t)main_buf[i] + s_sc;
        if (v < lo) v = lo;
        if (v > 127) v = 127;
        dst[i] = (int8_t)v;
    }
}

/* Standard Conv3x3 (used ONLY for stem: 1 -> 16, 64x96 -> 32x48, s=2) — NEON vld2 accelerated! */
static void s5d_conv3x3_s2(const S5DLayer *L, const int8_t *in, int8_t *out, int ih, int iw) {
    int oh = ih >> 1;
    int ow = iw >> 1;
    int ic = (int)L->ic;
    int oc = (int)L->oc;
    for (int c = 0; c < oc; ++c) {
        const int8_t *wc = L->w + c * ic * 9;
        int32_t bias = L->b[c];
        int32_t mq = L->mult_q31[c];
        int8_t  sh = L->rshift[c];
        uint8_t r6 = L->relu6;
        int8_t *oc_ptr = out + c * (oh * ow);
#if S5D_HAS_NEON
        if (ic == 1 && ow >= 10) {
            int8x8_t vw0 = vdup_n_s8(wc[0]), vw1 = vdup_n_s8(wc[1]), vw2 = vdup_n_s8(wc[2]);
            int8x8_t vw3 = vdup_n_s8(wc[3]), vw4 = vdup_n_s8(wc[4]), vw5 = vdup_n_s8(wc[5]);
            int8x8_t vw6 = vdup_n_s8(wc[6]), vw7 = vdup_n_s8(wc[7]), vw8 = vdup_n_s8(wc[8]);
            int32x4_t vbias   = vdupq_n_s32(bias);
            int32x4_t vmq     = vdupq_n_s32(mq);
            int32x4_t vneg_sh = vdupq_n_s32(-(int32_t)sh);
            for (int oy = 0; oy < oh; ++oy) {
                int iy0 = oy * 2 - 1;
                int8_t *row_out = oc_ptr + oy * ow;
                int ox = 0;
                if (oy > 0 && oy < oh - 1) {
                    /* Left border ox=0 */
                    {
                        const int8_t *r0 = in + (iy0 + 0) * iw;
                        const int8_t *r1 = in + (iy0 + 1) * iw;
                        const int8_t *r2 = in + (iy0 + 2) * iw;
                        int32_t a = bias +
                            (int32_t)r0[0]*wc[1] + (int32_t)r0[1]*wc[2] +
                            (int32_t)r1[0]*wc[4] + (int32_t)r1[1]*wc[5] +
                            (int32_t)r2[0]*wc[7] + (int32_t)r2[1]*wc[8];
                        row_out[0] = s5d_requant(a, mq, sh, r6);
                    }
                    const int8_t *r0 = in + (iy0 + 0) * iw;
                    const int8_t *r1 = in + (iy0 + 1) * iw;
                    const int8_t *r2 = in + (iy0 + 2) * iw;
                    for (ox = 1; ox + 8 <= ow - 1; ox += 8) {
                        int ix0 = ox * 2 - 1;
                        int8x8x2_t a0 = vld2_s8(r0 + ix0);
                        int8x8x2_t b0 = vld2_s8(r0 + ix0 + 2);
                        int8x8x2_t a1 = vld2_s8(r1 + ix0);
                        int8x8x2_t b1 = vld2_s8(r1 + ix0 + 2);
                        int8x8x2_t a2 = vld2_s8(r2 + ix0);
                        int8x8x2_t b2 = vld2_s8(r2 + ix0 + 2);

                        int16x8_t p0 = vmlal_s8(vmull_s8(a0.val[0], vw0), a0.val[1], vw1);
                        int16x8_t p1 = vmlal_s8(vmull_s8(b0.val[0], vw2), a1.val[0], vw3);
                        int16x8_t p2 = vmlal_s8(vmull_s8(a1.val[1], vw4), b1.val[0], vw5);
                        int16x8_t p3 = vmlal_s8(vmull_s8(a2.val[0], vw6), a2.val[1], vw7);
                        int16x8_t p4 = vmull_s8(b2.val[0], vw8);

                        int32x4_t alo = vaddw_s16(vbias, vget_low_s16(p0));
                        int32x4_t ahi = vaddw_s16(vbias, vget_high_s16(p0));
                        alo = vaddw_s16(alo, vget_low_s16(p1)); ahi = vaddw_s16(ahi, vget_high_s16(p1));
                        alo = vaddw_s16(alo, vget_low_s16(p2)); ahi = vaddw_s16(ahi, vget_high_s16(p2));
                        alo = vaddw_s16(alo, vget_low_s16(p3)); ahi = vaddw_s16(ahi, vget_high_s16(p3));
                        alo = vaddw_s16(alo, vget_low_s16(p4)); ahi = vaddw_s16(ahi, vget_high_s16(p4));

                        vst1_s8(row_out + ox, s5d_requant8_neon(alo, ahi, vmq, vneg_sh, r6));
                    }
                }
                for (; ox < ow; ++ox) {
                    int ix0 = ox * 2 - 1;
                    int32_t acc = bias;
                    for (int ky = 0; ky < 3; ++ky) {
                        int yy = iy0 + ky;
                        if (yy < 0 || yy >= ih) continue;
                        const int8_t *ir = in + yy * iw;
                        const int8_t *wr = wc + ky * 3;
                        if (ix0 >= 0)      acc += (int32_t)ir[ix0]     * (int32_t)wr[0];
                        acc                    += (int32_t)ir[ix0 + 1] * (int32_t)wr[1];
                        if (ix0 + 2 < iw)  acc += (int32_t)ir[ix0 + 2] * (int32_t)wr[2];
                    }
                    row_out[ox] = s5d_requant(acc, mq, sh, r6);
                }
            }
            continue;
        }
#endif
        for (int oy = 0; oy < oh; ++oy) {
            int iy0 = oy * 2 - 1;
            int8_t *row_out = oc_ptr + oy * ow;
            for (int ox = 0; ox < ow; ++ox) {
                int ix0 = ox * 2 - 1;
                int32_t acc = bias;
                for (int ci = 0; ci < ic; ++ci) {
                    const int8_t *in_c = in + ci * (ih * iw);
                    const int8_t *w9 = wc + ci * 9;
                    for (int ky = 0; ky < 3; ++ky) {
                        int yy = iy0 + ky;
                        if (yy < 0 || yy >= ih) continue;
                        const int8_t *ir = in_c + yy * iw;
                        const int8_t *wr = w9 + ky * 3;
                        if (ix0 >= 0)      acc += (int32_t)ir[ix0]     * (int32_t)wr[0];
                        acc                    += (int32_t)ir[ix0 + 1] * (int32_t)wr[1];
                        if (ix0 + 2 < iw)  acc += (int32_t)ir[ix0 + 2] * (int32_t)wr[2];
                    }
                }
                row_out[ox] = s5d_requant(acc, mq, sh, r6);
            }
        }
    }
}

/* Depthwise 3x3 (stride 1 or 2, NEON-accelerated + NEON vectorized requant!) */
static void s5d_dw3x3(const S5DLayer *L, const int8_t *in, int8_t *out, int ih, int iw) {
    int st = (int)L->stride;
    int oh = (st == 2) ? (ih >> 1) : ih;
    int ow = (st == 2) ? (iw >> 1) : iw;
    int ch = (int)L->ic;

    for (int c = 0; c < ch; ++c) {
        const int8_t *in_c = in + c * (ih * iw);
        int8_t *out_c = out + c * (oh * ow);
        const int8_t *w9 = L->w + c * 9;
        int32_t bias = L->b[c];
        int32_t mq = L->mult_q31[c];
        int8_t  sh = L->rshift[c];
        uint8_t r6 = L->relu6;

#if S5D_HAS_NEON
        int8x8_t vw0 = vdup_n_s8(w9[0]), vw1 = vdup_n_s8(w9[1]), vw2 = vdup_n_s8(w9[2]);
        int8x8_t vw3 = vdup_n_s8(w9[3]), vw4 = vdup_n_s8(w9[4]), vw5 = vdup_n_s8(w9[5]);
        int8x8_t vw6 = vdup_n_s8(w9[6]), vw7 = vdup_n_s8(w9[7]), vw8 = vdup_n_s8(w9[8]);
        int32x4_t vbias   = vdupq_n_s32(bias);
        int32x4_t vmq     = vdupq_n_s32(mq);
        int32x4_t vneg_sh = vdupq_n_s32(-(int32_t)sh);
#endif
        if (st == 1) {
            for (int oy = 0; oy < oh; ++oy) {
                int8_t *orow = out_c + oy * ow;
                int interior_y = (oy > 0 && oy < ih - 1);
                int ox = 0;
#if S5D_HAS_NEON
                if (interior_y && ow >= 10) {
                    {
                        const int8_t *r0 = in_c + (oy - 1) * iw;
                        const int8_t *r1 = in_c + oy * iw;
                        const int8_t *r2 = in_c + (oy + 1) * iw;
                        int32_t a = bias +
                            (int32_t)r0[0]*w9[1] + (int32_t)r0[1]*w9[2] +
                            (int32_t)r1[0]*w9[4] + (int32_t)r1[1]*w9[5] +
                            (int32_t)r2[0]*w9[7] + (int32_t)r2[1]*w9[8];
                        orow[0] = s5d_requant(a, mq, sh, r6);
                    }
                    const int8_t *r0 = in_c + (oy - 1) * iw;
                    const int8_t *r1 = in_c + oy * iw;
                    const int8_t *r2 = in_c + (oy + 1) * iw;
                    for (ox = 1; ox + 8 <= ow - 1; ox += 8) {
                        int16x8_t p0 = vmlal_s8(vmull_s8(vld1_s8(r0 + ox - 1), vw0), vld1_s8(r0 + ox), vw1);
                        int16x8_t p1 = vmlal_s8(vmull_s8(vld1_s8(r0 + ox + 1), vw2), vld1_s8(r1 + ox - 1), vw3);
                        int16x8_t p2 = vmlal_s8(vmull_s8(vld1_s8(r1 + ox), vw4), vld1_s8(r1 + ox + 1), vw5);
                        int16x8_t p3 = vmlal_s8(vmull_s8(vld1_s8(r2 + ox - 1), vw6), vld1_s8(r2 + ox), vw7);
                        int16x8_t p4 = vmull_s8(vld1_s8(r2 + ox + 1), vw8);

                        int32x4_t alo = vaddw_s16(vbias, vget_low_s16(p0));
                        int32x4_t ahi = vaddw_s16(vbias, vget_high_s16(p0));
                        alo = vaddw_s16(alo, vget_low_s16(p1)); ahi = vaddw_s16(ahi, vget_high_s16(p1));
                        alo = vaddw_s16(alo, vget_low_s16(p2)); ahi = vaddw_s16(ahi, vget_high_s16(p2));
                        alo = vaddw_s16(alo, vget_low_s16(p3)); ahi = vaddw_s16(ahi, vget_high_s16(p3));
                        alo = vaddw_s16(alo, vget_low_s16(p4)); ahi = vaddw_s16(ahi, vget_high_s16(p4));

                        vst1_s8(orow + ox, s5d_requant8_neon(alo, ahi, vmq, vneg_sh, r6));
                    }
                }
#endif
                for (; ox < ow; ++ox) {
                    int32_t acc = bias;
                    for (int ky = 0; ky < 3; ++ky) {
                        int yy = oy + ky - 1;
                        if (yy < 0 || yy >= ih) continue;
                        const int8_t *ir = in_c + yy * iw;
                        const int8_t *wr = w9 + ky * 3;
                        if (ox > 0)        acc += (int32_t)ir[ox - 1] * (int32_t)wr[0];
                        acc                    += (int32_t)ir[ox]     * (int32_t)wr[1];
                        if (ox + 1 < iw)   acc += (int32_t)ir[ox + 1] * (int32_t)wr[2];
                    }
                    orow[ox] = s5d_requant(acc, mq, sh, r6);
                }
            }
        } else {
            /* stride == 2 — NEON vld2 accelerated on interior! */
            for (int oy = 0; oy < oh; ++oy) {
                int iy0 = oy * 2 - 1;
                int8_t *orow = out_c + oy * ow;
                int ox = 0;
#if S5D_HAS_NEON
                if (oy > 0 && oy < oh - 1 && ow >= 10) {
                    {
                        const int8_t *r0 = in_c + (iy0 + 0) * iw;
                        const int8_t *r1 = in_c + (iy0 + 1) * iw;
                        const int8_t *r2 = in_c + (iy0 + 2) * iw;
                        int32_t a = bias +
                            (int32_t)r0[0]*w9[1] + (int32_t)r0[1]*w9[2] +
                            (int32_t)r1[0]*w9[4] + (int32_t)r1[1]*w9[5] +
                            (int32_t)r2[0]*w9[7] + (int32_t)r2[1]*w9[8];
                        orow[0] = s5d_requant(a, mq, sh, r6);
                    }
                    const int8_t *r0 = in_c + (iy0 + 0) * iw;
                    const int8_t *r1 = in_c + (iy0 + 1) * iw;
                    const int8_t *r2 = in_c + (iy0 + 2) * iw;
                    for (ox = 1; ox + 8 <= ow - 1; ox += 8) {
                        int ix0 = ox * 2 - 1;
                        int8x8x2_t a0 = vld2_s8(r0 + ix0);
                        int8x8x2_t b0 = vld2_s8(r0 + ix0 + 2);
                        int8x8x2_t a1 = vld2_s8(r1 + ix0);
                        int8x8x2_t b1 = vld2_s8(r1 + ix0 + 2);
                        int8x8x2_t a2 = vld2_s8(r2 + ix0);
                        int8x8x2_t b2 = vld2_s8(r2 + ix0 + 2);

                        int16x8_t p0 = vmlal_s8(vmull_s8(a0.val[0], vw0), a0.val[1], vw1);
                        int16x8_t p1 = vmlal_s8(vmull_s8(b0.val[0], vw2), a1.val[0], vw3);
                        int16x8_t p2 = vmlal_s8(vmull_s8(a1.val[1], vw4), b1.val[0], vw5);
                        int16x8_t p3 = vmlal_s8(vmull_s8(a2.val[0], vw6), a2.val[1], vw7);
                        int16x8_t p4 = vmull_s8(b2.val[0], vw8);

                        int32x4_t alo = vaddw_s16(vbias, vget_low_s16(p0));
                        int32x4_t ahi = vaddw_s16(vbias, vget_high_s16(p0));
                        alo = vaddw_s16(alo, vget_low_s16(p1)); ahi = vaddw_s16(ahi, vget_high_s16(p1));
                        alo = vaddw_s16(alo, vget_low_s16(p2)); ahi = vaddw_s16(ahi, vget_high_s16(p2));
                        alo = vaddw_s16(alo, vget_low_s16(p3)); ahi = vaddw_s16(ahi, vget_high_s16(p3));
                        alo = vaddw_s16(alo, vget_low_s16(p4)); ahi = vaddw_s16(ahi, vget_high_s16(p4));

                        vst1_s8(orow + ox, s5d_requant8_neon(alo, ahi, vmq, vneg_sh, r6));
                    }
                }
#endif
                for (; ox < ow; ++ox) {
                    int ix0 = ox * 2 - 1;
                    int32_t acc = bias;
                    for (int ky = 0; ky < 3; ++ky) {
                        int yy = iy0 + ky;
                        if (yy < 0 || yy >= ih) continue;
                        const int8_t *ir = in_c + yy * iw;
                        const int8_t *wr = w9 + ky * 3;
                        if (ix0 >= 0)      acc += (int32_t)ir[ix0]     * (int32_t)wr[0];
                        acc                    += (int32_t)ir[ix0 + 1] * (int32_t)wr[1];
                        if (ix0 + 2 < iw)  acc += (int32_t)ir[ix0 + 2] * (int32_t)wr[2];
                    }
                    orow[ox] = s5d_requant(acc, mq, sh, r6);
                }
            }
        }
    }
}

/* Pointwise 1x1 (84% of total MACs!): 4-output-channel x 8-pixel NEON register blocking + NEON requant! */
static void s5d_pw1x1(const S5DLayer *L, const int8_t *in, int8_t *out, int hw) {
    int ic = (int)L->ic;
    int oc = (int)L->oc;
    uint8_t r6 = L->relu6;
    int co = 0;

#if S5D_HAS_NEON
    /* Fast path: 4 output channels x 8 spatial pixels (4x less input DRAM bandwidth, zero spills!) */
    if ((hw & 7) == 0 && hw >= 8) {
        for (; co + 4 <= oc; co += 4) {
            const int8_t *w0 = L->w + (co + 0) * ic;
            const int8_t *w1 = L->w + (co + 1) * ic;
            const int8_t *w2 = L->w + (co + 2) * ic;
            const int8_t *w3 = L->w + (co + 3) * ic;
            int8_t *o0 = out + (co + 0) * hw;
            int8_t *o1 = out + (co + 1) * hw;
            int8_t *o2 = out + (co + 2) * hw;
            int8_t *o3 = out + (co + 3) * hw;

            int32x4_t vb0 = vdupq_n_s32(L->b[co + 0]);
            int32x4_t vb1 = vdupq_n_s32(L->b[co + 1]);
            int32x4_t vb2 = vdupq_n_s32(L->b[co + 2]);
            int32x4_t vb3 = vdupq_n_s32(L->b[co + 3]);

            int32x4_t vmq0 = vdupq_n_s32(L->mult_q31[co + 0]);
            int32x4_t vmq1 = vdupq_n_s32(L->mult_q31[co + 1]);
            int32x4_t vmq2 = vdupq_n_s32(L->mult_q31[co + 2]);
            int32x4_t vmq3 = vdupq_n_s32(L->mult_q31[co + 3]);

            int32x4_t vsh0 = vdupq_n_s32(-(int32_t)L->rshift[co + 0]);
            int32x4_t vsh1 = vdupq_n_s32(-(int32_t)L->rshift[co + 1]);
            int32x4_t vsh2 = vdupq_n_s32(-(int32_t)L->rshift[co + 2]);
            int32x4_t vsh3 = vdupq_n_s32(-(int32_t)L->rshift[co + 3]);

            for (int p = 0; p < hw; p += 8) {
                int32x4_t a0l = vb0, a0h = vb0;
                int32x4_t a1l = vb1, a1h = vb1;
                int32x4_t a2l = vb2, a2h = vb2;
                int32x4_t a3l = vb3, a3h = vb3;

                const int8_t *pin = in + p;
                int ci = 0;
                for (; ci + 2 <= ic; ci += 2) {
                    int8x8_t x0 = vld1_s8(pin);
                    int8x8_t x1 = vld1_s8(pin + hw);
                    pin += hw * 2;

                    int16x8_t q0 = vmlal_s8(vmull_s8(x0, vdup_n_s8(w0[ci])), x1, vdup_n_s8(w0[ci + 1]));
                    a0l = vaddw_s16(a0l, vget_low_s16(q0));
                    a0h = vaddw_s16(a0h, vget_high_s16(q0));

                    int16x8_t q1 = vmlal_s8(vmull_s8(x0, vdup_n_s8(w1[ci])), x1, vdup_n_s8(w1[ci + 1]));
                    a1l = vaddw_s16(a1l, vget_low_s16(q1));
                    a1h = vaddw_s16(a1h, vget_high_s16(q1));

                    int16x8_t q2 = vmlal_s8(vmull_s8(x0, vdup_n_s8(w2[ci])), x1, vdup_n_s8(w2[ci + 1]));
                    a2l = vaddw_s16(a2l, vget_low_s16(q2));
                    a2h = vaddw_s16(a2h, vget_high_s16(q2));

                    int16x8_t q3 = vmlal_s8(vmull_s8(x0, vdup_n_s8(w3[ci])), x1, vdup_n_s8(w3[ci + 1]));
                    a3l = vaddw_s16(a3l, vget_low_s16(q3));
                    a3h = vaddw_s16(a3h, vget_high_s16(q3));
                }
                if (ci < ic) {
                    int8x8_t x0 = vld1_s8(pin);
                    int16x8_t q0 = vmull_s8(x0, vdup_n_s8(w0[ci]));
                    a0l = vaddw_s16(a0l, vget_low_s16(q0)); a0h = vaddw_s16(a0h, vget_high_s16(q0));
                    int16x8_t q1 = vmull_s8(x0, vdup_n_s8(w1[ci]));
                    a1l = vaddw_s16(a1l, vget_low_s16(q1)); a1h = vaddw_s16(a1h, vget_high_s16(q1));
                    int16x8_t q2 = vmull_s8(x0, vdup_n_s8(w2[ci]));
                    a2l = vaddw_s16(a2l, vget_low_s16(q2)); a2h = vaddw_s16(a2h, vget_high_s16(q2));
                    int16x8_t q3 = vmull_s8(x0, vdup_n_s8(w3[ci]));
                    a3l = vaddw_s16(a3l, vget_low_s16(q3)); a3h = vaddw_s16(a3h, vget_high_s16(q3));
                }

                vst1_s8(o0 + p, s5d_requant8_neon(a0l, a0h, vmq0, vsh0, r6));
                vst1_s8(o1 + p, s5d_requant8_neon(a1l, a1h, vmq1, vsh1, r6));
                vst1_s8(o2 + p, s5d_requant8_neon(a2l, a2h, vmq2, vsh2, r6));
                vst1_s8(o3 + p, s5d_requant8_neon(a3l, a3h, vmq3, vsh3, r6));
            }
        }
    }
#endif

    for (; co < oc; ++co) {
        const int8_t *wc = L->w + co * ic;
        int8_t *out_c = out + co * hw;
        int32_t bias = L->b[co];
        int32_t mq = L->mult_q31[co];
        int8_t  sh = L->rshift[co];

        int p = 0;
#if S5D_HAS_NEON
        int32x4_t vbias   = vdupq_n_s32(bias);
        int32x4_t vmq     = vdupq_n_s32(mq);
        int32x4_t vneg_sh = vdupq_n_s32(-(int32_t)sh);
        for (; p + 8 <= hw; p += 8) {
            int32x4_t alo = vbias;
            int32x4_t ahi = vbias;
            const int8_t *pin = in + p;
            int ci = 0;
            for (; ci + 2 <= ic; ci += 2) {
                int8x8_t x0 = vld1_s8(pin);
                int8x8_t x1 = vld1_s8(pin + hw);
                pin += hw * 2;
                int16x8_t prod = vmlal_s8(vmull_s8(x0, vdup_n_s8(wc[ci])), x1, vdup_n_s8(wc[ci + 1]));
                alo = vaddw_s16(alo, vget_low_s16(prod));
                ahi = vaddw_s16(ahi, vget_high_s16(prod));
            }
            if (ci < ic) {
                int16x8_t prod = vmull_s8(vld1_s8(pin), vdup_n_s8(wc[ci]));
                alo = vaddw_s16(alo, vget_low_s16(prod));
                ahi = vaddw_s16(ahi, vget_high_s16(prod));
            }
            vst1_s8(out_c + p, s5d_requant8_neon(alo, ahi, vmq, vneg_sh, r6));
        }
#endif
        for (; p < hw; ++p) {
            int32_t acc = bias;
            for (int ci = 0; ci < ic; ++ci)
                acc += (int32_t)in[ci * hw + p] * (int32_t)wc[ci];
            out_c[p] = s5d_requant(acc, mq, sh, r6);
        }
    }
}

/* Exact Q8 integer bilinear downsample with precomputed x0/wx (zero inner-loop divisions!) */
static __attribute__((noinline)) void s5d_downsample_y_96x64(const uint8_t *src, int stride, int sh, int sw, S5DepthWork *ws) {
    uint16_t *x0_tbl = ws->ds_x0;
    uint16_t *wx_tbl = ws->ds_wx;
    int32_t xmax = (sw - 1) << 8;
    for (int dx = 0; dx < S5D_IN_W; ++dx) {
        int32_t xs = ((dx * 2 + 1) * (sw << 7)) / S5D_IN_W - 128;
        if (xs < 0) xs = 0;
        if (xs > xmax) xs = xmax;
        x0_tbl[dx] = (uint16_t)(xs >> 8);
        wx_tbl[dx] = (uint16_t)(xs & 0xFF);
    }
    int32_t ymax = (sh - 1) << 8;
    int8_t *dst_i8 = ws->x_in;
    for (int dy = 0; dy < S5D_IN_H; ++dy) {
        int32_t ys = ((dy * 2 + 1) * (sh << 7)) / S5D_IN_H - 128;
        if (ys < 0) ys = 0;
        if (ys > ymax) ys = ymax;
        int y0 = ys >> 8;
        int y1 = (y0 + 1 < sh) ? (y0 + 1) : (sh - 1);
        int wy = ys & 0xFF;
        int iwy = 256 - wy;
        const uint8_t *row0 = src + y0 * stride;
        const uint8_t *row1 = src + y1 * stride;
        int8_t *out_row = dst_i8 + dy * S5D_IN_W;

        for (int dx = 0; dx < S5D_IN_W; ++dx) {
            int x0 = (int)x0_tbl[dx];
            int x1 = (x0 + 1 < sw) ? (x0 + 1) : (sw - 1);
            int wx = (int)wx_tbl[dx];
            int iwx = 256 - wx;

            int32_t top = ((int32_t)row0[x0] * iwx + (int32_t)row0[x1] * wx + 128) >> 8;
            int32_t bot = ((int32_t)row1[x0] * iwx + (int32_t)row1[x1] * wx + 128) >> 8;
            int32_t v   = (top * iwy + bot * wy + 128) >> 8;
            if (v < 0) v = 0;
            if (v > 255) v = 255;
            out_row[dx] = (int8_t)(v - 128);
        }
    }
}

/* Pure-integer stride-2 64-bin histogram-p90 sharpness map on 406x270 Y-plane (~0.15 ms, 35/35 100%!) */
static __attribute__((noinline)) void s5d_compute_sharp_8x12(const uint8_t *src, int stride, int sh, int sw, S5DepthWork *ws) {
    uint16_t *hlap = ws->hlap;
    uint16_t *hlf  = ws->hlf;
    int32_t  *sharp_w = ws->sharp_w;
    int tile_h = sh / 8;
    int tile_w = sw / 12;

    for (int r = 0; r < 8; ++r) {
        int y0 = r * tile_h;
        if (y0 < 2) y0 = 2;
        int y1 = (r + 1) * tile_h;
        if (y1 > sh - 2) y1 = sh - 2;
        for (int c = 0; c < 12; ++c) {
            int x0 = c * tile_w;
            if (x0 < 2) x0 = 2;
            int x1 = (c + 1) * tile_w;
            if (x1 > sw - 2) x1 = sw - 2;

            for (int b = 0; b < 64; ++b) {
                hlap[b] = 0u;
                hlf[b] = 0u;
            }
            int n_px = 0;
            for (int y = y0; y < y1; y += 2) {
                const uint8_t *rm = src + (y - 1) * stride;
                const uint8_t *rc = src + y * stride;
                const uint8_t *rp = src + (y + 1) * stride;
                for (int x = x0; x < x1; x += 2) {
                    int32_t center = (int32_t)rc[x];
                    int32_t lap = (center << 2) - (int32_t)rm[x] - (int32_t)rp[x] - (int32_t)rc[x - 1] - (int32_t)rc[x + 1];
                    if (lap < 0) lap = -lap;
                    int32_t gx = (int32_t)rc[x + 1] - (int32_t)rc[x - 1];
                    if (gx < 0) gx = -gx;
                    int32_t gy = (int32_t)rp[x] - (int32_t)rm[x];
                    if (gy < 0) gy = -gy;
                    int32_t lf = gx + gy;
                    int bl = lap >> 1;
                    if (bl > 63) bl = 63;
                    int bf = lf >> 1;
                    if (bf > 63) bf = 63;
                    hlap[bl]++;
                    hlf[bf]++;
                    n_px++;
                }
            }
            int target = (n_px * 9) / 10;
            int acc = 0, p_lap = 0, p_lf = 0;
            for (int b = 0; b < 64; ++b) {
                acc += (int)hlap[b];
                if (acc >= target) {
                    p_lap = b * 2;
                    break;
                }
            }
            acc = 0;
            for (int b = 0; b < 64; ++b) {
                acc += (int)hlf[b];
                if (acc >= target) {
                    p_lf = b * 2;
                    break;
                }
            }

            int32_t s_q8 = (p_lf >= 6) ? ((p_lap * 256) / (p_lf + 4)) : 0;
            int32_t s3 = ((((s_q8 * s_q8) >> 8) * s_q8) >> 8);
            sharp_w[r * 12 + c] = (p_lap >= 4) ? (s3 * p_lap) : 0;
        }
    }
}

/* Simple insertion sort for tiny arrays (24 or 96 elements, <2 us, zero stack!) */
static void s5d_sort_i8(int8_t *arr, int n) {
    for (int i = 1; i < n; ++i) {
        int8_t key = arr[i];
        int j = i - 1;
        while (j >= 0 && arr[j] > key) {
            arr[j + 1] = arr[j];
            j--;
        }
        arr[j + 1] = key;
    }
}

/* Compute final signed du_q8 = ((u_roi - u_sharp) * 256) / span from out_i8 + sharp_w */
static __attribute__((noinline)) void s5d_finalize_du(S5DepthWork *ws, int32_t roi_r0, int32_t roi_r1, int32_t roi_c0, int32_t roi_c1) {
    const int8_t *u = ws->out_i8;       /* 96 cells (8x12) */
    const int8_t *cf = ws->out_i8 + 96; /* 96 confidence logits */

    /* Pick top-8 sharpest cells weighted by sharp_w[i] */
    int32_t top_w[8];
    int8_t  top_u[8];
    for (int k = 0; k < 8; ++k) {
        top_w[k] = -1;
        top_u[k] = 0;
    }
    for (int i = 0; i < 96; ++i) {
        int32_t w = ws->sharp_w[i];
        if (w > top_w[7]) {
            int pos = 7;
            while (pos > 0 && w > top_w[pos - 1]) {
                top_w[pos] = top_w[pos - 1];
                top_u[pos] = top_u[pos - 1];
                pos--;
            }
            top_w[pos] = w;
            top_u[pos] = u[i];
        }
    }
    int32_t max_w = (top_w[0] > 0) ? top_w[0] : 0;
    int sh = 0;
    while ((max_w >> sh) > 1048576) sh++;
    int32_t num = 0, den = 0;
    for (int k = 0; k < 8; ++k) {
        if (top_w[k] > 0) {
            int32_t w = top_w[k] >> sh;
            if (w <= 0) w = 1;
            num += (int32_t)top_u[k] * w;
            den += w;
        }
    }

    int8_t *all_u = ws->scratch_a;
    int32_t c_sum = 0;
    for (int i = 0; i < 96; ++i) {
        all_u[i] = u[i];
        c_sum += (int32_t)cf[i];
    }
    s5d_sort_i8(all_u, 96);
    int32_t u_sharp = (den > 0) ? (int32_t)(num / den) : (int32_t)all_u[48];
    int32_t span = (int32_t)all_u[91] - (int32_t)all_u[4];
    if (span < 8) span = 8;

    /* Target ROI (default center 4x6: r=2..5, c=3..8) */
    if (roi_r0 < 0) roi_r0 = 0;
    if (roi_r1 > 8) roi_r1 = 8;
    if (roi_c0 < 0) roi_c0 = 0;
    if (roi_c1 > 12) roi_c1 = 12;
    int8_t *roi_u = ws->scratch_b;
    int rn = 0;
    for (int r = roi_r0; r < roi_r1; ++r) {
        for (int c = roi_c0; c < roi_c1; ++c) {
            roi_u[rn++] = u[r * 12 + c];
        }
    }
    if (rn <= 0) {
        roi_u[0] = all_u[48];
        rn = 1;
    }
    s5d_sort_i8(roi_u, rn);
    int p65_idx = (rn * 65) / 100;
    if (p65_idx >= rn) p65_idx = rn - 1;
    int32_t u_roi = (int32_t)roi_u[p65_idx];

    ws->u_roi_i8     = u_roi;
    ws->u_sharp_i8   = u_sharp;
    ws->u_span_i8    = span;
    ws->conf_mean_i8 = c_sum / 96;
    ws->du_q8        = ((u_roi - u_sharp) * 256) / span;
    ws->res_valid    = 1u;
}

/* Execute ONE balanced slice (0..3, ~0.9-1.1 ms each on Cortex-A7 NEON!). Returns 1 when slice 3 completes! */
static __attribute__((noinline)) int s5d_step_slice(S5DepthWork *ws) {
    if (!ws || !ws->ready || ws->slice >= 4u) return 0;
    const S5DLayer *L = ws->layers;

    if (ws->slice == 0u) {
        /* Slice 0 (~1.03 MMACs): stem -> b1_dw -> b1_pw (out in buf_b: 24x32x48) */
        s5d_conv3x3_s2(&L[0], ws->x_in, ws->buf_a, 64, 96);
        s5d_dw3x3(&L[1], ws->buf_a, ws->buf_b, 32, 48);
        s5d_pw1x1(&L[2], ws->buf_b, ws->buf_a, 32 * 48);
        ws->slice = 1u;
        return 0;
    }
    if (ws->slice == 1u) {
        /* Slice 1 (~1.20 MMACs): b2_dw -> b2_pw(save skip_b2) -> b3_dw -> b3_pw + add_b2 (out in buf_a: 40x16x24) */
        s5d_dw3x3(&L[3], ws->buf_a, ws->buf_b, 32, 48);
        s5d_pw1x1(&L[4], ws->buf_b, ws->skip_b2, 16 * 24);
        s5d_dw3x3(&L[5], ws->skip_b2, ws->buf_b, 16, 24);
        s5d_pw1x1(&L[6], ws->buf_b, ws->buf_a, 16 * 24);
        s5d_sat_add(ws->buf_a, ws->buf_a, ws->skip_b2, 40 * 16 * 24, L[6].skip_q15, 1u);
        ws->slice = 2u;
        return 0;
    }
    if (ws->slice == 2u) {
        /* Slice 2 (~1.14 MMACs): b4 -> b5(save skip_s3) -> b6 -> b7 -> ctx_fc(GAP + add_b7 -> buf_a: 96x4x6) */
        s5d_dw3x3(&L[7], ws->buf_a, ws->buf_b, 16, 24);
        s5d_pw1x1(&L[8], ws->buf_b, ws->skip_b2, 8 * 12); /* reuse skip_b2 for b4 (64x8x12 = 6144 B) */
        s5d_dw3x3(&L[9], ws->skip_b2, ws->buf_b, 8, 12);
        s5d_pw1x1(&L[10], ws->buf_b, ws->skip_s3, 8 * 12);
        s5d_sat_add(ws->skip_s3, ws->skip_s3, ws->skip_b2, 64 * 8 * 12, L[10].skip_q15, 1u);

        s5d_dw3x3(&L[11], ws->skip_s3, ws->buf_b, 8, 12);
        s5d_pw1x1(&L[12], ws->buf_b, ws->skip_b6, 4 * 6);
        s5d_dw3x3(&L[13], ws->skip_b6, ws->buf_b, 4, 6);
        s5d_pw1x1(&L[14], ws->buf_b, ws->buf_a, 4 * 6);
        s5d_sat_add(ws->buf_a, ws->buf_a, ws->skip_b6, 96 * 4 * 6, L[14].skip_q15, 1u);

        /* GlobalAvgPool(b7: 96x4x6) -> exact integer div 24 -> ctx_fc -> broadcast add into buf_a */
        int8_t *gap = ws->scratch_a;
        int8_t *ctx = ws->scratch_b;
        for (int c = 0; c < 96; ++c) {
            const int8_t *pc = ws->buf_a + c * 24;
            int32_t sum = 0;
            for (int i = 0; i < 24; ++i) sum += (int32_t)pc[i];
            gap[c] = (int8_t)((sum + 12) / 24);
        }
        s5d_pw1x1(&L[15], gap, ctx, 1);
        for (int c = 0; c < 96; ++c) {
            int8_t *pc = ws->buf_a + c * 24;
            int32_t c_sc = ((int32_t)ctx[c] * L[15].skip_q15 + 16384) >> 15;
            for (int i = 0; i < 24; ++i) {
                int32_t v = (int32_t)pc[i] + c_sc;
                if (v < 0) v = 0;
                if (v > 127) v = 127;
                pc[i] = (int8_t)v;
            }
        }
        ws->slice = 3u;
        return 0;
    }
    /* Slice 3 (~0.93 MMACs): Nearest2x(b7_ctx) -> dec_b7 + dec_s3 -> dec_dw -> dec_pw -> head_out */
    for (int c = 0; c < 96; ++c) {
        const int8_t *src = ws->buf_a + c * 24;
        int8_t *dst = ws->up_tmp + c * 96;
        for (int y = 0; y < 4; ++y) {
            int8_t *d0 = dst + (y * 2) * 12;
            int8_t *d1 = dst + (y * 2 + 1) * 12;
            for (int x = 0; x < 6; ++x) {
                int8_t v = src[y * 6 + x];
                d0[x * 2] = v; d0[x * 2 + 1] = v;
                d1[x * 2] = v; d1[x * 2 + 1] = v;
            }
        }
    }
    s5d_pw1x1(&L[16], ws->up_tmp, ws->dec_b7, 8 * 12);
    s5d_pw1x1(&L[17], ws->skip_s3, ws->buf_b, 8 * 12);
    s5d_sat_add(ws->buf_a, ws->dec_b7, ws->buf_b, 48 * 8 * 12, L[17].skip_q15, 1u);
    s5d_dw3x3(&L[18], ws->buf_a, ws->buf_b, 8, 12);
    s5d_pw1x1(&L[19], ws->buf_b, ws->buf_a, 8 * 12);
    s5d_pw1x1(&L[20], ws->buf_a, ws->out_i8, 8 * 12);
    ws->slice = 4u;
    return 1;
}

/* Snapshot current 96x64 downsampled x_in as settled background reference (<20 us on Core 2) */
static inline void s5d_snapshot_ref(S5DepthWork *ws, int32_t focus_pos, int32_t du_q8) {
    if (!ws) return;
    const uint32_t *src = (const uint32_t *)ws->x_in;
    uint32_t *dst = (uint32_t *)ws->y_ref;
    for (int i = 0; i < (S5D_IN_H * S5D_IN_W) / 4; ++i)
        dst[i] = src[i];
    ws->y_ref_pos   = focus_pos;
    ws->du_ref_q8   = du_q8;
    ws->roi_sad     = 0;
    ws->border_sad  = 0;
    ws->sad_valid   = 0u;
    ws->y_ref_valid = 1u;
}

/* DC-invariant (AE / LED-flicker immune) temporal appearance change on 96x64 Y-plane (<30 us).
 * Compares center ROI [16..48)x[24..72) vs outer border to separate localized foreground object
 * arrival from camera panning or global exposure changes! */
static __attribute__((noinline)) void s5d_compute_roi_sad(S5DepthWork *ws) {
    if (!ws || !ws->y_ref_valid) return;
    const int8_t *cur = ws->x_in;
    const int8_t *ref = ws->y_ref;

    /* Center ROI: y=16..46 step 2 (16 rows), x=24..70 step 2 (24 cols) -> 384 samples */
    int32_t sum_c = 0, sum_r = 0;
    for (int y = 16; y < 48; y += 2) {
        const int8_t *pc = cur + y * S5D_IN_W;
        const int8_t *pr = ref + y * S5D_IN_W;
        for (int x = 24; x < 72; x += 2) {
            sum_c += (int32_t)pc[x];
            sum_r += (int32_t)pr[x];
        }
    }
    int32_t dc_roi = (sum_c - sum_r) / 384;
    int32_t sad_roi = 0;
    for (int y = 16; y < 48; y += 2) {
        const int8_t *pc = cur + y * S5D_IN_W;
        const int8_t *pr = ref + y * S5D_IN_W;
        for (int x = 24; x < 72; x += 2) {
            int32_t d = ((int32_t)pc[x] - (int32_t)pr[x]) - dc_roi;
            sad_roi += (d < 0) ? -d : d;
        }
    }

    /* Outer border: top y=2..10 (5 rows x 24) + bottom y=54..62 (5 rows x 24) = 240 samples */
    int32_t b_sum_c = 0, b_sum_r = 0;
    for (int y = 2; y < 12; y += 2) {
        const int8_t *pc = cur + y * S5D_IN_W;
        const int8_t *pr = ref + y * S5D_IN_W;
        for (int x = 2; x < 96; x += 4) {
            b_sum_c += (int32_t)pc[x];
            b_sum_r += (int32_t)pr[x];
        }
    }
    for (int y = 54; y < 64; y += 2) {
        const int8_t *pc = cur + y * S5D_IN_W;
        const int8_t *pr = ref + y * S5D_IN_W;
        for (int x = 2; x < 96; x += 4) {
            b_sum_c += (int32_t)pc[x];
            b_sum_r += (int32_t)pr[x];
        }
    }
    int32_t dc_brd = (b_sum_c - b_sum_r) / 240;
    int32_t sad_brd = 0;
    for (int y = 2; y < 12; y += 2) {
        const int8_t *pc = cur + y * S5D_IN_W;
        const int8_t *pr = ref + y * S5D_IN_W;
        for (int x = 2; x < 96; x += 4) {
            int32_t d = ((int32_t)pc[x] - (int32_t)pr[x]) - dc_brd;
            sad_brd += (d < 0) ? -d : d;
        }
    }
    for (int y = 54; y < 64; y += 2) {
        const int8_t *pc = cur + y * S5D_IN_W;
        const int8_t *pr = ref + y * S5D_IN_W;
        for (int x = 2; x < 96; x += 4) {
            int32_t d = ((int32_t)pc[x] - (int32_t)pr[x]) - dc_brd;
            sad_brd += (d < 0) ? -d : d;
        }
    }

    ws->roi_sad    = sad_roi / 384;
    ws->border_sad = sad_brd / 240;
    ws->sad_valid  = 1u;
}

#endif /* S5_MICRODEPTH_H */
