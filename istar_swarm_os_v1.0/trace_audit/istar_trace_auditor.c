/*
 * KR-HQM + I*-Mesh Multi-GB/s Out-of-Order Multi-Agent Execution Trace Auditor
 * ============================================================================
 * Fuses:
 *   - Track 3 KR-HQM v0.9: AVX-512 + Spin(4) = I* x I* fast-rejector +
 *     associative Dyck-2 stack-merge monoid with online out-of-order interval merging
 *   - Hardened I*-Mesh v1.0: Axis-disjoint (I*)^8 non-Abelian holonomy via
 *     Track 1 constant-time AVX-512 VBMI (zero secret-indexed loads) +
 *     native C SipHash-2-4-128 keyed binding +
 *     LPS 5-adic Bruhat-Tits provenance (a == 1 mod 4, exact norm N(Q)=5^L,
 *     and exact parent backward-walk verification).
 *
 * Corpus: 64 MiB (64 x 1 MiB shards), each shard = 256 frames of 4096 bytes
 *         (4032 bytes nested JSON-RPC tool invocations + 64 bytes hardened I*-Mesh checkpoint).
 *
 * Build:
 *   gcc -O3 -march=native -Wall -Wextra -Werror -I/tmp/istar_v09_track1 \
 *       istar_trace_auditor.c -o istar_trace_auditor
 */

#define _GNU_SOURCE
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <immintrin.h>
#include "istar_tables.h"

/* ============================================================================
 * Constants & Layout
 * ============================================================================ */
#define NUM_SHARDS         64U
#define SHARD_SIZE         (1024U * 1024U)          /* 1 MiB */
#define TOTAL_CORPUS_SIZE  (NUM_SHARDS * SHARD_SIZE)/* 64 MiB */
#define FRAME_SIZE         4096U
#define JSON_PAYLOAD_SIZE  4032U                    /* 63 * 64B AVX-512 vectors */
#define CKPT_SIZE          64U
#define FRAMES_PER_SHARD   (SHARD_SIZE / FRAME_SIZE)/* 256 */
#define TOTAL_CKPTS        (NUM_SHARDS * FRAMES_PER_SHARD) /* 16,384 */
#define CKPT_MAGIC         0x49535452U              /* "ISTR" */
#define Q5_WINDOW_MAX      12U

/* Track 3 verified Spin(4) = I* x I* generators (orders: G1=(10,10), G2=(6,5), lcm=30) */
#define ISTAR_G1_L         76U
#define ISTAR_G1_R         77U
#define ISTAR_G1_INV_L     87U
#define ISTAR_G1_INV_R     86U
#define ISTAR_G2_L         100U
#define ISTAR_G2_R         22U
#define ISTAR_G2_INV_L     119U
#define ISTAR_G2_INV_R     33U

/* Error bitmask flags */
#define ERR_NONE           0x00U
#define ERR_SPIN4          0x01U
#define ERR_STACK_MERGE    0x02U
#define ERR_HOLONOMY       0x04U
#define ERR_Q5_LPS_MOD4    0x08U
#define ERR_Q5_NORM_DEPTH  0x10U
#define ERR_Q5_PARENT_WALK 0x20U
#define ERR_SIPHASH        0x40U
#define ERR_MAGIC          0x80U

/* Verified 6 Sylow-5 C10 axes in I* (0/1920 cross-axis commutations) */
static const uint8_t SYLOW5_AXES[6][8] = {
    {25, 30, 34, 45, 76, 87, 91, 96},
    {24, 31, 35, 44, 77, 86, 90, 97},
    {23, 32, 36, 43, 78, 85, 89, 98},
    {22, 33, 37, 42, 79, 84, 88, 99},
    {27, 28, 38, 41, 80, 83, 93, 94},
    {26, 29, 39, 40, 81, 82, 92, 95}
};

/* Exact powers of 5 up to 5^12 = 244,140,625 */
static const int64_t POW5[13] = {
    1LL, 5LL, 25LL, 125LL, 625LL, 3125LL, 15625LL,
    78125LL, 390625LL, 1953125LL, 9765625LL, 48828125LL, 244140625LL
};

/* Secret 128-bit SipHash-2-4-128 key */
static const uint64_t AUDIT_KEY0 = 0x0706050403020100ULL;
static const uint64_t AUDIT_KEY1 = 0x0F0E0D0C0B0A0908ULL;

/* ============================================================================
 * 64-Byte Hardened I*-Mesh Provenance Checkpoint
 * ============================================================================ */
typedef struct __attribute__((packed, aligned(64))) {
    uint32_t magic;       /*  4B: 0x49535452 ("ISTR") */
    uint16_t shard_id;    /*  2B: 0..63 */
    uint16_t ckpt_idx;    /*  2B: 0..255 */
    uint32_t epoch;       /*  4B: causal epoch */
    uint16_t cap_flags;   /*  2B: capability bitmask */
    uint8_t  q5_depth;    /*  1B: 5-adic depth L in [1..12] */
    uint8_t  q5_gen_idx;  /*  1B: LPS generator index 0..5 */
    uint64_t step_gen;    /*  8B: axis-disjoint (I*)^8 tool-call generator */
    uint64_t holonomy8;   /*  8B: running (I*)^8 holonomy in shard */
    int32_t  q5[4];       /* 16B: LPS 5-adic Bruhat-Tits coordinate (w,x,y,z) */
    uint64_t mac0;        /*  8B: SipHash-2-4-128 lo */
    uint64_t mac1;        /*  8B: SipHash-2-4-128 hi */
} istar_ckpt_t;

_Static_assert(sizeof(istar_ckpt_t) == 64, "istar_ckpt_t must be exactly 64 bytes");

/* ============================================================================
 * Timing & PRNG Utilities
 * ============================================================================ */
static inline double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

/* ============================================================================
 * Native C SipHash-2-4-128 (Aumasson & Bernstein)
 * ============================================================================ */
#define ROTL64(x, b) (uint64_t)(((x) << (b)) | ((x) >> (64 - (b))))

#define SIPROUND            \
    do {                    \
        v0 += v1;           \
        v1 = ROTL64(v1, 13);\
        v1 ^= v0;           \
        v0 = ROTL64(v0, 32);\
        v2 += v3;           \
        v3 = ROTL64(v3, 16);\
        v3 ^= v2;           \
        v0 += v3;           \
        v3 = ROTL64(v3, 21);\
        v3 ^= v0;           \
        v2 += v1;           \
        v1 = ROTL64(v1, 17);\
        v1 ^= v2;           \
        v2 = ROTL64(v2, 32);\
    } while (0)

/* Computes 128-bit SipHash-2-4 over the first 48 bytes (6 x uint64_t) of istar_ckpt_t */
static inline void siphash24_128_ckpt(const istar_ckpt_t *c, uint64_t k0, uint64_t k1,
                                      uint64_t *out0, uint64_t *out1) {
    uint64_t v0 = 0x736f6d6570736575ULL ^ k0;
    uint64_t v1 = 0x646f72616e646f6dULL ^ k1 ^ 0xeeULL; /* 128-bit mode */
    uint64_t v2 = 0x6c7967656e657261ULL ^ k0;
    uint64_t v3 = 0x7465646279746573ULL ^ k1;

    const uint64_t *w = (const uint64_t *)c;
    for (int i = 0; i < 6; i++) {
        uint64_t m = w[i];
        v3 ^= m;
        SIPROUND;
        SIPROUND;
        v0 ^= m;
    }

    /* Final length byte: 48 bytes = 0x30 */
    uint64_t b = 48ULL << 56;
    v3 ^= b;
    SIPROUND;
    SIPROUND;
    v0 ^= b;

    /* Finalization for 128-bit output: first 64-bit word */
    v2 ^= 0xeeULL;
    SIPROUND; SIPROUND; SIPROUND; SIPROUND;
    *out0 = v0 ^ v1 ^ v2 ^ v3;

    /* Second 64-bit word */
    v1 ^= 0xddULL;
    SIPROUND; SIPROUND; SIPROUND; SIPROUND;
    *out1 = v0 ^ v1 ^ v2 ^ v3;
}

/* ============================================================================
 * LPS 5-Adic Bruhat-Tits Quaternion Algebra (p = 5)
 * Generators: S_5 = { 1 +- 2i, 1 +- 2j, 1 +- 2k }, all with w == 1 (mod 4)
 * ============================================================================ */
typedef struct {
    int32_t w, x, y, z;
} q5_t;

static inline q5_t q5_mul_lps(q5_t q, uint8_t gen_idx) {
    q5_t r;
    switch (gen_idx % 6U) {
        case 0: /* 1 + 2i */
            r.w = q.w - 2 * q.x; r.x = q.x + 2 * q.w;
            r.y = q.y + 2 * q.z; r.z = q.z - 2 * q.y;
            break;
        case 1: /* 1 - 2i */
            r.w = q.w + 2 * q.x; r.x = q.x - 2 * q.w;
            r.y = q.y - 2 * q.z; r.z = q.z + 2 * q.y;
            break;
        case 2: /* 1 + 2j */
            r.w = q.w - 2 * q.y; r.x = q.x - 2 * q.z;
            r.y = q.y + 2 * q.w; r.z = q.z + 2 * q.x;
            break;
        case 3: /* 1 - 2j */
            r.w = q.w + 2 * q.y; r.x = q.x + 2 * q.z;
            r.y = q.y - 2 * q.w; r.z = q.z - 2 * q.x;
            break;
        case 4: /* 1 + 2k */
            r.w = q.w - 2 * q.z; r.x = q.x + 2 * q.y;
            r.y = q.y - 2 * q.x; r.z = q.z + 2 * q.w;
            break;
        default: /* 1 - 2k */
            r.w = q.w + 2 * q.z; r.x = q.x - 2 * q.y;
            r.y = q.y + 2 * q.x; r.z = q.z - 2 * q.w;
            break;
    }
    return r;
}

/* Exact parent backward-walk: multiply q on right by conj(g) and check == 5 * parent */
static inline int q5_verify_parent_walk(q5_t q, q5_t parent, uint8_t gen_idx) {
    /* conj(1 + 2i) = 1 - 2i, i.e., gen_idx ^ 1 */
    q5_t prod = q5_mul_lps(q, gen_idx ^ 1U);
    return (prod.w == 5 * parent.w) &&
           (prod.x == 5 * parent.x) &&
           (prod.y == 5 * parent.y) &&
           (prod.z == 5 * parent.z);
}

static inline uint32_t q5_verify_full(q5_t q, q5_t parent, uint8_t expected_depth, uint8_t gen_idx) {
    uint32_t err = ERR_NONE;
    /* 1. LPS canonical a == 1 (mod 4) and even imaginary coordinates */
    if (((q.w & 3) != 1) || ((q.x & 1) != 0) || ((q.y & 1) != 0) || ((q.z & 1) != 0)) {
        err |= ERR_Q5_LPS_MOD4;
    }
    /* 2. Exact 5-adic norm N(Q) == 5^L */
    int64_t norm = (int64_t)q.w * q.w + (int64_t)q.x * q.x +
                   (int64_t)q.y * q.y + (int64_t)q.z * q.z;
    if (expected_depth == 0 || expected_depth > Q5_WINDOW_MAX || norm != POW5[expected_depth]) {
        err |= ERR_Q5_NORM_DEPTH;
    }
    /* 3. Exact parent backward-walk */
    if (!q5_verify_parent_walk(q, parent, gen_idx)) {
        err |= ERR_Q5_PARENT_WALK;
    }
    return err;
}

/* ============================================================================
 * Track 1 Constant-Time AVX-512 VBMI (I*)^8 Engine (Zero Secret Loads)
 * ============================================================================ */
typedef struct {
    __m512i w0_lo, w0_hi, w1_lo, w1_hi;
    __m512i x0_lo, x0_hi, x1_lo, x1_hi;
    __m512i y0_lo, y0_hi, y1_lo, y1_hi;
    __m512i z0_lo, z0_hi, z1_lo, z1_hi;
    __m512i rev0, rev1, rev2, rev3;
} istar_ct_ctx_t;

static void istar_ct_init(istar_ct_ctx_t *ctx) {
    ctx->w0_lo = _mm512_load_si512(ISTAR_W0);      ctx->w0_hi = _mm512_load_si512(ISTAR_W0 + 64);
    ctx->w1_lo = _mm512_load_si512(ISTAR_W1);      ctx->w1_hi = _mm512_load_si512(ISTAR_W1 + 64);
    ctx->x0_lo = _mm512_load_si512(ISTAR_X0);      ctx->x0_hi = _mm512_load_si512(ISTAR_X0 + 64);
    ctx->x1_lo = _mm512_load_si512(ISTAR_X1);      ctx->x1_hi = _mm512_load_si512(ISTAR_X1 + 64);
    ctx->y0_lo = _mm512_load_si512(ISTAR_Y0);      ctx->y0_hi = _mm512_load_si512(ISTAR_Y0 + 64);
    ctx->y1_lo = _mm512_load_si512(ISTAR_Y1);      ctx->y1_hi = _mm512_load_si512(ISTAR_Y1 + 64);
    ctx->z0_lo = _mm512_load_si512(ISTAR_Z0);      ctx->z0_hi = _mm512_load_si512(ISTAR_Z0 + 64);
    ctx->z1_lo = _mm512_load_si512(ISTAR_Z1);      ctx->z1_hi = _mm512_load_si512(ISTAR_Z1 + 64);
    ctx->rev0  = _mm512_load_si512(ISTAR_HASH_REV);
    ctx->rev1  = _mm512_load_si512(ISTAR_HASH_REV + 64);
    ctx->rev2  = _mm512_load_si512(ISTAR_HASH_REV + 128);
    ctx->rev3  = _mm512_load_si512(ISTAR_HASH_REV + 192);
}

static inline __m512i mul5_512(__m512i x) {
    return _mm512_add_epi16(_mm512_slli_epi16(x, 2), x);
}

/* 32-lane (= 4 concurrent 8-lane checkpoints) constant-time algebraic I* mul */
static inline __m256i istar_mul32_ct(const istar_ct_ctx_t *ctx, __m256i a32, __m256i b32) {
    __m256i mask7 = _mm256_set1_epi8(127);
    a32 = _mm256_and_si256(a32, mask7);
    b32 = _mm256_and_si256(b32, mask7);
    __m512i ab = _mm512_inserti64x4(_mm512_castsi256_si512(a32), b32, 1);

    __m512i w0_ab = _mm512_permutex2var_epi8(ctx->w0_lo, ab, ctx->w0_hi);
    __m512i w1_ab = _mm512_permutex2var_epi8(ctx->w1_lo, ab, ctx->w1_hi);
    __m512i x0_ab = _mm512_permutex2var_epi8(ctx->x0_lo, ab, ctx->x0_hi);
    __m512i x1_ab = _mm512_permutex2var_epi8(ctx->x1_lo, ab, ctx->x1_hi);
    __m512i y0_ab = _mm512_permutex2var_epi8(ctx->y0_lo, ab, ctx->y0_hi);
    __m512i y1_ab = _mm512_permutex2var_epi8(ctx->y1_lo, ab, ctx->y1_hi);
    __m512i z0_ab = _mm512_permutex2var_epi8(ctx->z0_lo, ab, ctx->z0_hi);
    __m512i z1_ab = _mm512_permutex2var_epi8(ctx->z1_lo, ab, ctx->z1_hi);

    #define U32(v, va, vb) \
        __m512i va = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(v)); \
        __m512i vb = _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(v, 1));
    U32(w0_ab, aw0, bw0); U32(w1_ab, aw1, bw1);
    U32(x0_ab, ax0, bx0); U32(x1_ab, ax1, bx1);
    U32(y0_ab, ay0, by0); U32(y1_ab, ay1, by1);
    U32(z0_ab, az0, bz0); U32(z1_ab, az1, bz1);
    #undef U32

    #define M(p,q) _mm512_mullo_epi16((p),(q))
    #define A(p,q) _mm512_add_epi16((p),(q))
    #define S(p,q) _mm512_sub_epi16((p),(q))
    __m512i rw0 = _mm512_srai_epi16(A(S(S(S(M(aw0,bw0), M(ax0,bx0)), M(ay0,by0)), M(az0,bz0)),
                                      mul5_512(S(S(S(M(aw1,bw1), M(ax1,bx1)), M(ay1,by1)), M(az1,bz1)))), 2);
    __m512i rw1 = _mm512_srai_epi16(S(S(S(A(M(aw0,bw1), M(aw1,bw0)), A(M(ax0,bx1), M(ax1,bx0))),
                                        A(M(ay0,by1), M(ay1,by0))), A(M(az0,bz1), M(az1,bz0))), 2);
    __m512i rx0 = _mm512_srai_epi16(A(S(A(A(M(aw0,bx0), M(ax0,bw0)), M(ay0,bz0)), M(az0,by0)),
                                      mul5_512(S(A(A(M(aw1,bx1), M(ax1,bw1)), M(ay1,bz1)), M(az1,by1)))), 2);
    __m512i rx1 = _mm512_srai_epi16(S(A(A(A(M(aw0,bx1), M(aw1,bx0)), A(M(ax0,bw1), M(ax1,bw0))),
                                        A(M(ay0,bz1), M(ay1,bz0))), A(M(az0,by1), M(az1,by0))), 2);
    __m512i ry0 = _mm512_srai_epi16(A(A(A(S(M(aw0,by0), M(ax0,bz0)), M(ay0,bw0)), M(az0,bx0)),
                                      mul5_512(A(A(S(M(aw1,by1), M(ax1,bz1)), M(ay1,bw1)), M(az1,bx1)))), 2);
    __m512i ry1 = _mm512_srai_epi16(A(A(S(A(M(aw0,by1), M(aw1,by0)), A(M(ax0,bz1), M(ax1,bz0))),
                                        A(M(ay0,bw1), M(ay1,bw0))), A(M(az0,bx1), M(az1,bx0))), 2);
    __m512i rz0 = _mm512_srai_epi16(A(A(S(A(M(aw0,bz0), M(ax0,by0)), M(ay0,bx0)), M(az0,bw0)),
                                      mul5_512(A(S(A(M(aw1,bz1), M(ax1,by1)), M(ay1,bx1)), M(az1,bw1)))), 2);
    __m512i rz1 = _mm512_srai_epi16(A(S(A(A(M(aw0,bz1), M(aw1,bz0)), A(M(ax0,by1), M(ax1,by0))),
                                        A(M(ay0,bx1), M(ay1,bx0))), A(M(az0,bw1), M(az1,bw0))), 2);
    #undef M
    #undef A
    #undef S

    __m512i h = _mm512_mullo_epi16(rw0, _mm512_set1_epi16(ISTAR_HASH_W[0]));
    h = _mm512_add_epi16(h, _mm512_mullo_epi16(rw1, _mm512_set1_epi16(ISTAR_HASH_W[1])));
    h = _mm512_add_epi16(h, _mm512_mullo_epi16(rx0, _mm512_set1_epi16(ISTAR_HASH_W[2])));
    h = _mm512_add_epi16(h, _mm512_mullo_epi16(rx1, _mm512_set1_epi16(ISTAR_HASH_W[3])));
    h = _mm512_add_epi16(h, _mm512_mullo_epi16(ry0, _mm512_set1_epi16(ISTAR_HASH_W[4])));
    h = _mm512_add_epi16(h, _mm512_mullo_epi16(ry1, _mm512_set1_epi16(ISTAR_HASH_W[5])));
    h = _mm512_add_epi16(h, _mm512_mullo_epi16(rz0, _mm512_set1_epi16(ISTAR_HASH_W[6])));
    h = _mm512_add_epi16(h, _mm512_mullo_epi16(rz1, _mm512_set1_epi16(ISTAR_HASH_W[7])));
    __m256i h8 = _mm512_cvtepi16_epi8(h);
    __m512i h512 = _mm512_castsi256_si512(h8);

    __m512i lo_res = _mm512_permutex2var_epi8(ctx->rev0, h512, ctx->rev1);
    __m512i hi_res = _mm512_permutex2var_epi8(ctx->rev2, h512, ctx->rev3);
    __mmask64 hi_bit = _mm512_test_epi8_mask(h512, _mm512_set1_epi8((char)0x80));
    __m256i prod = _mm512_castsi512_si256(_mm512_mask_mov_epi8(lo_res, hi_bit, hi_res));

    __mmask32 a_trap = _mm256_cmpgt_epi8_mask(a32, _mm256_set1_epi8(119));
    __mmask32 b_trap = _mm256_cmpgt_epi8_mask(b32, _mm256_set1_epi8(119));
    __m256i res = _mm256_mask_mov_epi8(prod, b_trap, b32);
    return _mm256_mask_mov_epi8(res, a_trap, a32);
}

static inline uint64_t istar_mul8_ct(const istar_ct_ctx_t *ctx, uint64_t a, uint64_t b) {
    __m256i va = _mm256_castsi128_si256(_mm_cvtsi64_si128((long long)a));
    __m256i vb = _mm256_castsi128_si256(_mm_cvtsi64_si128((long long)b));
    __m256i vr = istar_mul32_ct(ctx, va, vb);
    return (uint64_t)_mm_cvtsi128_si64(_mm256_castsi256_si128(vr));
}

static inline uint64_t istar_mul8_scalar(uint64_t a, uint64_t b) {
    uint64_t out = 0;
    for (int lane = 0; lane < 8; lane++) {
        uint8_t al = (uint8_t)((a >> (lane * 8)) & 0x7FU);
        uint8_t bl = (uint8_t)((b >> (lane * 8)) & 0x7FU);
        out |= ((uint64_t)ISTAR_MUL[al][bl]) << (lane * 8);
    }
    return out;
}

static inline uint64_t make_axis_disjoint_gen(uint32_t step_id, uint64_t salt) {
    uint32_t axis = step_id % 6U;
    uint64_t gen = 0;
    for (int lane = 0; lane < 8; lane++) {
        uint32_t idx = (uint32_t)((salt + (uint64_t)lane * 3U + step_id) & 7U);
        gen |= ((uint64_t)SYLOW5_AXES[axis][idx]) << (lane * 8);
    }
    return gen;
}

/* ============================================================================
 * Track 3 Spin(4) + Associative Dyck-2 Stack-Merge Monoid
 * ============================================================================ */
typedef struct {
    uint8_t  gL;
    uint8_t  gR;
    uint64_t delim_count;
} Spin4Summary;

static inline Spin4Summary spin4_merge(Spin4Summary a, Spin4Summary b) {
    Spin4Summary out;
    out.gL = ISTAR_MUL[a.gL][b.gL];
    out.gR = ISTAR_MUL[a.gR][b.gR];
    out.delim_count = a.delim_count + b.delim_count;
    return out;
}

typedef struct {
    int      valid;
    uint8_t *closes;
    size_t   closes_len;
    size_t   closes_cap;
    uint8_t *opens;
    size_t   opens_len;
    size_t   opens_cap;
    uint64_t delim_count;
} StackSummary;

static void stack_summary_init(StackSummary *s, size_t cap) {
    s->valid = 1;
    s->closes = (uint8_t *)malloc(cap);
    s->opens  = (uint8_t *)malloc(cap);
    s->closes_len = 0;
    s->opens_len  = 0;
    s->closes_cap = cap;
    s->opens_cap  = cap;
    s->delim_count = 0;
}

static void stack_summary_free(StackSummary *s) {
    free(s->closes);
    free(s->opens);
    s->closes = NULL;
    s->opens  = NULL;
}

static inline void stack_push_open(StackSummary *s, uint8_t kind) {
    if (__builtin_expect(s->opens_len == s->opens_cap, 0)) {
        s->opens_cap *= 2;
        s->opens = (uint8_t *)realloc(s->opens, s->opens_cap);
    }
    s->opens[s->opens_len++] = kind;
}

static inline void stack_push_close(StackSummary *s, uint8_t kind) {
    if (__builtin_expect(s->closes_len == s->closes_cap, 0)) {
        s->closes_cap *= 2;
        s->closes = (uint8_t *)realloc(s->closes, s->closes_cap);
    }
    s->closes[s->closes_len++] = kind;
}

static StackSummary stack_merge(const StackSummary *a, const StackSummary *b, int *boundary_fail) {
    StackSummary out;
    if (boundary_fail) *boundary_fail = 0;
    if (!a->valid || !b->valid) {
        stack_summary_init(&out, 8);
        out.valid = 0;
        out.delim_count = a->delim_count + b->delim_count;
        return out;
    }

    size_t cancel = (a->opens_len < b->closes_len) ? a->opens_len : b->closes_len;
    for (size_t k = 0; k < cancel; k++) {
        if (a->opens[a->opens_len - 1 - k] != b->closes[k]) {
            if (boundary_fail) *boundary_fail = 1;
            stack_summary_init(&out, 8);
            out.valid = 0;
            out.delim_count = a->delim_count + b->delim_count;
            return out;
        }
    }

    size_t rem_a_opens  = a->opens_len - cancel;
    size_t rem_b_closes = b->closes_len - cancel;
    size_t new_closes   = a->closes_len + rem_b_closes;
    size_t new_opens    = rem_a_opens + b->opens_len;

    size_t cap = (new_closes > new_opens ? new_closes : new_opens) + 16;
    stack_summary_init(&out, cap);
    out.valid = 1;
    out.delim_count = a->delim_count + b->delim_count;
    if (a->closes_len) memcpy(out.closes, a->closes, a->closes_len);
    if (rem_b_closes)  memcpy(out.closes + a->closes_len, b->closes + cancel, rem_b_closes);
    out.closes_len = new_closes;
    if (rem_a_opens)   memcpy(out.opens, a->opens, rem_a_opens);
    if (b->opens_len)  memcpy(out.opens + rem_a_opens, b->opens, b->opens_len);
    out.opens_len = new_opens;
    return out;
}

/* ============================================================================
 * Audit Report Structures
 * ============================================================================ */
#define MAX_LOGGED_FAULTS 64

typedef struct {
    uint32_t err_mask;
    int      shard_id;       /* shard where fault occurred, or left shard for boundary */
    int      shard_right;    /* right shard for boundary fault, else -1 */
    int      ckpt_idx;       /* 0..255 for checkpoint faults, else -1 */
} FaultRecord;

typedef struct {
    Spin4Summary spin4;
    int          dyck_valid;
    size_t       unmatched_opens;
    size_t       unmatched_closes;
    uint64_t     global_holonomy8;
    uint32_t     ckpts_audited;
    uint32_t     total_faults;
    uint32_t     err_union;
    uint32_t     num_logged;
    FaultRecord  faults[MAX_LOGGED_FAULTS];
} AuditResult;

static void log_fault(AuditResult *res, uint32_t err_mask, int shard_id, int shard_right, int ckpt_idx) {
    res->total_faults++;
    res->err_union |= err_mask;
    if (res->num_logged < MAX_LOGGED_FAULTS) {
        res->faults[res->num_logged++] = (FaultRecord){err_mask, shard_id, shard_right, ckpt_idx};
    }
}

/* ============================================================================
 * 64 MiB Multi-Agent Trace Corpus Generator
 * ============================================================================ */
static void generate_trace_corpus(uint8_t *corpus) {
    static const char *TOOLS[6] = {
        "kv_read", "sql_query", "vec_search", "policy_eval", "rpc_commit", "sandbox_run"
    };

    for (uint32_t s = 0; s < NUM_SHARDS; s++) {
        uint8_t *shard = corpus + (size_t)s * SHARD_SIZE;
        uint64_t running_h = 0; /* Identity in (I*)^8 */
        q5_t running_q = {1, 0, 0, 0};

        for (uint32_t f = 0; f < FRAMES_PER_SHARD; f++) {
            uint8_t *frame = shard + (size_t)f * FRAME_SIZE;
            /* Fill 4032 bytes with realistic nested JSON-RPC tool invocations */
            size_t pos = 0;
            uint32_t call_seq = 0;
            while (pos + 210 <= JSON_PAYLOAD_SIZE) {
                const char *tool = TOOLS[(s + f + call_seq) % 6U];
                int n = snprintf((char *)(frame + pos), JSON_PAYLOAD_SIZE - pos,
                    "{\"jsonrpc\":\"2.0\",\"id\":%u,\"method\":\"agent.tool\",\"params\":{\"worker\":%u,\"frame\":%u,\"tool\":\"%s\",\"args\":[\"k%03u\",\"v%03u\"],\"meta\":{\"ok\":true}}}\n",
                    (s << 16) | (f << 6) | call_seq, s, f, tool,
                    (unsigned)((f * 7U + call_seq) & 511U),
                    (unsigned)((s * 13U + call_seq) & 511U));
                if (n <= 0 || pos + (size_t)n > JSON_PAYLOAD_SIZE) break;
                pos += (size_t)n;
                call_seq++;
            }
            /* Pad remaining bytes of the 4032-byte JSON-RPC region with spaces */
            if (pos < JSON_PAYLOAD_SIZE) {
                memset(frame + pos, ' ', JSON_PAYLOAD_SIZE - pos);
            }

            /* Build 64-byte hardened I*-Mesh provenance checkpoint at offset 4032 */
            uint8_t depth = (uint8_t)((f % Q5_WINDOW_MAX) + 1U);
            if (depth == 1U) {
                running_q = (q5_t){1, 0, 0, 0};
            }
            uint8_t gidx = (uint8_t)((s * 5U + f * 3U + 1U) % 6U);
            running_q = q5_mul_lps(running_q, gidx);

            uint64_t step_gen = make_axis_disjoint_gen(f, (uint64_t)s * 17ULL + 3ULL);
            running_h = istar_mul8_scalar(running_h, step_gen);

            istar_ckpt_t *ck = (istar_ckpt_t *)(frame + JSON_PAYLOAD_SIZE);
            ck->magic      = CKPT_MAGIC;
            ck->shard_id   = (uint16_t)s;
            ck->ckpt_idx   = (uint16_t)f;
            ck->epoch      = s * 32U + (f / Q5_WINDOW_MAX);
            ck->cap_flags  = (uint16_t)(0x0015U | ((s & 3U) << 8));
            ck->q5_depth   = depth;
            ck->q5_gen_idx = gidx;
            ck->step_gen   = step_gen;
            ck->holonomy8  = running_h;
            ck->q5[0]      = running_q.w;
            ck->q5[1]      = running_q.x;
            ck->q5[2]      = running_q.y;
            ck->q5[3]      = running_q.z;
            siphash24_128_ckpt(ck, AUDIT_KEY0, AUDIT_KEY1, &ck->mac0, &ck->mac1);
        }
    }
}

/* ============================================================================
 * Reference Scalar -O3 Auditor (Sequential Shard 0..63)
 * ============================================================================ */
__attribute__((noinline))
static AuditResult audit_scalar_ref(const uint8_t *corpus) {
    AuditResult res;
    memset(&res, 0, sizeof(res));

    uint8_t gL = 0, gR = 0;
    uint64_t delim_count = 0;

    size_t stk_cap = 4096;
    uint8_t *stk = (uint8_t *)malloc(stk_cap);
    size_t stk_len = 0;
    int dyck_valid = 1;
    int first_dyck_fault_shard = -1;

    uint64_t global_h = 0;

    for (uint32_t s = 0; s < NUM_SHARDS; s++) {
        const uint8_t *shard = corpus + (size_t)s * SHARD_SIZE;
        uint64_t prev_h = 0;
        q5_t prev_q = {1, 0, 0, 0};

        for (uint32_t f = 0; f < FRAMES_PER_SHARD; f++) {
            const uint8_t *frame = shard + (size_t)f * FRAME_SIZE;

            /* 1. Scalar byte-by-byte JSON-RPC Spin(4) + Dyck-2 stack scan */
            for (size_t i = 0; i < JSON_PAYLOAD_SIZE; i++) {
                uint8_t c = frame[i];
                if (c == '{') {
                    gL = ISTAR_MUL[gL][ISTAR_G1_L];
                    gR = ISTAR_MUL[gR][ISTAR_G1_R];
                    delim_count++;
                    if (dyck_valid) {
                        if (stk_len == stk_cap) {
                            stk_cap *= 2;
                            stk = (uint8_t *)realloc(stk, stk_cap);
                        }
                        stk[stk_len++] = 0;
                    }
                } else if (c == '[') {
                    gL = ISTAR_MUL[gL][ISTAR_G2_L];
                    gR = ISTAR_MUL[gR][ISTAR_G2_R];
                    delim_count++;
                    if (dyck_valid) {
                        if (stk_len == stk_cap) {
                            stk_cap *= 2;
                            stk = (uint8_t *)realloc(stk, stk_cap);
                        }
                        stk[stk_len++] = 1;
                    }
                } else if (c == '}') {
                    gL = ISTAR_MUL[gL][ISTAR_G1_INV_L];
                    gR = ISTAR_MUL[gR][ISTAR_G1_INV_R];
                    delim_count++;
                    if (dyck_valid) {
                        if (stk_len == 0 || stk[--stk_len] != 0) {
                            dyck_valid = 0;
                            first_dyck_fault_shard = (int)s;
                        }
                    }
                } else if (c == ']') {
                    gL = ISTAR_MUL[gL][ISTAR_G2_INV_L];
                    gR = ISTAR_MUL[gR][ISTAR_G2_INV_R];
                    delim_count++;
                    if (dyck_valid) {
                        if (stk_len == 0 || stk[--stk_len] != 1) {
                            dyck_valid = 0;
                            first_dyck_fault_shard = (int)s;
                        }
                    }
                }
            }

            /* 2. Scalar checkpoint audit */
            const istar_ckpt_t *ck = (const istar_ckpt_t *)(frame + JSON_PAYLOAD_SIZE);
            uint32_t err = ERR_NONE;
            if (ck->magic != CKPT_MAGIC) err |= ERR_MAGIC;

            uint64_t expected_h = istar_mul8_scalar(prev_h, ck->step_gen);
            if (expected_h != ck->holonomy8) err |= ERR_HOLONOMY;

            uint8_t expected_depth = (uint8_t)((f % Q5_WINDOW_MAX) + 1U);
            q5_t parent_q = (expected_depth == 1U) ? (q5_t){1, 0, 0, 0} : prev_q;
            q5_t cur_q = {ck->q5[0], ck->q5[1], ck->q5[2], ck->q5[3]};
            err |= q5_verify_full(cur_q, parent_q, expected_depth, ck->q5_gen_idx);

            uint64_t m0, m1;
            siphash24_128_ckpt(ck, AUDIT_KEY0, AUDIT_KEY1, &m0, &m1);
            if (m0 != ck->mac0 || m1 != ck->mac1) err |= ERR_SIPHASH;

            if (err != ERR_NONE) {
                log_fault(&res, err, (int)s, -1, (int)f);
            }

            prev_h = ck->holonomy8;
            prev_q = cur_q;
            res.ckpts_audited++;
        }

        global_h = istar_mul8_scalar(global_h, prev_h);
    }

    if (gL != 0 || gR != 0) {
        log_fault(&res, ERR_SPIN4, -1, -1, -1);
    }
    if (!dyck_valid || stk_len != 0) {
        log_fault(&res, ERR_STACK_MERGE, first_dyck_fault_shard, -1, -1);
    }

    res.spin4 = (Spin4Summary){gL, gR, delim_count};
    res.dyck_valid = (dyck_valid && stk_len == 0) ? 1 : 0;
    res.unmatched_opens = stk_len;
    res.unmatched_closes = 0;
    res.global_holonomy8 = global_h;

    free(stk);
    return res;
}

/* ============================================================================
 * Hardened KR-HQM + AVX-512 Out-of-Order Auditor
 * ============================================================================ */
typedef struct {
    Spin4Summary spin4;
    StackSummary stack;
    uint64_t     shard_holonomy8;
    uint32_t     ckpts_audited;
    uint32_t     fault_count;
    uint32_t     err_union;
    FaultRecord  faults[16];
    uint32_t     num_logged;
} ShardAudit;

static inline void shard_log_fault(ShardAudit *sa, uint32_t err, int shard_id, int ckpt_idx) {
    sa->fault_count++;
    sa->err_union |= err;
    if (sa->num_logged < 16U) {
        sa->faults[sa->num_logged++] = (FaultRecord){err, shard_id, -1, ckpt_idx};
    }
}

/* Single-pass fused AVX-512 shard scanner + batched 32-lane VBMI (I*)^8 + SipHash + LPS 5-adic */
__attribute__((noinline))
static void audit_shard_avx512(const istar_ct_ctx_t *ctx, const uint8_t *shard,
                               uint32_t shard_id, ShardAudit *out) {
    memset(out, 0, sizeof(*out));
    stack_summary_init(&out->stack, 512);

    const __m512i v_lb = _mm512_set1_epi8('{');
    const __m512i v_rb = _mm512_set1_epi8('}');
    const __m512i v_ls = _mm512_set1_epi8('[');
    const __m512i v_rs = _mm512_set1_epi8(']');

    uint8_t gL = 0, gR = 0;
    uint64_t delim_count = 0;
    int stk_valid = 1;

    /* 1. Fused AVX-512 structural scan across all 256 frames (63 x 64B JSON per frame) */
    for (uint32_t f = 0; f < FRAMES_PER_SHARD; f++) {
        const uint8_t *frame = shard + (size_t)f * FRAME_SIZE;
        for (size_t i = 0; i < JSON_PAYLOAD_SIZE; i += 64) {
            __m512i v = _mm512_loadu_si512((const void *)(frame + i));
            uint64_t m_lb = (uint64_t)_mm512_cmpeq_epi8_mask(v, v_lb);
            uint64_t m_rb = (uint64_t)_mm512_cmpeq_epi8_mask(v, v_rb);
            uint64_t m_ls = (uint64_t)_mm512_cmpeq_epi8_mask(v, v_ls);
            uint64_t m_rs = (uint64_t)_mm512_cmpeq_epi8_mask(v, v_rs);
            uint64_t any = m_lb | m_rb | m_ls | m_rs;
            if (!any) continue;

            delim_count += (uint64_t)__builtin_popcountll(any);
            while (any) {
                uint64_t bit = any & (~any + 1ULL);
                any ^= bit;
                if (m_lb & bit) {
                    gL = ISTAR_MUL[gL][ISTAR_G1_L];
                    gR = ISTAR_MUL[gR][ISTAR_G1_R];
                    if (stk_valid) stack_push_open(&out->stack, 0);
                } else if (m_ls & bit) {
                    gL = ISTAR_MUL[gL][ISTAR_G2_L];
                    gR = ISTAR_MUL[gR][ISTAR_G2_R];
                    if (stk_valid) stack_push_open(&out->stack, 1);
                } else if (m_rb & bit) {
                    gL = ISTAR_MUL[gL][ISTAR_G1_INV_L];
                    gR = ISTAR_MUL[gR][ISTAR_G1_INV_R];
                    if (stk_valid) {
                        if (out->stack.opens_len > 0) {
                            if (out->stack.opens[--out->stack.opens_len] != 0) stk_valid = 0;
                        } else {
                            stack_push_close(&out->stack, 0);
                        }
                    }
                } else {
                    gL = ISTAR_MUL[gL][ISTAR_G2_INV_L];
                    gR = ISTAR_MUL[gR][ISTAR_G2_INV_R];
                    if (stk_valid) {
                        if (out->stack.opens_len > 0) {
                            if (out->stack.opens[--out->stack.opens_len] != 1) stk_valid = 0;
                        } else {
                            stack_push_close(&out->stack, 1);
                        }
                    }
                }
            }
        }
    }

    out->spin4 = (Spin4Summary){gL, gR, delim_count};
    out->stack.valid = stk_valid;
    out->stack.delim_count = delim_count;
    if (!stk_valid) {
        shard_log_fault(out, ERR_STACK_MERGE, (int)shard_id, -1);
    }

    /* 2. Batched 4-way (32-lane) constant-time AVX-512 VBMI (I*)^8 + SipHash + LPS 5-adic */
    uint64_t prev_h_tail = 0;
    q5_t prev_q_tail = {1, 0, 0, 0};

    for (uint32_t f = 0; f < FRAMES_PER_SHARD; f += 4U) {
        const istar_ckpt_t *ck[4];
        for (uint32_t j = 0; j < 4U; j++) {
            ck[j] = (const istar_ckpt_t *)(shard + (size_t)(f + j) * FRAME_SIZE + JSON_PAYLOAD_SIZE);
        }

        /* Pack 4 consecutive step checks into one 32-lane constant-time VBMI multiply */
        uint64_t prev_arr[4] __attribute__((aligned(32))) = {
            prev_h_tail, ck[0]->holonomy8, ck[1]->holonomy8, ck[2]->holonomy8
        };
        uint64_t step_arr[4] __attribute__((aligned(32))) = {
            ck[0]->step_gen, ck[1]->step_gen, ck[2]->step_gen, ck[3]->step_gen
        };
        __m256i va = _mm256_load_si256((const __m256i *)prev_arr);
        __m256i vb = _mm256_load_si256((const __m256i *)step_arr);
        __m256i vr = istar_mul32_ct(ctx, va, vb);
        uint64_t exp_arr[4] __attribute__((aligned(32)));
        _mm256_store_si256((__m256i *)exp_arr, vr);

        q5_t pq = prev_q_tail;
        for (uint32_t j = 0; j < 4U; j++) {
            uint32_t idx = f + j;
            uint32_t err = ERR_NONE;
            if (ck[j]->magic != CKPT_MAGIC) err |= ERR_MAGIC;
            if (exp_arr[j] != ck[j]->holonomy8) err |= ERR_HOLONOMY;

            uint8_t expected_depth = (uint8_t)((idx % Q5_WINDOW_MAX) + 1U);
            q5_t parent_q = (expected_depth == 1U) ? (q5_t){1, 0, 0, 0} : pq;
            q5_t cur_q = {ck[j]->q5[0], ck[j]->q5[1], ck[j]->q5[2], ck[j]->q5[3]};
            err |= q5_verify_full(cur_q, parent_q, expected_depth, ck[j]->q5_gen_idx);

            uint64_t m0, m1;
            siphash24_128_ckpt(ck[j], AUDIT_KEY0, AUDIT_KEY1, &m0, &m1);
            if (m0 != ck[j]->mac0 || m1 != ck[j]->mac1) err |= ERR_SIPHASH;

            if (err != ERR_NONE) {
                shard_log_fault(out, err, (int)shard_id, (int)idx);
            }
            pq = cur_q;
            out->ckpts_audited++;
        }
        prev_h_tail = ck[3]->holonomy8;
        prev_q_tail = pq;
    }

    out->shard_holonomy8 = prev_h_tail;
}

/* Online Out-of-Order Interval Merger across arbitrary shard arrival order perm[0..63] */
typedef struct {
    int          present;
    uint32_t     left;
    uint32_t     right;
    Spin4Summary spin4;
    StackSummary stack;
    uint64_t     holonomy8;
} IntervalNode;

__attribute__((noinline))
static AuditResult audit_avx512_ooo(const istar_ct_ctx_t *ctx, const uint8_t *corpus,
                                    const uint32_t *perm) {
    AuditResult res;
    memset(&res, 0, sizeof(res));

    IntervalNode slots[NUM_SHARDS];
    memset(slots, 0, sizeof(slots));

    for (uint32_t step = 0; step < NUM_SHARDS; step++) {
        uint32_t s = perm[step];
        ShardAudit sa;
        audit_shard_avx512(ctx, corpus + (size_t)s * SHARD_SIZE, s, &sa);

        res.ckpts_audited += sa.ckpts_audited;
        for (uint32_t k = 0; k < sa.num_logged; k++) {
            log_fault(&res, sa.faults[k].err_mask, sa.faults[k].shard_id, -1, sa.faults[k].ckpt_idx);
        }

        uint32_t L = s, R = s;
        Spin4Summary cur_s4 = sa.spin4;
        StackSummary cur_st = sa.stack;
        uint64_t     cur_h  = sa.shard_holonomy8;

        /* Merge with already-present left contiguous interval [left_L .. s-1] */
        if (s > 0 && slots[s - 1].present) {
            uint32_t left_L = slots[s - 1].left;
            int bfail = 0;
            Spin4Summary merged_s4 = spin4_merge(slots[left_L].spin4, cur_s4);
            StackSummary merged_st = stack_merge(&slots[left_L].stack, &cur_st, &bfail);
            uint64_t     merged_h  = istar_mul8_ct(ctx, slots[left_L].holonomy8, cur_h);
            if (bfail) {
                log_fault(&res, ERR_STACK_MERGE, (int)(s - 1U), (int)s, -1);
            }
            stack_summary_free(&slots[left_L].stack);
            stack_summary_free(&cur_st);
            slots[left_L].present = 0;
            slots[s - 1].present  = 0;
            L = left_L;
            cur_s4 = merged_s4;
            cur_st = merged_st;
            cur_h  = merged_h;
        }

        /* Merge with already-present right contiguous interval [s+1 .. right_R] */
        if (s + 1U < NUM_SHARDS && slots[s + 1U].present) {
            uint32_t right_R = slots[s + 1U].right;
            int bfail = 0;
            Spin4Summary merged_s4 = spin4_merge(cur_s4, slots[s + 1U].spin4);
            StackSummary merged_st = stack_merge(&cur_st, &slots[s + 1U].stack, &bfail);
            uint64_t     merged_h  = istar_mul8_ct(ctx, cur_h, slots[s + 1U].holonomy8);
            if (bfail) {
                log_fault(&res, ERR_STACK_MERGE, (int)s, (int)(s + 1U), -1);
            }
            stack_summary_free(&cur_st);
            stack_summary_free(&slots[s + 1U].stack);
            slots[s + 1U].present  = 0;
            slots[right_R].present = 0;
            R = right_R;
            cur_s4 = merged_s4;
            cur_st = merged_st;
            cur_h  = merged_h;
        }

        slots[L].present   = 1;
        slots[L].left      = L;
        slots[L].right     = R;
        slots[L].spin4     = cur_s4;
        slots[L].stack     = cur_st;
        slots[L].holonomy8 = cur_h;
        if (R != L) {
            slots[R].present = 1;
            slots[R].left    = L;
            slots[R].right   = R;
        }
    }

    res.spin4            = slots[0].spin4;
    res.dyck_valid       = (slots[0].stack.valid && slots[0].stack.opens_len == 0 && slots[0].stack.closes_len == 0) ? 1 : 0;
    res.unmatched_opens  = slots[0].stack.opens_len;
    res.unmatched_closes = slots[0].stack.closes_len;
    res.global_holonomy8 = slots[0].holonomy8;

    if (res.spin4.gL != 0 || res.spin4.gR != 0) {
        log_fault(&res, ERR_SPIN4, -1, -1, -1);
    }

    stack_summary_free(&slots[0].stack);
    return res;
}

/* ============================================================================
 * Adversarial Fault Injection Suite (5 Orthogonal Faults)
 * ============================================================================ */
typedef struct {
    const char *id;
    const char *name;
    int         target_shard;
    int         target_shard_right;
    int         target_ckpt;
    uint32_t    expected_err;
    int         detected;
    int         localized_exact;
    uint32_t    observed_err;
    int         spin4_bypassed;
    int         norm_bypassed;
    int         holonomy_bypassed;
} FaultTestOutcome;

static void shuffle_perm(uint32_t *perm, uint32_t n, uint64_t seed) {
    for (uint32_t i = 0; i < n; i++) perm[i] = i;
    uint64_t rng = seed;
    for (uint32_t i = n - 1U; i > 0; i--) {
        uint32_t j = (uint32_t)(xorshift64(&rng) % (i + 1U));
        uint32_t tmp = perm[i];
        perm[i] = perm[j];
        perm[j] = tmp;
    }
}

static FaultTestOutcome run_fault_test(const istar_ct_ctx_t *ctx, const uint8_t *clean_corpus,
                                       uint8_t *scratch, const uint32_t *perm, int fault_case) {
    memcpy(scratch, clean_corpus, TOTAL_CORPUS_SIZE);
    FaultTestOutcome out;
    memset(&out, 0, sizeof(out));
    out.target_shard_right = -1;
    out.target_ckpt = -1;

    if (fault_case == 0) {
        /* (a) Single swapped adjacent tool call inside shard 37 (ckpts 100 & 101) */
        out.id = "fault_a_causal_swap";
        out.name = "Swapped adjacent tool call in shard 37 (non-Abelian commutator)";
        out.target_shard = 37;
        out.target_ckpt = 101;
        out.expected_err = ERR_HOLONOMY;

        istar_ckpt_t *ck99  = (istar_ckpt_t *)(scratch + 37ULL * SHARD_SIZE + 99ULL  * FRAME_SIZE + JSON_PAYLOAD_SIZE);
        istar_ckpt_t *ck100 = (istar_ckpt_t *)(scratch + 37ULL * SHARD_SIZE + 100ULL * FRAME_SIZE + JSON_PAYLOAD_SIZE);
        istar_ckpt_t *ck101 = (istar_ckpt_t *)(scratch + 37ULL * SHARD_SIZE + 101ULL * FRAME_SIZE + JSON_PAYLOAD_SIZE);

        uint64_t gA = ck100->step_gen;
        uint64_t gB = ck101->step_gen;
        /* Swap gA and gB; even if attacker updates ck100's holonomy to H99*gB,
         * ck101 sees H99*gB*gA != H99*gA*gB in ALL 8 lanes! */
        ck100->step_gen  = gB;
        ck100->holonomy8 = istar_mul8_scalar(ck99->holonomy8, gB);
        siphash24_128_ckpt(ck100, AUDIT_KEY0, AUDIT_KEY1, &ck100->mac0, &ck100->mac1);
        ck101->step_gen  = gA;
        siphash24_128_ckpt(ck101, AUDIT_KEY0, AUDIT_KEY1, &ck101->mac0, &ck101->mac1);
    } else if (fault_case == 1) {
        /* (b) Single adversarial Spin(4) kernel collision ({^30 [^30 }^30 ]^30) straddling shard 31/32 */
        out.id = "fault_b_spin4_kernel_boundary";
        out.name = "Spin(4) kernel collision ({^30 [^30 }^30 ]^30) straddling shard 31/32";
        out.target_shard = 31;
        out.target_shard_right = 32;
        out.target_ckpt = -1;
        out.expected_err = ERR_STACK_MERGE;

        /* Place {^30 [^30 at the very end of shard 31's last JSON-RPC payload */
        uint8_t *end31 = scratch + 31ULL * SHARD_SIZE + (FRAMES_PER_SHARD - 1ULL) * FRAME_SIZE + (JSON_PAYLOAD_SIZE - 60U);
        memset(end31,      '{', 30);
        memset(end31 + 30, '[', 30);

        /* Place }^30 ]^30 at the very start of shard 32's first JSON-RPC payload (in padding/prefix) */
        uint8_t *start32 = scratch + 32ULL * SHARD_SIZE;
        /* Shift first valid JSON object or overwrite padding safely: overwrite first 60 bytes?
         * Better: clear shard 32 frame 0 JSON payload to spaces and place }^30 ]^30 at offset 0! */
        memset(start32, ' ', JSON_PAYLOAD_SIZE);
        memset(start32,      '}', 30);
        memset(start32 + 30, ']', 30);
    } else if (fault_case == 2) {
        /* (c) Single replayed approval checkpoint from an earlier epoch (caught by 5-adic norm depth) */
        out.id = "fault_c_epoch_replay";
        out.name = "Replayed approval checkpoint from earlier epoch (5-adic norm depth)";
        out.target_shard = 19;
        out.target_ckpt = 140; /* expected depth = (140 % 12) + 1 = 9 -> 5^9 */
        out.expected_err = ERR_Q5_NORM_DEPTH;

        /* Copy genuine earlier checkpoint 15 (depth = 4 -> 5^4, valid SipHash & LPS mod 4) */
        istar_ckpt_t *src = (istar_ckpt_t *)(scratch + 19ULL * SHARD_SIZE + 15ULL  * FRAME_SIZE + JSON_PAYLOAD_SIZE);
        istar_ckpt_t *dst = (istar_ckpt_t *)(scratch + 19ULL * SHARD_SIZE + 140ULL * FRAME_SIZE + JSON_PAYLOAD_SIZE);
        *dst = *src;
    } else if (fault_case == 3) {
        /* (d) Single -Q sign-flip grinding attack on 5-adic coordinate (caught by LPS a == 1 mod 4) */
        out.id = "fault_d_neg_q_grinding";
        out.name = "-Q sign-flip grinding attack on 5-adic coordinate (LPS a == 1 mod 4)";
        out.target_shard = 48;
        out.target_ckpt = 77;
        out.expected_err = ERR_Q5_LPS_MOD4;

        istar_ckpt_t *ck = (istar_ckpt_t *)(scratch + 48ULL * SHARD_SIZE + 77ULL * FRAME_SIZE + JSON_PAYLOAD_SIZE);
        ck->q5[0] = -ck->q5[0];
        ck->q5[1] = -ck->q5[1];
        ck->q5[2] = -ck->q5[2];
        ck->q5[3] = -ck->q5[3];
    } else {
        /* (e) Single forged capability bit flip with unkeyed holonomy match (caught by SipHash-2-4-128) */
        out.id = "fault_e_cap_bitflip_siphash";
        out.name = "Forged capability bit flip with unkeyed holonomy match (SipHash-2-4-128)";
        out.target_shard = 55;
        out.target_ckpt = 200;
        out.expected_err = ERR_SIPHASH;

        istar_ckpt_t *ck = (istar_ckpt_t *)(scratch + 55ULL * SHARD_SIZE + 200ULL * FRAME_SIZE + JSON_PAYLOAD_SIZE);
        ck->cap_flags ^= 0x0080U; /* Escalate capability bit without touching holonomy or q5 */
    }

    AuditResult r = audit_avx512_ooo(ctx, scratch, perm);
    out.spin4_bypassed = (r.spin4.gL == 0 && r.spin4.gR == 0) ? 1 : 0;

    for (uint32_t i = 0; i < r.num_logged; i++) {
        FaultRecord fr = r.faults[i];
        if ((fr.err_mask & out.expected_err) &&
            fr.shard_id == out.target_shard &&
            fr.shard_right == out.target_shard_right &&
            fr.ckpt_idx == out.target_ckpt) {
            out.detected = 1;
            out.localized_exact = 1;
            out.observed_err = fr.err_mask;
            out.norm_bypassed = ((fr.err_mask & ERR_Q5_NORM_DEPTH) == 0) ? 1 : 0;
            out.holonomy_bypassed = ((fr.err_mask & ERR_HOLONOMY) == 0) ? 1 : 0;
            break;
        }
    }
    return out;
}

/* ============================================================================
 * Main: Verification, Parity, 5/5 Fault Localization, and Multi-GB/s Benchmark
 * ============================================================================ */
int main(void) {
    istar_ct_ctx_t ctx;
    istar_ct_init(&ctx);

    uint8_t *corpus  = (uint8_t *)aligned_alloc(64, TOTAL_CORPUS_SIZE);
    uint8_t *scratch = (uint8_t *)aligned_alloc(64, TOTAL_CORPUS_SIZE);
    if (!corpus || !scratch) {
        fprintf(stderr, "Allocation failed\n");
        return 1;
    }

    double t_gen0 = now_sec();
    generate_trace_corpus(corpus);
    double t_gen1 = now_sec();

    /* 1. Bit-Exact Parity Check: Scalar -O3 vs AVX-512 OOO across 4 distinct shard permutations */
    AuditResult ref_res = audit_scalar_ref(corpus);

    uint32_t perms[4][NUM_SHARDS];
    for (int p = 0; p < 4; p++) {
        shuffle_perm(perms[p], NUM_SHARDS, 0xCAFEBABE12340001ULL + (uint64_t)p * 9973ULL);
    }

    int parity_ok = (ref_res.total_faults == 0 && ref_res.dyck_valid == 1 &&
                     ref_res.spin4.gL == 0 && ref_res.spin4.gR == 0 &&
                     ref_res.ckpts_audited == TOTAL_CKPTS);

    AuditResult avx_res;
    memset(&avx_res, 0, sizeof(avx_res));
    for (int p = 0; p < 4; p++) {
        avx_res = audit_avx512_ooo(&ctx, corpus, perms[p]);
        if (avx_res.spin4.gL != ref_res.spin4.gL ||
            avx_res.spin4.gR != ref_res.spin4.gR ||
            avx_res.spin4.delim_count != ref_res.spin4.delim_count ||
            avx_res.dyck_valid != ref_res.dyck_valid ||
            avx_res.global_holonomy8 != ref_res.global_holonomy8 ||
            avx_res.ckpts_audited != ref_res.ckpts_audited ||
            avx_res.total_faults != ref_res.total_faults) {
            parity_ok = 0;
        }
    }

    /* 2. 5 Adversarial Fault Injection & Pinpoint Localization Tests (under shuffled OOO delivery) */
    FaultTestOutcome outcomes[5];
    int faults_detected = 0;
    int faults_localized = 0;
    for (int c = 0; c < 5; c++) {
        outcomes[c] = run_fault_test(&ctx, corpus, scratch, perms[c % 4], c);
        if (outcomes[c].detected) faults_detected++;
        if (outcomes[c].localized_exact) faults_localized++;
    }

    /* 3. Throughput Benchmark (Warmup + Timed Runs on 64 MiB Corpus) */
    const int SCALAR_RUNS = 5;
    const int AVX_RUNS    = 20;

    /* Warmup */
    (void)audit_scalar_ref(corpus);
    (void)audit_avx512_ooo(&ctx, corpus, perms[0]);

    double scalar_best = 1e9, scalar_sum = 0.0;
    volatile uint64_t sink = 0;
    for (int r = 0; r < SCALAR_RUNS; r++) {
        double t0 = now_sec();
        AuditResult ar = audit_scalar_ref(corpus);
        double dt = now_sec() - t0;
        sink ^= ar.global_holonomy8 ^ ar.spin4.delim_count;
        scalar_sum += dt;
        if (dt < scalar_best) scalar_best = dt;
    }

    double avx_best = 1e9, avx_sum = 0.0;
    for (int r = 0; r < AVX_RUNS; r++) {
        double t0 = now_sec();
        AuditResult ar = audit_avx512_ooo(&ctx, corpus, perms[r & 3]);
        double dt = now_sec() - t0;
        sink ^= ar.global_holonomy8 ^ ar.spin4.delim_count;
        avx_sum += dt;
        if (dt < avx_best) avx_best = dt;
    }

    double corpus_gb = (double)TOTAL_CORPUS_SIZE / 1e9;
    double corpus_gib = (double)TOTAL_CORPUS_SIZE / (1024.0 * 1024.0 * 1024.0);
    double scalar_mean = scalar_sum / (double)SCALAR_RUNS;
    double avx_mean    = avx_sum / (double)AVX_RUNS;

    double scalar_gbps_mean = corpus_gb / scalar_mean;
    double scalar_gbps_best = corpus_gb / scalar_best;
    double avx_gbps_mean    = corpus_gb / avx_mean;
    double avx_gbps_best    = corpus_gb / avx_best;
    double speedup_mean     = scalar_mean / avx_mean;
    double speedup_best     = scalar_best / avx_best;

    /* Emit structured JSON report */
    printf("{\n");
    printf("  \"corpus\": {\n");
    printf("    \"total_bytes\": %u,\n", TOTAL_CORPUS_SIZE);
    printf("    \"total_mib\": 64,\n");
    printf("    \"num_shards\": %u,\n", NUM_SHARDS);
    printf("    \"shard_bytes\": %u,\n", SHARD_SIZE);
    printf("    \"frames_per_shard\": %u,\n", FRAMES_PER_SHARD);
    printf("    \"total_checkpoints\": %u,\n", TOTAL_CKPTS);
    printf("    \"json_delimiters\": %llu,\n", (unsigned long long)ref_res.spin4.delim_count);
    printf("    \"generation_ms\": %.3f\n", (t_gen1 - t_gen0) * 1e3);
    printf("  },\n");
    printf("  \"parity\": {\n");
    printf("    \"bit_exact_parity\": %s,\n", parity_ok ? "true" : "false");
    printf("    \"ooo_permutations_verified\": 4,\n");
    printf("    \"global_holonomy8_hex\": \"0x%016llx\",\n", (unsigned long long)ref_res.global_holonomy8);
    printf("    \"spin4_gL\": %u,\n", ref_res.spin4.gL);
    printf("    \"spin4_gR\": %u,\n", ref_res.spin4.gR);
    printf("    \"dyck_valid\": %s,\n", ref_res.dyck_valid ? "true" : "false");
    printf("    \"clean_faults\": %u\n", ref_res.total_faults);
    printf("  },\n");
    printf("  \"benchmarks\": {\n");
    printf("    \"scalar_o3\": {\n");
    printf("      \"runs\": %d,\n", SCALAR_RUNS);
    printf("      \"mean_ms\": %.3f,\n", scalar_mean * 1e3);
    printf("      \"best_ms\": %.3f,\n", scalar_best * 1e3);
    printf("      \"mean_gb_s\": %.3f,\n", scalar_gbps_mean);
    printf("      \"best_gb_s\": %.3f,\n", scalar_gbps_best);
    printf("      \"best_gib_s\": %.3f\n", corpus_gib / scalar_best);
    printf("    },\n");
    printf("    \"avx512_ooo\": {\n");
    printf("      \"runs\": %d,\n", AVX_RUNS);
    printf("      \"mean_ms\": %.3f,\n", avx_mean * 1e3);
    printf("      \"best_ms\": %.3f,\n", avx_best * 1e3);
    printf("      \"mean_gb_s\": %.3f,\n", avx_gbps_mean);
    printf("      \"best_gb_s\": %.3f,\n", avx_gbps_best);
    printf("      \"best_gib_s\": %.3f\n", corpus_gib / avx_best);
    printf("    },\n");
    printf("    \"speedup_vs_scalar_mean\": %.3f,\n", speedup_mean);
    printf("    \"speedup_vs_scalar_best\": %.3f,\n", speedup_best);
    printf("    \"sink_guard\": \"0x%016llx\"\n", (unsigned long long)sink);
    printf("  },\n");
    printf("  \"adversarial_faults\": {\n");
    printf("    \"detected\": %d,\n", faults_detected);
    printf("    \"localized_exact\": %d,\n", faults_localized);
    printf("    \"total\": 5,\n");
    printf("    \"cases\": [\n");
    for (int c = 0; c < 5; c++) {
        printf("      {\n");
        printf("        \"id\": \"%s\",\n", outcomes[c].id);
        printf("        \"name\": \"%s\",\n", outcomes[c].name);
        printf("        \"target_shard\": %d,\n", outcomes[c].target_shard);
        printf("        \"target_shard_right\": %d,\n", outcomes[c].target_shard_right);
        printf("        \"target_ckpt\": %d,\n", outcomes[c].target_ckpt);
        printf("        \"expected_err_mask\": \"0x%02x\",\n", outcomes[c].expected_err);
        printf("        \"observed_err_mask\": \"0x%02x\",\n", outcomes[c].observed_err);
        printf("        \"detected\": %s,\n", outcomes[c].detected ? "true" : "false");
        printf("        \"localized_exact\": %s,\n", outcomes[c].localized_exact ? "true" : "false");
        printf("        \"spin4_bypassed\": %s,\n", outcomes[c].spin4_bypassed ? "true" : "false");
        printf("        \"norm_bypassed\": %s,\n", outcomes[c].norm_bypassed ? "true" : "false");
        printf("        \"holonomy_bypassed\": %s\n", outcomes[c].holonomy_bypassed ? "true" : "false");
        printf("      }%s\n", (c < 4) ? "," : "");
    }
    printf("    ]\n");
    printf("  }\n");
    printf("}\n");

    free(corpus);
    free(scratch);
    return (parity_ok && faults_detected == 5 && faults_localized == 5) ? 0 : 1;
}
