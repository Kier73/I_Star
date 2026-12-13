#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include <immintrin.h>
#include <x86intrin.h>
#include "istar_tables.h"

// -----------------------------------------------------------------------------
// 0. Baseline L1 Cayley Table (Vulnerable to Flush+Reload / Prime+Probe)
// -----------------------------------------------------------------------------
static inline uint8_t istar_mul_l1_ref(uint8_t a, uint8_t b) {
    return ISTAR_MUL[a & 127][b & 127];
}

// -----------------------------------------------------------------------------
// 1. v0.2 Baseline Linear-Scan Constant-Time (Zero secret-indexed loads)
// -----------------------------------------------------------------------------
__attribute__((noinline))
uint8_t istar_mul_ct_linear(uint8_t a, uint8_t b) {
    a &= 127; b &= 127;
    uint8_t res = 0;
    for (int i = 0; i < 128; i++) {
        uint8_t eq_a = (uint8_t)(-((int)(i == a)));
        const uint8_t *row = ISTAR_MUL[i];
        uint8_t row_val = 0;
        for (int j = 0; j < 128; j++) {
            uint8_t eq_b = (uint8_t)(-((int)(j == b)));
            row_val |= (row[j] & eq_b);
        }
        res |= (row_val & eq_a);
    }
    return res;
}

// -----------------------------------------------------------------------------
// 2. Portable AVX2 Constant-Time Register-Only Lookup Helpers
//    Reads fixed 128B or 256B tables unconditionally into YMM registers (no
//    secret-dependent addresses) and selects via vpshufb + vpcmpeqb blends.
// -----------------------------------------------------------------------------
static inline __m256i avx2_lut128_epi8(const int8_t *tbl, __m256i idx) {
    // idx in 0..127. 128 bytes = 8 chunks of 16 bytes.
    // Broadcast each 16-byte chunk to both 128-bit lanes of a YMM register.
    __m256i lo_nib = _mm256_and_si256(idx, _mm256_set1_epi8(0x0F));
    __m256i hi_nib = _mm256_and_si256(_mm256_srli_epi16(idx, 4), _mm256_set1_epi8(0x07));
    __m256i acc = _mm256_setzero_si256();
    for (int c = 0; c < 8; c++) {
        __m128i chunk128 = _mm_loadu_si128((const __m128i *)(tbl + c * 16));
        __m256i chunk = _mm256_broadcastsi128_si256(chunk128);
        __m256i vals = _mm256_shuffle_epi8(chunk, lo_nib);
        __m256i mask = _mm256_cmpeq_epi8(hi_nib, _mm256_set1_epi8((char)c));
        acc = _mm256_or_si256(acc, _mm256_and_si256(vals, mask));
    }
    return acc;
}

static inline __m256i avx2_lut256_epi8(const uint8_t *tbl, __m256i idx) {
    __m256i lo_nib = _mm256_and_si256(idx, _mm256_set1_epi8(0x0F));
    __m256i hi_nib = _mm256_and_si256(_mm256_srli_epi16(idx, 4), _mm256_set1_epi8(0x0F));
    __m256i acc = _mm256_setzero_si256();
    for (int c = 0; c < 16; c++) {
        __m128i chunk128 = _mm_loadu_si128((const __m128i *)(tbl + c * 16));
        __m256i chunk = _mm256_broadcastsi128_si256(chunk128);
        __m256i vals = _mm256_shuffle_epi8(chunk, lo_nib);
        __m256i mask = _mm256_cmpeq_epi8(hi_nib, _mm256_set1_epi8((char)c));
        acc = _mm256_or_si256(acc, _mm256_and_si256(vals, mask));
    }
    return acc;
}

// Compute 16-bit algebraic Hamilton product of 16 lanes in (1/4) Z[sqrt(5)]^4
// Inputs: 16 signed int16 lanes in [-4, 4]
static inline void zsqrt5_mul16(__m256i p0, __m256i p1, __m256i q0, __m256i q1,
                                __m256i *r0, __m256i *r1) {
    __m256i five = _mm256_set1_epi16(5);
    __m256i p0q0 = _mm256_mullo_epi16(p0, q0);
    __m256i p1q1 = _mm256_mullo_epi16(p1, q1);
    *r0 = _mm256_add_epi16(p0q0, _mm256_mullo_epi16(five, p1q1));
    *r1 = _mm256_add_epi16(_mm256_mullo_epi16(p0, q1), _mm256_mullo_epi16(p1, q0));
}

// Portable AVX2 16-lane constant-time algebraic I* multiplier (ZERO secret-indexed loads)
__attribute__((noinline))
__m128i istar_mul16_ct_avx2(__m128i a16, __m128i b16) {
    __m128i mask7 = _mm_set1_epi8(127);
    a16 = _mm_and_si128(a16, mask7);
    b16 = _mm_and_si128(b16, mask7);

    // Pack a16 in low 128-bit lane, b16 in high 128-bit lane so ONE 128B lookup fetches BOTH a and b!
    __m256i ab = _mm256_set_m128i(b16, a16);
    __m256i w0_ab = avx2_lut128_epi8(ISTAR_W0, ab);
    __m256i w1_ab = avx2_lut128_epi8(ISTAR_W1, ab);
    __m256i x0_ab = avx2_lut128_epi8(ISTAR_X0, ab);
    __m256i x1_ab = avx2_lut128_epi8(ISTAR_X1, ab);
    __m256i y0_ab = avx2_lut128_epi8(ISTAR_Y0, ab);
    __m256i y1_ab = avx2_lut128_epi8(ISTAR_Y1, ab);
    __m256i z0_ab = avx2_lut128_epi8(ISTAR_Z0, ab);
    __m256i z1_ab = avx2_lut128_epi8(ISTAR_Z1, ab);

    // Unpack int8 -> int16 (16 lanes each for a and b)
    #define UNPACK_AB(v, va, vb) \
        __m256i va = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(v)); \
        __m256i vb = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(v, 1));
    UNPACK_AB(w0_ab, aw0, bw0); UNPACK_AB(w1_ab, aw1, bw1);
    UNPACK_AB(x0_ab, ax0, bx0); UNPACK_AB(x1_ab, ax1, bx1);
    UNPACK_AB(y0_ab, ay0, by0); UNPACK_AB(y1_ab, ay1, by1);
    UNPACK_AB(z0_ab, az0, bz0); UNPACK_AB(z1_ab, az1, bz1);
    #undef UNPACK_AB

    __m256i t0, t1, u0, u1, v0, v1, s0, s1;
    // W = (aw*bw - ax*bx - ay*by - az*bz) / 4
    zsqrt5_mul16(aw0, aw1, bw0, bw1, &t0, &t1);
    zsqrt5_mul16(ax0, ax1, bx0, bx1, &u0, &u1);
    zsqrt5_mul16(ay0, ay1, by0, by1, &v0, &v1);
    zsqrt5_mul16(az0, az1, bz0, bz1, &s0, &s1);
    __m256i rw0 = _mm256_srai_epi16(_mm256_sub_epi16(_mm256_sub_epi16(_mm256_sub_epi16(t0, u0), v0), s0), 2);
    __m256i rw1 = _mm256_srai_epi16(_mm256_sub_epi16(_mm256_sub_epi16(_mm256_sub_epi16(t1, u1), v1), s1), 2);

    // X = (aw*bx + ax*bw + ay*bz - az*by) / 4
    zsqrt5_mul16(aw0, aw1, bx0, bx1, &t0, &t1);
    zsqrt5_mul16(ax0, ax1, bw0, bw1, &u0, &u1);
    zsqrt5_mul16(ay0, ay1, bz0, bz1, &v0, &v1);
    zsqrt5_mul16(az0, az1, by0, by1, &s0, &s1);
    __m256i rx0 = _mm256_srai_epi16(_mm256_sub_epi16(_mm256_add_epi16(_mm256_add_epi16(t0, u0), v0), s0), 2);
    __m256i rx1 = _mm256_srai_epi16(_mm256_sub_epi16(_mm256_add_epi16(_mm256_add_epi16(t1, u1), v1), s1), 2);

    // Y = (aw*by - ax*bz + ay*bw + az*bx) / 4
    zsqrt5_mul16(aw0, aw1, by0, by1, &t0, &t1);
    zsqrt5_mul16(ax0, ax1, bz0, bz1, &u0, &u1);
    zsqrt5_mul16(ay0, ay1, bw0, bw1, &v0, &v1);
    zsqrt5_mul16(az0, az1, bx0, bx1, &s0, &s1);
    __m256i ry0 = _mm256_srai_epi16(_mm256_add_epi16(_mm256_add_epi16(_mm256_sub_epi16(t0, u0), v0), s0), 2);
    __m256i ry1 = _mm256_srai_epi16(_mm256_add_epi16(_mm256_add_epi16(_mm256_sub_epi16(t1, u1), v1), s1), 2);

    // Z = (aw*bz + ax*by - ay*bx + az*bw) / 4
    zsqrt5_mul16(aw0, aw1, bz0, bz1, &t0, &t1);
    zsqrt5_mul16(ax0, ax1, by0, by1, &u0, &u1);
    zsqrt5_mul16(ay0, ay1, bx0, bx1, &v0, &v1);
    zsqrt5_mul16(az0, az1, bw0, bw1, &s0, &s1);
    __m256i rz0 = _mm256_srai_epi16(_mm256_add_epi16(_mm256_sub_epi16(_mm256_add_epi16(t0, u0), v0), s0), 2);
    __m256i rz1 = _mm256_srai_epi16(_mm256_add_epi16(_mm256_sub_epi16(_mm256_add_epi16(t1, u1), v1), s1), 2);

    // 8-bit perfect linear hash mod 256
    __m256i h = _mm256_mullo_epi16(rw0, _mm256_set1_epi16(ISTAR_HASH_W[0]));
    h = _mm256_add_epi16(h, _mm256_mullo_epi16(rw1, _mm256_set1_epi16(ISTAR_HASH_W[1])));
    h = _mm256_add_epi16(h, _mm256_mullo_epi16(rx0, _mm256_set1_epi16(ISTAR_HASH_W[2])));
    h = _mm256_add_epi16(h, _mm256_mullo_epi16(rx1, _mm256_set1_epi16(ISTAR_HASH_W[3])));
    h = _mm256_add_epi16(h, _mm256_mullo_epi16(ry0, _mm256_set1_epi16(ISTAR_HASH_W[4])));
    h = _mm256_add_epi16(h, _mm256_mullo_epi16(ry1, _mm256_set1_epi16(ISTAR_HASH_W[5])));
    h = _mm256_add_epi16(h, _mm256_mullo_epi16(rz0, _mm256_set1_epi16(ISTAR_HASH_W[6])));
    h = _mm256_add_epi16(h, _mm256_mullo_epi16(rz1, _mm256_set1_epi16(ISTAR_HASH_W[7])));
    h = _mm256_and_si256(h, _mm256_set1_epi16(0x00FF));

    // Pack 16 uint16 hashes into 16 uint8 lanes
    __m128i h_lo = _mm256_castsi256_si128(h);
    __m128i h_hi = _mm256_extracti128_si256(h, 1);
    __m128i h8 = _mm_packus_epi16(h_lo, h_hi);
    __m256i prod256 = avx2_lut256_epi8(ISTAR_HASH_REV, _mm256_castsi128_si256(h8));
    __m128i prod = _mm256_castsi256_si128(prod256);

    // Branchless absorbing trap propagation: if a >= 120 -> a; else if b >= 120 -> b; else prod
    __m128i c119 = _mm_set1_epi8(119);
    __m128i a_trap = _mm_cmpgt_epi8(a16, c119); // signed compare OK since 0..127
    __m128i b_trap = _mm_cmpgt_epi8(b16, c119);
    __m128i res = _mm_blendv_epi8(prod, b16, b_trap);
    res = _mm_blendv_epi8(res, a16, a_trap);
    return res;
}

// -----------------------------------------------------------------------------
// 3. AVX-512 VBMI Register-Only Constant-Time Algebraic Multiplier (32 lanes!)
//    128-byte LUT = ONE vpermi2b instruction! 256-byte LUT = TWO vpermi2b + mask!
//    ZERO secret-indexed memory accesses!
// -----------------------------------------------------------------------------
typedef struct {
    __m512i w0_lo, w0_hi, w1_lo, w1_hi;
    __m512i x0_lo, x0_hi, x1_lo, x1_hi;
    __m512i y0_lo, y0_hi, y1_lo, y1_hi;
    __m512i z0_lo, z0_hi, z1_lo, z1_hi;
    __m512i rev0, rev1, rev2, rev3;
} istar_avx512_ctx_t;

static void istar_avx512_init(istar_avx512_ctx_t *ctx) {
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

static inline void zsqrt5_mul32(__m512i p0, __m512i p1, __m512i q0, __m512i q1,
                                __m512i *r0, __m512i *r1) {
    __m512i five = _mm512_set1_epi16(5);
    *r0 = _mm512_add_epi16(_mm512_mullo_epi16(p0, q0),
                           _mm512_mullo_epi16(five, _mm512_mullo_epi16(p1, q1)));
    *r1 = _mm512_add_epi16(_mm512_mullo_epi16(p0, q1),
                           _mm512_mullo_epi16(p1, q0));
}

// 32-lane constant-time AVX-512 VBMI algebraic I* multiplier!
// Packs 32 lanes of a (low 256 bits) + 32 lanes of b (high 256 bits) into ONE ZMM
// so EVERY coordinate lookup for BOTH a and b is literally ONE vpermi2b instruction!
__attribute__((noinline))
__m256i istar_mul32_ct_avx512(const istar_avx512_ctx_t *ctx, __m256i a32, __m256i b32) {
    __m256i mask7 = _mm256_set1_epi8(127);
    a32 = _mm256_and_si256(a32, mask7);
    b32 = _mm256_and_si256(b32, mask7);

    __m512i ab = _mm512_inserti64x4(_mm512_castsi256_si512(a32), b32, 1);

    // 8 single-instruction vpermi2b lookups fetch ALL 8 coords for 32 a's AND 32 b's!
    __m512i w0_ab = _mm512_permutex2var_epi8(ctx->w0_lo, ab, ctx->w0_hi);
    __m512i w1_ab = _mm512_permutex2var_epi8(ctx->w1_lo, ab, ctx->w1_hi);
    __m512i x0_ab = _mm512_permutex2var_epi8(ctx->x0_lo, ab, ctx->x0_hi);
    __m512i x1_ab = _mm512_permutex2var_epi8(ctx->x1_lo, ab, ctx->x1_hi);
    __m512i y0_ab = _mm512_permutex2var_epi8(ctx->y0_lo, ab, ctx->y0_hi);
    __m512i y1_ab = _mm512_permutex2var_epi8(ctx->y1_lo, ab, ctx->y1_hi);
    __m512i z0_ab = _mm512_permutex2var_epi8(ctx->z0_lo, ab, ctx->z0_hi);
    __m512i z1_ab = _mm512_permutex2var_epi8(ctx->z1_lo, ab, ctx->z1_hi);

    #define UNPACK32(v, va, vb) \
        __m512i va = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(v)); \
        __m512i vb = _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(v, 1));
    UNPACK32(w0_ab, aw0, bw0); UNPACK32(w1_ab, aw1, bw1);
    UNPACK32(x0_ab, ax0, bx0); UNPACK32(x1_ab, ax1, bx1);
    UNPACK32(y0_ab, ay0, by0); UNPACK32(y1_ab, ay1, by1);
    UNPACK32(z0_ab, az0, bz0); UNPACK32(z1_ab, az1, bz1);
    #undef UNPACK32

    __m512i t0, t1, u0, u1, v0, v1, s0, s1;
    // W
    zsqrt5_mul32(aw0, aw1, bw0, bw1, &t0, &t1);
    zsqrt5_mul32(ax0, ax1, bx0, bx1, &u0, &u1);
    zsqrt5_mul32(ay0, ay1, by0, by1, &v0, &v1);
    zsqrt5_mul32(az0, az1, bz0, bz1, &s0, &s1);
    __m512i rw0 = _mm512_srai_epi16(_mm512_sub_epi16(_mm512_sub_epi16(_mm512_sub_epi16(t0, u0), v0), s0), 2);
    __m512i rw1 = _mm512_srai_epi16(_mm512_sub_epi16(_mm512_sub_epi16(_mm512_sub_epi16(t1, u1), v1), s1), 2);

    // X
    zsqrt5_mul32(aw0, aw1, bx0, bx1, &t0, &t1);
    zsqrt5_mul32(ax0, ax1, bw0, bw1, &u0, &u1);
    zsqrt5_mul32(ay0, ay1, bz0, bz1, &v0, &v1);
    zsqrt5_mul32(az0, az1, by0, by1, &s0, &s1);
    __m512i rx0 = _mm512_srai_epi16(_mm512_sub_epi16(_mm512_add_epi16(_mm512_add_epi16(t0, u0), v0), s0), 2);
    __m512i rx1 = _mm512_srai_epi16(_mm512_sub_epi16(_mm512_add_epi16(_mm512_add_epi16(t1, u1), v1), s1), 2);

    // Y
    zsqrt5_mul32(aw0, aw1, by0, by1, &t0, &t1);
    zsqrt5_mul32(ax0, ax1, bz0, bz1, &u0, &u1);
    zsqrt5_mul32(ay0, ay1, bw0, bw1, &v0, &v1);
    zsqrt5_mul32(az0, az1, bx0, bx1, &s0, &s1);
    __m512i ry0 = _mm512_srai_epi16(_mm512_add_epi16(_mm512_add_epi16(_mm512_sub_epi16(t0, u0), v0), s0), 2);
    __m512i ry1 = _mm512_srai_epi16(_mm512_add_epi16(_mm512_add_epi16(_mm512_sub_epi16(t1, u1), v1), s1), 2);

    // Z
    zsqrt5_mul32(aw0, aw1, bz0, bz1, &t0, &t1);
    zsqrt5_mul32(ax0, ax1, by0, by1, &u0, &u1);
    zsqrt5_mul32(ay0, ay1, bx0, bx1, &v0, &v1);
    zsqrt5_mul32(az0, az1, bw0, bw1, &s0, &s1);
    __m512i rz0 = _mm512_srai_epi16(_mm512_add_epi16(_mm512_sub_epi16(_mm512_add_epi16(t0, u0), v0), s0), 2);
    __m512i rz1 = _mm512_srai_epi16(_mm512_add_epi16(_mm512_sub_epi16(_mm512_add_epi16(t1, u1), v1), s1), 2);

    // 8-bit perfect linear hash mod 256
    __m512i h = _mm512_mullo_epi16(rw0, _mm512_set1_epi16(ISTAR_HASH_W[0]));
    h = _mm512_add_epi16(h, _mm512_mullo_epi16(rw1, _mm512_set1_epi16(ISTAR_HASH_W[1])));
    h = _mm512_add_epi16(h, _mm512_mullo_epi16(rx0, _mm512_set1_epi16(ISTAR_HASH_W[2])));
    h = _mm512_add_epi16(h, _mm512_mullo_epi16(rx1, _mm512_set1_epi16(ISTAR_HASH_W[3])));
    h = _mm512_add_epi16(h, _mm512_mullo_epi16(ry0, _mm512_set1_epi16(ISTAR_HASH_W[4])));
    h = _mm512_add_epi16(h, _mm512_mullo_epi16(ry1, _mm512_set1_epi16(ISTAR_HASH_W[5])));
    h = _mm512_add_epi16(h, _mm512_mullo_epi16(rz0, _mm512_set1_epi16(ISTAR_HASH_W[6])));
    h = _mm512_add_epi16(h, _mm512_mullo_epi16(rz1, _mm512_set1_epi16(ISTAR_HASH_W[7])));

    // Truncate 32 int16 -> 32 uint8
    __m256i h8 = _mm512_cvtepi16_epi8(h);
    __m512i h512 = _mm512_castsi256_si512(h8);

    // 256-byte register-only lookup via TWO vpermi2b + 1 masked select!
    __m512i lo_res = _mm512_permutex2var_epi8(ctx->rev0, h512, ctx->rev1);
    __m512i hi_res = _mm512_permutex2var_epi8(ctx->rev2, h512, ctx->rev3);
    __mmask64 hi_bit = _mm512_test_epi8_mask(h512, _mm512_set1_epi8((char)0x80));
    __m256i prod = _mm512_castsi512_si256(_mm512_mask_mov_epi8(lo_res, hi_bit, hi_res));

    // Branchless absorbing trap propagation
    __mmask32 a_trap = _mm256_cmpgt_epi8_mask(a32, _mm256_set1_epi8(119));
    __mmask32 b_trap = _mm256_cmpgt_epi8_mask(b32, _mm256_set1_epi8(119));
    __m256i res = _mm256_mask_mov_epi8(prod, b_trap, b32);
    res = _mm256_mask_mov_epi8(res, a_trap, a32);
    return res;
}

// Single-word 8-lane (I*)^8 constant-time multiplier (1 uint64_t -> 1 uint64_t)
static inline uint64_t istar_mul8_ct_avx512(const istar_avx512_ctx_t *ctx, uint64_t a, uint64_t b) {
    __m256i va = _mm256_castsi128_si256(_mm_cvtsi64_si128((long long)a));
    __m256i vb = _mm256_castsi128_si256(_mm_cvtsi64_si128((long long)b));
    __m256i vr = istar_mul32_ct_avx512(ctx, va, vb);
    return (uint64_t)_mm_cvtsi128_si64(_mm256_castsi256_si128(vr));
}

// Timing helper
static double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

// Welch's t-test (dudect-style) constant-time side-channel audit
typedef struct { double n, mean, m2; } welford_t;
static void welford_push(welford_t *w, double x) {
    w->n += 1.0;
    double d = x - w->mean;
    w->mean += d / w->n;
    w->m2 += d * (x - w->mean);
}
static double welch_t(welford_t a, welford_t b) {
    double va = a.m2 / (a.n - 1.0);
    double vb = b.m2 / (b.n - 1.0);
    double denom = sqrt(va / a.n + vb / b.n);
    return denom > 0.0 ? (a.mean - b.mean) / denom : 0.0;
}

int main(void) {
    istar_avx512_ctx_t ctx;
    istar_avx512_init(&ctx);

    // 1. Exhaustive 16,384 / 16,384 parity verification
    int err_lin = 0, err_avx2 = 0, err_avx512 = 0;
    for (int a = 0; a < 128; a++) {
        // Test linear on subset of rows (first 4 + traps) + full AVX2/AVX512 on ALL 16,384!
        if (a < 4 || a >= 120) {
            for (int b = 0; b < 128; b++) {
                if (istar_mul_ct_linear(a, b) != istar_mul_l1_ref(a, b)) err_lin++;
            }
        }
        // AVX2 16-lane sweep across all b=0..127
        for (int b0 = 0; b0 < 128; b0 += 16) {
            uint8_t aa[16], bb[16], rr[16];
            for (int k = 0; k < 16; k++) { aa[k] = (uint8_t)a; bb[k] = (uint8_t)(b0 + k); }
            __m128i vr = istar_mul16_ct_avx2(_mm_loadu_si128((const __m128i *)aa),
                                             _mm_loadu_si128((const __m128i *)bb));
            _mm_storeu_si128((__m128i *)rr, vr);
            for (int k = 0; k < 16; k++) {
                if (rr[k] != istar_mul_l1_ref(aa[k], bb[k])) err_avx2++;
            }
        }
        // AVX-512 32-lane sweep across all b=0..127
        for (int b0 = 0; b0 < 128; b0 += 32) {
            uint8_t aa[32], bb[32], rr[32];
            for (int k = 0; k < 32; k++) { aa[k] = (uint8_t)a; bb[k] = (uint8_t)(b0 + k); }
            __m256i vr = istar_mul32_ct_avx512(&ctx,
                                               _mm256_loadu_si256((const __m256i *)aa),
                                               _mm256_loadu_si256((const __m256i *)bb));
            _mm256_storeu_si256((__m256i *)rr, vr);
            for (int k = 0; k < 32; k++) {
                if (rr[k] != istar_mul_l1_ref(aa[k], bb[k])) err_avx512++;
            }
        }
    }
    printf("PARITY: linear_sample_err=%d avx2_16384_err=%d avx512_16384_err=%d\n",
           err_lin, err_avx2, err_avx512);
    if (err_lin || err_avx2 || err_avx512) return 1;

    // 2. Benchmarks
    const int N_LIN = 50000;
    volatile uint8_t sink8 = 0;
    uint8_t acc = 7;
    double t0 = now_ns();
    for (int i = 0; i < N_LIN; i++) acc = istar_mul_ct_linear(acc, (uint8_t)((i * 37 + 13) % 120));
    double ns_lin = (now_ns() - t0) / N_LIN;
    sink8 = acc;

    const int N_L1 = 20000000;
    acc = 7;
    t0 = now_ns();
    for (int i = 0; i < N_L1; i++) acc = istar_mul_l1_ref(acc, (uint8_t)((i * 37 + 13) % 120));
    double ns_l1 = (now_ns() - t0) / N_L1;
    sink8 = acc;

    // AVX2 serial latency (16-lane dependent chain)
    const int N_AVX2 = 4000000;
    __m128i va2 = _mm_set1_epi8(7), vb2 = _mm_set1_epi8(23);
    t0 = now_ns();
    for (int i = 0; i < N_AVX2; i++) va2 = istar_mul16_ct_avx2(va2, vb2);
    double ns_avx2_call = (now_ns() - t0) / N_AVX2;
    double ns_avx2_per_op = ns_avx2_call / 16.0;
    sink8 ^= (uint8_t)_mm_extract_epi8(va2, 0);

    // AVX-512 serial latency (32-lane dependent chain)
    const int N_AVX512 = 10000000;
    __m256i va5 = _mm256_set1_epi8(7), vb5 = _mm256_set1_epi8(23);
    t0 = now_ns();
    for (int i = 0; i < N_AVX512; i++) va5 = istar_mul32_ct_avx512(&ctx, va5, vb5);
    double ns_avx512_call = (now_ns() - t0) / N_AVX512;
    double ns_avx512_per_op = ns_avx512_call / 32.0;
    sink8 ^= (uint8_t)_mm256_extract_epi8(va5, 0);

    // AVX-512 4-way independent throughput (128 lanes/iter)
    __m256i p0 = _mm256_set1_epi8(3), p1 = _mm256_set1_epi8(5), p2 = _mm256_set1_epi8(9), p3 = _mm256_set1_epi8(11);
    t0 = now_ns();
    for (int i = 0; i < N_AVX512; i++) {
        p0 = istar_mul32_ct_avx512(&ctx, p0, vb5);
        p1 = istar_mul32_ct_avx512(&ctx, p1, vb5);
        p2 = istar_mul32_ct_avx512(&ctx, p2, vb5);
        p3 = istar_mul32_ct_avx512(&ctx, p3, vb5);
    }
    double dt_tp = now_ns() - t0;
    double gops_avx512_1c = (double)N_AVX512 * 128.0 / dt_tp; // ops/ns = Gops/s
    sink8 ^= (uint8_t)_mm256_extract_epi8(_mm256_xor_si256(_mm256_xor_si256(p0, p1), _mm256_xor_si256(p2, p3)), 0);

    // 8-lane (I*)^8 uint64_t wrapper latency
    volatile uint64_t acc64 = 0x0102030405060708ULL;
    uint64_t step64 = 0x1112131415161718ULL;
    t0 = now_ns();
    for (int i = 0; i < N_AVX512; i++) acc64 = istar_mul8_ct_avx512(&ctx, acc64, step64);
    double ns_mul8_word = (now_ns() - t0) / N_AVX512;

    printf("BENCH_NS: l1_ref=%.2f ct_linear=%.2f avx2_16lane_call=%.2f avx2_per_op=%.2f avx512_32lane_call=%.2f avx512_per_op=%.2f avx512_mul8_word=%.2f avx512_1core_gops=%.3f\n",
           ns_l1, ns_lin, ns_avx2_call, ns_avx2_per_op, ns_avx512_call, ns_avx512_per_op, ns_mul8_word, gops_avx512_1c);

    // 3. dudect-style Welch's t-test (1,000,000 samples per class, fixed vs random)
    const int SAMPLES = 1000000;
    welford_t w_fix_512 = {0}, w_rnd_512 = {0};
    welford_t w_fix_2 = {0}, w_rnd_2 = {0};
    uint64_t rng = 0x9e3779b97f4a7c15ULL;
    unsigned aux;
    __m256i fix_a = _mm256_set1_epi8(0), fix_b = _mm256_set1_epi8(1);
    __m128i fix_a2 = _mm_set1_epi8(0), fix_b2 = _mm_set1_epi8(1);

    for (int i = 0; i < SAMPLES; i++) {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        uint64_t r = rng * 2685821657736338717ULL;
        int cls = (int)(r & 1);
        __m256i ta = cls ? _mm256_set1_epi8((char)((r >> 8) & 127)) : fix_a;
        __m256i tb = cls ? _mm256_set1_epi8((char)((r >> 16) & 127)) : fix_b;
        uint64_t c0 = __rdtscp(&aux);
        __m256i out = istar_mul32_ct_avx512(&ctx, ta, tb);
        uint64_t c1 = __rdtscp(&aux);
        sink8 ^= (uint8_t)_mm256_extract_epi8(out, 0);
        uint64_t dt = c1 - c0;
        if (dt < 500) { // crop OS interrupt outliers per dudect protocol
            if (cls == 0) welford_push(&w_fix_512, (double)dt);
            else          welford_push(&w_rnd_512, (double)dt);
        }

        __m128i ta2 = cls ? _mm_set1_epi8((char)((r >> 24) & 127)) : fix_a2;
        __m128i tb2 = cls ? _mm_set1_epi8((char)((r >> 32) & 127)) : fix_b2;
        c0 = __rdtscp(&aux);
        __m128i out2 = istar_mul16_ct_avx2(ta2, tb2);
        c1 = __rdtscp(&aux);
        sink8 ^= (uint8_t)_mm_extract_epi8(out2, 0);
        dt = c1 - c0;
        if (dt < 1000) {
            if (cls == 0) welford_push(&w_fix_2, (double)dt);
            else          welford_push(&w_rnd_2, (double)dt);
        }
    }
    double t_512 = welch_t(w_fix_512, w_rnd_512);
    double t_2   = welch_t(w_fix_2, w_rnd_2);
    printf("DUDECT_WELCH_T: avx512_t=%.3f (fix=%.2f cyc, rnd=%.2f cyc) avx2_t=%.3f (fix=%.2f cyc, rnd=%.2f cyc)\n",
           t_512, w_fix_512.mean, w_rnd_512.mean, t_2, w_fix_2.mean, w_rnd_2.mean);
    (void)sink8;
    return 0;
}
