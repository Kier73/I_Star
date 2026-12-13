#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include <immintrin.h>
#include <x86intrin.h>
#include "istar_tables.h"

static inline uint8_t istar_mul_l1_ref(uint8_t a, uint8_t b) {
    return ISTAR_MUL[a & 127][b & 127];
}

// Fast 5*x via (x << 2) + x (2 cycles, zero multiply port pressure)
static inline __m512i mul5_512(__m512i x) {
    return _mm512_add_epi16(_mm512_slli_epi16(x, 2), x);
}
static inline __m256i mul5_256(__m256i x) {
    return _mm256_add_epi16(_mm256_slli_epi16(x, 2), x);
}
static inline __m128i mul5_128(__m128i x) {
    return _mm_add_epi16(_mm_slli_epi16(x, 2), x);
}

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

// Optimized 32-lane AVX-512 VBMI constant-time algebraic I* multiplier
// Factors out 5* and uses shift-add: cuts 16 vpmullw instructions!
__attribute__((noinline))
__m256i istar_mul32_ct_avx512(const istar_avx512_ctx_t *ctx, __m256i a32, __m256i b32) {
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

    // W = (aw*bw - ax*bx - ay*by - az*bz) / 4
    __m512i rw0 = _mm512_srai_epi16(A(S(S(S(M(aw0,bw0), M(ax0,bx0)), M(ay0,by0)), M(az0,bz0)),
                                      mul5_512(S(S(S(M(aw1,bw1), M(ax1,bx1)), M(ay1,by1)), M(az1,bz1)))), 2);
    __m512i rw1 = _mm512_srai_epi16(S(S(S(A(M(aw0,bw1), M(aw1,bw0)), A(M(ax0,bx1), M(ax1,bx0))),
                                        A(M(ay0,by1), M(ay1,by0))), A(M(az0,bz1), M(az1,bz0))), 2);

    // X = (aw*bx + ax*bw + ay*bz - az*by) / 4
    __m512i rx0 = _mm512_srai_epi16(A(S(A(A(M(aw0,bx0), M(ax0,bw0)), M(ay0,bz0)), M(az0,by0)),
                                      mul5_512(S(A(A(M(aw1,bx1), M(ax1,bw1)), M(ay1,bz1)), M(az1,by1)))), 2);
    __m512i rx1 = _mm512_srai_epi16(S(A(A(A(M(aw0,bx1), M(aw1,bx0)), A(M(ax0,bw1), M(ax1,bw0))),
                                        A(M(ay0,bz1), M(ay1,bz0))), A(M(az0,by1), M(az1,by0))), 2);

    // Y = (aw*by - ax*bz + ay*bw + az*bx) / 4
    __m512i ry0 = _mm512_srai_epi16(A(A(A(S(M(aw0,by0), M(ax0,bz0)), M(ay0,bw0)), M(az0,bx0)),
                                      mul5_512(A(A(S(M(aw1,by1), M(ax1,bz1)), M(ay1,bw1)), M(az1,bx1)))), 2);
    __m512i ry1 = _mm512_srai_epi16(A(A(S(A(M(aw0,by1), M(aw1,by0)), A(M(ax0,bz1), M(ax1,bz0))),
                                        A(M(ay0,bw1), M(ay1,bw0))), A(M(az0,bx1), M(az1,bx0))), 2);

    // Z = (aw*bz + ax*by - ay*bx + az*bw) / 4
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
    res = _mm256_mask_mov_epi8(res, a_trap, a32);
    return res;
}

// Fast 8-lane (I*)^8 uint64_t constant-time multiplier using 128-bit arithmetic + VBMI LUT!
__attribute__((noinline))
uint64_t istar_mul8_ct_xmm_vbmi(const istar_avx512_ctx_t *ctx, uint64_t a64, uint64_t b64) {
    a64 &= 0x7F7F7F7F7F7F7F7FULL;
    b64 &= 0x7F7F7F7F7F7F7F7FULL;
    // Pack a64 in bytes 0..7, b64 in bytes 8..15 of 128-bit lane!
    __m128i ab128 = _mm_set_epi64x((long long)b64, (long long)a64);
    __m512i ab = _mm512_castsi128_si512(ab128);

    // 8 VBMI register lookups fetch all 8 coords for both a (bytes 0..7) and b (bytes 8..15)
    #define FETCH8(lo, hi, va, vb) \
        __m128i _v_##va = _mm512_castsi512_si128(_mm512_permutex2var_epi8(ctx->lo, ab, ctx->hi)); \
        __m128i va = _mm_cvtepi8_epi16(_v_##va); \
        __m128i vb = _mm_cvtepi8_epi16(_mm_srli_si128(_v_##va, 8));
    FETCH8(w0_lo, w0_hi, aw0, bw0); FETCH8(w1_lo, w1_hi, aw1, bw1);
    FETCH8(x0_lo, x0_hi, ax0, bx0); FETCH8(x1_lo, x1_hi, ax1, bx1);
    FETCH8(y0_lo, y0_hi, ay0, by0); FETCH8(y1_lo, y1_hi, ay1, by1);
    FETCH8(z0_lo, z0_hi, az0, bz0); FETCH8(z1_lo, z1_hi, az1, bz1);
    #undef FETCH8

    #define M(p,q) _mm_mullo_epi16((p),(q))
    #define A(p,q) _mm_add_epi16((p),(q))
    #define S(p,q) _mm_sub_epi16((p),(q))

    __m128i rw0 = _mm_srai_epi16(A(S(S(S(M(aw0,bw0), M(ax0,bx0)), M(ay0,by0)), M(az0,bz0)),
                                   mul5_128(S(S(S(M(aw1,bw1), M(ax1,bx1)), M(ay1,by1)), M(az1,bz1)))), 2);
    __m128i rw1 = _mm_srai_epi16(S(S(S(A(M(aw0,bw1), M(aw1,bw0)), A(M(ax0,bx1), M(ax1,bx0))),
                                     A(M(ay0,by1), M(ay1,by0))), A(M(az0,bz1), M(az1,bz0))), 2);

    __m128i rx0 = _mm_srai_epi16(A(S(A(A(M(aw0,bx0), M(ax0,bw0)), M(ay0,bz0)), M(az0,by0)),
                                   mul5_128(S(A(A(M(aw1,bx1), M(ax1,bw1)), M(ay1,bz1)), M(az1,by1)))), 2);
    __m128i rx1 = _mm_srai_epi16(S(A(A(A(M(aw0,bx1), M(aw1,bx0)), A(M(ax0,bw1), M(ax1,bw0))),
                                     A(M(ay0,bz1), M(ay1,bz0))), A(M(az0,by1), M(az1,by0))), 2);

    __m128i ry0 = _mm_srai_epi16(A(A(A(S(M(aw0,by0), M(ax0,bz0)), M(ay0,bw0)), M(az0,bx0)),
                                   mul5_128(A(A(S(M(aw1,by1), M(ax1,bz1)), M(ay1,bw1)), M(az1,bx1)))), 2);
    __m128i ry1 = _mm_srai_epi16(A(A(S(A(M(aw0,by1), M(aw1,by0)), A(M(ax0,bz1), M(ax1,bz0))),
                                     A(M(ay0,bw1), M(ay1,bw0))), A(M(az0,bx1), M(az1,bx0))), 2);

    __m128i rz0 = _mm_srai_epi16(A(A(S(A(M(aw0,bz0), M(ax0,by0)), M(ay0,bx0)), M(az0,bw0)),
                                   mul5_128(A(S(A(M(aw1,bz1), M(ax1,by1)), M(ay1,bx1)), M(az1,bw1)))), 2);
    __m128i rz1 = _mm_srai_epi16(A(S(A(A(M(aw0,bz1), M(aw1,bz0)), A(M(ax0,by1), M(ax1,by0))),
                                     A(M(ay0,bx1), M(ay1,bx0))), A(M(az0,bw1), M(az1,bw0))), 2);
    #undef M
    #undef A
    #undef S

    __m128i h = _mm_mullo_epi16(rw0, _mm_set1_epi16(ISTAR_HASH_W[0]));
    h = _mm_add_epi16(h, _mm_mullo_epi16(rw1, _mm_set1_epi16(ISTAR_HASH_W[1])));
    h = _mm_add_epi16(h, _mm_mullo_epi16(rx0, _mm_set1_epi16(ISTAR_HASH_W[2])));
    h = _mm_add_epi16(h, _mm_mullo_epi16(rx1, _mm_set1_epi16(ISTAR_HASH_W[3])));
    h = _mm_add_epi16(h, _mm_mullo_epi16(ry0, _mm_set1_epi16(ISTAR_HASH_W[4])));
    h = _mm_add_epi16(h, _mm_mullo_epi16(ry1, _mm_set1_epi16(ISTAR_HASH_W[5])));
    h = _mm_add_epi16(h, _mm_mullo_epi16(rz0, _mm_set1_epi16(ISTAR_HASH_W[6])));
    h = _mm_add_epi16(h, _mm_mullo_epi16(rz1, _mm_set1_epi16(ISTAR_HASH_W[7])));
    h = _mm_and_si128(h, _mm_set1_epi16(0x00FF));

    __m128i h8 = _mm_packus_epi16(h, _mm_setzero_si128());
    __m512i h512 = _mm512_castsi128_si512(h8);
    __m512i lo_res = _mm512_permutex2var_epi8(ctx->rev0, h512, ctx->rev1);
    __m512i hi_res = _mm512_permutex2var_epi8(ctx->rev2, h512, ctx->rev3);
    __mmask64 hi_bit = _mm512_test_epi8_mask(h512, _mm512_set1_epi8((char)0x80));
    __m128i prod = _mm512_castsi512_si128(_mm512_mask_mov_epi8(lo_res, hi_bit, hi_res));

    __m128i a_v = _mm_cvtsi64_si128((long long)a64);
    __m128i b_v = _mm_cvtsi64_si128((long long)b64);
    __m128i c119 = _mm_set1_epi8(119);
    __m128i res = _mm_blendv_epi8(prod, b_v, _mm_cmpgt_epi8(b_v, c119));
    res = _mm_blendv_epi8(res, a_v, _mm_cmpgt_epi8(a_v, c119));
    return (uint64_t)_mm_cvtsi128_si64(res);
}

static double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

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

    // Exhaustive 16,384 / 16,384 parity for both 32-lane and 8-lane
    int err32 = 0, err8 = 0;
    for (int a = 0; a < 128; a++) {
        for (int b0 = 0; b0 < 128; b0 += 32) {
            uint8_t aa[32], bb[32], rr[32];
            for (int k = 0; k < 32; k++) { aa[k] = (uint8_t)a; bb[k] = (uint8_t)(b0 + k); }
            __m256i vr = istar_mul32_ct_avx512(&ctx,
                                               _mm256_loadu_si256((const __m256i *)aa),
                                               _mm256_loadu_si256((const __m256i *)bb));
            _mm256_storeu_si256((__m256i *)rr, vr);
            for (int k = 0; k < 32; k++) if (rr[k] != istar_mul_l1_ref(aa[k], bb[k])) err32++;
        }
        for (int b0 = 0; b0 < 128; b0 += 8) {
            uint64_t a64 = 0, b64 = 0;
            for (int k = 0; k < 8; k++) {
                a64 |= ((uint64_t)a << (8 * k));
                b64 |= ((uint64_t)(b0 + k) << (8 * k));
            }
            uint64_t r64 = istar_mul8_ct_xmm_vbmi(&ctx, a64, b64);
            for (int k = 0; k < 8; k++) {
                uint8_t got = (uint8_t)((r64 >> (8 * k)) & 0xFF);
                if (got != istar_mul_l1_ref(a, b0 + k)) err8++;
            }
        }
    }
    printf("PARITY_V2: avx512_32lane_err=%d xmm_vbmi_8lane_err=%d\n", err32, err8);
    if (err32 || err8) return 1;

    // Benchmarks
    const int N = 10000000;
    volatile uint64_t sink = 0;
    __m256i va5 = _mm256_set1_epi8(7), vb5 = _mm256_set1_epi8(23);
    double t0 = now_ns();
    for (int i = 0; i < N; i++) va5 = istar_mul32_ct_avx512(&ctx, va5, vb5);
    double ns_32_call = (now_ns() - t0) / N;
    sink ^= (uint64_t)_mm256_extract_epi8(va5, 0);

    // 4-way pipelined throughput (128 lanes/iter)
    __m256i p0 = _mm256_set1_epi8(3), p1 = _mm256_set1_epi8(5), p2 = _mm256_set1_epi8(9), p3 = _mm256_set1_epi8(11);
    t0 = now_ns();
    for (int i = 0; i < N; i++) {
        p0 = istar_mul32_ct_avx512(&ctx, p0, vb5);
        p1 = istar_mul32_ct_avx512(&ctx, p1, vb5);
        p2 = istar_mul32_ct_avx512(&ctx, p2, vb5);
        p3 = istar_mul32_ct_avx512(&ctx, p3, vb5);
    }
    double gops_1c = (double)N * 128.0 / (now_ns() - t0);
    sink ^= (uint64_t)_mm256_extract_epi8(_mm256_xor_si256(_mm256_xor_si256(p0, p1), _mm256_xor_si256(p2, p3)), 0);

    // 8-lane (I*)^8 latency
    uint64_t acc64 = 0x0102030405060708ULL, step64 = 0x1112131415161718ULL;
    t0 = now_ns();
    for (int i = 0; i < N; i++) acc64 = istar_mul8_ct_xmm_vbmi(&ctx, acc64, step64);
    double ns_8_word = (now_ns() - t0) / N;
    sink ^= acc64;

    printf("BENCH_V2: avx512_32lane_call=%.2f ns (%.2f ns/op) gops_1core=%.3f xmm_vbmi_8lane_word=%.2f ns (%.2f ns/lane)\n",
           ns_32_call, ns_32_call / 32.0, gops_1c, ns_8_word, ns_8_word / 8.0);

    // Clean dudect (pre-generated arrays, zero branches inside timing window, lfence serialized!)
    const int M = 1000000;
    uint64_t *in_a = malloc(M * sizeof(uint64_t));
    uint64_t *in_b = malloc(M * sizeof(uint64_t));
    uint8_t  *cls  = malloc(M);
    uint64_t rng = 0x9e3779b97f4a7c15ULL;
    for (int i = 0; i < M; i++) {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        uint64_t r = rng * 2685821657736338717ULL;
        cls[i] = (uint8_t)(r & 1);
        if (cls[i] == 0) {
            in_a[i] = 0x0000000000000000ULL; // fixed identity
            in_b[i] = 0x0101010101010101ULL; // fixed -1
        } else {
            in_a[i] = r & 0x7F7F7F7F7F7F7F7FULL; // random including traps 120..127!
            in_b[i] = (r >> 7) & 0x7F7F7F7F7F7F7F7FULL;
        }
    }

    welford_t w0 = {0}, w1 = {0};
    unsigned aux;
    // Warmup
    for (int i = 0; i < 10000; i++) sink ^= istar_mul8_ct_xmm_vbmi(&ctx, in_a[i], in_b[i]);

    for (int i = 0; i < M; i++) {
        uint64_t a = in_a[i], b = in_b[i];
        _mm_lfence();
        uint64_t c0 = __rdtscp(&aux);
        uint64_t out = istar_mul8_ct_xmm_vbmi(&ctx, a, b);
        uint64_t c1 = __rdtscp(&aux);
        _mm_lfence();
        sink ^= out;
        uint64_t dt = c1 - c0;
        if (dt < 400) {
            if (cls[i] == 0) welford_push(&w0, (double)dt);
            else             welford_push(&w1, (double)dt);
        }
    }
    double t_val = welch_t(w0, w1);
    printf("DUDECT_CLEAN_XMM_VBMI: welch_t=%.3f (fix_mean=%.2f cyc n=%.0f, rnd_mean=%.2f cyc n=%.0f) PASS=%s\n",
           t_val, w0.mean, w0.n, w1.mean, w1.n, fabs(t_val) < 4.5 ? "YES" : "NO");

    free(in_a); free(in_b); free(cls);
    (void)sink;
    return 0;
}
