/*
 * kr_hqm_hal.h — Hardware-Agnostic Multi-Target Algebraic Monoid HAL (v0.7)
 *
 * Compiles ONE algebraic monoid IR across:
 *   - KR_TARGET_SCALAR       : 100% Pure ISO C11 + 64-bit SWAR (ZERO SIMD, ZERO <immintrin.h>)
 *   - KR_TARGET_PORTABLE_VEC : Portable C11 vector_size(16) + __builtin_shuffle (ZERO <immintrin.h>)
 *                              Maps symmetrically to x86 PSHUFB, ARM64 NEON TBL, WASM i8x16.swizzle, RVV vrgather.
 *   - KR_TARGET_NATIVE_AVX2  : Native x86_64 AVX2 + PCLMULQDQ peak ceiling
 *   - Native ARM64 NEON / WASM SIMD128 paths included conditionally for direct cross-compilation.
 */
#ifndef KR_HQM_HAL_H
#define KR_HQM_HAL_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>

/* Default target selection if none explicitly specified */
#if !defined(KR_TARGET_SCALAR) && !defined(KR_TARGET_PORTABLE_VEC) && !defined(KR_TARGET_NATIVE_AVX2)
#  if defined(__AVX2__) && defined(__PCLMUL__)
#    define KR_TARGET_NATIVE_AVX2 1
#  elif defined(__GNUC__) || defined(__clang__)
#    define KR_TARGET_PORTABLE_VEC 1
#  else
#    define KR_TARGET_SCALAR 1
#  endif
#endif

#if defined(KR_TARGET_NATIVE_AVX2)
#  include <immintrin.h>
#  include <wmmintrin.h>
#elif defined(__ARM_NEON) && !defined(KR_TARGET_SCALAR)
#  include <arm_neon.h>
#elif defined(__wasm_simd128__) && !defined(KR_TARGET_SCALAR)
#  include <wasm_simd128.h>
#endif

/* =========================================================================
 * 1. Universal Zero-SIMD Pure-C11 SWAR Primitives (Work on EVERY 64-bit CPU)
 * ========================================================================= */

/* Portable 6-op Prefix-XOR (exact algebraic equivalent of PCLMULQDQ by ~0ULL) */
static inline uint64_t kr_prefix_xor64_swar(uint64_t m) {
    m ^= m << 1;
    m ^= m << 2;
    m ^= m << 4;
    m ^= m << 8;
    m ^= m << 16;
    m ^= m << 32;
    return m;
}

static inline uint64_t kr_prefix_xor64(uint64_t m) {
#if defined(KR_TARGET_NATIVE_AVX2)
    return (uint64_t)_mm_cvtsi128_si64(
        _mm_clmulepi64_si128(_mm_cvtsi64_si128((long long)m), _mm_set1_epi8(-1), 0x00));
#elif defined(__ARM_FEATURE_CRYPTO) && !defined(KR_TARGET_SCALAR)
    return (uint64_t)vmull_p64((poly64_t)m, ~(poly64_t)0ULL);
#else
    return kr_prefix_xor64_swar(m);
#endif
}

/* Exact 64-bit SWAR odd-escape-run carry (100% pure ISO C11 on all targets!) */
static inline uint64_t kr_compute_escaped_64(uint64_t bs, uint64_t *prev_esc_io) {
    uint64_t prev = *prev_esc_io;
    uint64_t active_bs = bs & ~prev;
    if (__builtin_expect(active_bs == 0ULL, 1)) {
        *prev_esc_io = 0ULL;
        return prev;
    }
    uint64_t starts = active_bs & ~(active_bs << 1);
    uint64_t even_starts = starts & 0x5555555555555555ULL;
    uint64_t odd_starts  = starts & 0xAAAAAAAAAAAAAAAAULL;
    uint64_t even_carries = active_bs + even_starts;
    uint64_t odd_carries  = active_bs + odd_starts;
    uint64_t even_zone = even_carries ^ active_bs;
    uint64_t odd_zone  = odd_carries  ^ active_bs;
    uint64_t escaped = prev | (even_zone & 0xAAAAAAAAAAAAAAAAULL) | (odd_zone & 0x5555555555555555ULL);
    *prev_esc_io = (uint64_t)(odd_carries < active_bs);
    return escaped;
}

/* Pure-C11 64-bit SWAR: pack MSB of each byte in w into low 8 bits (bit i = byte i MSB) */
static inline uint64_t kr_swar_pack_msbs(uint64_t msb_word) {
    /* msb_word has only bit 7 set in matching bytes (0x80 or 0x00 per byte).
       Multiply by magic constant collects bits 7,15,23,31,39,47,55,63 into bits 56..63! */
    return ((msb_word >> 7) * 0x0102040810204080ULL) >> 56;
}

/* Pure-C11 64-bit SWAR: ZERO-BORROW byte equality (exact across all 2^64 words!) */
static inline uint64_t kr_swar_cmpeq_msb(uint64_t w, uint8_t b) {
    uint64_t x = w ^ (0x0101010101010101ULL * (uint64_t)b);
    uint64_t nz = ((x & 0x7F7F7F7F7F7F7F7FULL) + 0x7F7F7F7F7F7F7F7FULL) | x;
    return ~nz & 0x8080808080808080ULL;
}

/* Pure-C11 64-bit SWAR: ZERO-BORROW unsigned byte < thr (for 0 <= thr <= 128) */
static inline uint64_t kr_swar_cmplt_msb(uint64_t w, uint8_t thr) {
    uint64_t t = 0x0101010101010101ULL * (uint64_t)thr;
    uint64_t diff = ((w & 0x7F7F7F7F7F7F7F7FULL) | 0x8080808080808080ULL) - t;
    return (~diff & ~w) & 0x8080808080808080ULL;
}

/* Pure-C11 64-bit SWAR: ZERO-CARRY unsigned byte > thr (for 0 <= thr <= 127) */
static inline uint64_t kr_swar_cmpgt_msb(uint64_t w, uint8_t thr) {
    uint64_t add = 0x0101010101010101ULL * (uint64_t)(127u - thr);
    uint64_t sum = (w & 0x7F7F7F7F7F7F7F7FULL) + add;
    return (sum | w) & 0x8080808080808080ULL;
}

/* Pure-C11 64-bit SWAR: exact 64-byte single-byte equality mask (ZERO SIMD!) */
static inline uint64_t kr_swar_mask64_eq1(const uint8_t *p, uint8_t b) {
    uint64_t out = 0ULL;
    for (int k = 0; k < 8; ++k) {
        uint64_t w;
        memcpy(&w, p + k * 8, 8);
        out |= kr_swar_pack_msbs(kr_swar_cmpeq_msb(w, b)) << (k * 8);
    }
    return out;
}

/* =========================================================================
 * 2. Portable 16-Byte Vector Primitive (kr_v16u8) — ZERO <immintrin.h>
 * ========================================================================= */
#if defined(KR_TARGET_PORTABLE_VEC)

typedef uint8_t kr_v16u8 __attribute__((vector_size(16)));

static inline kr_v16u8 kr_v16_load(const uint8_t *p) {
    kr_v16u8 v; memcpy(&v, p, 16); return v;
}
static inline void kr_v16_store(uint8_t *p, kr_v16u8 v) {
    memcpy(p, &v, 16);
}
static inline kr_v16u8 kr_v16_splat(uint8_t x) {
    kr_v16u8 v = {x,x,x,x,x,x,x,x,x,x,x,x,x,x,x,x};
    return v;
}
static inline kr_v16u8 kr_v16_shuf(kr_v16u8 tbl, kr_v16u8 idx) {
#if defined(__ARM_NEON)
    return (kr_v16u8)vqtbl1q_u8((uint8x16_t)tbl, (uint8x16_t)idx);
#elif defined(__wasm_simd128__)
    return (kr_v16u8)wasm_i8x16_swizzle((v128_t)tbl, (v128_t)idx);
#elif defined(__GNUC__) && !defined(__clang__)
    /* Compiles to 1-cycle vpshufb/pshufb on x86_64, tbl on aarch64, with ZERO intrinsics! */
    return __builtin_shuffle(tbl, idx);
#else
    uint8_t t[16], k[16], o[16];
    memcpy(t, &tbl, 16); memcpy(k, &idx, 16);
    for (int i = 0; i < 16; ++i) o[i] = t[k[i] & 15u];
    kr_v16u8 r; memcpy(&r, o, 16); return r;
#endif
}
static inline kr_v16u8 kr_v16_cmpeq(kr_v16u8 a, kr_v16u8 b) { return (kr_v16u8)(a == b); }
static inline kr_v16u8 kr_v16_cmpge(kr_v16u8 a, kr_v16u8 b) { return (kr_v16u8)(a >= b); }
static inline kr_v16u8 kr_v16_blend(kr_v16u8 a, kr_v16u8 b, kr_v16u8 mask) {
    return (a & ~mask) | (b & mask);
}
/* Portable 16-lane movemask (0xFF/0x00 lanes -> 16-bit mask, zero intrinsics!) */
static inline uint16_t kr_v16_movemask(kr_v16u8 m) {
    uint64_t lo, hi;
    memcpy(&lo, &m, 8);
    memcpy(&hi, (const uint8_t *)&m + 8, 8);
    uint64_t b0 = kr_swar_pack_msbs(lo & 0x8080808080808080ULL);
    uint64_t b1 = kr_swar_pack_msbs(hi & 0x8080808080808080ULL);
    return (uint16_t)(b0 | (b1 << 8));
}

#elif defined(KR_TARGET_SCALAR)

typedef struct { uint8_t b[16]; } kr_v16u8;
static inline kr_v16u8 kr_v16_load(const uint8_t *p) { kr_v16u8 v; memcpy(v.b, p, 16); return v; }
static inline void kr_v16_store(uint8_t *p, kr_v16u8 v) { memcpy(p, v.b, 16); }
static inline kr_v16u8 kr_v16_splat(uint8_t x) { kr_v16u8 v; memset(v.b, x, 16); return v; }
static inline kr_v16u8 kr_v16_shuf(kr_v16u8 tbl, kr_v16u8 idx) {
    kr_v16u8 o;
    for (int i = 0; i < 16; ++i) o.b[i] = tbl.b[idx.b[i] & 15u];
    return o;
}
static inline kr_v16u8 kr_v16_cmpeq(kr_v16u8 a, kr_v16u8 b) {
    kr_v16u8 o; for (int i = 0; i < 16; ++i) o.b[i] = (a.b[i] == b.b[i]) ? 0xFFu : 0u; return o;
}
static inline kr_v16u8 kr_v16_cmpge(kr_v16u8 a, kr_v16u8 b) {
    kr_v16u8 o; for (int i = 0; i < 16; ++i) o.b[i] = (a.b[i] >= b.b[i]) ? 0xFFu : 0u; return o;
}
static inline kr_v16u8 kr_v16_blend(kr_v16u8 a, kr_v16u8 b, kr_v16u8 mask) {
    kr_v16u8 o; for (int i = 0; i < 16; ++i) o.b[i] = (uint8_t)((a.b[i] & ~mask.b[i]) | (b.b[i] & mask.b[i])); return o;
}
static inline uint16_t kr_v16_movemask(kr_v16u8 m) {
    uint64_t lo, hi;
    memcpy(&lo, m.b, 8); memcpy(&hi, m.b + 8, 8);
    return (uint16_t)(kr_swar_pack_msbs(lo & 0x8080808080808080ULL) |
                     (kr_swar_pack_msbs(hi & 0x8080808080808080ULL) << 8));
}

#endif /* KR_TARGET_PORTABLE_VEC / KR_TARGET_SCALAR */

/* =========================================================================
 * 3. Unified 16 / 32 / 64-State Transformation Monoid Composition Primitives
 * ========================================================================= */
#if defined(KR_TARGET_NATIVE_AVX2)

typedef __m128i kr_m16_t;
typedef __m256i kr_m32_t;
typedef struct { __m256i lo, hi; } kr_m64_t;

static inline kr_m16_t kr_m16_load(const uint8_t *p) { return _mm_loadu_si128((const __m128i *)p); }
static inline void kr_m16_store(uint8_t *p, kr_m16_t m) { _mm_storeu_si128((__m128i *)p, m); }
static inline kr_m16_t kr_m16_comp(kr_m16_t b, kr_m16_t a) { return _mm_shuffle_epi8(b, a); }
static inline int kr_m16_is_const(kr_m16_t f, uint32_t active_mask) {
    __m128i b0 = _mm_shuffle_epi8(f, _mm_setzero_si128());
    uint32_t eq = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(f, b0));
    return (eq & active_mask) == active_mask;
}

static inline kr_m32_t kr_m32_load(const uint8_t *p) { return _mm256_loadu_si256((const __m256i *)p); }
static inline void kr_m32_store(uint8_t *p, kr_m32_t m) { _mm256_storeu_si256((__m256i *)p, m); }
static inline kr_m32_t kr_m32_comp(kr_m32_t b, kr_m32_t a) {
    __m256i blo = _mm256_permute2x128_si256(b, b, 0x00);
    __m256i bhi = _mm256_permute2x128_si256(b, b, 0x11);
    __m256i v0  = _mm256_shuffle_epi8(blo, a);
    __m256i v1  = _mm256_shuffle_epi8(bhi, a);
    __m256i sel = _mm256_slli_epi16(a, 3);
    return _mm256_blendv_epi8(v0, v1, sel);
}
static inline int kr_m32_is_const(kr_m32_t f, uint32_t active_mask) {
    __m256i b0 = _mm256_set1_epi8((char)(uint8_t)_mm_cvtsi128_si32(_mm256_castsi256_si128(f)));
    uint32_t eq = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(f, b0));
    return (eq & active_mask) == active_mask;
}

static inline kr_m64_t kr_m64_load(const uint8_t *p) {
    kr_m64_t m;
    m.lo = _mm256_loadu_si256((const __m256i *)p);
    m.hi = _mm256_loadu_si256((const __m256i *)(p + 32));
    return m;
}
static inline void kr_m64_store(uint8_t *p, kr_m64_t m) {
    _mm256_storeu_si256((__m256i *)p, m.lo);
    _mm256_storeu_si256((__m256i *)(p + 32), m.hi);
}
static inline __m256i _kr_m64_lookup32(__m256i b0, __m256i b1, __m256i b2, __m256i b3, __m256i idx) {
    __m256i v0  = _mm256_shuffle_epi8(b0, idx);
    __m256i v1  = _mm256_shuffle_epi8(b1, idx);
    __m256i v2  = _mm256_shuffle_epi8(b2, idx);
    __m256i v3  = _mm256_shuffle_epi8(b3, idx);
    __m256i s4  = _mm256_slli_epi16(idx, 3);
    __m256i s5  = _mm256_slli_epi16(idx, 2);
    __m256i lo  = _mm256_blendv_epi8(v0, v1, s4);
    __m256i hi  = _mm256_blendv_epi8(v2, v3, s4);
    return _mm256_blendv_epi8(lo, hi, s5);
}
static inline kr_m64_t kr_m64_comp(kr_m64_t b, kr_m64_t a) {
    __m256i b0 = _mm256_permute2x128_si256(b.lo, b.lo, 0x00);
    __m256i b1 = _mm256_permute2x128_si256(b.lo, b.lo, 0x11);
    __m256i b2 = _mm256_permute2x128_si256(b.hi, b.hi, 0x00);
    __m256i b3 = _mm256_permute2x128_si256(b.hi, b.hi, 0x11);
    kr_m64_t out;
    out.lo = _kr_m64_lookup32(b0, b1, b2, b3, a.lo);
    out.hi = _kr_m64_lookup32(b0, b1, b2, b3, a.hi);
    return out;
}
static inline int kr_m64_is_const(kr_m64_t f, uint64_t active_mask) {
    __m256i b0 = _mm256_set1_epi8((char)(uint8_t)_mm_cvtsi128_si32(_mm256_castsi256_si128(f.lo)));
    uint64_t eq = (uint64_t)(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(f.lo, b0))
                | ((uint64_t)(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(f.hi, b0)) << 32);
    return (eq & active_mask) == active_mask;
}

#else /* KR_TARGET_PORTABLE_VEC or KR_TARGET_SCALAR (ZERO <immintrin.h>!) */

typedef kr_v16u8 kr_m16_t;
typedef struct { kr_v16u8 lo, hi; } kr_m32_t;
typedef struct { kr_v16u8 b0, b1, b2, b3; } kr_m64_t;

static inline kr_m16_t kr_m16_load(const uint8_t *p) { return kr_v16_load(p); }
static inline void kr_m16_store(uint8_t *p, kr_m16_t m) { kr_v16_store(p, m); }
static inline kr_m16_t kr_m16_comp(kr_m16_t b, kr_m16_t a) { return kr_v16_shuf(b, a); }
static inline int kr_m16_is_const(kr_m16_t f, uint32_t active_mask) {
    uint8_t tmp[16]; kr_v16_store(tmp, f);
    kr_v16u8 b0 = kr_v16_splat(tmp[0]);
    uint32_t eq = (uint32_t)kr_v16_movemask(kr_v16_cmpeq(f, b0));
    return (eq & active_mask) == active_mask;
}

static inline kr_m32_t kr_m32_load(const uint8_t *p) {
    kr_m32_t m = { kr_v16_load(p), kr_v16_load(p + 16) };
    return m;
}
static inline void kr_m32_store(uint8_t *p, kr_m32_t m) {
    kr_v16_store(p, m.lo); kr_v16_store(p + 16, m.hi);
}
static inline kr_v16u8 _kr_m32_lkp(kr_m32_t b, kr_v16u8 idx) {
    kr_v16u8 mask = kr_v16_cmpge(idx, kr_v16_splat(16u));
    return kr_v16_blend(kr_v16_shuf(b.lo, idx), kr_v16_shuf(b.hi, idx), mask);
}
static inline kr_m32_t kr_m32_comp(kr_m32_t b, kr_m32_t a) {
    kr_m32_t o = { _kr_m32_lkp(b, a.lo), _kr_m32_lkp(b, a.hi) };
    return o;
}
static inline int kr_m32_is_const(kr_m32_t f, uint32_t active_mask) {
    uint8_t tmp[16]; kr_v16_store(tmp, f.lo);
    kr_v16u8 b0 = kr_v16_splat(tmp[0]);
    uint32_t eq = (uint32_t)kr_v16_movemask(kr_v16_cmpeq(f.lo, b0))
                | ((uint32_t)kr_v16_movemask(kr_v16_cmpeq(f.hi, b0)) << 16);
    return (eq & active_mask) == active_mask;
}

static inline kr_m64_t kr_m64_load(const uint8_t *p) {
    kr_m64_t m = { kr_v16_load(p), kr_v16_load(p+16), kr_v16_load(p+32), kr_v16_load(p+48) };
    return m;
}
static inline void kr_m64_store(uint8_t *p, kr_m64_t m) {
    kr_v16_store(p, m.b0); kr_v16_store(p+16, m.b1); kr_v16_store(p+32, m.b2); kr_v16_store(p+48, m.b3);
}
static inline kr_v16u8 _kr_m64_lkp(kr_m64_t b, kr_v16u8 idx) {
    kr_v16u8 m16 = kr_v16_cmpge(idx, kr_v16_splat(16u));
    kr_v16u8 m32 = kr_v16_cmpge(idx, kr_v16_splat(32u));
    kr_v16u8 m48 = kr_v16_cmpge(idx, kr_v16_splat(48u));
    kr_v16u8 lo = kr_v16_blend(kr_v16_shuf(b.b0, idx), kr_v16_shuf(b.b1, idx), m16);
    kr_v16u8 hi = kr_v16_blend(kr_v16_shuf(b.b2, idx), kr_v16_shuf(b.b3, idx), m48);
    return kr_v16_blend(lo, hi, m32);
}
static inline kr_m64_t kr_m64_comp(kr_m64_t b, kr_m64_t a) {
    kr_m64_t o = { _kr_m64_lkp(b, a.b0), _kr_m64_lkp(b, a.b1), _kr_m64_lkp(b, a.b2), _kr_m64_lkp(b, a.b3) };
    return o;
}
static inline int kr_m64_is_const(kr_m64_t f, uint64_t active_mask) {
    uint8_t tmp[16]; kr_v16_store(tmp, f.b0);
    kr_v16u8 b0 = kr_v16_splat(tmp[0]);
    uint64_t eq = (uint64_t)kr_v16_movemask(kr_v16_cmpeq(f.b0, b0))
                | ((uint64_t)kr_v16_movemask(kr_v16_cmpeq(f.b1, b0)) << 16)
                | ((uint64_t)kr_v16_movemask(kr_v16_cmpeq(f.b2, b0)) << 32)
                | ((uint64_t)kr_v16_movemask(kr_v16_cmpeq(f.b3, b0)) << 48);
    return (eq & active_mask) == active_mask;
}

#endif

#endif /* KR_HQM_HAL_H */
