#define _POSIX_C_SOURCE 199309L
#include "kr_hqm_hal.h"
#include "istar_alu.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <time.h>
#include <omp.h>

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

/* =========================================================================
 * A1. ADLER-32 (Z_65521 2x2 Upper-Triangular Affine Matrix Monoid)
 * Textbook serial (naive & zlib-style 5552-deferred) vs. Zero-SIMD 8-Core Monoid!
 *
 * Algebraic Composition Law:
 *   Chunk k of length L_k has (sum_1, sum_2) starting from (s1=0, s2=0):
 *     s1_after = (s1_before + sum_1) mod P
 *     s2_after = (s2_before + L_k * s1_before + sum_2) mod P
 * ========================================================================= */
#define ADLER_P 65521ULL
#define ADLER_NMAX 5552u

uint64_t a1_adler32_serial_naive(const uint8_t *buf, size_t n, uint32_t *out) {
    uint64_t t0 = now_ns();
    uint32_t s1 = 1u, s2 = 0u;
    for (size_t i = 0; i < n; ++i) {
        s1 = (s1 + buf[i]) % 65521u;
        s2 = (s2 + s1) % 65521u;
    }
    *out = (s2 << 16) | s1;
    return now_ns() - t0;
}

uint64_t a1_adler32_serial_zlib(const uint8_t *buf, size_t n, uint32_t *out) {
    uint64_t t0 = now_ns();
    uint32_t s1 = 1u, s2 = 0u;
    size_t i = 0;
    while (i < n) {
        size_t lim = (n - i < ADLER_NMAX) ? (n - i) : ADLER_NMAX;
        size_t end = i + lim;
        for (; i + 4u <= end; i += 4u) {
            s1 += buf[i];     s2 += s1;
            s1 += buf[i + 1]; s2 += s1;
            s1 += buf[i + 2]; s2 += s1;
            s1 += buf[i + 3]; s2 += s1;
        }
        for (; i < end; ++i) { s1 += buf[i]; s2 += s1; }
        s1 %= 65521u;
        s2 %= 65521u;
    }
    *out = (s2 << 16) | s1;
    return now_ns() - t0;
}

uint64_t a1_adler32_monoid_par(const uint8_t *buf, size_t n, int n_thr, uint32_t *out) {
    if (n_thr < 1) n_thr = 1;
    if (n_thr > 64) n_thr = 64;
    uint64_t t0 = now_ns();
    uint64_t c_s1[64], c_s2[64], c_len[64];
    #pragma omp parallel num_threads(n_thr)
    {
        int tid = omp_get_thread_num();
        size_t lo = ((size_t)tid * n) / (size_t)n_thr;
        size_t hi = ((size_t)(tid + 1) * n) / (size_t)n_thr;
        uint32_t s1 = 0u, s2 = 0u;
        size_t i = lo;
        while (i < hi) {
            size_t lim = (hi - i < ADLER_NMAX) ? (hi - i) : ADLER_NMAX;
            size_t end = i + lim;
            for (; i + 8u <= end; i += 8u) {
                s1 += buf[i];     s2 += s1;
                s1 += buf[i + 1]; s2 += s1;
                s1 += buf[i + 2]; s2 += s1;
                s1 += buf[i + 3]; s2 += s1;
                s1 += buf[i + 4]; s2 += s1;
                s1 += buf[i + 5]; s2 += s1;
                s1 += buf[i + 6]; s2 += s1;
                s1 += buf[i + 7]; s2 += s1;
            }
            for (; i < end; ++i) { s1 += buf[i]; s2 += s1; }
            s1 %= 65521u;
            s2 %= 65521u;
        }
        c_s1[tid] = s1;
        c_s2[tid] = s2;
        c_len[tid] = (uint64_t)(hi - lo);
    }
    /* Associative 2x2 Matrix Monoid Fold across chunks: O(P) = 8 ops! */
    uint64_t s1 = 1ULL, s2 = 0ULL;
    for (int tid = 0; tid < n_thr; ++tid) {
        uint64_t Lmod = c_len[tid] % ADLER_P;
        s2 = (s2 + Lmod * s1 + c_s2[tid]) % ADLER_P;
        s1 = (s1 + c_s1[tid]) % ADLER_P;
    }
    *out = (uint32_t)((s2 << 16) | s1);
    return now_ns() - t0;
}

/* =========================================================================
 * A2. KADANE MAXIMUM SUBARRAY (Tropical 4-Tuple Monoid)
 * Textbook O(N) serial DP vs. Zero-SIMD 8-Core Associative Tropical Monoid!
 *   M = (total_sum, best_prefix, best_suffix, best_subarray)
 *   M_L o M_R = (sum_L + sum_R,
 *                max(pref_L, sum_L + pref_R),
 *                max(suf_R,  suf_L + sum_R),
 *                max(sub_L, sub_R, suf_L + pref_R))
 * ========================================================================= */
typedef struct { int64_t sum, pref, suf, best; } kr_trop4_t;
static inline int64_t i64_max(int64_t a, int64_t b) { return a > b ? a : b; }

uint64_t a2_kadane_serial(const int8_t *buf, size_t n, int64_t *best_out, int64_t *end_cur_out) {
    uint64_t t0 = now_ns();
    int64_t cur = 0, best = 0;
    for (size_t i = 0; i < n; ++i) {
        int64_t s = cur + (int64_t)buf[i];
        cur = (s > 0) ? s : 0;
        if (cur > best) best = cur;
    }
    *best_out = best;
    *end_cur_out = cur;
    return now_ns() - t0;
}

uint64_t a2_kadane_monoid_par(const int8_t *buf, size_t n, int n_thr, int64_t *best_out, int64_t *end_cur_out) {
    if (n_thr < 1) n_thr = 1;
    if (n_thr > 64) n_thr = 64;
    uint64_t t0 = now_ns();
    kr_trop4_t ch[64];
    #pragma omp parallel num_threads(n_thr)
    {
        int tid = omp_get_thread_num();
        size_t lo = ((size_t)tid * n) / (size_t)n_thr;
        size_t hi = ((size_t)(tid + 1) * n) / (size_t)n_thr;
        int64_t sum = 0, pref = 0, cur = 0, best = 0;
        for (size_t i = lo; i < hi; ++i) {
            int64_t v = (int64_t)buf[i];
            sum += v;
            if (sum > pref) pref = sum;
            int64_t s = cur + v;
            cur = (s > 0) ? s : 0;
            if (cur > best) best = cur;
        }
        ch[tid].sum = sum;
        ch[tid].pref = pref;
        ch[tid].suf = cur;
        ch[tid].best = best;
    }
    kr_trop4_t acc = {0, 0, 0, 0};
    for (int tid = 0; tid < n_thr; ++tid) {
        kr_trop4_t r = ch[tid];
        kr_trop4_t nxt;
        nxt.sum  = acc.sum + r.sum;
        nxt.pref = i64_max(acc.pref, acc.sum + r.pref);
        nxt.suf  = i64_max(r.suf, acc.suf + r.sum);
        nxt.best = i64_max(i64_max(acc.best, r.best), acc.suf + r.pref);
        acc = nxt;
    }
    *best_out = acc.best;
    *end_cur_out = acc.suf;
    return now_ns() - t0;
}

/* =========================================================================
 * A3. SHATTERING THE R7 CFG WALL — UNBOUNDED DYCK-1 / JSON BRACKET DEPTH
 *     Bicyclic Monoid (delta, min_prefix, max_prefix) Fused w/ Quote-Parity!
 *
 *   Valid JSON/Dyck-1 nesting (arbitrary depth D up to 2^62!) iff:
 *     delta_total == 0  AND  min_prefix >= 0
 *   Max nesting depth = max_prefix (EXACT for D = 1,000,000+!).
 *   Associative Composition:
 *     (dL, minL, maxL) o (dR, minR, maxR) =
 *       (dL + dR, min(minL, dL + minR), max(maxL, dL + maxR))
 * ========================================================================= */
typedef struct { int64_t delta, min_p, max_p; } kr_dyck_t;

uint64_t a3_json_dyck_serial(const uint8_t *buf, size_t n, int *valid_out, int64_t *max_d_out, int64_t *end_d_out) {
    uint64_t t0 = now_ns();
    int in_str = 0, esc = 0;
    int64_t d = 0, min_d = 0, max_d = 0;
    for (size_t i = 0; i < n; ++i) {
        uint8_t b = buf[i];
        if (in_str) {
            if (esc) esc = 0;
            else if (b == '\\') esc = 1;
            else if (b == '"') in_str = 0;
        } else {
            if (b == '"') in_str = 1;
            else if (b == '{' || b == '[') { d++; if (d > max_d) max_d = d; }
            else if (b == '}' || b == ']') { d--; if (d < min_d) min_d = d; }
        }
    }
    *valid_out = (in_str == 0 && d == 0 && min_d >= 0) ? 1 : 0;
    *max_d_out = max_d;
    *end_d_out = d;
    return now_ns() - t0;
}

static inline void _dyck_scan_block64(uint64_t m_open, uint64_t m_close, kr_dyck_t *acc) {
    /* Fast path: if only opens OR only closes (common in deep runs & flat blocks!) -> O(1) popcount! */
    if (__builtin_expect((m_open | m_close) == 0ULL, 0)) return;
    if (m_close == 0ULL) {
        acc->delta += (int64_t)__builtin_popcountll(m_open);
        if (acc->delta > acc->max_p) acc->max_p = acc->delta;
        return;
    }
    if (m_open == 0ULL) {
        acc->delta -= (int64_t)__builtin_popcountll(m_close);
        if (acc->delta < acc->min_p) acc->min_p = acc->delta;
        return;
    }
    /* Mixed opens & closes: jump strictly to active bracket bit positions via ctzll! */
    uint64_t both = m_open | m_close;
    while (both) {
        int bit = __builtin_ctzll(both);
        uint64_t mask = 1ULL << bit;
        both &= both - 1ULL;
        if (m_open & mask) {
            acc->delta++;
            if (acc->delta > acc->max_p) acc->max_p = acc->delta;
        } else {
            acc->delta--;
            if (acc->delta < acc->min_p) acc->min_p = acc->delta;
        }
    }
}

uint64_t a3_json_dyck_monoid_par(const uint8_t *buf, size_t n, int n_thr, int *valid_out, int64_t *max_d_out, int64_t *end_d_out) {
    if (n_thr < 1) n_thr = 1;
    if (n_thr > 64) n_thr = 64;
    size_t n_words = (n + 63u) / 64u;
    uint64_t t0 = now_ns();

    /* Stage 1: Exact Backward Sync for 3-state JSON string/escape automaton (0:out, 1:in, 2:esc) */
    uint8_t cf[64][3];
    static const uint8_t JSTEP[4][3] = {
        {0, 1, 1}, /* other */
        {1, 0, 1}, /* '"' */
        {0, 2, 1}, /* '\\' */
        {0, 1, 1}
    };
    #pragma omp parallel num_threads(n_thr)
    {
        int tid = omp_get_thread_num();
        size_t w_lo = ((size_t)tid * n_words) / (size_t)n_thr;
        size_t w_hi = ((size_t)(tid + 1) * n_words) / (size_t)n_thr;
        size_t lo = w_lo * 64u;
        size_t hi = w_hi * 64u; if (hi > n) hi = n;
        int synced = 0;
        if (tid < n_thr - 1 && hi > lo) {
            uint8_t s0 = 0, s1 = 1, s2 = 2;
            size_t wlim = (hi - lo > 2048u) ? 2048u : (hi - lo);
            for (size_t step = 0; step < wlim; ++step) {
                uint8_t b = buf[hi - 1u - step];
                uint8_t c = (b == '"') ? 1u : ((b == '\\') ? 2u : 0u);
                const uint8_t *col = JSTEP[c];
                uint8_t n0 = (col[0] == 0) ? s0 : ((col[0] == 1) ? s1 : s2);
                uint8_t n1 = (col[1] == 0) ? s0 : ((col[1] == 1) ? s1 : s2);
                uint8_t n2 = (col[2] == 0) ? s0 : ((col[2] == 1) ? s1 : s2);
                s0 = n0; s1 = n1; s2 = n2;
                if (s0 == s1 && s1 == s2) {
                    cf[tid][0] = s0; cf[tid][1] = s1; cf[tid][2] = s2;
                    synced = 1; break;
                }
            }
        }
        if (!synced && tid < n_thr - 1) {
            uint8_t s0 = 0, s1 = 1, s2 = 2;
            for (size_t i = lo; i < hi; ++i) {
                uint8_t b = buf[i];
                uint8_t c = (b == '"') ? 1u : ((b == '\\') ? 2u : 0u);
                s0 = JSTEP[c][s0]; s1 = JSTEP[c][s1]; s2 = JSTEP[c][s2];
            }
            cf[tid][0] = s0; cf[tid][1] = s1; cf[tid][2] = s2;
        }
    }
    uint8_t st[65];
    st[0] = 0;
    for (int tid = 0; tid < n_thr - 1; ++tid) st[tid + 1] = cf[tid][st[tid]];

    /* Stage 2: Parallel Fused Quote-Parity + Bicyclic Dyck Monoid across all cores! */
    kr_dyck_t ch[64];
    uint8_t end_st[64];
    #pragma omp parallel num_threads(n_thr)
    {
        int tid = omp_get_thread_num();
        size_t w_lo = ((size_t)tid * n_words) / (size_t)n_thr;
        size_t w_hi = ((size_t)(tid + 1) * n_words) / (size_t)n_thr;
        uint8_t s = st[tid];
        uint64_t prev_in  = (s == 1u || s == 2u) ? 1ULL : 0ULL;
        uint64_t prev_esc = (s == 2u) ? 1ULL : 0ULL;
        kr_dyck_t acc = {0, 0, 0};

#if defined(KR_TARGET_NATIVE_AVX2)
        const __m256i v_q  = _mm256_set1_epi8('"');
        const __m256i v_bs = _mm256_set1_epi8('\\');
        const __m256i v_lb = _mm256_set1_epi8('{');
        const __m256i v_rb = _mm256_set1_epi8('}');
        const __m256i v_ls = _mm256_set1_epi8('[');
        const __m256i v_rs = _mm256_set1_epi8(']');
#elif defined(KR_TARGET_PORTABLE_VEC)
        const kr_v16u8 v_q  = kr_v16_splat('"');
        const kr_v16u8 v_bs = kr_v16_splat('\\');
        const kr_v16u8 v_lb = kr_v16_splat('{');
        const kr_v16u8 v_rb = kr_v16_splat('}');
        const kr_v16u8 v_ls = kr_v16_splat('[');
        const kr_v16u8 v_rs = kr_v16_splat(']');
#endif
        for (size_t w = w_lo; w < w_hi; ++w) {
            size_t base = w * 64u;
            if (__builtin_expect(base + 64u <= n, 1)) {
                const uint8_t *p = buf + base;
#if defined(KR_TARGET_NATIVE_AVX2)
                __m256i c0 = _mm256_loadu_si256((const __m256i *)p);
                __m256i c1 = _mm256_loadu_si256((const __m256i *)(p + 32));
                uint64_t m_q   = (uint64_t)(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(c0, v_q))
                               | ((uint64_t)(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(c1, v_q)) << 32);
                uint64_t m_bs  = (uint64_t)(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(c0, v_bs))
                               | ((uint64_t)(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(c1, v_bs)) << 32);
                uint64_t m_op  = (uint64_t)(uint32_t)_mm256_movemask_epi8(_mm256_or_si256(_mm256_cmpeq_epi8(c0, v_lb), _mm256_cmpeq_epi8(c0, v_ls)))
                               | ((uint64_t)(uint32_t)_mm256_movemask_epi8(_mm256_or_si256(_mm256_cmpeq_epi8(c1, v_lb), _mm256_cmpeq_epi8(c1, v_ls))) << 32);
                uint64_t m_cl  = (uint64_t)(uint32_t)_mm256_movemask_epi8(_mm256_or_si256(_mm256_cmpeq_epi8(c0, v_rb), _mm256_cmpeq_epi8(c0, v_rs)))
                               | ((uint64_t)(uint32_t)_mm256_movemask_epi8(_mm256_or_si256(_mm256_cmpeq_epi8(c1, v_rb), _mm256_cmpeq_epi8(c1, v_rs))) << 32);
#elif defined(KR_TARGET_PORTABLE_VEC)
                kr_v16u8 q0 = kr_v16_load(p), q1 = kr_v16_load(p+16), q2 = kr_v16_load(p+32), q3 = kr_v16_load(p+48);
                uint64_t m_q  = (uint64_t)kr_v16_movemask(kr_v16_cmpeq(q0, v_q)) | ((uint64_t)kr_v16_movemask(kr_v16_cmpeq(q1, v_q)) << 16)
                              | ((uint64_t)kr_v16_movemask(kr_v16_cmpeq(q2, v_q)) << 32) | ((uint64_t)kr_v16_movemask(kr_v16_cmpeq(q3, v_q)) << 48);
                uint64_t m_bs = (uint64_t)kr_v16_movemask(kr_v16_cmpeq(q0, v_bs)) | ((uint64_t)kr_v16_movemask(kr_v16_cmpeq(q1, v_bs)) << 16)
                              | ((uint64_t)kr_v16_movemask(kr_v16_cmpeq(q2, v_bs)) << 32) | ((uint64_t)kr_v16_movemask(kr_v16_cmpeq(q3, v_bs)) << 48);
                uint64_t m_op = (uint64_t)kr_v16_movemask(kr_v16_cmpeq(q0, v_lb) | kr_v16_cmpeq(q0, v_ls))
                              | ((uint64_t)kr_v16_movemask(kr_v16_cmpeq(q1, v_lb) | kr_v16_cmpeq(q1, v_ls)) << 16)
                              | ((uint64_t)kr_v16_movemask(kr_v16_cmpeq(q2, v_lb) | kr_v16_cmpeq(q2, v_ls)) << 32)
                              | ((uint64_t)kr_v16_movemask(kr_v16_cmpeq(q3, v_lb) | kr_v16_cmpeq(q3, v_ls)) << 48);
                uint64_t m_cl = (uint64_t)kr_v16_movemask(kr_v16_cmpeq(q0, v_rb) | kr_v16_cmpeq(q0, v_rs))
                              | ((uint64_t)kr_v16_movemask(kr_v16_cmpeq(q1, v_rb) | kr_v16_cmpeq(q1, v_rs)) << 16)
                              | ((uint64_t)kr_v16_movemask(kr_v16_cmpeq(q2, v_rb) | kr_v16_cmpeq(q2, v_rs)) << 32)
                              | ((uint64_t)kr_v16_movemask(kr_v16_cmpeq(q3, v_rb) | kr_v16_cmpeq(q3, v_rs)) << 48);
#else
                uint64_t m_q = 0ULL, m_bs = 0ULL, m_op = 0ULL, m_cl = 0ULL;
                for (int k = 0; k < 8; ++k) {
                    uint64_t ww; memcpy(&ww, p + k * 8, 8);
                    m_q  |= kr_swar_pack_msbs(kr_swar_cmpeq_msb(ww, '"')) << (k * 8);
                    m_bs |= kr_swar_pack_msbs(kr_swar_cmpeq_msb(ww, '\\')) << (k * 8);
                    m_op |= kr_swar_pack_msbs(kr_swar_cmpeq_msb(ww, '{') | kr_swar_cmpeq_msb(ww, '[')) << (k * 8);
                    m_cl |= kr_swar_pack_msbs(kr_swar_cmpeq_msb(ww, '}') | kr_swar_cmpeq_msb(ww, ']')) << (k * 8);
                }
#endif
                uint64_t saved_esc = prev_esc;
                uint64_t esc_m = kr_compute_escaped_64(m_bs, &prev_esc);
                uint64_t real_q = m_q & ~esc_m;
                uint64_t in_after = kr_prefix_xor64(real_q) ^ (0ULL - prev_in);
                uint64_t in_before = (in_after << 1) | prev_in;
                if (__builtin_expect((m_bs & ~in_before) != 0ULL, 0)) {
                    int ins = (int)prev_in, es = (int)saved_esc;
                    for (size_t b = 0; b < 64u; ++b) {
                        uint8_t c = p[b];
                        if (ins) { if (es) es = 0; else if (c == '\\') es = 1; else if (c == '"') ins = 0; }
                        else {
                            if (c == '"') ins = 1;
                            else if (c == '{' || c == '[') { acc.delta++; if (acc.delta > acc.max_p) acc.max_p = acc.delta; }
                            else if (c == '}' || c == ']') { acc.delta--; if (acc.delta < acc.min_p) acc.min_p = acc.delta; }
                        }
                    }
                    prev_in = (uint64_t)ins; prev_esc = (uint64_t)es;
                } else {
                    _dyck_scan_block64(m_op & ~in_after, m_cl & ~in_after, &acc);
                    prev_in = in_after >> 63;
                }
            } else {
                int ins = (int)prev_in, es = (int)prev_esc;
                for (size_t b = base; b < n; ++b) {
                    uint8_t c = buf[b];
                    if (ins) { if (es) es = 0; else if (c == '\\') es = 1; else if (c == '"') ins = 0; }
                    else {
                        if (c == '"') ins = 1;
                        else if (c == '{' || c == '[') { acc.delta++; if (acc.delta > acc.max_p) acc.max_p = acc.delta; }
                        else if (c == '}' || c == ']') { acc.delta--; if (acc.delta < acc.min_p) acc.min_p = acc.delta; }
                    }
                }
                prev_in = (uint64_t)ins; prev_esc = (uint64_t)es;
            }
        }
        ch[tid] = acc;
        end_st[tid] = prev_esc ? 2u : (prev_in ? 1u : 0u);
    }
    /* Associative Bicyclic Monoid Fold across chunks: 3 integers! */
    kr_dyck_t tot = {0, 0, 0};
    for (int tid = 0; tid < n_thr; ++tid) {
        int64_t cand_min = tot.delta + ch[tid].min_p;
        int64_t cand_max = tot.delta + ch[tid].max_p;
        if (cand_min < tot.min_p) tot.min_p = cand_min;
        if (cand_max > tot.max_p) tot.max_p = cand_max;
        tot.delta += ch[tid].delta;
    }
    *valid_out = (end_st[n_thr - 1] == 0u && tot.delta == 0 && tot.min_p >= 0) ? 1 : 0;
    *max_d_out = tot.max_p;
    *end_d_out = tot.delta;
    return now_ns() - t0;
}

/* =========================================================================
 * A4. ROLLING POLYNOMIAL HASH / LCG (Affine Ring Monoid Aff(Z_{2^64}))
 *     + O(log N) Binary Monoid Exponentiation (N = 10^9 periodic loop collapse!)
 * ========================================================================= */
static inline uint64_t u64_pow(uint64_t base, uint64_t exp) {
    uint64_t r = 1ULL;
    while (exp) { if (exp & 1ULL) r *= base; base *= base; exp >>= 1; }
    return r;
}

uint64_t a4_affine_serial(const uint8_t *buf, size_t n, uint64_t a, uint64_t b_off, uint64_t h0, uint64_t *out) {
    uint64_t t0 = now_ns();
    uint64_t h = h0;
    for (size_t i = 0; i < n; ++i) h = h * a + (uint64_t)buf[i] + b_off;
    *out = h;
    return now_ns() - t0;
}

uint64_t a4_affine_monoid_par(const uint8_t *buf, size_t n, uint64_t a, uint64_t b_off, uint64_t h0, int n_thr, uint64_t *out) {
    if (n_thr < 1) n_thr = 1;
    if (n_thr > 64) n_thr = 64;
    uint64_t t0 = now_ns();
    uint64_t c_a[64], c_b[64];
    #pragma omp parallel num_threads(n_thr)
    {
        int tid = omp_get_thread_num();
        size_t lo = ((size_t)tid * n) / (size_t)n_thr;
        size_t hi = ((size_t)(tid + 1) * n) / (size_t)n_thr;
        uint64_t b_acc = 0ULL;
        for (size_t i = lo; i < hi; ++i) b_acc = b_acc * a + (uint64_t)buf[i] + b_off;
        c_a[tid] = u64_pow(a, (uint64_t)(hi - lo));
        c_b[tid] = b_acc;
    }
    uint64_t h = h0;
    for (int tid = 0; tid < n_thr; ++tid) h = h * c_a[tid] + c_b[tid];
    *out = h;
    return now_ns() - t0;
}

uint64_t a4_affine_periodic_collapse(const uint8_t *pat, size_t L, uint64_t reps,
                                     uint64_t a, uint64_t b_off, uint64_t h0, uint64_t *out) {
    /* O(L + log(reps)) exact collapse of reps * L sequential iterations! */
    uint64_t t0 = now_ns();
    uint64_t b_pat = 0ULL;
    for (size_t i = 0; i < L; ++i) b_pat = b_pat * a + (uint64_t)pat[i] + b_off;
    uint64_t a_pat = u64_pow(a, (uint64_t)L);
    /* Compose (a_pat, b_pat)^reps in O(log reps) */
    uint64_t ra = 1ULL, rb = 0ULL;
    uint64_t pa = a_pat, pb = b_pat;
    uint64_t e = reps;
    while (e) {
        if (e & 1ULL) { rb = pa * rb + pb; ra = pa * ra; }
        pb = pa * pb + pb;
        pa = pa * pa;
        e >>= 1;
    }
    *out = ra * h0 + rb;
    return now_ns() - t0;
}


/* =========================================================================
 * A5. FUSED BICYCLIC + NON-ABELIAN Spin(4) = I* x I* HOLONOMY DYCK-2 VALIDATOR
 *
 * Bridges the Dyck-1 -> Dyck-2 Free-Group (F_2) Complexity Boundary:
 *   - Per-type Bicyclic monoids for {} and [] catch unbalanced counts & underflows.
 *   - Non-Abelian Spin(4) = I* x I* homomorphism phi: F_2 -> I* x I*
 *       '{' -> (g1=76,  h1=100),  '}' -> (inv(76),  inv(100))
 *       '[' -> (g2=77,  h2=76),   ']' -> (inv(77),  inv(76))
 *     uses ONLY 2 bytes of L1-resident holonomy state (ISTAR_MUL[128][128])!
 *   - 1-Sided Exact Algebraic Certificate:
 *       * Every valid Dyck-2 JSON stream evaluates to (H1, H2) == (0, 0) (ZERO false negatives).
 *       * Crossed nesting `{[}]` evaluates to ([76,77]=83 [ord 10], [100,76]=104 [ord 6]) != (0,0),
 *         catching non-Abelian nesting errors in O(1) space & O(N/P + log P) depth where
 *         Abelian counters are 100% blind!
 *   - Honest Finite-Group Kernel Boundary:
 *       Repeating `{[}]` lcm(10, 6) = 30 times lands in ker(F_2 -> Spin(4)) -> (0, 0).
 * ========================================================================= */
typedef struct {
    kr_dyck_t curly;
    kr_dyck_t square;
    uint8_t h1;
    uint8_t h2;
} kr_dyck2_spin4_t;

static inline void _dyck2_scan_block64(
    uint64_t m_lb, uint64_t m_rb, uint64_t m_ls, uint64_t m_rs, kr_dyck2_spin4_t *acc
) {
    uint64_t any = m_lb | m_rb | m_ls | m_rs;
    if (__builtin_expect(any == 0ULL, 0)) return;
    const uint8_t G1 = 76u, G1I = ISTAR_INV[76u];
    const uint8_t G2 = 77u, G2I = ISTAR_INV[77u];
    const uint8_t H1 = 100u, H1I = ISTAR_INV[100u];
    const uint8_t H2 = 76u, H2I = ISTAR_INV[76u];
    while (any) {
        int bit = __builtin_ctzll(any);
        uint64_t mask = 1ULL << bit;
        any &= any - 1ULL;
        if (m_lb & mask) {
            acc->curly.delta++;
            if (acc->curly.delta > acc->curly.max_p) acc->curly.max_p = acc->curly.delta;
            acc->h1 = ISTAR_MUL[acc->h1][G1];
            acc->h2 = ISTAR_MUL[acc->h2][H1];
        } else if (m_rb & mask) {
            acc->curly.delta--;
            if (acc->curly.delta < acc->curly.min_p) acc->curly.min_p = acc->curly.delta;
            acc->h1 = ISTAR_MUL[acc->h1][G1I];
            acc->h2 = ISTAR_MUL[acc->h2][H1I];
        } else if (m_ls & mask) {
            acc->square.delta++;
            if (acc->square.delta > acc->square.max_p) acc->square.max_p = acc->square.delta;
            acc->h1 = ISTAR_MUL[acc->h1][G2];
            acc->h2 = ISTAR_MUL[acc->h2][H2];
        } else {
            acc->square.delta--;
            if (acc->square.delta < acc->square.min_p) acc->square.min_p = acc->square.delta;
            acc->h1 = ISTAR_MUL[acc->h1][G2I];
            acc->h2 = ISTAR_MUL[acc->h2][H2I];
        }
    }
}

uint64_t a5_dyck2_spin4_par(
    const uint8_t *buf, size_t n, int n_thr,
    int *valid_out, int *abelian_ok_out, uint32_t *h1_out, uint32_t *h2_out
) {
    if (n_thr < 1) n_thr = 1;
    if (n_thr > 64) n_thr = 64;
    size_t n_words = (n + 63u) / 64u;
    uint64_t t0 = now_ns();

    /* Stage 1: Exact Backward Sync for 3-state JSON string/escape automaton */
    uint8_t cf[64][3];
    static const uint8_t JSTEP[4][3] = {{0,1,1},{1,0,1},{0,2,1},{0,1,1}};
    #pragma omp parallel num_threads(n_thr)
    {
        int tid = omp_get_thread_num();
        size_t w_lo = ((size_t)tid * n_words) / (size_t)n_thr;
        size_t w_hi = ((size_t)(tid + 1) * n_words) / (size_t)n_thr;
        size_t lo = w_lo * 64u;
        size_t hi = w_hi * 64u; if (hi > n) hi = n;
        int synced = 0;
        if (tid < n_thr - 1 && hi > lo) {
            uint8_t s0 = 0, s1 = 1, s2 = 2;
            size_t wlim = (hi - lo > 2048u) ? 2048u : (hi - lo);
            for (size_t step = 0; step < wlim; ++step) {
                uint8_t b = buf[hi - 1u - step];
                uint8_t c = (b == '"') ? 1u : ((b == '\\') ? 2u : 0u);
                const uint8_t *col = JSTEP[c];
                uint8_t n0 = (col[0] == 0) ? s0 : ((col[0] == 1) ? s1 : s2);
                uint8_t n1 = (col[1] == 0) ? s0 : ((col[1] == 1) ? s1 : s2);
                uint8_t n2 = (col[2] == 0) ? s0 : ((col[2] == 1) ? s1 : s2);
                s0 = n0; s1 = n1; s2 = n2;
                if (s0 == s1 && s1 == s2) { cf[tid][0]=s0; cf[tid][1]=s1; cf[tid][2]=s2; synced=1; break; }
            }
        }
        if (!synced && tid < n_thr - 1) {
            uint8_t s0 = 0, s1 = 1, s2 = 2;
            for (size_t i = lo; i < hi; ++i) {
                uint8_t b = buf[i];
                uint8_t c = (b == '"') ? 1u : ((b == '\\') ? 2u : 0u);
                s0 = JSTEP[c][s0]; s1 = JSTEP[c][s1]; s2 = JSTEP[c][s2];
            }
            cf[tid][0]=s0; cf[tid][1]=s1; cf[tid][2]=s2;
        }
    }
    uint8_t st[65];
    st[0] = 0;
    for (int tid = 0; tid < n_thr - 1; ++tid) st[tid + 1] = cf[tid][st[tid]];

    const uint8_t G1 = 76u, G1I = ISTAR_INV[76u];
    const uint8_t G2 = 77u, G2I = ISTAR_INV[77u];
    const uint8_t H1 = 100u, H1I = ISTAR_INV[100u];
    const uint8_t H2 = 76u, H2I = ISTAR_INV[76u];

    kr_dyck2_spin4_t ch[64];
    uint8_t end_st[64];
    #pragma omp parallel num_threads(n_thr)
    {
        int tid = omp_get_thread_num();
        size_t w_lo = ((size_t)tid * n_words) / (size_t)n_thr;
        size_t w_hi = ((size_t)(tid + 1) * n_words) / (size_t)n_thr;
        uint8_t s = st[tid];
        uint64_t prev_in = (s == 1u || s == 2u) ? 1ULL : 0ULL;
        uint64_t prev_esc = (s == 2u) ? 1ULL : 0ULL;
        kr_dyck2_spin4_t acc = {{0,0,0}, {0,0,0}, 0u, 0u};

#if defined(KR_TARGET_NATIVE_AVX2)
        const __m256i v_q = _mm256_set1_epi8('"'), v_bs = _mm256_set1_epi8('\\');
        const __m256i v_lb = _mm256_set1_epi8('{'), v_rb = _mm256_set1_epi8('}');
        const __m256i v_ls = _mm256_set1_epi8('['), v_rs = _mm256_set1_epi8(']');
#elif defined(KR_TARGET_PORTABLE_VEC)
        const kr_v16u8 v_q = kr_v16_splat('"'), v_bs = kr_v16_splat('\\');
        const kr_v16u8 v_lb = kr_v16_splat('{'), v_rb = kr_v16_splat('}');
        const kr_v16u8 v_ls = kr_v16_splat('['), v_rs = kr_v16_splat(']');
#endif
        for (size_t w = w_lo; w < w_hi; ++w) {
            size_t base = w * 64u;
            if (__builtin_expect(base + 64u <= n, 1)) {
                const uint8_t *p = buf + base;
#if defined(KR_TARGET_NATIVE_AVX2)
                __m256i c0 = _mm256_loadu_si256((const __m256i *)p);
                __m256i c1 = _mm256_loadu_si256((const __m256i *)(p + 32));
                uint64_t m_q  = (uint64_t)(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(c0, v_q))  | ((uint64_t)(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(c1, v_q))  << 32);
                uint64_t m_bs = (uint64_t)(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(c0, v_bs)) | ((uint64_t)(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(c1, v_bs)) << 32);
                uint64_t m_lb = (uint64_t)(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(c0, v_lb)) | ((uint64_t)(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(c1, v_lb)) << 32);
                uint64_t m_rb = (uint64_t)(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(c0, v_rb)) | ((uint64_t)(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(c1, v_rb)) << 32);
                uint64_t m_ls = (uint64_t)(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(c0, v_ls)) | ((uint64_t)(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(c1, v_ls)) << 32);
                uint64_t m_rs = (uint64_t)(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(c0, v_rs)) | ((uint64_t)(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(c1, v_rs)) << 32);
#elif defined(KR_TARGET_PORTABLE_VEC)
                kr_v16u8 q0 = kr_v16_load(p), q1 = kr_v16_load(p+16), q2 = kr_v16_load(p+32), q3 = kr_v16_load(p+48);
                uint64_t m_q  = (uint64_t)kr_v16_movemask(kr_v16_cmpeq(q0,v_q))  | ((uint64_t)kr_v16_movemask(kr_v16_cmpeq(q1,v_q))<<16)  | ((uint64_t)kr_v16_movemask(kr_v16_cmpeq(q2,v_q))<<32)  | ((uint64_t)kr_v16_movemask(kr_v16_cmpeq(q3,v_q))<<48);
                uint64_t m_bs = (uint64_t)kr_v16_movemask(kr_v16_cmpeq(q0,v_bs)) | ((uint64_t)kr_v16_movemask(kr_v16_cmpeq(q1,v_bs))<<16) | ((uint64_t)kr_v16_movemask(kr_v16_cmpeq(q2,v_bs))<<32) | ((uint64_t)kr_v16_movemask(kr_v16_cmpeq(q3,v_bs))<<48);
                uint64_t m_lb = (uint64_t)kr_v16_movemask(kr_v16_cmpeq(q0,v_lb)) | ((uint64_t)kr_v16_movemask(kr_v16_cmpeq(q1,v_lb))<<16) | ((uint64_t)kr_v16_movemask(kr_v16_cmpeq(q2,v_lb))<<32) | ((uint64_t)kr_v16_movemask(kr_v16_cmpeq(q3,v_lb))<<48);
                uint64_t m_rb = (uint64_t)kr_v16_movemask(kr_v16_cmpeq(q0,v_rb)) | ((uint64_t)kr_v16_movemask(kr_v16_cmpeq(q1,v_rb))<<16) | ((uint64_t)kr_v16_movemask(kr_v16_cmpeq(q2,v_rb))<<32) | ((uint64_t)kr_v16_movemask(kr_v16_cmpeq(q3,v_rb))<<48);
                uint64_t m_ls = (uint64_t)kr_v16_movemask(kr_v16_cmpeq(q0,v_ls)) | ((uint64_t)kr_v16_movemask(kr_v16_cmpeq(q1,v_ls))<<16) | ((uint64_t)kr_v16_movemask(kr_v16_cmpeq(q2,v_ls))<<32) | ((uint64_t)kr_v16_movemask(kr_v16_cmpeq(q3,v_ls))<<48);
                uint64_t m_rs = (uint64_t)kr_v16_movemask(kr_v16_cmpeq(q0,v_rs)) | ((uint64_t)kr_v16_movemask(kr_v16_cmpeq(q1,v_rs))<<16) | ((uint64_t)kr_v16_movemask(kr_v16_cmpeq(q2,v_rs))<<32) | ((uint64_t)kr_v16_movemask(kr_v16_cmpeq(q3,v_rs))<<48);
#else
                uint64_t m_q = 0ULL, m_bs = 0ULL, m_lb = 0ULL, m_rb = 0ULL, m_ls = 0ULL, m_rs = 0ULL;
                for (int k = 0; k < 8; ++k) {
                    uint64_t ww; memcpy(&ww, p + k * 8, 8);
                    m_q  |= kr_swar_pack_msbs(kr_swar_cmpeq_msb(ww, '"'))  << (k * 8);
                    m_bs |= kr_swar_pack_msbs(kr_swar_cmpeq_msb(ww, '\\')) << (k * 8);
                    m_lb |= kr_swar_pack_msbs(kr_swar_cmpeq_msb(ww, '{'))  << (k * 8);
                    m_rb |= kr_swar_pack_msbs(kr_swar_cmpeq_msb(ww, '}'))  << (k * 8);
                    m_ls |= kr_swar_pack_msbs(kr_swar_cmpeq_msb(ww, '['))  << (k * 8);
                    m_rs |= kr_swar_pack_msbs(kr_swar_cmpeq_msb(ww, ']'))  << (k * 8);
                }
#endif
                uint64_t saved_esc = prev_esc;
                uint64_t esc_m = kr_compute_escaped_64(m_bs, &prev_esc);
                uint64_t real_q = m_q & ~esc_m;
                uint64_t in_after = kr_prefix_xor64(real_q) ^ (0ULL - prev_in);
                uint64_t in_before = (in_after << 1) | prev_in;
                if (__builtin_expect((m_bs & ~in_before) != 0ULL, 0)) {
                    int ins = (int)prev_in, es = (int)saved_esc;
                    for (size_t b = 0; b < 64u; ++b) {
                        uint8_t c = p[b];
                        if (ins) { if (es) es = 0; else if (c == '\\') es = 1; else if (c == '"') ins = 0; }
                        else {
                            if (c == '"') ins = 1;
                            else if (c == '{') { acc.curly.delta++; if (acc.curly.delta > acc.curly.max_p) acc.curly.max_p = acc.curly.delta; acc.h1 = ISTAR_MUL[acc.h1][G1]; acc.h2 = ISTAR_MUL[acc.h2][H1]; }
                            else if (c == '}') { acc.curly.delta--; if (acc.curly.delta < acc.curly.min_p) acc.curly.min_p = acc.curly.delta; acc.h1 = ISTAR_MUL[acc.h1][G1I]; acc.h2 = ISTAR_MUL[acc.h2][H1I]; }
                            else if (c == '[') { acc.square.delta++; if (acc.square.delta > acc.square.max_p) acc.square.max_p = acc.square.delta; acc.h1 = ISTAR_MUL[acc.h1][G2]; acc.h2 = ISTAR_MUL[acc.h2][H2]; }
                            else if (c == ']') { acc.square.delta--; if (acc.square.delta < acc.square.min_p) acc.square.min_p = acc.square.delta; acc.h1 = ISTAR_MUL[acc.h1][G2I]; acc.h2 = ISTAR_MUL[acc.h2][H2I]; }
                        }
                    }
                    prev_in = (uint64_t)ins; prev_esc = (uint64_t)es;
                } else {
                    uint64_t out = ~in_after;
                    _dyck2_scan_block64(m_lb & out, m_rb & out, m_ls & out, m_rs & out, &acc);
                    prev_in = in_after >> 63;
                }
            } else {
                int ins = (int)prev_in, es = (int)prev_esc;
                for (size_t b = base; b < n; ++b) {
                    uint8_t c = buf[b];
                    if (ins) { if (es) es = 0; else if (c == '\\') es = 1; else if (c == '"') ins = 0; }
                    else {
                        if (c == '"') ins = 1;
                        else if (c == '{') { acc.curly.delta++; if (acc.curly.delta > acc.curly.max_p) acc.curly.max_p = acc.curly.delta; acc.h1 = ISTAR_MUL[acc.h1][G1]; acc.h2 = ISTAR_MUL[acc.h2][H1]; }
                        else if (c == '}') { acc.curly.delta--; if (acc.curly.delta < acc.curly.min_p) acc.curly.min_p = acc.curly.delta; acc.h1 = ISTAR_MUL[acc.h1][G1I]; acc.h2 = ISTAR_MUL[acc.h2][H1I]; }
                        else if (c == '[') { acc.square.delta++; if (acc.square.delta > acc.square.max_p) acc.square.max_p = acc.square.delta; acc.h1 = ISTAR_MUL[acc.h1][G2]; acc.h2 = ISTAR_MUL[acc.h2][H2]; }
                        else if (c == ']') { acc.square.delta--; if (acc.square.delta < acc.square.min_p) acc.square.min_p = acc.square.delta; acc.h1 = ISTAR_MUL[acc.h1][G2I]; acc.h2 = ISTAR_MUL[acc.h2][H2I]; }
                    }
                }
                prev_in = (uint64_t)ins; prev_esc = (uint64_t)es;
            }
        }
        ch[tid] = acc;
        end_st[tid] = prev_esc ? 2u : (prev_in ? 1u : 0u);
    }
    kr_dyck2_spin4_t tot = {{0,0,0}, {0,0,0}, 0u, 0u};
    for (int tid = 0; tid < n_thr; ++tid) {
        if (tot.curly.delta + ch[tid].curly.min_p < tot.curly.min_p) tot.curly.min_p = tot.curly.delta + ch[tid].curly.min_p;
        if (tot.curly.delta + ch[tid].curly.max_p > tot.curly.max_p) tot.curly.max_p = tot.curly.delta + ch[tid].curly.max_p;
        tot.curly.delta += ch[tid].curly.delta;
        if (tot.square.delta + ch[tid].square.min_p < tot.square.min_p) tot.square.min_p = tot.square.delta + ch[tid].square.min_p;
        if (tot.square.delta + ch[tid].square.max_p > tot.square.max_p) tot.square.max_p = tot.square.delta + ch[tid].square.max_p;
        tot.square.delta += ch[tid].square.delta;
        tot.h1 = ISTAR_MUL[tot.h1][ch[tid].h1];
        tot.h2 = ISTAR_MUL[tot.h2][ch[tid].h2];
    }
    int ab_ok = (end_st[n_thr - 1] == 0u && tot.curly.delta == 0 && tot.curly.min_p >= 0 &&
                 tot.square.delta == 0 && tot.square.min_p >= 0) ? 1 : 0;
    *abelian_ok_out = ab_ok;
    *valid_out = (ab_ok && tot.h1 == 0u && tot.h2 == 0u) ? 1 : 0;
    *h1_out = (uint32_t)tot.h1;
    *h2_out = (uint32_t)tot.h2;
    return now_ns() - t0;
}
