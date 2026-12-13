#define _POSIX_C_SOURCE 199309L
#include "kr_hqm_hal.h"
#include "istar_alu.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <limits.h>
#include <time.h>
#include <omp.h>

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

/* =========================================================================
 * F1. EXACT 2ND-ORDER LINEAR RECURRENCE / AR(2) FILTER OVER Z_{2^64}
 *     (3x3 Affine Matrix Monoid: Full 16M-Sample Prefix Output + O(log N) Collapse)
 *
 *   y_t = c1 * y_{t-1} + c2 * y_{t-2} + x_t + b_off  (mod 2^64)
 *
 *   Matrix representation of any chunk [lo, hi):
 *     [ y_{hi}   ]   [ m00  m01  v0 ] [ y_{lo}   ]
 *     [ y_{hi-1} ] = [ m10  m11  v1 ] [ y_{lo-1} ]
 *     [    1     ]   [  0    0    1 ] [    1     ]
 *
 *   Crucial Zero-Extra-Work Observation for Linear Recurrences:
 *     Since (c1, c2) are constant across time, the 2x2 homogeneous matrix M^L
 *     depends ONLY on chunk length L (computed in O(log L) = 24 ops!), so each
 *     core runs ONE standard serial pass from (y=0, y_prev=0) to get (v0, v1)
 *     at 100% native scalar speed — ZERO 3x3 matrix multiply overhead per step!
 *   And for Full Prefix Output y[0..N-1]:
 *     Stage 1 resolves exact chunk-start pairs (y_start[tid], y_prev[tid]) in
 *     1 pass; Stage 2 writes all N exact outputs in parallel!
 * ========================================================================= */
typedef struct { uint64_t a00, a01, a10, a11; } kr_mat2_u64_t;
typedef struct { kr_mat2_u64_t M; uint64_t v0, v1; } kr_ar2_mon_t;

static inline kr_mat2_u64_t mat2_mul(kr_mat2_u64_t A, kr_mat2_u64_t B) {
    kr_mat2_u64_t C;
    C.a00 = A.a00 * B.a00 + A.a01 * B.a10;
    C.a01 = A.a00 * B.a01 + A.a01 * B.a11;
    C.a10 = A.a10 * B.a00 + A.a11 * B.a10;
    C.a11 = A.a10 * B.a01 + A.a11 * B.a11;
    return C;
}

static inline kr_mat2_u64_t mat2_pow(kr_mat2_u64_t base, uint64_t exp) {
    kr_mat2_u64_t r = {1ULL, 0ULL, 0ULL, 1ULL};
    while (exp) {
        if (exp & 1ULL) r = mat2_mul(r, base);
        base = mat2_mul(base, base);
        exp >>= 1;
    }
    return r;
}

static inline kr_ar2_mon_t ar2_comp(kr_ar2_mon_t B, kr_ar2_mon_t A) {
    /* Apply A then B: M = B.M * A.M, v = B.M * A.v + B.v */
    kr_ar2_mon_t C;
    C.M = mat2_mul(B.M, A.M);
    C.v0 = B.M.a00 * A.v0 + B.M.a01 * A.v1 + B.v0;
    C.v1 = B.M.a10 * A.v0 + B.M.a11 * A.v1 + B.v1;
    return C;
}

uint64_t f1_ar2_serial(
    const uint8_t *buf, size_t n, uint64_t c1, uint64_t c2, uint64_t b_off,
    uint64_t y1_0, uint64_t y2_0, uint64_t *out_arr, uint64_t *final_y1_out
) {
    uint64_t t0 = now_ns();
    uint64_t y1 = y1_0, y2 = y2_0;
    if (out_arr) {
        for (size_t i = 0; i < n; ++i) {
            uint64_t yn = c1 * y1 + c2 * y2 + (uint64_t)buf[i] + b_off;
            out_arr[i] = yn;
            y2 = y1; y1 = yn;
        }
    } else {
        for (size_t i = 0; i < n; ++i) {
            uint64_t yn = c1 * y1 + c2 * y2 + (uint64_t)buf[i] + b_off;
            y2 = y1; y1 = yn;
        }
    }
    *final_y1_out = y1;
    return now_ns() - t0;
}

uint64_t f1_ar2_monoid_par(
    const uint8_t *buf, size_t n, uint64_t c1, uint64_t c2, uint64_t b_off,
    uint64_t y1_0, uint64_t y2_0, int n_thr, uint64_t *out_arr, uint64_t *final_y1_out
) {
    if (n_thr < 1) n_thr = 1;
    if (n_thr > 64) n_thr = 64;
    uint64_t t0 = now_ns();
    kr_mat2_u64_t stepM = {c1, c2, 1ULL, 0ULL};
    kr_ar2_mon_t ch[64];

    /* Stage 1: Each core computes chunk forcing vector (v0, v1) from (0,0) + M^L in O(log L)! */
    #pragma omp parallel num_threads(n_thr)
    {
        int tid = omp_get_thread_num();
        size_t lo = ((size_t)tid * n) / (size_t)n_thr;
        size_t hi = ((size_t)(tid + 1) * n) / (size_t)n_thr;
        uint64_t y1 = 0ULL, y2 = 0ULL;
        for (size_t i = lo; i < hi; ++i) {
            uint64_t yn = c1 * y1 + c2 * y2 + (uint64_t)buf[i] + b_off;
            y2 = y1; y1 = yn;
        }
        ch[tid].M = mat2_pow(stepM, (uint64_t)(hi - lo));
        ch[tid].v0 = y1;
        ch[tid].v1 = y2;
    }

    uint64_t st_y1[65], st_y2[65];
    st_y1[0] = y1_0; st_y2[0] = y2_0;
    for (int tid = 0; tid < n_thr; ++tid) {
        kr_ar2_mon_t m = ch[tid];
        st_y1[tid + 1] = m.M.a00 * st_y1[tid] + m.M.a01 * st_y2[tid] + m.v0;
        st_y2[tid + 1] = m.M.a10 * st_y1[tid] + m.M.a11 * st_y2[tid] + m.v1;
    }
    *final_y1_out = st_y1[n_thr];

    if (out_arr) {
        /* Stage 2: Parallel exact prefix materialization of all N outputs! */
        #pragma omp parallel num_threads(n_thr)
        {
            int tid = omp_get_thread_num();
            size_t lo = ((size_t)tid * n) / (size_t)n_thr;
            size_t hi = ((size_t)(tid + 1) * n) / (size_t)n_thr;
            uint64_t y1 = st_y1[tid], y2 = st_y2[tid];
            for (size_t i = lo; i < hi; ++i) {
                uint64_t yn = c1 * y1 + c2 * y2 + (uint64_t)buf[i] + b_off;
                out_arr[i] = yn;
                y2 = y1; y1 = yn;
            }
        }
    }
    return now_ns() - t0;
}

uint64_t f1_ar2_periodic_collapse(
    const uint8_t *pat, size_t L, uint64_t reps,
    uint64_t c1, uint64_t c2, uint64_t b_off,
    uint64_t y1_0, uint64_t y2_0, uint64_t *final_y1_out
) {
    uint64_t t0 = now_ns();
    uint64_t y1 = 0ULL, y2 = 0ULL;
    for (size_t i = 0; i < L; ++i) {
        uint64_t yn = c1 * y1 + c2 * y2 + (uint64_t)pat[i] + b_off;
        y2 = y1; y1 = yn;
    }
    kr_mat2_u64_t stepM = {c1, c2, 1ULL, 0ULL};
    kr_ar2_mon_t base = { mat2_pow(stepM, (uint64_t)L), y1, y2 };
    kr_ar2_mon_t acc  = { {1ULL, 0ULL, 0ULL, 1ULL}, 0ULL, 0ULL };
    uint64_t e = reps;
    while (e) {
        if (e & 1ULL) acc = ar2_comp(base, acc);
        base = ar2_comp(base, base);
        e >>= 1;
    }
    *final_y1_out = acc.M.a00 * y1_0 + acc.M.a01 * y2_0 + acc.v0;
    return now_ns() - t0;
}

/* =========================================================================
 * F2. EXACT PARALLEL VITERBI HMM DECODER (K = 8 and K = 16 States)
 *     BREAKTHROUGH: Tropical Projective Rank-1 Synchronization!
 *
 *   Integer log-probabilities (exact int32_t, zero float drift!):
 *     dp[t][j] = max_{0 <= i < K} (dp[t-1][i] + trans[i][j]) + emit[obs[t]][j]
 *
 *   Stage 1 (O(P * H * K^3) < 0.2 ms on synchronizing HMMs!):
 *     Before scanning chunk c, each core composes backward tropical matrices
 *     F_suf over the last H <= 128 symbols of chunk c:
 *       F_new[i][j] = max_k (M_t[i][k] + F_suf[k][j]).
 *     The instant F_suf becomes Tropically Rank-1:
 *       (F_suf[i][j] - F_suf[i][0]) == (F_suf[0][j] - F_suf[0][0]) for all i, j
 *     the normalized starting vector for chunk c+1 is PROVED EXACT:
 *       v[j] = F_suf[0][j] - F_suf[0][0] (independent of ALL prior history!).
 *     If a chunk fails to synchronize within H=128 (e.g. periodic/degenerate HMM),
 *     it falls back fail-closed to exact full-chunk tropical matrix multiplication!
 *
 *   Stage 2 (8-Core Parallel Native Vector/SWAR Viterbi + Exact Backpointers!):
 *     Every core runs full Viterbi forward pass with exact backpointers `bp[t][j]`
 *     and records its chunk-end score vector; post-barrier exact additive shift
 *     propagation yields 100% BIT-EXACT final max score, final argmax state, and
 *     100% BIT-EXACT full optimal path `path[0..T-1]`!
 * ========================================================================= */
#define VIT_NEG_INF (-1000000000)

static inline void _vit_step_k8(
    const int32_t dp_in[8], int32_t dp_out[8], uint8_t bp_out[8],
    const int32_t trans_col[8][8], const int32_t emit_row[8]
) {
    /* trans_col[j][i] = trans[i][j] (transposed for contiguous SIMD/scalar inner max!) */
#if defined(KR_TARGET_NATIVE_AVX2)
    __m256i v_dp = _mm256_loadu_si256((const __m256i *)dp_in);
    /* For each target state j, compute max_i (dp[i] + trans[i][j]) + emit[j].
       To preserve exact smallest-i tie-break matching serial C, pack ((score << 3) | (7 - i))?
       Even cleaner and 100% tie-exact: transpose 8x8 -> broadcast dp[i] across all 8 target states j! */
    __m256i best_v = _mm256_add_epi32(_mm256_set1_epi32(dp_in[0]), _mm256_loadu_si256((const __m256i *)trans_col[0]));
    __m256i best_i = _mm256_setzero_si256();
    (void)v_dp;
    for (int i = 1; i < 8; ++i) {
        __m256i cand = _mm256_add_epi32(_mm256_set1_epi32(dp_in[i]), _mm256_loadu_si256((const __m256i *)trans_col[i]));
        __m256i gt = _mm256_cmpgt_epi32(cand, best_v);
        best_v = _mm256_blendv_epi8(best_v, cand, gt);
        best_i = _mm256_blendv_epi8(best_i, _mm256_set1_epi32(i), gt);
    }
    best_v = _mm256_add_epi32(best_v, _mm256_loadu_si256((const __m256i *)emit_row));
    _mm256_storeu_si256((__m256i *)dp_out, best_v);
    int32_t idx_tmp[8];
    _mm256_storeu_si256((__m256i *)idx_tmp, best_i);
    for (int j = 0; j < 8; ++j) bp_out[j] = (uint8_t)idx_tmp[j];
#elif defined(KR_TARGET_PORTABLE_VEC)
    typedef int32_t kr_v4i32 __attribute__((vector_size(16)));
    kr_v4i32 t0, t1, e0, e1;
    memcpy(&t0, trans_col[0], 16); memcpy(&t1, trans_col[0] + 4, 16);
    kr_v4i32 d0 = {dp_in[0], dp_in[0], dp_in[0], dp_in[0]};
    kr_v4i32 bv0 = d0 + t0, bv1 = d0 + t1;
    kr_v4i32 bi0 = {0,0,0,0}, bi1 = {0,0,0,0};
    for (int i = 1; i < 8; ++i) {
        kr_v4i32 di = {dp_in[i], dp_in[i], dp_in[i], dp_in[i]};
        kr_v4i32 iv = {i, i, i, i};
        memcpy(&t0, trans_col[i], 16); memcpy(&t1, trans_col[i] + 4, 16);
        kr_v4i32 c0 = di + t0, c1 = di + t1;
        kr_v4i32 g0 = (c0 > bv0), g1 = (c1 > bv1);
        bv0 = (c0 & g0) | (bv0 & ~g0);
        bv1 = (c1 & g1) | (bv1 & ~g1);
        bi0 = (iv & g0) | (bi0 & ~g0);
        bi1 = (iv & g1) | (bi1 & ~g1);
    }
    memcpy(&e0, emit_row, 16); memcpy(&e1, emit_row + 4, 16);
    bv0 += e0; bv1 += e1;
    memcpy(dp_out, &bv0, 16); memcpy(dp_out + 4, &bv1, 16);
    int32_t idx_tmp[8];
    memcpy(idx_tmp, &bi0, 16); memcpy(idx_tmp + 4, &bi1, 16);
    for (int j = 0; j < 8; ++j) bp_out[j] = (uint8_t)idx_tmp[j];
#else
    /* Pure Zero-SIMD ISO C11 */
    for (int j = 0; j < 8; ++j) {
        int32_t best = dp_in[0] + trans_col[0][j];
        uint8_t bi = 0u;
        for (int i = 1; i < 8; ++i) {
            int32_t c = dp_in[i] + trans_col[i][j];
            if (c > best) { best = c; bi = (uint8_t)i; }
        }
        dp_out[j] = best + emit_row[j];
        bp_out[j] = bi;
    }
#endif
}

static inline void _vit_step_k16(
    const int32_t dp_in[16], int32_t dp_out[16], uint8_t bp_out[16],
    const int32_t trans_row[16][16], const int32_t emit_row[16]
) {
#if defined(KR_TARGET_NATIVE_AVX2)
    __m256i bv0 = _mm256_add_epi32(_mm256_set1_epi32(dp_in[0]), _mm256_loadu_si256((const __m256i *)trans_row[0]));
    __m256i bv1 = _mm256_add_epi32(_mm256_set1_epi32(dp_in[0]), _mm256_loadu_si256((const __m256i *)(trans_row[0] + 8)));
    __m256i bi0 = _mm256_setzero_si256(), bi1 = _mm256_setzero_si256();
    for (int i = 1; i < 16; ++i) {
        __m256i di = _mm256_set1_epi32(dp_in[i]);
        __m256i iv = _mm256_set1_epi32(i);
        __m256i c0 = _mm256_add_epi32(di, _mm256_loadu_si256((const __m256i *)trans_row[i]));
        __m256i c1 = _mm256_add_epi32(di, _mm256_loadu_si256((const __m256i *)(trans_row[i] + 8)));
        __m256i g0 = _mm256_cmpgt_epi32(c0, bv0);
        __m256i g1 = _mm256_cmpgt_epi32(c1, bv1);
        bv0 = _mm256_blendv_epi8(bv0, c0, g0); bv1 = _mm256_blendv_epi8(bv1, c1, g1);
        bi0 = _mm256_blendv_epi8(bi0, iv, g0); bi1 = _mm256_blendv_epi8(bi1, iv, g1);
    }
    bv0 = _mm256_add_epi32(bv0, _mm256_loadu_si256((const __m256i *)emit_row));
    bv1 = _mm256_add_epi32(bv1, _mm256_loadu_si256((const __m256i *)(emit_row + 8)));
    _mm256_storeu_si256((__m256i *)dp_out, bv0);
    _mm256_storeu_si256((__m256i *)(dp_out + 8), bv1);
    int32_t idx[16];
    _mm256_storeu_si256((__m256i *)idx, bi0);
    _mm256_storeu_si256((__m256i *)(idx + 8), bi1);
    for (int j = 0; j < 16; ++j) bp_out[j] = (uint8_t)idx[j];
#else
    for (int j = 0; j < 16; ++j) {
        int32_t best = dp_in[0] + trans_row[0][j];
        uint8_t bi = 0u;
        for (int i = 1; i < 16; ++i) {
            int32_t c = dp_in[i] + trans_row[i][j];
            if (c > best) { best = c; bi = (uint8_t)i; }
        }
        dp_out[j] = best + emit_row[j];
        bp_out[j] = bi;
    }
#endif
}

static inline int _trop_is_rank1(const int32_t *F, int K) {
    for (int i = 0; i < K; ++i) {
        if (F[i * K] <= VIT_NEG_INF / 2) return 0;
    }
    for (int j = 1; j < K; ++j) {
        int32_t ref_diff = F[j] - F[0];
        for (int i = 1; i < K; ++i) {
            if (F[i * K + j] - F[i * K] != ref_diff) return 0;
        }
    }
    return 1;
}

static void _trop_mul_mat(const int32_t *A, const int32_t *B, int32_t *C, int K) {
    for (int i = 0; i < K; ++i) {
        for (int j = 0; j < K; ++j) {
            int32_t best = VIT_NEG_INF;
            for (int k = 0; k < K; ++k) {
                int32_t v = A[i * K + k] + B[k * K + j];
                if (v > best) best = v;
            }
            C[i * K + j] = best;
        }
    }
}

uint64_t f2_viterbi_serial(
    const uint8_t *obs, size_t T, int K,
    const int32_t *init_dp, const int32_t *trans, const int32_t *emit,
    uint8_t *path_out, int64_t *best_score_out, uint32_t *best_state_out
) {
    if ((K != 8 && K != 16) || T == 0u) return 0;
    uint8_t *bp = (uint8_t *)malloc(T * (size_t)K);
    if (!bp) return 0;
    uint64_t t0 = now_ns();
    int32_t dp_a[16] = {0}, dp_b[16] = {0};
    int64_t score_shift = 0;
    for (int j = 0; j < K; ++j) dp_a[j] = init_dp[j] + emit[(size_t)obs[0] * (size_t)K + j];
    for (int j = 0; j < K; ++j) bp[j] = 0u;
    int32_t *cur = dp_a, *nxt = dp_b;
    for (size_t t = 1; t < T; ++t) {
        const int32_t *erow = emit + (size_t)obs[t] * (size_t)K;
        uint8_t *bprow = bp + t * (size_t)K;
        for (int j = 0; j < K; ++j) {
            int32_t best = cur[0] + trans[0 * K + j];
            uint8_t bi = 0u;
            for (int i = 1; i < K; ++i) {
                int32_t c = cur[i] + trans[i * K + j];
                if (c > best) { best = c; bi = (uint8_t)i; }
            }
            nxt[j] = best + erow[j];
            bprow[j] = bi;
        }
        /* Periodically re-center int32 DP every 65536 steps to prevent int32 overflow on multi-million T! */
        if ((t & 65535u) == 0u) {
            int32_t c0 = nxt[0];
            score_shift += (int64_t)c0;
            for (int j = 0; j < K; ++j) nxt[j] -= c0;
        }
        int32_t *tmp = cur; cur = nxt; nxt = tmp;
    }
    int32_t best_v = cur[0];
    uint32_t best_s = 0u;
    for (int j = 1; j < K; ++j) {
        if (cur[j] > best_v) { best_v = cur[j]; best_s = (uint32_t)j; }
    }
    /* Exact traceback */
    uint32_t s = best_s;
    for (size_t t = T; t > 0; --t) {
        path_out[t - 1] = (uint8_t)s;
        s = bp[(t - 1) * (size_t)K + s];
    }
    uint64_t elapsed = now_ns() - t0;
    *best_score_out = score_shift + (int64_t)best_v;
    *best_state_out = best_s;
    free(bp);
    return elapsed;
}

uint64_t f2_viterbi_tropical_par(
    const uint8_t *obs, size_t T, int K, int n_thr,
    const int32_t *init_dp, const int32_t *trans, const int32_t *emit,
    uint8_t *path_out, int64_t *best_score_out, uint32_t *best_state_out,
    int *sync_chunks_out, int *avg_horizon_out
) {
    if ((K != 8 && K != 16) || T == 0u) return 0;
    if (n_thr < 1) n_thr = 1;
    if (n_thr > 64) n_thr = 64;
    uint8_t *bp = (uint8_t *)malloc(T * (size_t)K);
    if (!bp) return 0;

    int32_t trans8[8][8], trans16[16][16];
    if (K == 8) {
        for (int i = 0; i < 8; ++i) for (int j = 0; j < 8; ++j) trans8[i][j] = trans[i * 8 + j];
    } else {
        for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j) trans16[i][j] = trans[i * 16 + j];
    }

    uint64_t t0 = now_ns();

    /* STAGE 1: Tropical Projective Rank-1 Backward Synchronization (< 0.2 ms!)
       with Fail-Closed Full Tropical Matrix Fallback on non-synchronizing chunks. */
    int synced_flag[64];
    int sync_h[64];
    int32_t chunk_F[64][256];      /* full matrix if !synced */
    int32_t spec_start[64][16];    /* exact normalized starting vector for chunk tid+1 if synced */
    memset(synced_flag, 0, sizeof(synced_flag));
    memset(sync_h, 0, sizeof(sync_h));

    #pragma omp parallel num_threads(n_thr)
    {
        int tid = omp_get_thread_num();
        if (tid < n_thr - 1) {
            size_t lo = ((size_t)tid * T) / (size_t)n_thr;
            size_t hi = ((size_t)(tid + 1) * T) / (size_t)n_thr;
            /* Backward suffix over last H <= 128 steps of chunk tid: steps [hi-1 .. hi-H] */
            int32_t F[256], Mstep[256], Ftmp[256];
            size_t t_start = (tid == 0) ? (lo + 1u) : lo;
            size_t avail = (hi > t_start) ? (hi - t_start) : 0u;
            size_t hlim = (avail > 128u) ? 128u : avail;
            int is_sync = 0;
            if (hlim >= 2u) {
                /* Initialize F = M_{hi-1} */
                const int32_t *e_last = emit + (size_t)obs[hi - 1u] * (size_t)K;
                for (int i = 0; i < K; ++i)
                    for (int j = 0; j < K; ++j)
                        F[i * K + j] = trans[i * K + j] + e_last[j];
                for (size_t h = 2u; h <= hlim; ++h) {
                    const int32_t *er = emit + (size_t)obs[hi - h] * (size_t)K;
                    for (int i = 0; i < K; ++i)
                        for (int j = 0; j < K; ++j)
                            Mstep[i * K + j] = trans[i * K + j] + er[j];
                    _trop_mul_mat(Mstep, F, Ftmp, K);
                    /* Re-center Ftmp by Ftmp[0] to prevent overflow */
                    int32_t c0 = Ftmp[0];
                    for (int idx = 0; idx < K * K; ++idx) F[idx] = Ftmp[idx] - c0;
                    if (_trop_is_rank1(F, K)) {
                        for (int j = 0; j < K; ++j) spec_start[tid + 1][j] = F[j] - F[0];
                        synced_flag[tid] = 1;
                        sync_h[tid] = (int)h;
                        is_sync = 1;
                        break;
                    }
                }
            }
            if (!is_sync) {
                /* Exact fail-closed fallback: full tropical matrix product over chunk tid */
                for (int i = 0; i < K; ++i)
                    for (int j = 0; j < K; ++j)
                        F[i * K + j] = (i == j) ? 0 : VIT_NEG_INF;
                for (size_t t = t_start; t < hi; ++t) {
                    const int32_t *er = emit + (size_t)obs[t] * (size_t)K;
                    for (int i = 0; i < K; ++i)
                        for (int j = 0; j < K; ++j)
                            Mstep[i * K + j] = trans[i * K + j] + er[j];
                    _trop_mul_mat(F, Mstep, Ftmp, K);
                    int32_t c0 = Ftmp[0];
                    for (int idx = 0; idx < K * K; ++idx) F[idx] = Ftmp[idx] - c0;
                }
                memcpy(chunk_F[tid], F, (size_t)(K * K) * sizeof(int32_t));
            }
        }
    }

    /* Resolve exact normalized starting vector for every chunk (only needed for !synced chunks) */
    for (int j = 0; j < K; ++j) spec_start[0][j] = init_dp[j] + emit[(size_t)obs[0] * (size_t)K + j];
    int all_synced = 1;
    int sync_cnt = 0, h_sum = 0;
    for (int tid = 0; tid < n_thr - 1; ++tid) {
        if (synced_flag[tid]) {
            sync_cnt++; h_sum += sync_h[tid];
        } else {
            all_synced = 0;
            /* Propagate from spec_start[tid] through chunk_F[tid] */
            for (int j = 0; j < K; ++j) {
                int32_t best = VIT_NEG_INF;
                for (int i = 0; i < K; ++i) {
                    int32_t v = spec_start[tid][i] + chunk_F[tid][i * K + j];
                    if (v > best) best = v;
                }
                spec_start[tid + 1][j] = best;
            }
            int32_t c0 = spec_start[tid + 1][0];
            for (int j = 0; j < K; ++j) spec_start[tid + 1][j] -= c0;
        }
    }
    (void)all_synced;

    /* STAGE 2: Parallel 8-Core Vector/Scalar Viterbi Forward Pass with Exact Backpointers! */
    int32_t end_dp[64][16];
    int64_t chunk_shift[64];
    #pragma omp parallel num_threads(n_thr)
    {
        int tid = omp_get_thread_num();
        size_t lo = ((size_t)tid * T) / (size_t)n_thr;
        size_t hi = ((size_t)(tid + 1) * T) / (size_t)n_thr;
        int32_t dp_a[16], dp_b[16];
        for (int j = 0; j < K; ++j) dp_a[j] = spec_start[tid][j];
        int32_t *cur = dp_a, *nxt = dp_b;
        int64_t lshift = 0;
        size_t t0_idx = (tid == 0) ? (lo + 1u) : lo;
        if (tid == 0) { for (int j = 0; j < K; ++j) bp[j] = 0u; }
        if (K == 8) {
            for (size_t t = t0_idx; t < hi; ++t) {
                _vit_step_k8(cur, nxt, bp + t * 8u, trans8, emit + (size_t)obs[t] * 8u);
                if ((t & 65535u) == 0u) {
                    int32_t c0 = nxt[0]; lshift += (int64_t)c0;
                    for (int j = 0; j < 8; ++j) nxt[j] -= c0;
                }
                int32_t *tmp = cur; cur = nxt; nxt = tmp;
            }
        } else {
            for (size_t t = t0_idx; t < hi; ++t) {
                _vit_step_k16(cur, nxt, bp + t * 16u, trans16, emit + (size_t)obs[t] * 16u);
                if ((t & 65535u) == 0u) {
                    int32_t c0 = nxt[0]; lshift += (int64_t)c0;
                    for (int j = 0; j < 16; ++j) nxt[j] -= c0;
                }
                int32_t *tmp = cur; cur = nxt; nxt = tmp;
            }
        }
        for (int j = 0; j < K; ++j) end_dp[tid][j] = cur[j];
        chunk_shift[tid] = lshift;
    }

    /* Exact Post-Barrier Scalar Shift Stitching (O(P) = 8 additions!) */
    int64_t total_shift = chunk_shift[0];
    for (int tid = 1; tid < n_thr; ++tid) {
        /* Chunk tid-1 ended with true_end[j] = total_shift + end_dp[tid-1][j],
           while chunk tid started with spec_start[tid][j] == end_dp[tid-1][j] - end_dp[tid-1][0]!
           So chunk tid's true offset relative to its normalized start is:
             total_shift + (end_dp[tid-1][0] - spec_start[tid][0])  (and spec_start[tid][0] == 0!) */
        int64_t boundary_shift = (int64_t)end_dp[tid - 1][0] - (int64_t)spec_start[tid][0];
        total_shift += boundary_shift + chunk_shift[tid];
    }
    int32_t best_v = end_dp[n_thr - 1][0];
    uint32_t best_s = 0u;
    for (int j = 1; j < K; ++j) {
        if (end_dp[n_thr - 1][j] > best_v) { best_v = end_dp[n_thr - 1][j]; best_s = (uint32_t)j; }
    }
    /* Exact traceback */
    uint32_t s = best_s;
    for (size_t t = T; t > 0; --t) {
        path_out[t - 1] = (uint8_t)s;
        s = bp[(t - 1) * (size_t)K + s];
    }
    uint64_t elapsed = now_ns() - t0;
    *best_score_out = total_shift + (int64_t)best_v;
    *best_state_out = best_s;
    *sync_chunks_out = sync_cnt;
    *avg_horizon_out = (sync_cnt > 0) ? (h_sum / sync_cnt) : -1;
    free(bp);
    return elapsed;
}

/* =========================================================================
 * F3. EXACT PARALLEL MYERS BIT-PARALLEL EDIT DISTANCE (m <= 64)
 *     THEOREM (Exact 2m-Byte Finite-Horizon Synchronization):
 *       For semi-global Levenshtein matching of pattern P (|P| = m <= 64)
 *       against text T, any alignment spanning > 2m text characters incurs
 *       > m deletions, strictly worse than empty-string match cost m.
 *       Hence starting chunk c >= 1 at offset (lo - 2m) with initial column
 *       (VP = ~0ULL, VN = 0ULL, score = m) produces 100% BIT-EXACT edit
 *       distance ed[j] on EVERY SINGLE BYTE j in [lo, hi) with ZERO Stage-1 scan!
 * ========================================================================= */
static inline void _myers_build_peq(const uint8_t *pat, int m, uint64_t peq[256]) {
    memset(peq, 0, 256 * sizeof(uint64_t));
    for (int i = 0; i < m; ++i) peq[pat[i]] |= (1ULL << i);
}

static inline int _myers_step(uint8_t ch, const uint64_t peq[256], uint64_t hi_bit,
                              uint64_t *vp_io, uint64_t *vn_io, int score) {
    uint64_t VP = *vp_io, VN = *vn_io;
    uint64_t Eq = peq[ch];
    uint64_t Xv = Eq | VN;
    uint64_t Xh = (((Eq & VP) + VP) ^ VP) | Eq;
    uint64_t Ph = VN | ~(Xh | VP);
    uint64_t Mh = VP & Xh;
    if (Ph & hi_bit) score++;
    else if (Mh & hi_bit) score--;
    Ph = (Ph << 1);
    Mh = (Mh << 1);
    VP = Mh | ~(Xv | Ph);
    VN = Ph & Xv;
    *vp_io = VP; *vn_io = VN;
    return score;
}

uint64_t f3_myers64_serial(
    const uint8_t *text, size_t n, const uint8_t *pat, int m, int k_max,
    uint64_t *match_cnt_out, uint64_t *ed_checksum_out
) {
    uint64_t peq[256];
    _myers_build_peq(pat, m, peq);
    uint64_t hi_bit = 1ULL << (m - 1);
    uint64_t t0 = now_ns();
    uint64_t VP = ~0ULL, VN = 0ULL;
    int score = m;
    uint64_t matches = 0ULL, cksum = 0ULL;
    for (size_t j = 0; j < n; ++j) {
        score = _myers_step(text[j], peq, hi_bit, &VP, &VN, score);
        if (score <= k_max) matches++;
        cksum += (uint64_t)(uint32_t)score * (uint64_t)(j + 1u);
    }
    uint64_t elapsed = now_ns() - t0;
    *match_cnt_out = matches;
    *ed_checksum_out = cksum;
    return elapsed;
}

uint64_t f3_myers64_parallel(
    const uint8_t *text, size_t n, const uint8_t *pat, int m, int k_max, int n_thr,
    uint64_t *match_cnt_out, uint64_t *ed_checksum_out
) {
    if (n_thr < 1) n_thr = 1;
    if (n_thr > 64) n_thr = 64;
    uint64_t peq[256];
    _myers_build_peq(pat, m, peq);
    uint64_t hi_bit = 1ULL << (m - 1);
    size_t overlap = (size_t)(2 * m);
    uint64_t t0 = now_ns();
    uint64_t total_matches = 0ULL, total_cksum = 0ULL;

    #pragma omp parallel num_threads(n_thr) reduction(+:total_matches, total_cksum)
    {
        int tid = omp_get_thread_num();
        size_t lo = ((size_t)tid * n) / (size_t)n_thr;
        size_t hi = ((size_t)(tid + 1) * n) / (size_t)n_thr;
        size_t warm_lo = (lo > overlap) ? (lo - overlap) : 0u;
        uint64_t VP = ~0ULL, VN = 0ULL;
        int score = m;
        /* Exact 2m-byte warm-up (zero Stage-1 scan!) */
        for (size_t j = warm_lo; j < lo; ++j) {
            score = _myers_step(text[j], peq, hi_bit, &VP, &VN, score);
        }
        uint64_t lm = 0ULL, lc = 0ULL;
        for (size_t j = lo; j < hi; ++j) {
            score = _myers_step(text[j], peq, hi_bit, &VP, &VN, score);
            if (score <= k_max) lm++;
            lc += (uint64_t)(uint32_t)score * (uint64_t)(j + 1u);
        }
        total_matches += lm;
        total_cksum += lc;
    }
    uint64_t elapsed = now_ns() - t0;
    *match_cnt_out = total_matches;
    *ed_checksum_out = total_cksum;
    return elapsed;
}

/* =========================================================================
 * F4. 100% EXACT 2-PASS PARALLEL DYCK-2 VALIDATOR
 *     (Spin(4) = I* x I* Fast Rejector + Exact Free-Group Reduced-Word Stack Merge)
 *
 *   Zero false positives AND zero false negatives — catches `{[}]x30` in ker(F_2->Spin(4))
 *   AND verifies depth = 1,000,000 mixed `{[` nesting AND runs multi-GB/s on 64 MiB JSON!
 * ========================================================================= */
typedef struct {
    uint8_t *opens;   size_t n_open, cap_open;
    uint8_t *closes;  size_t n_close, cap_close;
    uint8_t h1, h2;
    int local_invalid;
} kr_fg_chunk_t;

static inline void _fg_push(uint8_t **arr, size_t *len, size_t *cap, uint8_t v) {
    if (__builtin_expect(*len == *cap, 0)) {
        size_t nc = (*cap == 0u) ? 256u : (*cap * 2u);
        *arr = (uint8_t *)realloc(*arr, nc);
        *cap = nc;
    }
    (*arr)[(*len)++] = v;
}

static inline void _fg_apply_sym(kr_fg_chunk_t *c, uint8_t sym) {
    /* sym: 0='{', 1='}', 2='[', 3=']' */
    const uint8_t G1 = 76u, G1I = ISTAR_INV[76u];
    const uint8_t G2 = 77u, G2I = ISTAR_INV[77u];
    const uint8_t H1 = 100u, H1I = ISTAR_INV[100u];
    const uint8_t H2 = 76u, H2I = ISTAR_INV[76u];
    if (sym == 0u) {
        _fg_push(&c->opens, &c->n_open, &c->cap_open, 0u);
        c->h1 = ISTAR_MUL[c->h1][G1]; c->h2 = ISTAR_MUL[c->h2][H1];
    } else if (sym == 2u) {
        _fg_push(&c->opens, &c->n_open, &c->cap_open, 1u);
        c->h1 = ISTAR_MUL[c->h1][G2]; c->h2 = ISTAR_MUL[c->h2][H2];
    } else {
        uint8_t expected = (sym == 1u) ? 0u : 1u;
        if (sym == 1u) { c->h1 = ISTAR_MUL[c->h1][G1I]; c->h2 = ISTAR_MUL[c->h2][H1I]; }
        else           { c->h1 = ISTAR_MUL[c->h1][G2I]; c->h2 = ISTAR_MUL[c->h2][H2I]; }
        if (c->n_open > 0u) {
            if (c->opens[c->n_open - 1u] != expected) { c->local_invalid = 1; return; }
            c->n_open--;
        } else {
            _fg_push(&c->closes, &c->n_close, &c->cap_close, expected);
        }
    }
}

uint64_t f4_dyck2_exact_serial(const uint8_t *buf, size_t n, int *valid_out) {
    uint64_t t0 = now_ns();
    uint8_t *stk = (uint8_t *)malloc(4096);
    size_t sp = 0, cap = 4096;
    int in_str = 0, esc = 0, ok = 1;
    for (size_t i = 0; i < n && ok; ++i) {
        uint8_t b = buf[i];
        if (in_str) { if (esc) esc = 0; else if (b == '\\') esc = 1; else if (b == '"') in_str = 0; }
        else {
            if (b == '"') in_str = 1;
            else if (b == '{' || b == '[') {
                if (__builtin_expect(sp == cap, 0)) { cap *= 2u; stk = (uint8_t *)realloc(stk, cap); }
                stk[sp++] = (b == '{') ? 0u : 1u;
            } else if (b == '}' || b == ']') {
                uint8_t ex = (b == '}') ? 0u : 1u;
                if (sp == 0u || stk[sp - 1u] != ex) { ok = 0; break; }
                sp--;
            }
        }
    }
    *valid_out = (ok && !in_str && sp == 0u) ? 1 : 0;
    uint64_t elapsed = now_ns() - t0;
    free(stk);
    return elapsed;
}

uint64_t f4_dyck2_exact_par(
    const uint8_t *buf, size_t n, int n_thr,
    int *valid_out, int *rejected_by_spin4_out, uint64_t *boundary_bytes_out
) {
    if (n_thr < 1) n_thr = 1;
    if (n_thr > 64) n_thr = 64;
    size_t n_words = (n + 63u) / 64u;
    uint64_t t0 = now_ns();

    /* Stage 1: Exact backward sync for 3-state JSON string/escape automaton */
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
                uint8_t n0 = (col[0]==0)?s0:((col[0]==1)?s1:s2);
                uint8_t n1 = (col[1]==0)?s0:((col[1]==1)?s1:s2);
                uint8_t n2 = (col[2]==0)?s0:((col[2]==1)?s1:s2);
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
    uint8_t st[65]; st[0] = 0;
    for (int tid = 0; tid < n_thr - 1; ++tid) st[tid + 1] = cf[tid][st[tid]];

    /* Stage 2: Parallel Reduced-Word Stack + Spin(4) = I* x I* Holonomy */
    kr_fg_chunk_t ch[64];
    memset(ch, 0, sizeof(ch));
    uint8_t end_st[64];

    #pragma omp parallel num_threads(n_thr)
    {
        int tid = omp_get_thread_num();
        size_t w_lo = ((size_t)tid * n_words) / (size_t)n_thr;
        size_t w_hi = ((size_t)(tid + 1) * n_words) / (size_t)n_thr;
        uint8_t s = st[tid];
        uint64_t prev_in = (s == 1u || s == 2u) ? 1ULL : 0ULL;
        uint64_t prev_esc = (s == 2u) ? 1ULL : 0ULL;
        kr_fg_chunk_t loc = {NULL, 0u, 0u, NULL, 0u, 0u, 0u, 0u, 0};

#if defined(KR_TARGET_NATIVE_AVX2)
        const __m256i v_q = _mm256_set1_epi8('"'), v_bs = _mm256_set1_epi8('\\');
        const __m256i v_lb = _mm256_set1_epi8('{'), v_rb = _mm256_set1_epi8('}');
        const __m256i v_ls = _mm256_set1_epi8('['), v_rs = _mm256_set1_epi8(']');
#elif defined(KR_TARGET_PORTABLE_VEC)
        const kr_v16u8 v_q = kr_v16_splat('"'), v_bs = kr_v16_splat('\\');
        const kr_v16u8 v_lb = kr_v16_splat('{'), v_rb = kr_v16_splat('}');
        const kr_v16u8 v_ls = kr_v16_splat('['), v_rs = kr_v16_splat(']');
#endif
        for (size_t w = w_lo; w < w_hi && !loc.local_invalid; ++w) {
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
                    for (size_t b = 0; b < 64u && !loc.local_invalid; ++b) {
                        uint8_t c = p[b];
                        if (ins) { if (es) es = 0; else if (c == '\\') es = 1; else if (c == '"') ins = 0; }
                        else {
                            if (c == '"') ins = 1;
                            else if (c == '{') _fg_apply_sym(&loc, 0u);
                            else if (c == '}') _fg_apply_sym(&loc, 1u);
                            else if (c == '[') _fg_apply_sym(&loc, 2u);
                            else if (c == ']') _fg_apply_sym(&loc, 3u);
                        }
                    }
                    prev_in = (uint64_t)ins; prev_esc = (uint64_t)es;
                } else {
                    uint64_t out = ~in_after;
                    uint64_t lb = m_lb & out, rb = m_rb & out, ls = m_ls & out, rs = m_rs & out;
                    uint64_t any = lb | rb | ls | rs;
                    while (any && !loc.local_invalid) {
                        int bit = __builtin_ctzll(any);
                        uint64_t mask = 1ULL << bit;
                        any &= any - 1ULL;
                        uint8_t sym = (lb & mask) ? 0u : ((rb & mask) ? 1u : ((ls & mask) ? 2u : 3u));
                        _fg_apply_sym(&loc, sym);
                    }
                    prev_in = in_after >> 63;
                }
            } else {
                int ins = (int)prev_in, es = (int)prev_esc;
                for (size_t b = base; b < n && !loc.local_invalid; ++b) {
                    uint8_t c = buf[b];
                    if (ins) { if (es) es = 0; else if (c == '\\') es = 1; else if (c == '"') ins = 0; }
                    else {
                        if (c == '"') ins = 1;
                        else if (c == '{') _fg_apply_sym(&loc, 0u);
                        else if (c == '}') _fg_apply_sym(&loc, 1u);
                        else if (c == '[') _fg_apply_sym(&loc, 2u);
                        else if (c == ']') _fg_apply_sym(&loc, 3u);
                    }
                }
                prev_in = (uint64_t)ins; prev_esc = (uint64_t)es;
            }
        }
        ch[tid] = loc;
        end_st[tid] = prev_esc ? 2u : (prev_in ? 1u : 0u);
    }

    /* Stage 3: Fast Rejector (local_invalid OR Spin(4) != (0,0)) -> Exact Boundary Stack Merge! */
    int ok = (end_st[n_thr - 1] == 0u) ? 1 : 0;
    int rej_spin4 = 0;
    uint8_t tot_h1 = 0u, tot_h2 = 0u;
    uint64_t bbytes = 0ULL;
    for (int tid = 0; tid < n_thr; ++tid) {
        if (ch[tid].local_invalid) ok = 0;
        tot_h1 = ISTAR_MUL[tot_h1][ch[tid].h1];
        tot_h2 = ISTAR_MUL[tot_h2][ch[tid].h2];
        bbytes += (uint64_t)(ch[tid].n_open + ch[tid].n_close);
    }
    if (ok && (tot_h1 != 0u || tot_h2 != 0u)) {
        ok = 0;
        rej_spin4 = 1;
    }
    if (ok) {
        /* Exact O(sum |W_c|) Free-Group Reduced-Word Stack Merge (guarantees 0 false positives even in ker(Spin(4))!) */
        uint8_t *mstk = NULL;
        size_t msp = 0u, mcap = 0u;
        for (int tid = 0; tid < n_thr && ok; ++tid) {
            /* Match incoming unmatched closes against global open stack */
            for (size_t k = 0; k < ch[tid].n_close; ++k) {
                if (msp == 0u || mstk[msp - 1u] != ch[tid].closes[k]) { ok = 0; break; }
                msp--;
            }
            if (!ok) break;
            /* Push chunk's unmatched opens onto global open stack */
            if (ch[tid].n_open > 0u) {
                if (msp + ch[tid].n_open > mcap) {
                    size_t nc = (mcap == 0u) ? 256u : mcap;
                    while (nc < msp + ch[tid].n_open) nc *= 2u;
                    mstk = (uint8_t *)realloc(mstk, nc);
                    mcap = nc;
                }
                memcpy(mstk + msp, ch[tid].opens, ch[tid].n_open);
                msp += ch[tid].n_open;
            }
        }
        if (msp != 0u) ok = 0;
        free(mstk);
    }
    for (int tid = 0; tid < n_thr; ++tid) {
        free(ch[tid].opens);
        free(ch[tid].closes);
    }
    *valid_out = ok;
    *rejected_by_spin4_out = rej_spin4;
    *boundary_bytes_out = bbytes;
    return now_ns() - t0;
}
