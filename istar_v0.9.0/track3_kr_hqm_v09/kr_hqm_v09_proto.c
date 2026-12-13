/*
 * KR-HQM v0.9 Framed-Protocol & HTTP 206 Out-of-Order Parallel Scanner
 *
 * Compiles with: gcc -O3 -march=native -Wall -Wextra -o kr_hqm_v09_proto kr_hqm_v09_proto.c
 *
 * Implements and benchmarks on 64 MiB synthetic realistic corpora:
 *   (A) Protobuf Varint & Wire-Field Boundary Scanner:
 *       Scalar -O3 reference vs. AVX-512 continuation-bit (0x80) extraction +
 *       PCLMULQDQ prefix-XOR tag/value parity scan + 10-byte overlong-trap monoid.
 *   (B) Nested Framed-Stream Validator (HTTP/2-style / Nested Envelope + HTTP 206
 *       Out-of-Order 1 MiB Chunk Merge):
 *       Scalar -O3 reference vs. 2-pass Spin(4)=I*xI* fast-rejector +
 *       exact associative Dyck-2 stack-merge monoid, tested on 64 MiB valid corpus
 *       and adversarial kernel-collision torture inputs ({^30 [^30 }^30 ]^30, etc.).
 */

#define _POSIX_C_SOURCE 200809L

#include <immintrin.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "istar_table.h"

#define CORPUS_BYTES (64ULL * 1024ULL * 1024ULL) /* 64 MiB */
#define CHUNK_BYTES  (1ULL * 1024ULL * 1024ULL)  /* 1 MiB HTTP 206 chunk */
#define NUM_CHUNKS   (CORPUS_BYTES / CHUNK_BYTES)
#define BENCH_ITERS  7

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static inline uint64_t mix64(uint64_t h, uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
}

/* =========================================================================
 * PART (A): Protobuf Varint & Wire-Field Boundary Scanner (64 MiB)
 * ========================================================================= */

typedef struct {
    uint64_t varint_count;
    uint64_t tag_count;
    uint64_t end_mask_hash;
    uint64_t tag_mask_hash;
    int overlong_trap;
} ProtoScanResult;

static size_t encode_varint(uint8_t *dst, uint64_t val) {
    size_t n = 0;
    while (val >= 0x80ULL) {
        dst[n++] = (uint8_t)((val & 0x7FULL) | 0x80ULL);
        val >>= 7;
    }
    dst[n++] = (uint8_t)val;
    return n;
}

static void generate_protobuf_corpus(uint8_t *buf, size_t len) {
    uint64_t rng = 0x50524f544f425546ULL;
    size_t pos = 0;
    uint8_t tmp[16];

    while (pos + 20 <= len) {
        /* Realistic tag: wire_type=0 (varint), field_num 1..2047 */
        uint64_t r = xorshift64(&rng);
        uint64_t field_num = ((r & 0xFF) < 153) ? (1 + (r >> 8) % 15) : (16 + (r >> 8) % 2032);
        uint64_t tag = (field_num << 3) | 0ULL;
        size_t tlen = encode_varint(tmp, tag);

        /* Realistic skewed varint value length (1..10 bytes) */
        uint64_t rv = xorshift64(&rng);
        uint64_t bucket = rv % 100;
        uint64_t val;
        if (bucket < 45)      val = rv & 0x7FULL;                     /* 1 byte */
        else if (bucket < 70) val = 0x80ULL + (rv & 0x3F7FULL);       /* 2 bytes */
        else if (bucket < 85) val = 0x4000ULL + (rv & 0x1FBFFFULL);   /* 3 bytes */
        else if (bucket < 95) val = 0x200000ULL + (rv & 0xFFFFFFFULL);/* 4-5 bytes */
        else                  val = rv;                               /* up to 10 bytes */
        size_t vlen = encode_varint(tmp + tlen, val);

        if (pos + tlen + vlen > len) break;
        memcpy(buf + pos, tmp, tlen + vlen);
        pos += tlen + vlen;
    }
    /* Pad remainder with 1-byte varints (0x08, 0x00 pairs) */
    while (pos < len) {
        buf[pos] = (pos & 1) ? 0x00 : 0x08;
        pos++;
    }
}

/* Naive scalar C reference parser (compiled at -O3, no manual SIMD) */
__attribute__((noinline))
static ProtoScanResult scan_protobuf_scalar(const uint8_t *buf, size_t len,
                                            uint64_t *out_end_masks,
                                            uint64_t *out_tag_masks) {
    ProtoScanResult res = {0, 0, 0x123456789abcdef0ULL, 0xfedcba9876543210ULL, 0};
    uint64_t run_len = 0;
    uint64_t is_val = 0;     /* 0 = inside tag varint, 1 = inside value varint */
    uint64_t at_start = 1;   /* 1 = next byte starts a new varint */
    size_t nblocks = len / 64;

    for (size_t blk = 0; blk < nblocks; blk++) {
        const uint8_t *p = buf + blk * 64;
        uint64_t emask = 0;
        uint64_t tmask = 0;
        for (size_t i = 0; i < 64; i++) {
            uint8_t b = p[i];
            if (at_start && !is_val) {
                tmask |= (1ULL << i);
                res.tag_count++;
            }
            if (b & 0x80U) {
                run_len++;
                if (run_len >= 10) {
                    res.overlong_trap = 1;
                }
                at_start = 0;
            } else {
                emask |= (1ULL << i);
                res.varint_count++;
                run_len = 0;
                is_val ^= 1ULL;
                at_start = 1;
            }
        }
        res.end_mask_hash = mix64(res.end_mask_hash, emask);
        res.tag_mask_hash = mix64(res.tag_mask_hash, tmask);
        if (out_end_masks) out_end_masks[blk] = emask;
        if (out_tag_masks) out_tag_masks[blk] = tmask;
    }
    return res;
}

/* KR-HQM v0.9 AVX-512 + PCLMULQDQ Protobuf Varint & Tag Boundary Scanner */
__attribute__((noinline))
static ProtoScanResult scan_protobuf_kr_hqm(const uint8_t *buf, size_t len,
                                            uint64_t *out_end_masks,
                                            uint64_t *out_tag_masks) {
    ProtoScanResult res = {0, 0, 0x123456789abcdef0ULL, 0xfedcba9876543210ULL, 0};
    const __m128i all_ones = _mm_set1_epi64x(-1LL);
    uint64_t prev_ended = 1ULL;   /* byte 0 starts a varint */
    uint64_t carry_parity = 0ULL; /* 0 = tag, 1 = value */
    uint64_t trail_ones = 0ULL;
    int trap = 0;
    size_t nblocks = len / 64;

    for (size_t blk = 0; blk < nblocks; blk++) {
        __m512i v = _mm512_loadu_si512((const void *)(buf + blk * 64));
        /* 1-instruction AVX-512BW extraction of 64 continuation bits (MSB 0x80) */
        uint64_t cont_mask = (uint64_t)_mm512_movepi8_mask(v);
        uint64_t end_mask  = ~cont_mask;
        uint64_t start_mask = (end_mask << 1) | prev_ended;
        prev_ended = end_mask >> 63;

        /* 1-instruction PCLMULQDQ inclusive prefix-XOR scan over 64 varint ends */
        __m128i clm = _mm_clmulepi64_si128(_mm_set_epi64x(0, (long long)end_mask), all_ones, 0x00);
        uint64_t incl_xor = (uint64_t)_mm_cvtsi128_si64(clm);
        /* Exclusive prefix-XOR: parity of completed varints strictly before bit i */
        uint64_t excl_xor = (incl_xor << 1) ^ (0ULL - carry_parity);
        carry_parity ^= (incl_xor >> 63);

        /* Tag starts = varint starts where preceding varint count is even */
        uint64_t tag_start_mask = start_mask & ~excl_xor;

        /* 111-state overlong-varint monoid check (>= 10 consecutive cont bits) */
        uint64_t r2 = cont_mask & (cont_mask >> 1);
        uint64_t r4 = r2 & (r2 >> 2);
        uint64_t r8 = r4 & (r4 >> 4);
        uint64_t r10 = r8 & (r2 >> 8);
        if (__builtin_expect(r10 != 0 || end_mask == 0, 0)) {
            trap = 1;
        } else {
            uint64_t lead_ones = (uint64_t)__builtin_ctzll(end_mask);
            if (__builtin_expect(trail_ones + lead_ones >= 10, 0)) {
                trap = 1;
            }
            trail_ones = (uint64_t)__builtin_clzll(end_mask);
        }

        res.varint_count += (uint64_t)__builtin_popcountll(end_mask);
        res.tag_count    += (uint64_t)__builtin_popcountll(tag_start_mask);
        res.end_mask_hash = mix64(res.end_mask_hash, end_mask);
        res.tag_mask_hash = mix64(res.tag_mask_hash, tag_start_mask);
        if (out_end_masks) out_end_masks[blk] = end_mask;
        if (out_tag_masks) out_tag_masks[blk] = tag_start_mask;
    }
    res.overlong_trap = trap;
    return res;
}

/* =========================================================================
 * PART (B): Nested Framed-Stream Validator (HTTP/2-style / Nested Envelope)
 *           2-Pass Spin(4)=I*xI* Fast-Rejector + Associative Stack-Merge Monoid
 *           with HTTP 206 Out-of-Order 1 MiB Chunk Merge
 * ========================================================================= */

/* Generate a 64 MiB valid nested framed-stream corpus that crosses 1 MiB chunk boundaries */
static void generate_framed_corpus(uint8_t *buf, size_t len) {
    uint64_t rng = 0x48545450323036ULL;
    uint8_t stack[64];
    int depth = 0;
    const int max_depth = 12;
    size_t pos = 0;

    /* Reserve tail space to cleanly close any open frames at end of 64 MiB */
    size_t body_limit = len - 64;
    while (pos < body_limit) {
        uint64_t r = xorshift64(&rng);
        /* Emit 16..47 payload bytes (alphanumeric HTTP/2 header/body chars, no {}[]) */
        size_t plen = 16 + (r & 31);
        if (pos + plen + 1 >= body_limit) break;
        for (size_t i = 0; i < plen; i++) {
            buf[pos++] = (uint8_t)('a' + ((r + i) % 26));
        }
        /* Emit open or close delimiter; bias to keep depth >= 2 across 1 MiB boundaries */
        uint64_t action = (r >> 8) % 100;
        if (depth == 0 || (depth < max_depth && (depth < 2 || action < 52))) {
            uint8_t open_ch = ((r >> 16) & 1) ? '{' : '[';
            buf[pos++] = open_ch;
            stack[depth++] = open_ch;
        } else {
            uint8_t open_ch = stack[--depth];
            buf[pos++] = (open_ch == '{') ? '}' : ']';
        }
    }
    /* Close remaining open frames cleanly */
    while (depth > 0) {
        uint8_t open_ch = stack[--depth];
        buf[pos++] = (open_ch == '{') ? '}' : ']';
    }
    while (pos < len) {
        buf[pos++] = ' ';
    }
}

typedef struct {
    int valid;
    uint64_t total_delims;
    uint64_t max_depth;
} FramedScalarResult;

__attribute__((noinline))
static FramedScalarResult validate_framed_scalar(const uint8_t *buf, size_t len) {
    FramedScalarResult res = {1, 0, 0};
    size_t cap = 4096;
    uint8_t *stk = (uint8_t *)malloc(cap);
    size_t top = 0;

    for (size_t i = 0; i < len; i++) {
        uint8_t c = buf[i];
        if (c == '{' || c == '[') {
            res.total_delims++;
            if (__builtin_expect(top == cap, 0)) {
                cap *= 2;
                stk = (uint8_t *)realloc(stk, cap);
            }
            stk[top++] = c;
            if (top > res.max_depth) res.max_depth = top;
        } else if (c == '}' || c == ']') {
            res.total_delims++;
            if (top == 0) {
                res.valid = 0;
                break;
            }
            uint8_t expected = (c == '}') ? '{' : '[';
            if (stk[--top] != expected) {
                res.valid = 0;
                break;
            }
        }
    }
    if (top != 0) res.valid = 0;
    free(stk);
    return res;
}

/* --- Pass 1: Spin(4) = I* x I* Homomorphic Fast-Rejector --- */

typedef struct {
    uint8_t gL;
    uint8_t gR;
    uint64_t delim_count;
} Spin4Summary;

static inline Spin4Summary spin4_merge(Spin4Summary a, Spin4Summary b) {
    Spin4Summary out;
    out.gL = ISTAR_MUL[a.gL][b.gL];
    out.gR = ISTAR_MUL[a.gR][b.gR];
    out.delim_count = a.delim_count + b.delim_count;
    return out;
}

__attribute__((noinline))
static Spin4Summary scan_chunk_spin4_avx512(const uint8_t *buf, size_t len) {
    const __m512i v_lb = _mm512_set1_epi8('{');
    const __m512i v_rb = _mm512_set1_epi8('}');
    const __m512i v_ls = _mm512_set1_epi8('[');
    const __m512i v_rs = _mm512_set1_epi8(']');

    uint8_t gL = 0, gR = 0;
    uint64_t count = 0;
    size_t i = 0;

    for (; i + 64 <= len; i += 64) {
        __m512i v = _mm512_loadu_si512((const void *)(buf + i));
        uint64_t m_lb = (uint64_t)_mm512_cmpeq_epi8_mask(v, v_lb);
        uint64_t m_rb = (uint64_t)_mm512_cmpeq_epi8_mask(v, v_rb);
        uint64_t m_ls = (uint64_t)_mm512_cmpeq_epi8_mask(v, v_ls);
        uint64_t m_rs = (uint64_t)_mm512_cmpeq_epi8_mask(v, v_rs);
        uint64_t any = m_lb | m_rb | m_ls | m_rs;
        if (!any) continue;

        count += (uint64_t)__builtin_popcountll(any);
        while (any) {
            uint64_t bit = any & (~any + 1ULL);
            any ^= bit;
            if (m_lb & bit) {
                gL = ISTAR_MUL[gL][ISTAR_G1_L];
                gR = ISTAR_MUL[gR][ISTAR_G1_R];
            } else if (m_rb & bit) {
                gL = ISTAR_MUL[gL][ISTAR_G1_INV_L];
                gR = ISTAR_MUL[gR][ISTAR_G1_INV_R];
            } else if (m_ls & bit) {
                gL = ISTAR_MUL[gL][ISTAR_G2_L];
                gR = ISTAR_MUL[gR][ISTAR_G2_R];
            } else {
                gL = ISTAR_MUL[gL][ISTAR_G2_INV_L];
                gR = ISTAR_MUL[gR][ISTAR_G2_INV_R];
            }
        }
    }
    for (; i < len; i++) {
        uint8_t c = buf[i];
        if (c == '{') { gL = ISTAR_MUL[gL][ISTAR_G1_L]; gR = ISTAR_MUL[gR][ISTAR_G1_R]; count++; }
        else if (c == '}') { gL = ISTAR_MUL[gL][ISTAR_G1_INV_L]; gR = ISTAR_MUL[gR][ISTAR_G1_INV_R]; count++; }
        else if (c == '[') { gL = ISTAR_MUL[gL][ISTAR_G2_L]; gR = ISTAR_MUL[gR][ISTAR_G2_R]; count++; }
        else if (c == ']') { gL = ISTAR_MUL[gL][ISTAR_G2_INV_L]; gR = ISTAR_MUL[gR][ISTAR_G2_INV_R]; count++; }
    }
    Spin4Summary s = {gL, gR, count};
    return s;
}

/* --- Pass 2: Exact Associative Dyck-2 Stack-Merge Monoid --- */

typedef struct {
    int valid;          /* 0 = absorbing trap (INVALID), 1 = valid reduced element */
    uint8_t *closes;    /* unmatched leading closes (encoded: 0='}', 1=']') */
    size_t closes_len;
    size_t closes_cap;
    uint8_t *opens;     /* unmatched trailing opens (encoded: 0='{', 1='[') */
    size_t opens_len;
    size_t opens_cap;
    uint64_t delim_count;
} StackSummary;

static void stack_summary_init(StackSummary *s, size_t init_cap) {
    s->valid = 1;
    s->closes_len = 0;
    s->closes_cap = init_cap;
    s->closes = (uint8_t *)malloc(init_cap);
    s->opens_len = 0;
    s->opens_cap = init_cap;
    s->opens = (uint8_t *)malloc(init_cap);
    s->delim_count = 0;
}

static void stack_summary_free(StackSummary *s) {
    free(s->closes);
    free(s->opens);
    s->closes = NULL;
    s->opens = NULL;
    s->closes_len = s->opens_len = 0;
    s->closes_cap = s->opens_cap = 0;
}

static inline void push_open(StackSummary *s, uint8_t kind) {
    if (__builtin_expect(s->opens_len == s->opens_cap, 0)) {
        s->opens_cap *= 2;
        s->opens = (uint8_t *)realloc(s->opens, s->opens_cap);
    }
    s->opens[s->opens_len++] = kind;
}

static inline void push_close(StackSummary *s, uint8_t kind) {
    if (__builtin_expect(s->closes_len == s->closes_cap, 0)) {
        s->closes_cap *= 2;
        s->closes = (uint8_t *)realloc(s->closes, s->closes_cap);
    }
    s->closes[s->closes_len++] = kind;
}

__attribute__((noinline))
static StackSummary scan_chunk_stack_avx512(const uint8_t *buf, size_t len) {
    StackSummary s;
    stack_summary_init(&s, 256);

    const __m512i v_lb = _mm512_set1_epi8('{');
    const __m512i v_rb = _mm512_set1_epi8('}');
    const __m512i v_ls = _mm512_set1_epi8('[');
    const __m512i v_rs = _mm512_set1_epi8(']');

    size_t i = 0;
    for (; i + 64 <= len; i += 64) {
        __m512i v = _mm512_loadu_si512((const void *)(buf + i));
        uint64_t m_lb = (uint64_t)_mm512_cmpeq_epi8_mask(v, v_lb);
        uint64_t m_rb = (uint64_t)_mm512_cmpeq_epi8_mask(v, v_rb);
        uint64_t m_ls = (uint64_t)_mm512_cmpeq_epi8_mask(v, v_ls);
        uint64_t m_rs = (uint64_t)_mm512_cmpeq_epi8_mask(v, v_rs);
        uint64_t any = m_lb | m_rb | m_ls | m_rs;
        if (!any) continue;

        s.delim_count += (uint64_t)__builtin_popcountll(any);
        while (any) {
            uint64_t bit = any & (~any + 1ULL);
            any ^= bit;
            if (m_lb & bit) {
                push_open(&s, 0);
            } else if (m_ls & bit) {
                push_open(&s, 1);
            } else {
                uint8_t kind = (m_rb & bit) ? 0 : 1;
                if (s.opens_len > 0) {
                    if (s.opens[--s.opens_len] != kind) {
                        s.valid = 0;
                        return s;
                    }
                } else {
                    push_close(&s, kind);
                }
            }
        }
    }
    for (; i < len; i++) {
        uint8_t c = buf[i];
        if (c == '{') { s.delim_count++; push_open(&s, 0); }
        else if (c == '[') { s.delim_count++; push_open(&s, 1); }
        else if (c == '}' || c == ']') {
            s.delim_count++;
            uint8_t kind = (c == '}') ? 0 : 1;
            if (s.opens_len > 0) {
                if (s.opens[--s.opens_len] != kind) {
                    s.valid = 0;
                    return s;
                }
            } else {
                push_close(&s, kind);
            }
        }
    }
    return s;
}

/* Associative monoid merge: out = A o B */
static StackSummary stack_merge(const StackSummary *a, const StackSummary *b) {
    StackSummary out;
    if (!a->valid || !b->valid) {
        stack_summary_init(&out, 4);
        out.valid = 0;
        out.delim_count = a->delim_count + b->delim_count;
        return out;
    }

    size_t cancel = (a->opens_len < b->closes_len) ? a->opens_len : b->closes_len;
    for (size_t k = 0; k < cancel; k++) {
        if (a->opens[a->opens_len - 1 - k] != b->closes[k]) {
            stack_summary_init(&out, 4);
            out.valid = 0;
            out.delim_count = a->delim_count + b->delim_count;
            return out;
        }
    }

    size_t rem_a_opens  = a->opens_len - cancel;
    size_t rem_b_closes = b->closes_len - cancel;
    size_t new_closes   = a->closes_len + rem_b_closes;
    size_t new_opens    = rem_a_opens + b->opens_len;

    stack_summary_init(&out, (new_closes > new_opens ? new_closes : new_opens) + 16);
    out.valid = 1;
    out.delim_count = a->delim_count + b->delim_count;
    if (a->closes_len) memcpy(out.closes, a->closes, a->closes_len);
    if (rem_b_closes)  memcpy(out.closes + a->closes_len, b->closes + cancel, rem_b_closes);
    out.closes_len = new_closes;

    if (rem_a_opens)  memcpy(out.opens, a->opens, rem_a_opens);
    if (b->opens_len) memcpy(out.opens + rem_a_opens, b->opens, b->opens_len);
    out.opens_len = new_opens;
    return out;
}

static StackSummary stack_clone(const StackSummary *src) {
    StackSummary dst;
    size_t cap = (src->closes_len > src->opens_len ? src->closes_len : src->opens_len) + 16;
    stack_summary_init(&dst, cap);
    dst.valid = src->valid;
    dst.delim_count = src->delim_count;
    if (src->closes_len) memcpy(dst.closes, src->closes, src->closes_len);
    dst.closes_len = src->closes_len;
    if (src->opens_len) memcpy(dst.opens, src->opens, src->opens_len);
    dst.opens_len = src->opens_len;
    return dst;
}

/* Fused single-pass AVX-512 chunk scanner (computes both Spin(4) + StackSummary in 1 memory pass) */
__attribute__((noinline))
static void scan_chunk_fused_avx512(const uint8_t *buf, size_t len,
                                    Spin4Summary *out_s4, StackSummary *out_stk) {
    stack_summary_init(out_stk, 256);
    const __m512i v_lb = _mm512_set1_epi8('{');
    const __m512i v_rb = _mm512_set1_epi8('}');
    const __m512i v_ls = _mm512_set1_epi8('[');
    const __m512i v_rs = _mm512_set1_epi8(']');

    uint8_t gL = 0, gR = 0;
    uint64_t count = 0;
    int stk_valid = 1;
    size_t i = 0;

    for (; i + 64 <= len; i += 64) {
        __m512i v = _mm512_loadu_si512((const void *)(buf + i));
        uint64_t m_lb = (uint64_t)_mm512_cmpeq_epi8_mask(v, v_lb);
        uint64_t m_rb = (uint64_t)_mm512_cmpeq_epi8_mask(v, v_rb);
        uint64_t m_ls = (uint64_t)_mm512_cmpeq_epi8_mask(v, v_ls);
        uint64_t m_rs = (uint64_t)_mm512_cmpeq_epi8_mask(v, v_rs);
        uint64_t any = m_lb | m_rb | m_ls | m_rs;
        if (!any) continue;

        count += (uint64_t)__builtin_popcountll(any);
        while (any) {
            uint64_t bit = any & (~any + 1ULL);
            any ^= bit;
            if (m_lb & bit) {
                gL = ISTAR_MUL[gL][ISTAR_G1_L]; gR = ISTAR_MUL[gR][ISTAR_G1_R];
                if (stk_valid) push_open(out_stk, 0);
            } else if (m_ls & bit) {
                gL = ISTAR_MUL[gL][ISTAR_G2_L]; gR = ISTAR_MUL[gR][ISTAR_G2_R];
                if (stk_valid) push_open(out_stk, 1);
            } else if (m_rb & bit) {
                gL = ISTAR_MUL[gL][ISTAR_G1_INV_L]; gR = ISTAR_MUL[gR][ISTAR_G1_INV_R];
                if (stk_valid) {
                    if (out_stk->opens_len > 0) {
                        if (out_stk->opens[--out_stk->opens_len] != 0) stk_valid = 0;
                    } else push_close(out_stk, 0);
                }
            } else {
                gL = ISTAR_MUL[gL][ISTAR_G2_INV_L]; gR = ISTAR_MUL[gR][ISTAR_G2_INV_R];
                if (stk_valid) {
                    if (out_stk->opens_len > 0) {
                        if (out_stk->opens[--out_stk->opens_len] != 1) stk_valid = 0;
                    } else push_close(out_stk, 1);
                }
            }
        }
    }
    for (; i < len; i++) {
        uint8_t c = buf[i];
        if (c == '{') {
            gL = ISTAR_MUL[gL][ISTAR_G1_L]; gR = ISTAR_MUL[gR][ISTAR_G1_R]; count++;
            if (stk_valid) push_open(out_stk, 0);
        } else if (c == '[') {
            gL = ISTAR_MUL[gL][ISTAR_G2_L]; gR = ISTAR_MUL[gR][ISTAR_G2_R]; count++;
            if (stk_valid) push_open(out_stk, 1);
        } else if (c == '}') {
            gL = ISTAR_MUL[gL][ISTAR_G1_INV_L]; gR = ISTAR_MUL[gR][ISTAR_G1_INV_R]; count++;
            if (stk_valid) {
                if (out_stk->opens_len > 0) {
                    if (out_stk->opens[--out_stk->opens_len] != 0) stk_valid = 0;
                } else push_close(out_stk, 0);
            }
        } else if (c == ']') {
            gL = ISTAR_MUL[gL][ISTAR_G2_INV_L]; gR = ISTAR_MUL[gR][ISTAR_G2_INV_R]; count++;
            if (stk_valid) {
                if (out_stk->opens_len > 0) {
                    if (out_stk->opens[--out_stk->opens_len] != 1) stk_valid = 0;
                } else push_close(out_stk, 1);
            }
        }
    }
    out_s4->gL = gL;
    out_s4->gR = gR;
    out_s4->delim_count = count;
    out_stk->valid = stk_valid;
    out_stk->delim_count = count;
}

/* Online HTTP 206 Out-of-Order Interval Merger:
 * Chunks arrive in arbitrary permutation order perm[0..n-1].
 * Each arriving chunk is merged immediately with any already-present left/right
 * contiguous interval, proving full associativity under arbitrary delivery order.
 */
typedef struct {
    int present;
    size_t left;
    size_t right;
    StackSummary summary;
} IntervalSlot;

static StackSummary merge_http206_ooo(const StackSummary *chunks, size_t n, const size_t *perm) {
    IntervalSlot *slots = (IntervalSlot *)calloc(n, sizeof(IntervalSlot));
    for (size_t step = 0; step < n; step++) {
        size_t idx = perm[step];
        StackSummary cur = stack_clone(&chunks[idx]);
        size_t L = idx, R = idx;

        /* Merge with left contiguous interval if present */
        if (L > 0 && slots[L - 1].present) {
            size_t left_start = slots[L - 1].left;
            StackSummary merged = stack_merge(&slots[left_start].summary, &cur);
            stack_summary_free(&slots[left_start].summary);
            stack_summary_free(&cur);
            slots[left_start].present = 0;
            slots[L - 1].present = 0;
            cur = merged;
            L = left_start;
        }
        /* Merge with right contiguous interval if present */
        if (R + 1 < n && slots[R + 1].present) {
            size_t right_end = slots[R + 1].right;
            StackSummary merged = stack_merge(&cur, &slots[R + 1].summary);
            stack_summary_free(&slots[R + 1].summary);
            stack_summary_free(&cur);
            slots[R + 1].present = 0;
            slots[right_end].present = 0;
            cur = merged;
            R = right_end;
        }
        /* Store merged interval summary at both endpoints (ownership at L) */
        slots[L].present = 1;
        slots[L].left = L;
        slots[L].right = R;
        slots[L].summary = cur;
        if (R != L) {
            slots[R].present = 1;
            slots[R].left = L;
            slots[R].right = R;
        }
    }
    StackSummary final_res = slots[0].summary;
    free(slots);
    return final_res;
}

static StackSummary merge_tree(const StackSummary *chunks, size_t l, size_t r) {
    if (l == r) return stack_clone(&chunks[l]);
    size_t mid = l + (r - l) / 2;
    StackSummary left = merge_tree(chunks, l, mid);
    StackSummary right = merge_tree(chunks, mid + 1, r);
    StackSummary out = stack_merge(&left, &right);
    stack_summary_free(&left);
    stack_summary_free(&right);
    return out;
}

static int run_torture_case(const char *name, const uint8_t *buf, size_t len, int expected_valid) {
    FramedScalarResult sc = validate_framed_scalar(buf, len);

    /* Split into up to 4 chunks (or 64 chunks if >= 64 MiB) to test cross-boundary merges */
    size_t nchunks = (len >= CORPUS_BYTES) ? NUM_CHUNKS : ((len >= 16) ? 4 : 1);
    size_t base = len / nchunks;

    Spin4Summary s4_total = {0, 0, 0};
    StackSummary *stks = (StackSummary *)calloc(nchunks, sizeof(StackSummary));
    for (size_t c = 0; c < nchunks; c++) {
        size_t off = c * base;
        size_t clen = (c + 1 == nchunks) ? (len - off) : base;
        Spin4Summary s4 = scan_chunk_spin4_avx512(buf + off, clen);
        s4_total = spin4_merge(s4_total, s4);
        stks[c] = scan_chunk_stack_avx512(buf + off, clen);
    }

    /* Out-of-order permutation */
    size_t *perm = (size_t *)malloc(nchunks * sizeof(size_t));
    for (size_t c = 0; c < nchunks; c++) perm[c] = (c * 3 + 1) % nchunks;
    if (nchunks == 4) { perm[0] = 2; perm[1] = 0; perm[2] = 3; perm[3] = 1; }
    else if (nchunks == NUM_CHUNKS) {
        uint64_t rng = 0xCAFEBABE12345678ULL;
        for (size_t c = 0; c < nchunks; c++) perm[c] = c;
        for (size_t c = nchunks - 1; c > 0; c--) {
            size_t j = xorshift64(&rng) % (c + 1);
            size_t tmp = perm[c]; perm[c] = perm[j]; perm[j] = tmp;
        }
    }

    StackSummary merged = merge_http206_ooo(stks, nchunks, perm);
    int pass1_accepts = (s4_total.gL == 0 && s4_total.gR == 0);
    int pass2_accepts = (merged.valid && merged.closes_len == 0 && merged.opens_len == 0);
    int combined_accepts = pass1_accepts && pass2_accepts;

    int parity_ok = (sc.valid == expected_valid) && (combined_accepts == sc.valid);
    printf("  {\"case\": \"%s\", \"len\": %zu, \"expected_valid\": %d, \"scalar_valid\": %d, "
           "\"spin4_pass1_accepts\": %d, \"spin4_state\": [%u,%u], \"stack_pass2_accepts\": %d, "
           "\"combined_valid\": %d, \"parity_ok\": %d}",
           name, len, expected_valid, sc.valid, pass1_accepts,
           (unsigned)s4_total.gL, (unsigned)s4_total.gR, pass2_accepts, combined_accepts, parity_ok);

    for (size_t c = 0; c < nchunks; c++) stack_summary_free(&stks[c]);
    free(stks);
    free(perm);
    stack_summary_free(&merged);
    return parity_ok;
}

int main(void) {
    /* Allocate 64-byte aligned 64 MiB corpora */
    uint8_t *proto_buf = (uint8_t *)aligned_alloc(64, CORPUS_BYTES);
    uint8_t *frame_buf = (uint8_t *)aligned_alloc(64, CORPUS_BYTES);
    size_t nblocks = CORPUS_BYTES / 64;
    uint64_t *sc_end_masks = (uint64_t *)aligned_alloc(64, nblocks * sizeof(uint64_t));
    uint64_t *sc_tag_masks = (uint64_t *)aligned_alloc(64, nblocks * sizeof(uint64_t));
    uint64_t *vq_end_masks = (uint64_t *)aligned_alloc(64, nblocks * sizeof(uint64_t));
    uint64_t *vq_tag_masks = (uint64_t *)aligned_alloc(64, nblocks * sizeof(uint64_t));

    if (!proto_buf || !frame_buf || !sc_end_masks || !sc_tag_masks || !vq_end_masks || !vq_tag_masks) {
        fprintf(stderr, "Allocation failed\n");
        return 1;
    }

    generate_protobuf_corpus(proto_buf, CORPUS_BYTES);
    generate_framed_corpus(frame_buf, CORPUS_BYTES);

    /* =====================================================================
     * BENCHMARK (A): Protobuf Varint & Wire-Field Boundary Scanner
     * ===================================================================== */

    /* 1. Full 67,108,864-bit exact parity verification (writing full bitmasks) */
    ProtoScanResult p_sc_full = scan_protobuf_scalar(proto_buf, CORPUS_BYTES, sc_end_masks, sc_tag_masks);
    ProtoScanResult p_vq_full = scan_protobuf_kr_hqm(proto_buf, CORPUS_BYTES, vq_end_masks, vq_tag_masks);

    uint64_t end_bit_mismatches = 0, tag_bit_mismatches = 0;
    for (size_t b = 0; b < nblocks; b++) {
        end_bit_mismatches += (uint64_t)__builtin_popcountll(sc_end_masks[b] ^ vq_end_masks[b]);
        tag_bit_mismatches += (uint64_t)__builtin_popcountll(sc_tag_masks[b] ^ vq_tag_masks[b]);
    }
    int proto_parity_ok =
        (p_sc_full.varint_count == p_vq_full.varint_count) &&
        (p_sc_full.tag_count == p_vq_full.tag_count) &&
        (p_sc_full.end_mask_hash == p_vq_full.end_mask_hash) &&
        (p_sc_full.tag_mask_hash == p_vq_full.tag_mask_hash) &&
        (p_sc_full.overlong_trap == p_vq_full.overlong_trap) &&
        (end_bit_mismatches == 0) &&
        (tag_bit_mismatches == 0);

    /* Negative test: overlong 11-byte varint trap */
    uint8_t overlong_test[128];
    memset(overlong_test, 0x00, sizeof(overlong_test));
    /* Place 10 consecutive 0x80 bytes straddling the 64-byte block boundary (bytes 59..68) */
    for (int k = 59; k < 69; k++) overlong_test[k] = 0x80;
    ProtoScanResult ov_sc = scan_protobuf_scalar(overlong_test, sizeof(overlong_test), NULL, NULL);
    ProtoScanResult ov_vq = scan_protobuf_kr_hqm(overlong_test, sizeof(overlong_test), NULL, NULL);
    int overlong_trap_parity = (ov_sc.overlong_trap == 1 && ov_vq.overlong_trap == 1);

    /* 2. Timed hot-loop benchmark (pure scan with bit-exact rolling hash, best of BENCH_ITERS) */
    double proto_sc_best = 1e9, proto_vq_best = 1e9;
    volatile uint64_t sink = 0;
    for (int it = 0; it < BENCH_ITERS; it++) {
        double t0 = now_sec();
        ProtoScanResult r = scan_protobuf_scalar(proto_buf, CORPUS_BYTES, NULL, NULL);
        double dt = now_sec() - t0;
        sink ^= r.end_mask_hash ^ r.tag_mask_hash;
        if (dt < proto_sc_best) proto_sc_best = dt;
    }
    for (int it = 0; it < BENCH_ITERS; it++) {
        double t0 = now_sec();
        ProtoScanResult r = scan_protobuf_kr_hqm(proto_buf, CORPUS_BYTES, NULL, NULL);
        double dt = now_sec() - t0;
        sink ^= r.end_mask_hash ^ r.tag_mask_hash;
        if (dt < proto_vq_best) proto_vq_best = dt;
    }
    double gib = (double)CORPUS_BYTES / (1024.0 * 1024.0 * 1024.0);
    double gb  = (double)CORPUS_BYTES / 1e9;
    double proto_sc_gbs = gb / proto_sc_best;
    double proto_vq_gbs = gb / proto_vq_best;
    double proto_speedup = proto_sc_best / proto_vq_best;

    /* =====================================================================
     * BENCHMARK (B): Nested Framed-Stream Validator + HTTP 206 OOO Merge
     * ===================================================================== */

    /* Build deterministic HTTP 206 out-of-order chunk permutation */
    size_t perm[NUM_CHUNKS];
    for (size_t c = 0; c < NUM_CHUNKS; c++) perm[c] = c;
    uint64_t prng = 0x206206206ULL;
    for (size_t c = NUM_CHUNKS - 1; c > 0; c--) {
        size_t j = xorshift64(&prng) % (c + 1);
        size_t tmp = perm[c]; perm[c] = perm[j]; perm[j] = tmp;
    }

    /* Scalar reference benchmark */
    double frame_sc_best = 1e9;
    FramedScalarResult f_sc = {0, 0, 0};
    for (int it = 0; it < BENCH_ITERS; it++) {
        double t0 = now_sec();
        f_sc = validate_framed_scalar(frame_buf, CORPUS_BYTES);
        double dt = now_sec() - t0;
        sink ^= f_sc.total_delims;
        if (dt < frame_sc_best) frame_sc_best = dt;
    }

    /* Pass 1: Spin(4) AVX-512 out-of-order chunk scan + merge */
    double frame_p1_best = 1e9;
    Spin4Summary s4_chunks[NUM_CHUNKS];
    Spin4Summary s4_total = {0, 0, 0};
    for (int it = 0; it < BENCH_ITERS; it++) {
        double t0 = now_sec();
        for (size_t k = 0; k < NUM_CHUNKS; k++) {
            size_t c = perm[k];
            s4_chunks[c] = scan_chunk_spin4_avx512(frame_buf + c * CHUNK_BYTES, CHUNK_BYTES);
        }
        Spin4Summary acc = {0, 0, 0};
        for (size_t c = 0; c < NUM_CHUNKS; c++) acc = spin4_merge(acc, s4_chunks[c]);
        double dt = now_sec() - t0;
        s4_total = acc;
        sink ^= acc.delim_count;
        if (dt < frame_p1_best) frame_p1_best = dt;
    }

    /* Pass 2: Associative Stack-Merge Monoid AVX-512 out-of-order chunk scan + OOO merge */
    double frame_p2_best = 1e9;
    StackSummary stk_chunks[NUM_CHUNKS];
    int p2_valid = 0;
    uint64_t p2_delims = 0;
    for (int it = 0; it < BENCH_ITERS; it++) {
        double t0 = now_sec();
        for (size_t k = 0; k < NUM_CHUNKS; k++) {
            size_t c = perm[k];
            stk_chunks[c] = scan_chunk_stack_avx512(frame_buf + c * CHUNK_BYTES, CHUNK_BYTES);
        }
        StackSummary merged = merge_http206_ooo(stk_chunks, NUM_CHUNKS, perm);
        double dt = now_sec() - t0;
        p2_valid = (merged.valid && merged.closes_len == 0 && merged.opens_len == 0);
        p2_delims = merged.delim_count;
        sink ^= merged.delim_count;
        if (dt < frame_p2_best) frame_p2_best = dt;

        /* On last iteration, also verify L-to-R, R-to-L, Tree, and OOO merge equivalence */
        if (it + 1 < BENCH_ITERS) {
            for (size_t c = 0; c < NUM_CHUNKS; c++) stack_summary_free(&stk_chunks[c]);
            stack_summary_free(&merged);
        } else {
            /* Keep stk_chunks for multi-order associativity check below */
            stack_summary_free(&merged);
        }
    }

    /* Verify all 4 merge orders produce identical results on the 64 1-MiB HTTP 206 chunks */
    StackSummary m_ltr = stack_clone(&stk_chunks[0]);
    for (size_t c = 1; c < NUM_CHUNKS; c++) {
        StackSummary nxt = stack_merge(&m_ltr, &stk_chunks[c]);
        stack_summary_free(&m_ltr);
        m_ltr = nxt;
    }
    StackSummary m_rtl = stack_clone(&stk_chunks[NUM_CHUNKS - 1]);
    for (size_t c = NUM_CHUNKS - 1; c > 0; c--) {
        StackSummary nxt = stack_merge(&stk_chunks[c - 1], &m_rtl);
        stack_summary_free(&m_rtl);
        m_rtl = nxt;
    }
    StackSummary m_tree = merge_tree(stk_chunks, 0, NUM_CHUNKS - 1);
    StackSummary m_ooo  = merge_http206_ooo(stk_chunks, NUM_CHUNKS, perm);

    /* Count how many 1 MiB chunks actually had non-zero unmatched boundary brackets */
    size_t chunks_with_cross_boundary_state = 0;
    for (size_t c = 0; c < NUM_CHUNKS; c++) {
        if (stk_chunks[c].closes_len > 0 || stk_chunks[c].opens_len > 0) {
            chunks_with_cross_boundary_state++;
        }
    }

    int ooo_merge_all_match =
        (m_ltr.valid == 1 && m_ltr.closes_len == 0 && m_ltr.opens_len == 0) &&
        (m_rtl.valid == 1 && m_rtl.closes_len == 0 && m_rtl.opens_len == 0) &&
        (m_tree.valid == 1 && m_tree.closes_len == 0 && m_tree.opens_len == 0) &&
        (m_ooo.valid == 1 && m_ooo.closes_len == 0 && m_ooo.opens_len == 0) &&
        (m_ltr.delim_count == f_sc.total_delims) &&
        (m_rtl.delim_count == f_sc.total_delims) &&
        (m_tree.delim_count == f_sc.total_delims) &&
        (m_ooo.delim_count == f_sc.total_delims);

    for (size_t c = 0; c < NUM_CHUNKS; c++) stack_summary_free(&stk_chunks[c]);
    stack_summary_free(&m_ltr);
    stack_summary_free(&m_rtl);
    stack_summary_free(&m_tree);
    stack_summary_free(&m_ooo);

    /* Fused single-scan AVX-512 (Spin(4) + Stack-Merge in 1 memory pass + OOO merge) */
    double frame_fused_best = 1e9;
    int fused_valid = 0;
    for (int it = 0; it < BENCH_ITERS; it++) {
        double t0 = now_sec();
        for (size_t k = 0; k < NUM_CHUNKS; k++) {
            size_t c = perm[k];
            scan_chunk_fused_avx512(frame_buf + c * CHUNK_BYTES, CHUNK_BYTES,
                                    &s4_chunks[c], &stk_chunks[c]);
        }
        Spin4Summary s4acc = {0, 0, 0};
        for (size_t c = 0; c < NUM_CHUNKS; c++) s4acc = spin4_merge(s4acc, s4_chunks[c]);
        StackSummary merged = merge_http206_ooo(stk_chunks, NUM_CHUNKS, perm);
        double dt = now_sec() - t0;
        fused_valid = (s4acc.gL == 0 && s4acc.gR == 0 &&
                       merged.valid && merged.closes_len == 0 && merged.opens_len == 0);
        sink ^= merged.delim_count;
        if (dt < frame_fused_best) frame_fused_best = dt;
        for (size_t c = 0; c < NUM_CHUNKS; c++) stack_summary_free(&stk_chunks[c]);
        stack_summary_free(&merged);
    }

    double frame_sc_gbs    = gb / frame_sc_best;
    double frame_p1_gbs    = gb / frame_p1_best;
    double frame_p2_gbs    = gb / frame_p2_best;
    double frame_2pass_sec = frame_p1_best + frame_p2_best;
    double frame_2pass_gbs = gb / frame_2pass_sec;
    double frame_fused_gbs = gb / frame_fused_best;

    /* Emit structured JSON report to stdout */
    printf("{\n");
    printf("  \"corpus_bytes\": %llu,\n", (unsigned long long)CORPUS_BYTES);
    printf("  \"corpus_mib\": %.1f,\n", gib * 1024.0);
    printf("  \"http206_chunk_bytes\": %llu,\n", (unsigned long long)CHUNK_BYTES);
    printf("  \"http206_num_chunks\": %llu,\n", (unsigned long long)NUM_CHUNKS);
    printf("  \"bench_iters\": %d,\n", BENCH_ITERS);
    printf("  \"scanner_a_protobuf\": {\n");
    printf("    \"scalar_best_ms\": %.4f,\n", proto_sc_best * 1e3);
    printf("    \"scalar_gb_s\": %.4f,\n", proto_sc_gbs);
    printf("    \"kr_hqm_best_ms\": %.4f,\n", proto_vq_best * 1e3);
    printf("    \"kr_hqm_gb_s\": %.4f,\n", proto_vq_gbs);
    printf("    \"speedup_x\": %.3f,\n", proto_speedup);
    printf("    \"varint_count\": %llu,\n", (unsigned long long)p_vq_full.varint_count);
    printf("    \"tag_count\": %llu,\n", (unsigned long long)p_vq_full.tag_count);
    printf("    \"end_mask_hash\": \"0x%016llx\",\n", (unsigned long long)p_vq_full.end_mask_hash);
    printf("    \"tag_mask_hash\": \"0x%016llx\",\n", (unsigned long long)p_vq_full.tag_mask_hash);
    printf("    \"end_bit_mismatches_of_67108864\": %llu,\n", (unsigned long long)end_bit_mismatches);
    printf("    \"tag_bit_mismatches_of_67108864\": %llu,\n", (unsigned long long)tag_bit_mismatches);
    printf("    \"bit_exact_parity\": %s,\n", proto_parity_ok ? "true" : "false");
    printf("    \"cross_boundary_overlong_11byte_trap_parity\": %s\n", overlong_trap_parity ? "true" : "false");
    printf("  },\n");
    printf("  \"scanner_b_framed_http206\": {\n");
    printf("    \"scalar_best_ms\": %.4f,\n", frame_sc_best * 1e3);
    printf("    \"scalar_gb_s\": %.4f,\n", frame_sc_gbs);
    printf("    \"pass1_spin4_best_ms\": %.4f,\n", frame_p1_best * 1e3);
    printf("    \"pass1_spin4_gb_s\": %.4f,\n", frame_p1_gbs);
    printf("    \"pass1_spin4_speedup_x\": %.3f,\n", frame_sc_best / frame_p1_best);
    printf("    \"pass2_stack_merge_best_ms\": %.4f,\n", frame_p2_best * 1e3);
    printf("    \"pass2_stack_merge_gb_s\": %.4f,\n", frame_p2_gbs);
    printf("    \"pass2_stack_merge_speedup_x\": %.3f,\n", frame_sc_best / frame_p2_best);
    printf("    \"two_pass_separate_ms\": %.4f,\n", frame_2pass_sec * 1e3);
    printf("    \"two_pass_separate_gb_s\": %.4f,\n", frame_2pass_gbs);
    printf("    \"two_pass_separate_speedup_x\": %.3f,\n", frame_sc_best / frame_2pass_sec);
    printf("    \"fused_single_scan_ms\": %.4f,\n", frame_fused_best * 1e3);
    printf("    \"fused_single_scan_gb_s\": %.4f,\n", frame_fused_gbs);
    printf("    \"fused_single_scan_speedup_x\": %.3f,\n", frame_sc_best / frame_fused_best);
    printf("    \"total_delims\": %llu,\n", (unsigned long long)f_sc.total_delims);
    printf("    \"max_depth\": %llu,\n", (unsigned long long)f_sc.max_depth);
    printf("    \"scalar_valid\": %s,\n", f_sc.valid ? "true" : "false");
    printf("    \"spin4_final_state\": [%u, %u],\n", (unsigned)s4_total.gL, (unsigned)s4_total.gR);
    printf("    \"pass2_valid\": %s,\n", p2_valid ? "true" : "false");
    printf("    \"fused_valid\": %s,\n", fused_valid ? "true" : "false");
    printf("    \"chunks_with_cross_boundary_state\": %zu,\n", chunks_with_cross_boundary_state);
    printf("    \"http206_4way_merge_associativity_verified\": %s,\n", ooo_merge_all_match ? "true" : "false");
    printf("    \"delim_count_parity\": %s\n", (p2_delims == f_sc.total_delims && s4_total.delim_count == f_sc.total_delims) ? "true" : "false");
    printf("  },\n");

    /* Adversarial kernel-collision torture suite */
    printf("  \"torture_suite\": [\n");
    uint8_t t_30[120];
    memset(t_30, '{', 30); memset(t_30 + 30, '[', 30); memset(t_30 + 60, '}', 30); memset(t_30 + 90, ']', 30);

    uint8_t t_60[240];
    memset(t_60, '{', 60); memset(t_60 + 60, '[', 60); memset(t_60 + 120, '}', 60); memset(t_60 + 180, ']', 60);

    uint8_t t_valid30[120];
    memset(t_valid30, '{', 30); memset(t_valid30 + 30, '[', 30); memset(t_valid30 + 60, ']', 30); memset(t_valid30 + 90, '}', 30);

    int all_torture_ok = 1;
    all_torture_ok &= run_torture_case("kernel_collision_30_30", t_30, sizeof(t_30), 0); printf(",\n");
    all_torture_ok &= run_torture_case("kernel_collision_60_60", t_60, sizeof(t_60), 0); printf(",\n");
    all_torture_ok &= run_torture_case("valid_deep_nested_30_30", t_valid30, sizeof(t_valid30), 1); printf(",\n");
    all_torture_ok &= run_torture_case("cross_nested_curly_square", (const uint8_t *)"{[}]", 4, 0); printf(",\n");
    all_torture_ok &= run_torture_case("underflow_close_first", (const uint8_t *)"}{", 2, 0); printf(",\n");
    all_torture_ok &= run_torture_case("unclosed_mismatch", (const uint8_t *)"{[}", 3, 0); printf(",\n");

    /* Inject {^30 [^30 }^30 ]^30 right across the 32 MiB boundary (chunk 31 -> chunk 32) in the 64 MiB corpus! */
    /* Replace a contiguous payload region straddling byte 32*1024*1024 - 60 .. +60 */
    size_t mid = 32ULL * 1024ULL * 1024ULL;
    /* Wait: overwriting arbitrary bytes in frame_buf could overwrite existing delimiters;
       instead, find a safe spot or build a clean 64 MiB stream with the torture string inserted
       between balanced frames right at the 32 MiB boundary! */
    memset(frame_buf, 'x', CORPUS_BYTES);
    memcpy(frame_buf + mid - 60, t_30, sizeof(t_30));
    all_torture_ok &= run_torture_case("64MiB_http206_boundary_collision_30_30", frame_buf, CORPUS_BYTES, 0);
    printf("\n  ],\n");
    printf("  \"all_torture_parity_ok\": %s\n", all_torture_ok ? "true" : "false");
    printf("}\n");

    (void)sink;
    free(proto_buf);
    free(frame_buf);
    free(sc_end_masks);
    free(sc_tag_masks);
    free(vq_end_masks);
    free(vq_tag_masks);
    return (proto_parity_ok && overlong_trap_parity && ooo_merge_all_match && all_torture_ok) ? 0 : 2;
}
