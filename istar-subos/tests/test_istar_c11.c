#define _POSIX_C_SOURCE 199309L
#include "istar_alu.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static const istar_barr_instr_t MMU_PROG[88] = {
    {0, 0u, 96u},
    {3, 0u, 92u},
    {-1, 107u, 107u},
    {1, 0u, 95u},
    {-1, 117u, 117u},
    {2, 0u, 88u},
    {-1, 102u, 102u},
    {1, 0u, 92u},
    {-1, 99u, 99u},
    {2, 0u, 99u},
    {-1, 101u, 101u},
    {3, 0u, 95u},
    {-1, 98u, 98u},
    {2, 0u, 88u},
    {-1, 88u, 88u},
    {1, 0u, 95u},
    {-1, 117u, 117u},
    {2, 0u, 99u},
    {-1, 102u, 102u},
    {1, 0u, 92u},
    {-1, 106u, 106u},
    {0, 0u, 91u},
    {-1, 113u, 113u},
    {1, 0u, 95u},
    {-1, 117u, 117u},
    {2, 0u, 88u},
    {-1, 102u, 102u},
    {1, 0u, 92u},
    {-1, 99u, 99u},
    {2, 0u, 99u},
    {-1, 89u, 89u},
    {3, 0u, 92u},
    {-1, 118u, 118u},
    {2, 0u, 88u},
    {-1, 88u, 88u},
    {1, 0u, 95u},
    {-1, 117u, 117u},
    {2, 0u, 99u},
    {-1, 102u, 102u},
    {1, 0u, 92u},
    {-1, 112u, 112u},
    {3, 0u, 95u},
    {4, 0u, 96u},
    {-1, 91u, 91u},
    {3, 0u, 92u},
    {-1, 107u, 107u},
    {1, 0u, 95u},
    {-1, 117u, 117u},
    {2, 0u, 88u},
    {-1, 102u, 102u},
    {1, 0u, 92u},
    {-1, 99u, 99u},
    {2, 0u, 99u},
    {-1, 101u, 101u},
    {3, 0u, 95u},
    {-1, 98u, 98u},
    {2, 0u, 88u},
    {-1, 88u, 88u},
    {1, 0u, 95u},
    {-1, 117u, 117u},
    {2, 0u, 99u},
    {-1, 102u, 102u},
    {1, 0u, 92u},
    {-1, 106u, 106u},
    {0, 0u, 96u},
    {-1, 113u, 113u},
    {1, 0u, 95u},
    {-1, 117u, 117u},
    {2, 0u, 88u},
    {-1, 102u, 102u},
    {1, 0u, 92u},
    {-1, 99u, 99u},
    {2, 0u, 99u},
    {-1, 89u, 89u},
    {3, 0u, 92u},
    {-1, 118u, 118u},
    {2, 0u, 88u},
    {-1, 88u, 88u},
    {1, 0u, 95u},
    {-1, 117u, 117u},
    {2, 0u, 99u},
    {-1, 102u, 102u},
    {1, 0u, 92u},
    {-1, 112u, 112u},
    {3, 0u, 95u},
    {0, 0u, 91u},
    {-1, 96u, 96u},
    {4, 0u, 91u}
};

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

int main(void) {
    /* 1. Exhaustive group axioms + fail-closed trap absorption */
    for (uint32_t a = 0; a < 128; ++a) {
        uint8_t ia = istar_inv((uint8_t)a);
        if (a < 120) {
            if (istar_mul((uint8_t)a, ia) != 0 || istar_mul(ia, (uint8_t)a) != 0) {
                fprintf(stderr, "Inverse failure at %u\n", a);
                return 1;
            }
            if (istar_mul(1u, (uint8_t)a) != istar_mul((uint8_t)a, 1u)) {
                fprintf(stderr, "Central -1 failed commutation at %u\n", a);
                return 2;
            }
        } else {
            if (ia != (uint8_t)a) {
                fprintf(stderr, "Trap inv failure at %u\n", a);
                return 3;
            }
        }
        for (uint32_t b = 0; b < 128; ++b) {
            uint8_t p = istar_mul((uint8_t)a, (uint8_t)b);
            if (a >= 120 && p != (uint8_t)a) return 4;
            if (a < 120 && b >= 120 && p != (uint8_t)b) return 5;
            if (a < 120 && b < 120 && p >= 120) return 6;
        }
    }

    /* 2. Exhaustive 32/32 Barrington 5-var MMU policy check */
    uint32_t expected_mask = 43658u;
    for (uint32_t m = 0; m < 32; ++m) {
        uint8_t out = istar_eval_barrington(MMU_PROG, 88u, m);
        uint8_t want = ((expected_mask >> m) & 1u) ? ISTAR_BARR_G_TRUE : ISTAR_IDENTITY;
        if (out != want) {
            fprintf(stderr, "MMU Barrington mismatch at mask %u: got %u want %u\n", m, out, want);
            return 7;
        }
    }

    /* 3. Reversible 100,000-op zero-copy rollback check */
    enum { N_TX = 100000 };
    uint8_t *log_buf = (uint8_t *)malloc(N_TX);
    if (!log_buf) return 8;
    uint8_t state = 42u;
    uint32_t lcg = 20261209u;
    for (size_t i = 0; i < N_TX; ++i) {
        lcg = lcg * 1664525u + 1013904223u;
        uint8_t g = (uint8_t)(lcg % 120u);
        log_buf[i] = g;
        state = istar_mul(g, state);
    }
    uint8_t unwound = istar_tx_rollback(state, log_buf, N_TX);
    free(log_buf);
    if (unwound != 42u) {
        fprintf(stderr, "Rollback mismatch: got %u want 42\n", unwound);
        return 9;
    }

    /* 4. 100,000,000 dependent serial I* multiplications (L1 latency benchmark) */
    const uint64_t N_BENCH = 100000000ULL;
    uint8_t acc = 7u;
    uint64_t t0 = now_ns();
    for (uint64_t i = 0; i < N_BENCH; ++i) {
        uint8_t op = (uint8_t)((i * 37u + 13u) & 63u); /* in 0..63 subset I* */
        acc = istar_mul(acc, op);
    }
    uint64_t t1 = now_ns();
    uint64_t dt_mul_ns = t1 - t0;

    /* 5. 1,000,000 evaluations of the 88-op Barrington MMU gate */
    const uint64_t N_MMU = 1000000ULL;
    uint32_t mmu_sink = 0;
    uint64_t t2 = now_ns();
    for (uint64_t i = 0; i < N_MMU; ++i) {
        mmu_sink += istar_eval_barrington(MMU_PROG, 88u, (uint32_t)(i & 31u));
    }
    uint64_t t3 = now_ns();
    uint64_t dt_mmu_ns = t3 - t2;

    printf("C11_OK acc=%u mmu_sink=%u mul_100m_ns=%llu mmu_1m_ns=%llu\n",
           (unsigned)acc, (unsigned)mmu_sink,
           (unsigned long long)dt_mul_ns, (unsigned long long)dt_mmu_ns);
    return 0;
}
