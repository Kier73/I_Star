#define _POSIX_C_SOURCE 199309L
#include "istar_lane8.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <omp.h>

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

int main(void) {
    for (uint32_t a = 0; a < 128u; ++a) {
        if (istar_inv_ct((uint8_t)a) != istar_inv((uint8_t)a)) return 1;
        for (uint32_t b = 0; b < 128u; ++b) {
            if (istar_mul_ct((uint8_t)a, (uint8_t)b) != istar_mul((uint8_t)a, (uint8_t)b)) return 2;
        }
    }
    for (unsigned lane = 0; lane < 8u; ++lane) {
        for (uint32_t v = 0; v < 128u; ++v) {
            istar8_t w = ((uint64_t)v) << (lane * 8u);
            if (istar8_has_trap(w) != (v >= ISTAR_TRAP_MIN)) return 3;
        }
    }
    istar_vcpu_ctx_t ctx, child;
    istar_ctx_init(&ctx);
    istar8_t g1 = istar8_gen_from_id(101u);
    istar8_t g2 = istar8_gen_from_id(202u);
    if (istar8_comm(g1, g2) == ISTAR8_IDENTITY) return 4;
    if (istar_ctx_step(&ctx, g1) != 0u) return 5;
    istar8_t h_before_irq = ctx.h8;
    for (uint32_t lvl = 0; lvl < 3u; ++lvl) {
        if (istar_ctx_irq_enter(&ctx, istar8_gen_from_id(900u + lvl)) != 0u) return 6;
        if (istar_ctx_step(&ctx, istar8_gen_from_id(950u + lvl)) != 0u) return 7;
    }
    ctx.trap_sticky = ISTAR_TRAP_POLICY_DENIED;
    for (uint32_t lvl = 0; lvl < 3u; ++lvl) {
        if (istar_ctx_irq_exit(&ctx) != 0u) return 8;
    }
    if (ctx.h8 != h_before_irq || ctx.trap_sticky != 0u || ctx.ring_spinor != 0u) return 9;
    istar8_t cap = istar8_gen_from_id(777u);
    if (istar_ctx_fork_attenuate(&ctx, &child, cap) != 0u) return 10;
    if (child.h8 != istar8_mul(cap, ctx.h8) || child.h8 == ctx.h8) return 11;

    int conc_errors = 0;
    #pragma omp parallel reduction(+:conc_errors)
    {
        int tid = omp_get_thread_num();
        istar_vcpu_ctx_t tctx;
        istar_ctx_init(&tctx);
        for (int round = 0; round < 200; ++round) {
            istar8_t start_h = tctx.h8;
            for (int s = 0; s < 100; ++s) {
                istar_ctx_step(&tctx, istar8_gen_from_id((uint32_t)(tid * 10000 + round * 100 + s)));
            }
            istar_ctx_rollback(&tctx);
            if (tctx.h8 != start_h || tctx.undo_sp != 0u) conc_errors += 1;
        }
    }
    if (conc_errors != 0) return 12;

    /* L1-resident multi-vCPU throughput (8 threads x 4M 64-bit words = 256M I* ops) */
    const int n_threads = omp_get_max_threads();
    const uint64_t N_PER_THREAD = 4000000ULL;
    istar8_t gen_ring[256];
    for (uint32_t i = 0; i < 256u; ++i) gen_ring[i] = istar8_gen_from_id(i + 1u);
    uint64_t sink = 0;
    uint64_t t0 = now_ns();
    #pragma omp parallel reduction(^:sink)
    {
        uint32_t tid = (uint32_t)omp_get_thread_num();
        istar8_t h0 = gen_ring[(tid * 7u) & 255u];
        istar8_t h1 = gen_ring[(tid * 13u + 1u) & 255u];
        for (uint64_t i = 0; i < N_PER_THREAD / 2ULL; ++i) {
            istar8_t g0 = gen_ring[(uint32_t)(i + tid) & 255u];
            istar8_t g1 = gen_ring[(uint32_t)(i * 3u + tid) & 255u];
            h0 = istar8_mul(g0, h0);
            h1 = istar8_mul(g1, h1);
        }
        sink ^= (h0 ^ h1);
    }
    uint64_t t1 = now_ns();
    uint64_t l1_ns = t1 - t0;

    /* Constant-time istar_mul_ct latency (200k ops) */
    uint8_t ct_acc = 5u;
    uint64_t t2 = now_ns();
    for (uint32_t i = 0; i < 200000u; ++i) {
        ct_acc = istar_mul_ct(ct_acc, (uint8_t)((i * 29u + 7u) % 120u));
    }
    uint64_t t3 = now_ns();
    uint64_t ct_ns = t3 - t2;

    uint64_t total_l1_ops = (uint64_t)n_threads * N_PER_THREAD * 8ULL;
    printf("G21_OK threads=%d l1_ops=%llu l1_ns=%llu l1_gops=%.4f ct_ns=%llu ct_ns_per_op=%.2f sink=%llu ct_acc=%u\n",
           n_threads, (unsigned long long)total_l1_ops, (unsigned long long)l1_ns,
           (double)total_l1_ops / (double)l1_ns, (unsigned long long)ct_ns,
           (double)ct_ns / 200000.0, (unsigned long long)sink, (unsigned)ct_acc);
    return 0;
}
