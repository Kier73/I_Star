#include "istar_lane8.h"
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static const int8_t ISTAR_Z5[120][8] = {
    { 4, 0, 0, 0, 0, 0, 0, 0},
    {-4, 0, 0, 0, 0, 0, 0, 0},
    {-2, 0,-2, 0,-2, 0,-2, 0},
    {-2, 0,-2, 0,-2, 0, 2, 0},
    {-2, 0,-2, 0, 2, 0,-2, 0},
    {-2, 0,-2, 0, 2, 0, 2, 0},
    {-2, 0,-1,-1, 0, 0,-1, 1},
    {-2, 0,-1,-1, 0, 0, 1,-1},
    {-2, 0,-1, 1,-1,-1, 0, 0},
    {-2, 0,-1, 1, 1, 1, 0, 0},
    {-2, 0, 0, 0,-1, 1,-1,-1},
    {-2, 0, 0, 0,-1, 1, 1, 1},
    {-2, 0, 0, 0, 1,-1,-1,-1},
    {-2, 0, 0, 0, 1,-1, 1, 1},
    {-2, 0, 1,-1,-1,-1, 0, 0},
    {-2, 0, 1,-1, 1, 1, 0, 0},
    {-2, 0, 1, 1, 0, 0,-1, 1},
    {-2, 0, 1, 1, 0, 0, 1,-1},
    {-2, 0, 2, 0,-2, 0,-2, 0},
    {-2, 0, 2, 0,-2, 0, 2, 0},
    {-2, 0, 2, 0, 2, 0,-2, 0},
    {-2, 0, 2, 0, 2, 0, 2, 0},
    {-1,-1,-2, 0,-1, 1, 0, 0},
    {-1,-1,-2, 0, 1,-1, 0, 0},
    {-1,-1,-1, 1, 0, 0,-2, 0},
    {-1,-1,-1, 1, 0, 0, 2, 0},
    {-1,-1, 0, 0,-2, 0,-1, 1},
    {-1,-1, 0, 0,-2, 0, 1,-1},
    {-1,-1, 0, 0, 2, 0,-1, 1},
    {-1,-1, 0, 0, 2, 0, 1,-1},
    {-1,-1, 1,-1, 0, 0,-2, 0},
    {-1,-1, 1,-1, 0, 0, 2, 0},
    {-1,-1, 2, 0,-1, 1, 0, 0},
    {-1,-1, 2, 0, 1,-1, 0, 0},
    {-1, 1,-2, 0, 0, 0,-1,-1},
    {-1, 1,-2, 0, 0, 0, 1, 1},
    {-1, 1,-1,-1,-2, 0, 0, 0},
    {-1, 1,-1,-1, 2, 0, 0, 0},
    {-1, 1, 0, 0,-1,-1,-2, 0},
    {-1, 1, 0, 0,-1,-1, 2, 0},
    {-1, 1, 0, 0, 1, 1,-2, 0},
    {-1, 1, 0, 0, 1, 1, 2, 0},
    {-1, 1, 1, 1,-2, 0, 0, 0},
    {-1, 1, 1, 1, 2, 0, 0, 0},
    {-1, 1, 2, 0, 0, 0,-1,-1},
    {-1, 1, 2, 0, 0, 0, 1, 1},
    { 0, 0,-4, 0, 0, 0, 0, 0},
    { 0, 0,-2, 0,-1,-1,-1, 1},
    { 0, 0,-2, 0,-1,-1, 1,-1},
    { 0, 0,-2, 0, 1, 1,-1, 1},
    { 0, 0,-2, 0, 1, 1, 1,-1},
    { 0, 0,-1,-1,-1, 1,-2, 0},
    { 0, 0,-1,-1,-1, 1, 2, 0},
    { 0, 0,-1,-1, 1,-1,-2, 0},
    { 0, 0,-1,-1, 1,-1, 2, 0},
    { 0, 0,-1, 1,-2, 0,-1,-1},
    { 0, 0,-1, 1,-2, 0, 1, 1},
    { 0, 0,-1, 1, 2, 0,-1,-1},
    { 0, 0,-1, 1, 2, 0, 1, 1},
    { 0, 0, 0, 0,-4, 0, 0, 0},
    { 0, 0, 0, 0, 0, 0,-4, 0},
    { 0, 0, 0, 0, 0, 0, 4, 0},
    { 0, 0, 0, 0, 4, 0, 0, 0},
    { 0, 0, 1,-1,-2, 0,-1,-1},
    { 0, 0, 1,-1,-2, 0, 1, 1},
    { 0, 0, 1,-1, 2, 0,-1,-1},
    { 0, 0, 1,-1, 2, 0, 1, 1},
    { 0, 0, 1, 1,-1, 1,-2, 0},
    { 0, 0, 1, 1,-1, 1, 2, 0},
    { 0, 0, 1, 1, 1,-1,-2, 0},
    { 0, 0, 1, 1, 1,-1, 2, 0},
    { 0, 0, 2, 0,-1,-1,-1, 1},
    { 0, 0, 2, 0,-1,-1, 1,-1},
    { 0, 0, 2, 0, 1, 1,-1, 1},
    { 0, 0, 2, 0, 1, 1, 1,-1},
    { 0, 0, 4, 0, 0, 0, 0, 0},
    { 1,-1,-2, 0, 0, 0,-1,-1},
    { 1,-1,-2, 0, 0, 0, 1, 1},
    { 1,-1,-1,-1,-2, 0, 0, 0},
    { 1,-1,-1,-1, 2, 0, 0, 0},
    { 1,-1, 0, 0,-1,-1,-2, 0},
    { 1,-1, 0, 0,-1,-1, 2, 0},
    { 1,-1, 0, 0, 1, 1,-2, 0},
    { 1,-1, 0, 0, 1, 1, 2, 0},
    { 1,-1, 1, 1,-2, 0, 0, 0},
    { 1,-1, 1, 1, 2, 0, 0, 0},
    { 1,-1, 2, 0, 0, 0,-1,-1},
    { 1,-1, 2, 0, 0, 0, 1, 1},
    { 1, 1,-2, 0,-1, 1, 0, 0},
    { 1, 1,-2, 0, 1,-1, 0, 0},
    { 1, 1,-1, 1, 0, 0,-2, 0},
    { 1, 1,-1, 1, 0, 0, 2, 0},
    { 1, 1, 0, 0,-2, 0,-1, 1},
    { 1, 1, 0, 0,-2, 0, 1,-1},
    { 1, 1, 0, 0, 2, 0,-1, 1},
    { 1, 1, 0, 0, 2, 0, 1,-1},
    { 1, 1, 1,-1, 0, 0,-2, 0},
    { 1, 1, 1,-1, 0, 0, 2, 0},
    { 1, 1, 2, 0,-1, 1, 0, 0},
    { 1, 1, 2, 0, 1,-1, 0, 0},
    { 2, 0,-2, 0,-2, 0,-2, 0},
    { 2, 0,-2, 0,-2, 0, 2, 0},
    { 2, 0,-2, 0, 2, 0,-2, 0},
    { 2, 0,-2, 0, 2, 0, 2, 0},
    { 2, 0,-1,-1, 0, 0,-1, 1},
    { 2, 0,-1,-1, 0, 0, 1,-1},
    { 2, 0,-1, 1,-1,-1, 0, 0},
    { 2, 0,-1, 1, 1, 1, 0, 0},
    { 2, 0, 0, 0,-1, 1,-1,-1},
    { 2, 0, 0, 0,-1, 1, 1, 1},
    { 2, 0, 0, 0, 1,-1,-1,-1},
    { 2, 0, 0, 0, 1,-1, 1, 1},
    { 2, 0, 1,-1,-1,-1, 0, 0},
    { 2, 0, 1,-1, 1, 1, 0, 0},
    { 2, 0, 1, 1, 0, 0,-1, 1},
    { 2, 0, 1, 1, 0, 0, 1,-1},
    { 2, 0, 2, 0,-2, 0,-2, 0},
    { 2, 0, 2, 0,-2, 0, 2, 0},
    { 2, 0, 2, 0, 2, 0,-2, 0},
    { 2, 0, 2, 0, 2, 0, 2, 0}
};

static inline uint8_t ct_eq_u8(uint8_t x, uint8_t y) {
    uint32_t d = (uint32_t)(x ^ y);
    uint32_t is_zero = ((d | (0u - d)) >> 31) ^ 1u;
    return (uint8_t)(0u - is_zero);
}

static inline uint8_t ct_ge_u8(uint8_t x, uint8_t y) {
    uint32_t diff = (uint32_t)x - (uint32_t)y;
    uint32_t lt = (diff >> 31) & 1u;
    return (uint8_t)(0u - (lt ^ 1u));
}

static inline uint8_t ct_eq_i32(int32_t x, int32_t y) {
    uint32_t d = (uint32_t)(x ^ y);
    uint32_t is_zero = ((d | (0u - d)) >> 31) ^ 1u;
    return (uint8_t)(0u - is_zero);
}

static inline void ct_load_z5(uint8_t idx, int32_t out[8]) {
    for (int k = 0; k < 8; ++k) out[k] = 0;
    for (uint8_t i = 0; i < 120u; ++i) {
        int32_t mask = -(int32_t)(ct_eq_u8(idx, i) & 1u);
        for (int k = 0; k < 8; ++k) {
            out[k] |= (int32_t)ISTAR_Z5[i][k] & mask;
        }
    }
}

static inline uint8_t ct_find_z5(const int32_t q[8]) {
    uint8_t found = 0u;
    for (uint8_t i = 0; i < 120u; ++i) {
        uint8_t eq = 0xFFu;
        for (int k = 0; k < 8; ++k) {
            eq &= ct_eq_i32(q[k], (int32_t)ISTAR_Z5[i][k]);
        }
        found |= (i & eq);
    }
    return found;
}

static inline void z5_mul16(int32_t a0, int32_t a1, int32_t b0, int32_t b1, int32_t *r0, int32_t *r1) {
    *r0 = a0 * b0 + 5 * a1 * b1;
    *r1 = a0 * b1 + a1 * b0;
}

uint8_t istar_mul_ct(uint8_t a, uint8_t b) {
    uint8_t sa = a & 0x7Fu;
    uint8_t sb = b & 0x7Fu;
    uint8_t a_trap = ct_ge_u8(sa, ISTAR_TRAP_MIN);
    uint8_t b_trap = ct_ge_u8(sb, ISTAR_TRAP_MIN);

    int32_t p[8], q[8];
    ct_load_z5(sa, p);
    ct_load_z5(sb, q);

    int32_t t0, t1, u0, u1, v0, v1, w0, w1;
    int32_t res[8];

    z5_mul16(p[0], p[1], q[0], q[1], &t0, &t1);
    z5_mul16(p[2], p[3], q[2], q[3], &u0, &u1);
    z5_mul16(p[4], p[5], q[4], q[5], &v0, &v1);
    z5_mul16(p[6], p[7], q[6], q[7], &w0, &w1);
    res[0] = (t0 - u0 - v0 - w0) >> 2;
    res[1] = (t1 - u1 - v1 - w1) >> 2;

    z5_mul16(p[0], p[1], q[2], q[3], &t0, &t1);
    z5_mul16(p[2], p[3], q[0], q[1], &u0, &u1);
    z5_mul16(p[4], p[5], q[6], q[7], &v0, &v1);
    z5_mul16(p[6], p[7], q[4], q[5], &w0, &w1);
    res[2] = (t0 + u0 + v0 - w0) >> 2;
    res[3] = (t1 + u1 + v1 - w1) >> 2;

    z5_mul16(p[0], p[1], q[4], q[5], &t0, &t1);
    z5_mul16(p[2], p[3], q[6], q[7], &u0, &u1);
    z5_mul16(p[4], p[5], q[0], q[1], &v0, &v1);
    z5_mul16(p[6], p[7], q[2], q[3], &w0, &w1);
    res[4] = (t0 - u0 + v0 + w0) >> 2;
    res[5] = (t1 - u1 + v1 + w1) >> 2;

    z5_mul16(p[0], p[1], q[6], q[7], &t0, &t1);
    z5_mul16(p[2], p[3], q[4], q[5], &u0, &u1);
    z5_mul16(p[4], p[5], q[2], q[3], &v0, &v1);
    z5_mul16(p[6], p[7], q[0], q[1], &w0, &w1);
    res[6] = (t0 + u0 - v0 + w0) >> 2;
    res[7] = (t1 + u1 - v1 + w1) >> 2;

    uint8_t prod = ct_find_z5(res);
    uint8_t non_a = (uint8_t)((sb & b_trap) | (prod & (uint8_t)(~b_trap)));
    return (uint8_t)((sa & a_trap) | (non_a & (uint8_t)(~a_trap)));
}

uint8_t istar_inv_ct(uint8_t a) {
    uint8_t sa = a & 0x7Fu;
    uint8_t a_trap = ct_ge_u8(sa, ISTAR_TRAP_MIN);
    int32_t p[8];
    ct_load_z5(sa, p);
    for (int k = 2; k < 8; ++k) p[k] = -p[k];
    uint8_t inv = ct_find_z5(p);
    return (uint8_t)((sa & a_trap) | (inv & (uint8_t)(~a_trap)));
}

istar8_t istar8_gen_from_id(uint32_t event_id) {
    uint64_t x = (uint64_t)event_id * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL;
    uint8_t lanes[8];
    for (int i = 0; i < 8; ++i) {
        x ^= x >> 30;
        x *= 0xBF58476D1CE4E5B9ULL;
        x ^= x >> 27;
        x *= 0x94D049BB133111EBULL;
        x ^= x >> 31;
        lanes[i] = (uint8_t)(2u + (x % 118u));
    }
    return istar8_pack(lanes[0], lanes[1], lanes[2], lanes[3],
                       lanes[4], lanes[5], lanes[6], lanes[7]);
}

void istar8_mul_batch(const istar8_t *a, const istar8_t *b, istar8_t *out, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        out[i] = istar8_mul(a[i], b[i]);
    }
}

void istar8_mul_batch_omp(const istar8_t *a, const istar8_t *b, istar8_t *out, size_t n) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (size_t i = 0; i < n; ++i) {
        out[i] = istar8_mul(a[i], b[i]);
    }
}

istar8_t istar8_tx_rollback(istar8_t current_state, const istar8_t *applied_ops, size_t n_ops) {
    istar8_t h = current_state;
    if (istar8_has_trap(h)) return h;
    for (size_t i = n_ops; i > 0; --i) {
        h = istar8_mul(istar8_inv(applied_ops[i - 1]), h);
    }
    return h;
}

void istar_ctx_init(istar_vcpu_ctx_t *ctx) {
    memset(ctx, 0, sizeof(*ctx));
    ctx->h8 = ISTAR8_IDENTITY;
}

uint8_t istar_ctx_step(istar_vcpu_ctx_t *ctx, istar8_t gen) {
    if (ctx->trap_sticky) return ctx->trap_sticky;
    if (istar8_has_trap(ctx->h8) || istar8_has_trap(gen)) {
        ctx->trap_sticky = ISTAR_TRAP_INVALID_STATE;
        return ctx->trap_sticky;
    }
    if (ctx->undo_sp >= ISTAR_MAX_UNDO_DEPTH) {
        ctx->trap_sticky = ISTAR_TRAP_TX_ABORT;
        return ctx->trap_sticky;
    }
    ctx->h8 = istar8_mul(gen, ctx->h8);
    ctx->undo_log[ctx->undo_sp++] = gen;
    return 0u;
}

uint8_t istar_ctx_rollback(istar_vcpu_ctx_t *ctx) {
    uint16_t floor_sp = (ctx->irq_sp > 0u) ? ctx->irq_stack[ctx->irq_sp - 1u].saved_undo_sp : 0u;
    if (!istar8_has_trap(ctx->h8)) {
        while (ctx->undo_sp > floor_sp) {
            istar8_t g = ctx->undo_log[--ctx->undo_sp];
            ctx->h8 = istar8_mul(istar8_inv(g), ctx->h8);
        }
    }
    return 0u;
}

uint8_t istar_ctx_commit(istar_vcpu_ctx_t *ctx, istar8_t expected_h8) {
    if (ctx->trap_sticky) return ctx->trap_sticky;
    if (ctx->h8 != expected_h8) {
        ctx->trap_sticky = ISTAR_TRAP_HOLONOMY;
        istar_ctx_rollback(ctx);
        return ctx->trap_sticky;
    }
    ctx->undo_sp = (ctx->irq_sp > 0u) ? ctx->irq_stack[ctx->irq_sp - 1u].saved_undo_sp : 0u;
    return 0u;
}

uint8_t istar_ctx_irq_enter(istar_vcpu_ctx_t *ctx, istar8_t irq_gen) {
    if (ctx->irq_sp >= ISTAR_MAX_IRQ_DEPTH) {
        ctx->trap_sticky = ISTAR_TRAP_TX_ABORT;
        return ctx->trap_sticky;
    }
    istar_irq_frame_t *fr = &ctx->irq_stack[ctx->irq_sp++];
    fr->saved_h8 = ctx->h8;
    fr->saved_ring_spinor = ctx->ring_spinor;
    fr->saved_trap_sticky = ctx->trap_sticky;
    fr->saved_undo_sp = ctx->undo_sp;
    ctx->ring_spinor = istar_mul(ISTAR_SPINOR_NEG, ctx->ring_spinor);
    ctx->h8 = irq_gen;
    ctx->trap_sticky = 0u;
    return 0u;
}

uint8_t istar_ctx_irq_exit(istar_vcpu_ctx_t *ctx) {
    if (ctx->irq_sp == 0u) {
        ctx->trap_sticky = ISTAR_TRAP_RING_VIOLATION;
        return ctx->trap_sticky;
    }
    istar_irq_frame_t *fr = &ctx->irq_stack[--ctx->irq_sp];
    ctx->h8 = fr->saved_h8;
    ctx->ring_spinor = fr->saved_ring_spinor;
    ctx->trap_sticky = fr->saved_trap_sticky;
    ctx->undo_sp = fr->saved_undo_sp;
    return 0u;
}

uint8_t istar_ctx_fork_attenuate(const istar_vcpu_ctx_t *parent, istar_vcpu_ctx_t *child, istar8_t cap_attenuator) {
    istar_ctx_init(child);
    if (parent->trap_sticky || istar8_has_trap(parent->h8) || istar8_has_trap(cap_attenuator)) {
        child->trap_sticky = ISTAR_TRAP_POLICY_DENIED;
        return child->trap_sticky;
    }
    child->h8 = istar8_mul(cap_attenuator, parent->h8);
    child->ring_spinor = parent->ring_spinor;
    return 0u;
}
