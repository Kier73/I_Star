#ifndef ISTAR_LANE8_H
#define ISTAR_LANE8_H

#include "istar_alu.h"
#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

/*
 * Canonical (I*)^8 wire/receipt schema tag: "istar8_2i_u64"
 * 8-byte uint64_t packing 8 independent 7-bit lanes in 2I subset SU(2)
 * (0..119 = I*, 120..127 = sticky fail-closed TRAP ideal, identity = 0ULL).
 * Distinct from VLD Genomic-Algebra's 128-byte "sl2_z32_lane8" (SL_2(Z/2^32Z)^8).
 */
#define ISTAR8_WIRE_SCHEMA_TAG "istar8_2i_u64"
#define ISTAR8_SEAL_SCHEMA_ID  ((uint16_t)1u)
#define ISTAR8_WIRE_BYTES      8u
#define ISTAR8_LANES           8u
#define ISTAR8_GROUP_ORDER     120u
#define ISTAR8_TRAP_MIN_LANE   120u
#define ISTAR8_TRAP_MAX_LANE   127u

typedef uint64_t istar8_t;
#define ISTAR8_IDENTITY ((istar8_t)0ULL)

static inline istar8_t istar8_pack(
    uint8_t l0, uint8_t l1, uint8_t l2, uint8_t l3,
    uint8_t l4, uint8_t l5, uint8_t l6, uint8_t l7
) {
    return ((uint64_t)(l0 & 0x7Fu))       |
           ((uint64_t)(l1 & 0x7Fu) << 8)  |
           ((uint64_t)(l2 & 0x7Fu) << 16) |
           ((uint64_t)(l3 & 0x7Fu) << 24) |
           ((uint64_t)(l4 & 0x7Fu) << 32) |
           ((uint64_t)(l5 & 0x7Fu) << 40) |
           ((uint64_t)(l6 & 0x7Fu) << 48) |
           ((uint64_t)(l7 & 0x7Fu) << 56);
}

static inline uint8_t istar8_lane(istar8_t w, unsigned lane) {
    return (uint8_t)((w >> (lane * 8u)) & 0x7Fu);
}

static inline bool istar8_has_trap(istar8_t w) {
    return (((w & 0x7F7F7F7F7F7F7F7FULL) + 0x0808080808080808ULL) & 0x8080808080808080ULL) != 0ULL;
}

static inline istar8_t istar8_mul(istar8_t a, istar8_t b) {
    uint8_t r0 = ISTAR_MUL[(a >>  0) & 0x7Fu][(b >>  0) & 0x7Fu];
    uint8_t r1 = ISTAR_MUL[(a >>  8) & 0x7Fu][(b >>  8) & 0x7Fu];
    uint8_t r2 = ISTAR_MUL[(a >> 16) & 0x7Fu][(b >> 16) & 0x7Fu];
    uint8_t r3 = ISTAR_MUL[(a >> 24) & 0x7Fu][(b >> 24) & 0x7Fu];
    uint8_t r4 = ISTAR_MUL[(a >> 32) & 0x7Fu][(b >> 32) & 0x7Fu];
    uint8_t r5 = ISTAR_MUL[(a >> 40) & 0x7Fu][(b >> 40) & 0x7Fu];
    uint8_t r6 = ISTAR_MUL[(a >> 48) & 0x7Fu][(b >> 48) & 0x7Fu];
    uint8_t r7 = ISTAR_MUL[(a >> 56) & 0x7Fu][(b >> 56) & 0x7Fu];
    return ((uint64_t)r0)       | ((uint64_t)r1 <<  8) |
           ((uint64_t)r2 << 16) | ((uint64_t)r3 << 24) |
           ((uint64_t)r4 << 32) | ((uint64_t)r5 << 40) |
           ((uint64_t)r6 << 48) | ((uint64_t)r7 << 56);
}

static inline istar8_t istar8_inv(istar8_t a) {
    uint8_t r0 = ISTAR_INV[(a >>  0) & 0x7Fu];
    uint8_t r1 = ISTAR_INV[(a >>  8) & 0x7Fu];
    uint8_t r2 = ISTAR_INV[(a >> 16) & 0x7Fu];
    uint8_t r3 = ISTAR_INV[(a >> 24) & 0x7Fu];
    uint8_t r4 = ISTAR_INV[(a >> 32) & 0x7Fu];
    uint8_t r5 = ISTAR_INV[(a >> 40) & 0x7Fu];
    uint8_t r6 = ISTAR_INV[(a >> 48) & 0x7Fu];
    uint8_t r7 = ISTAR_INV[(a >> 56) & 0x7Fu];
    return ((uint64_t)r0)       | ((uint64_t)r1 <<  8) |
           ((uint64_t)r2 << 16) | ((uint64_t)r3 << 24) |
           ((uint64_t)r4 << 32) | ((uint64_t)r5 << 40) |
           ((uint64_t)r6 << 48) | ((uint64_t)r7 << 56);
}

static inline istar8_t istar8_comm(istar8_t a, istar8_t b) {
    return istar8_mul(istar8_mul(a, b), istar8_mul(istar8_inv(a), istar8_inv(b)));
}

uint8_t  istar_mul_ct(uint8_t a, uint8_t b);
uint8_t  istar_inv_ct(uint8_t a);
istar8_t istar8_gen_from_id(uint32_t event_id);
void     istar8_mul_batch(const istar8_t *a, const istar8_t *b, istar8_t *out, size_t n);
void     istar8_mul_batch_omp(const istar8_t *a, const istar8_t *b, istar8_t *out, size_t n);
istar8_t istar8_tx_rollback(istar8_t current_state, const istar8_t *applied_ops, size_t n_ops);

#define ISTAR_MAX_IRQ_DEPTH   16u
#define ISTAR_MAX_UNDO_DEPTH  256u

typedef struct {
    istar8_t saved_h8;
    uint8_t  saved_ring_spinor;
    uint8_t  saved_trap_sticky;
    uint16_t saved_undo_sp;
} istar_irq_frame_t;

typedef struct {
    istar8_t          h8;
    uint8_t           ring_spinor;
    uint8_t           trap_sticky;
    uint16_t          undo_sp;
    uint8_t           irq_sp;
    istar8_t          undo_log[ISTAR_MAX_UNDO_DEPTH];
    istar_irq_frame_t irq_stack[ISTAR_MAX_IRQ_DEPTH];
} istar_vcpu_ctx_t;

void     istar_ctx_init(istar_vcpu_ctx_t *ctx);
uint8_t  istar_ctx_step(istar_vcpu_ctx_t *ctx, istar8_t gen);
uint8_t  istar_ctx_rollback(istar_vcpu_ctx_t *ctx);
uint8_t  istar_ctx_commit(istar_vcpu_ctx_t *ctx, istar8_t expected_h8);
uint8_t  istar_ctx_irq_enter(istar_vcpu_ctx_t *ctx, istar8_t irq_gen);
uint8_t  istar_ctx_irq_exit(istar_vcpu_ctx_t *ctx);
uint8_t  istar_ctx_fork_attenuate(const istar_vcpu_ctx_t *parent, istar_vcpu_ctx_t *child, istar8_t cap_attenuator);

#endif /* ISTAR_LANE8_H */
