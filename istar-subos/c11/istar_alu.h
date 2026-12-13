#ifndef ISTAR_ALU_H
#define ISTAR_ALU_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#define ISTAR_ORDER                120u
#define ISTAR_TABLE_STRIDE         128u
#define ISTAR_IDENTITY             0u
#define ISTAR_SPINOR_NEG           1u
#define ISTAR_BARR_G_TRUE          88u
#define ISTAR_TRAP_MIN             120u
#define ISTAR_TRAP_UNSPECIFIED     120u
#define ISTAR_TRAP_INVALID_STATE   121u
#define ISTAR_TRAP_HOLONOMY        122u
#define ISTAR_TRAP_POLICY_DENIED   123u
#define ISTAR_TRAP_RING_VIOLATION  124u
#define ISTAR_TRAP_TX_ABORT        125u
#define ISTAR_TRAP_MEM_FAULT       126u
#define ISTAR_TRAP_TAMPER          127u
#define ISTAR_TABLE_SHA256         "90e3d2062e8bed34f9b32c707e441c18a86d996e246a71238041dc9095a8183f"

typedef struct {
    int8_t  var_idx;  /* -1 = constant step, >= 0 = bit index in env_mask */
    uint8_t g0;       /* I* element when bit == 0 (or constant) */
    uint8_t g1;       /* I* element when bit == 1 */
} istar_barr_instr_t;

extern const uint8_t ISTAR_MUL[128][128];
extern const uint8_t ISTAR_INV[128];

/* Branchless L1-resident single-cycle 7-bit I* group multiplication (fail-closed) */
static inline uint8_t istar_mul(uint8_t a, uint8_t b) {
    return ISTAR_MUL[a & 0x7Fu][b & 0x7Fu];
}

static inline uint8_t istar_inv(uint8_t a) {
    return ISTAR_INV[a & 0x7Fu];
}

static inline bool istar_is_trap(uint8_t a) {
    return (a & 0x7Fu) >= ISTAR_TRAP_MIN;
}

static inline uint8_t istar_conj(uint8_t u, uint8_t x) {
    return istar_mul(istar_mul(u, x), istar_inv(u));
}

static inline uint8_t istar_comm(uint8_t a, uint8_t b) {
    return istar_mul(istar_mul(a, b), istar_mul(istar_inv(a), istar_inv(b)));
}

uint8_t istar_mul_fn(uint8_t a, uint8_t b);
uint8_t istar_inv_fn(uint8_t a);
uint8_t istar_eval_barrington(const istar_barr_instr_t *prog, size_t n_instr, uint32_t env_mask);
uint8_t istar_tx_rollback(uint8_t current_state, const uint8_t *applied_ops, size_t n_ops);

#endif /* ISTAR_ALU_H */
