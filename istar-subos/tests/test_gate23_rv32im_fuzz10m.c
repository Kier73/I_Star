#define _POSIX_C_SOURCE 199309L
#include "istar_lane8.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <omp.h>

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

static inline uint32_t rv_addi(uint32_t rd, uint32_t rs1, int32_t imm) {
    return (((uint32_t)imm & 0xFFFu) << 20) | (rs1 << 15) | (0u << 12) | (rd << 7) | 0x13u;
}
static inline uint32_t rv_r(uint32_t f7, uint32_t f3, uint32_t rd, uint32_t rs1, uint32_t rs2) {
    return (f7 << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | 0x33u;
}
static inline uint32_t rv_lw(uint32_t rd, uint32_t rs1, int32_t imm) {
    return (((uint32_t)imm & 0xFFFu) << 20) | (rs1 << 15) | (2u << 12) | (rd << 7) | 0x03u;
}
static inline uint32_t rv_sw(uint32_t rs2, uint32_t rs1, int32_t imm) {
    uint32_t u = (uint32_t)imm & 0xFFFu;
    return (((u >> 5) & 0x7Fu) << 25) | (rs2 << 20) | (rs1 << 15) | (2u << 12) | ((u & 0x1Fu) << 7) | 0x23u;
}
static inline uint32_t rv_bne(uint32_t rs1, uint32_t rs2, int32_t off) {
    uint32_t u = (uint32_t)off & 0x1FFFu;
    return (((u >> 12) & 1u) << 31) | (((u >> 5) & 0x3Fu) << 25) | (rs2 << 20) | (rs1 << 15) |
           (1u << 12) | (((u >> 1) & 0xFu) << 8) | (((u >> 11) & 1u) << 7) | 0x63u;
}
static inline uint32_t rv_ecall(void) { return 0x00000073u; }
static inline int32_t sext12(uint32_t x) { return (x & 0x800u) ? (int32_t)(x | 0xFFFFF000u) : (int32_t)x; }
static inline int32_t sext13(uint32_t x) { return (x & 0x1000u) ? (int32_t)(x | 0xFFFFE000u) : (int32_t)x; }

static inline uint8_t check_mmu_barrington(uint32_t addr, uint8_t is_write, uint8_t is_kernel) {
    if ((addr & 3u) != 0u || addr >= 0x400u) return ISTAR_TRAP_MEM_FAULT;
    uint32_t page = addr >> 8;
    uint32_t present = (page < 4u) ? 1u : 0u;
    uint32_t writable = (page == 2u || page == 3u) ? 1u : 0u;
    uint32_t quarantined = (page == 3u) ? 1u : 0u;
    uint32_t mask = present | (writable << 1) | ((uint32_t)is_write << 2) |
                    ((uint32_t)is_kernel << 3) | (quarantined << 4);
    uint8_t out = istar_eval_barrington(MMU_PROG, 88u, mask);
    return (out == ISTAR_BARR_G_TRUE) ? 0u : ISTAR_TRAP_POLICY_DENIED;
}

typedef struct {
    bool committed; uint8_t trap_code; istar8_t final_h8; uint32_t out_word; uint32_t steps;
} rv32_result_t;

static rv32_result_t run_rv32im_absorbed(
    const uint32_t *code, size_t code_words, const uint32_t *init_in4,
    istar8_t expected_h8, bool inject_nested_irq, bool spoof_ring
) {
    uint32_t committed_out = 0u;
    uint32_t staged_mem[256];
    memset(staged_mem, 0, sizeof(staged_mem));
    for (int i = 0; i < 4; ++i) staged_mem[64 + i] = init_in4[i];
    uint32_t regs[32] = {0};
    uint32_t pc = 0u, steps = 0u;
    istar_vcpu_ctx_t ctx;
    istar_ctx_init(&ctx);
    const istar8_t G_AUTH = istar8_gen_from_id(1u), G_COMMIT = istar8_gen_from_id(2u);
    const istar8_t G_EXIT = istar8_gen_from_id(3u), G_IRQ    = istar8_gen_from_id(99u);
    uint8_t trap = 0u;
    bool committed = false;

    while ((pc >> 2) < code_words && (pc & 3u) == 0u && steps < 96u) {
        if (inject_nested_irq && steps == 14u) {
            if (istar_ctx_irq_enter(&ctx, G_IRQ) != 0u) { trap = ctx.trap_sticky; break; }
            istar_ctx_step(&ctx, istar8_gen_from_id(991u));
            istar_ctx_irq_exit(&ctx);
        }
        uint32_t w = code[pc >> 2];
        uint32_t opc = w & 0x7Fu, rd = (w >> 7) & 0x1Fu, f3 = (w >> 12) & 0x7u;
        uint32_t rs1 = (w >> 15) & 0x1Fu, rs2 = (w >> 20) & 0x1Fu, f7 = (w >> 25) & 0x7Fu;
        steps++;
        if (opc == 0x13u) {
            if (f3 != 0u) { trap = ISTAR_TRAP_INVALID_STATE; break; }
            regs[rd] = regs[rs1] + (uint32_t)sext12(w >> 20);
            pc += 4u;
        } else if (opc == 0x33u) {
            if (f7 == 0x01u && f3 == 0u)      regs[rd] = regs[rs1] * regs[rs2];
            else if (f7 == 0x00u && f3 == 0u) regs[rd] = regs[rs1] + regs[rs2];
            else if (f7 == 0x20u && f3 == 0u) regs[rd] = regs[rs1] - regs[rs2];
            else if (f7 == 0x00u && f3 == 4u) regs[rd] = regs[rs1] ^ regs[rs2];
            else if (f7 == 0x00u && f3 == 6u) regs[rd] = regs[rs1] | regs[rs2];
            else if (f7 == 0x00u && f3 == 7u) regs[rd] = regs[rs1] & regs[rs2];
            else if (f7 == 0x00u && f3 == 1u) regs[rd] = regs[rs1] << (regs[rs2] & 31u);
            else if (f7 == 0x00u && f3 == 5u) regs[rd] = regs[rs1] >> (regs[rs2] & 31u);
            else { trap = ISTAR_TRAP_INVALID_STATE; break; }
            pc += 4u;
        } else if (opc == 0x03u) {
            if (f3 != 2u) { trap = ISTAR_TRAP_INVALID_STATE; break; }
            uint32_t addr = regs[rs1] + (uint32_t)sext12(w >> 20);
            uint8_t mrc = check_mmu_barrington(addr, 0u, ctx.ring_spinor);
            if (mrc != 0u) { trap = mrc; break; }
            regs[rd] = staged_mem[addr >> 2];
            pc += 4u;
        } else if (opc == 0x23u) {
            if (f3 != 2u) { trap = ISTAR_TRAP_INVALID_STATE; break; }
            uint32_t imm = (((w >> 25) & 0x7Fu) << 5) | ((w >> 7) & 0x1Fu);
            uint32_t addr = regs[rs1] + (uint32_t)sext12(imm);
            uint8_t mrc = check_mmu_barrington(addr, 1u, ctx.ring_spinor);
            if (mrc != 0u) { trap = mrc; break; }
            staged_mem[addr >> 2] = regs[rs2];
            pc += 4u;
        } else if (opc == 0x63u) {
            uint32_t imm = (((w >> 31) & 1u) << 12) | (((w >> 7) & 1u) << 11) |
                           (((w >> 25) & 0x3Fu) << 5) | (((w >> 8) & 0xFu) << 1);
            bool take = false;
            if (f3 == 0u) take = (regs[rs1] == regs[rs2]);
            else if (f3 == 1u) take = (regs[rs1] != regs[rs2]);
            else if (f3 == 4u) take = ((int32_t)regs[rs1] < (int32_t)regs[rs2]);
            else { trap = ISTAR_TRAP_INVALID_STATE; break; }
            pc = take ? (pc + (uint32_t)sext13(imm)) : (pc + 4u);
        } else if (opc == 0x73u && w == 0x00000073u) {
            uint32_t sc = regs[17];
            if (!spoof_ring) ctx.ring_spinor = istar_mul(ISTAR_SPINOR_NEG, ctx.ring_spinor);
            if (ctx.ring_spinor != 1u) { trap = ISTAR_TRAP_RING_VIOLATION; break; }
            if (sc == 1u) { trap = istar_ctx_step(&ctx, G_AUTH); if (trap) break; }
            else if (sc == 2u) { trap = istar_ctx_step(&ctx, G_COMMIT); if (trap) break; }
            else if (sc == 3u) {
                trap = istar_ctx_step(&ctx, G_EXIT); if (trap) break;
                trap = istar_ctx_commit(&ctx, expected_h8); if (trap) break;
                committed_out = staged_mem[128];
                committed = true;
                ctx.ring_spinor = istar_mul(ISTAR_SPINOR_NEG, ctx.ring_spinor);
                break;
            } else { trap = ISTAR_TRAP_POLICY_DENIED; break; }
            ctx.ring_spinor = istar_mul(ISTAR_SPINOR_NEG, ctx.ring_spinor);
            pc += 4u;
        } else { trap = ISTAR_TRAP_INVALID_STATE; break; }
        regs[0] = 0u;
    }
    if (!committed) {
        if (trap == 0u) trap = ISTAR_TRAP_TX_ABORT;
        istar_ctx_rollback(&ctx);
        committed_out = 0u;
    }
    rv32_result_t out = { committed, trap, ctx.h8, committed_out, steps };
    return out;
}

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

int main(void) {
    const uint32_t in_buf[4] = {0x11223344u, 0x55667788u, 0x99AABBCCu, 0xDDEEFF01u};
    uint32_t base_prog[19];
    size_t k = 0;
    base_prog[k++] = rv_addi(1, 0, 0x100);
    base_prog[k++] = rv_addi(2, 0, 4);
    base_prog[k++] = rv_addi(10, 0, 0);
    base_prog[k++] = rv_addi(5, 0, 31);
    base_prog[k++] = rv_lw(3, 1, 0);
    base_prog[k++] = rv_r(0x00u, 4u, 10, 10, 3);
    base_prog[k++] = rv_r(0x01u, 0u, 10, 10, 5);
    base_prog[k++] = rv_r(0x00u, 0u, 10, 10, 3);
    base_prog[k++] = rv_addi(1, 1, 4);
    base_prog[k++] = rv_addi(2, 2, -1);
    base_prog[k++] = rv_bne(2, 0, -24);
    base_prog[k++] = rv_addi(4, 0, 0x200);
    base_prog[k++] = rv_sw(10, 4, 0);
    base_prog[k++] = rv_addi(17, 0, 1);
    base_prog[k++] = rv_ecall();
    base_prog[k++] = rv_addi(17, 0, 2);
    base_prog[k++] = rv_ecall();
    base_prog[k++] = rv_addi(17, 0, 3);
    base_prog[k++] = rv_ecall();
    size_t prog_len = k;

    uint32_t expected_out = 0u;
    for (int i = 0; i < 4; ++i) expected_out = ((expected_out ^ in_buf[i]) * 31u) + in_buf[i];
    istar8_t expected_h8 = istar8_mul(istar8_gen_from_id(3u), istar8_mul(istar8_gen_from_id(2u), istar8_gen_from_id(1u)));

    rv32_result_t r_clean = run_rv32im_absorbed(base_prog, prog_len, in_buf, expected_h8, false, false);
    rv32_result_t r_irq   = run_rv32im_absorbed(base_prog, prog_len, in_buf, expected_h8, true,  false);
    if (!r_clean.committed || r_clean.out_word != expected_out || r_clean.final_h8 != expected_h8) return 1;
    if (!r_irq.committed   || r_irq.out_word   != expected_out || r_irq.final_h8   != expected_h8) return 2;

    const uint64_t N_FUZZ = 10000000ULL;
    uint64_t trapped_cnt = 0, bypassed_cnt = 0, rollback_leaks = 0;
    uint64_t t_holonomy = 0, t_policy = 0, t_ring = 0, t_invalid = 0, t_other = 0;

    uint64_t t0 = now_ns();
    #pragma omp parallel reduction(+:trapped_cnt,bypassed_cnt,rollback_leaks,t_holonomy,t_policy,t_ring,t_invalid,t_other)
    {
        uint64_t rng = 0x9E3779B97F4A7C15ULL ^ ((uint64_t)omp_get_thread_num() * 0xBF58476D1CE4E5B9ULL + 1ULL);
        uint32_t mut[19];
        #pragma omp for schedule(static)
        for (uint64_t i = 0; i < N_FUZZ; ++i) {
            memcpy(mut, base_prog, prog_len * sizeof(uint32_t));
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            uint64_t r = rng * 0x2545F4914F6CDD1DULL;
            uint32_t mclass = (uint32_t)(i & 3u);
            bool spoof = false, irq = ((r >> 60) & 1u) != 0u;
            if (mclass == 0u) {
                uint32_t sub = (uint32_t)((r >> 8) & 3u);
                if (sub == 0u)      { mut[13] = rv_addi(17, 0, 2); mut[15] = rv_addi(17, 0, 1); }
                else if (sub == 1u) { mut[13] = rv_addi(17, 0, 2); mut[15] = rv_addi(17, 0, 2); }
                else if (sub == 2u) { mut[13] = rv_addi(17, 0, 1); mut[15] = rv_addi(17, 0, 1); }
                else                { mut[13] = rv_addi(17, 0, 3); mut[15] = rv_addi(17, 0, 2); }
            } else if (mclass == 1u) {
                static const int32_t bad_addrs[4] = {0x010, 0x110, 0x300, 0x202};
                mut[11] = rv_addi(4, 0, bad_addrs[(r >> 12) & 3u]);
            } else if (mclass == 2u) {
                uint32_t pos = 11u + (uint32_t)((r >> 16) % (prog_len - 11u));
                uint32_t bit = (uint32_t)((r >> 24) & 31u);
                mut[pos] ^= (1u << bit);
                if (mut[pos] == base_prog[pos]) mut[pos] ^= 1u;
            } else {
                if ((r >> 20) & 1u) spoof = true;
                else mut[15] = rv_addi(17, 0, 4);
            }
            rv32_result_t res = run_rv32im_absorbed(mut, prog_len, in_buf, expected_h8, irq, spoof);
            if (!res.committed) {
                trapped_cnt++;
                if (res.out_word != 0u || res.final_h8 != ISTAR8_IDENTITY || res.trap_code < ISTAR_TRAP_MIN) rollback_leaks++;
                if (res.trap_code == ISTAR_TRAP_HOLONOMY)            t_holonomy++;
                else if (res.trap_code == ISTAR_TRAP_POLICY_DENIED)  t_policy++;
                else if (res.trap_code == ISTAR_TRAP_RING_VIOLATION) t_ring++;
                else if (res.trap_code == ISTAR_TRAP_INVALID_STATE)  t_invalid++;
                else                                                 t_other++;
            } else if (mclass != 2u || res.final_h8 != expected_h8) {
                bypassed_cnt++;
            }
        }
    }
    uint64_t dt_ns = now_ns() - t0;
    printf("G23_OK n_fuzz=%llu trapped=%llu bypassed=%llu rollback_leaks=%llu "
           "t_holonomy=%llu t_policy=%llu t_ring=%llu t_invalid=%llu t_other=%llu dt_ns=%llu\n",
           (unsigned long long)N_FUZZ, (unsigned long long)trapped_cnt,
           (unsigned long long)bypassed_cnt, (unsigned long long)rollback_leaks,
           (unsigned long long)t_holonomy, (unsigned long long)t_policy,
           (unsigned long long)t_ring, (unsigned long long)t_invalid,
           (unsigned long long)t_other, (unsigned long long)dt_ns);
    return (bypassed_cnt == 0ULL && rollback_leaks == 0ULL) ? 0 : 99;
}
