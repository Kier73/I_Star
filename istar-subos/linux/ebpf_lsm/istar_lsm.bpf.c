// SPDX-License-Identifier: GPL-2.0
/*
 * istar_lsm.bpf.c — Linux 6.x CO-RE eBPF LSM Non-Abelian (I*)^8 Holonomy Enforcer
 * Build on Linux 6.x host with CONFIG_BPF_LSM=y:
 *   clang -O2 -g -target bpf -D__TARGET_ARCH_x86 -c istar_lsm.bpf.c -o istar_lsm.bpf.o
 */
#include <linux/bpf.h>
#include <linux/errno.h>
#include <bpf/bpf_helpers.h>
#include <bpf/bpf_tracing.h>

char LICENSE[] SEC("license") = "GPL";

struct istar_task_ctx {
    __u64 h8;
    __u64 expected_exec_h8;
    __u8  enforce_exec;
    __u8  trap_sticky;
    __u8  pad[6];
};

struct {
    __uint(type, BPF_MAP_TYPE_ARRAY);
    __uint(max_entries, 16384);
    __type(key, __u32);
    __type(value, __u8);
} istar_mul_map SEC(".maps");

struct {
    __uint(type, BPF_MAP_TYPE_TASK_STORAGE);
    __uint(map_flags, BPF_F_NO_PREALLOC);
    __type(key, int);
    __type(value, struct istar_task_ctx);
} task_holonomy_map SEC(".maps");

static __always_inline __u8 bpf_istar_mul(__u8 a, __u8 b) {
    __u32 idx = (((__u32)(a & 0x7Fu)) << 7) | ((__u32)(b & 0x7Fu));
    __u8 *val = bpf_map_lookup_elem(&istar_mul_map, &idx);
    return val ? *val : 121u;
}

static __always_inline __u64 bpf_istar8_mul(__u64 a, __u64 b) {
    __u64 out = 0;
    #pragma unroll
    for (int lane = 0; lane < 8; ++lane) {
        __u8 la = (__u8)((a >> (lane * 8)) & 0x7Fu);
        __u8 lb = (__u8)((b >> (lane * 8)) & 0x7Fu);
        out |= ((__u64)bpf_istar_mul(la, lb)) << (lane * 8);
    }
    return out;
}

static __always_inline int bpf_istar8_has_trap(__u64 w) {
    return (((w & 0x7F7F7F7F7F7F7F7FULL) + 0x0808080808080808ULL) & 0x8080808080808080ULL) != 0ULL;
}

static __always_inline __u64 bpf_istar8_gen(__u32 event_id) {
    __u64 x = (__u64)event_id * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL;
    __u64 out = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        x ^= x >> 30;
        x *= 0xBF58476D1CE4E5B9ULL;
        x ^= x >> 27;
        x *= 0x94D049BB133111EBULL;
        x ^= x >> 31;
        __u8 g = (__u8)(2u + (x % 118u));
        out |= ((__u64)g) << (i * 8);
    }
    return out;
}

SEC("lsm/task_alloc")
int BPF_PROG(istar_task_alloc, struct task_struct *task, unsigned long clone_flags) {
    struct task_struct *parent = bpf_get_current_task_btf();
    struct istar_task_ctx *pctx = bpf_task_storage_get(&task_holonomy_map, parent, 0, 0);
    struct istar_task_ctx *cctx = bpf_task_storage_get(&task_holonomy_map, task, 0, BPF_LOCAL_STORAGE_GET_F_CREATE);
    if (!cctx) return -ENOMEM;
    if (pctx) {
        if (pctx->trap_sticky || bpf_istar8_has_trap(pctx->h8)) {
            cctx->trap_sticky = 123u;
            return -EPERM;
        }
        cctx->h8 = bpf_istar8_mul(bpf_istar8_gen(0xF00Du ^ (__u32)clone_flags), pctx->h8);
        cctx->expected_exec_h8 = pctx->expected_exec_h8;
        cctx->enforce_exec = pctx->enforce_exec;
    }
    return 0;
}

SEC("lsm/file_open")
int BPF_PROG(istar_file_open, struct file *file) {
    struct task_struct *cur = bpf_get_current_task_btf();
    struct istar_task_ctx *ctx = bpf_task_storage_get(&task_holonomy_map, cur, 0, BPF_LOCAL_STORAGE_GET_F_CREATE);
    if (!ctx) return 0;
    if (ctx->trap_sticky || bpf_istar8_has_trap(ctx->h8)) return -EPERM;
    ctx->h8 = bpf_istar8_mul(bpf_istar8_gen(10u), ctx->h8);
    return 0;
}

SEC("lsm/bprm_check_security")
int BPF_PROG(istar_bprm_check, struct linux_binprm *bprm) {
    struct task_struct *cur = bpf_get_current_task_btf();
    struct istar_task_ctx *ctx = bpf_task_storage_get(&task_holonomy_map, cur, 0, 0);
    if (!ctx) return 0;
    if (ctx->trap_sticky || bpf_istar8_has_trap(ctx->h8)) return -EPERM;
    if (ctx->enforce_exec && ctx->h8 != ctx->expected_exec_h8) {
        ctx->trap_sticky = 122u;
        return -EPERM;
    }
    return 0;
}
