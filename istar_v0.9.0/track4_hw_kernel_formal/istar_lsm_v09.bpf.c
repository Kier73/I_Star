// =============================================================================
// I* Sub-OS v0.9 - Track 4: Linux 6.x eBPF/LSM Capability Enforcement
//
// Uses BPF_MAP_TYPE_TASK_STORAGE for lockless per-task_struct (I*)^8 holonomy
// state and enforces monotonic capability attenuation (H_child = cap * H_parent)
// with sticky absorbing traps (120..127) across:
//   - lsm/task_alloc
//   - lsm/bprm_check_security
//   - lsm/file_open
//   - lsm/io_uring_override_creds
//
// Build on Linux 6.x with BTF + libbpf:
//   clang -O2 -g -target bpf -D__TARGET_ARCH_x86 -c istar_lsm_v09.bpf.c -o istar_lsm_v09.bpf.o
// Syntax-check on hosts without vmlinux.h/libbpf:
//   clang -fsyntax-only -Wall -Wextra -Werror istar_lsm_v09.bpf.c
// =============================================================================

#if defined(__has_include) && __has_include("vmlinux.h") && __has_include(<bpf/bpf_helpers.h>)
#include "vmlinux.h"
#include <bpf/bpf_helpers.h>
#include <bpf/bpf_tracing.h>
#else
/* Minimal Linux 6.x UAPI / CO-RE compatibility definitions for syntax-only checks */
#include <linux/bpf.h>
#include <linux/errno.h>
#include <linux/types.h>

struct task_struct { int pid; };
struct linux_binprm { int cred_prepared; };
struct file { unsigned int f_flags; };
struct cred { unsigned int uid; };

#ifndef SEC
#define SEC(name) __attribute__((section(name), used))
#endif

#ifndef __uint
#define __uint(name, val) int (*name)[val]
#endif
#ifndef __type
#define __type(name, val) typeof(val) *name
#endif

#ifndef BPF_NO_F_CREATE
#define BPF_LOCAL_STORAGE_GET_F_CREATE (1ULL << 0)
#endif

static void *(*bpf_map_lookup_elem)(void *map, const void *key) = (void *)1;
static struct task_struct *(*bpf_get_current_task_btf)(void) = (void *)158;
static void *(*bpf_task_storage_get)(void *map, struct task_struct *task,
                                     void *value, __u64 flags) = (void *)156;

#define BPF_PROG(name, args...) \
    name(args)
#endif

char LICENSE[] SEC("license") = "Dual BSD/GPL";

#define ISTAR_TRAP_BASE      120U
#define ISTAR_TRAP_OVERFLOW  127U
#define ISTAR_TABLE_SIZE     16384U

/* Capability lanes in (I*)^8 packed 64-bit holonomy state */
#define ISTAR_LANE_FS        0
#define ISTAR_LANE_EXEC      1
#define ISTAR_LANE_FORK      2
#define ISTAR_LANE_IO_URING  3
#define ISTAR_LANE_NET       4
#define ISTAR_LANE_IPC       5
#define ISTAR_LANE_MEM       6
#define ISTAR_LANE_AUDIT     7

/* Per-task_struct lockless capability state stored in BPF_MAP_TYPE_TASK_STORAGE */
struct istar_task_state {
    __u64 holonomy;     /* 8 packed 8-bit lanes in I* U {120..127} */
    __u32 generation;   /* Monotonic attenuation counter */
    __u8  trap_mask;    /* Bitmask of trapped lanes (120..127) */
    __u8  enforcing;    /* 1 = enforce denial on trap, 0 = audit-only */
    __u16 reserved;
};

/* Single-entry array holding the canonical 128x128 Cayley+Trap LUT (16 KiB) */
struct istar_cayley_lut {
    __u8 tbl[ISTAR_TABLE_SIZE];
};

struct {
    __uint(type, BPF_MAP_TYPE_ARRAY);
    __uint(max_entries, 1);
    __type(key, __u32);
    __type(value, struct istar_cayley_lut);
} istar_cayley_map SEC(".maps");

/* Per-task lockless storage map */
struct {
    __uint(type, BPF_MAP_TYPE_TASK_STORAGE);
    __uint(map_flags, BPF_F_NO_PREALLOC);
    __type(key, int);
    __type(value, struct istar_task_state);
} istar_task_map SEC(".maps");

/* Policy map: hook_id -> 64-bit attenuation capability vector */
enum istar_hook_id {
    ISTAR_HOOK_TASK_ALLOC             = 0,
    ISTAR_HOOK_BPRM_CHECK             = 1,
    ISTAR_HOOK_FILE_OPEN              = 2,
    ISTAR_HOOK_IO_URING_OVERRIDE_CRED = 3,
    ISTAR_HOOK_MAX                    = 4,
};

struct {
    __uint(type, BPF_MAP_TYPE_ARRAY);
    __uint(max_entries, ISTAR_HOOK_MAX);
    __type(key, __u32);
    __type(value, __u64);
} istar_hook_policy SEC(".maps");

/* Constant-time, verifier-friendly single-lane multiply with sticky trap */
static __always_inline __u8 istar_mul_lane_bpf(const struct istar_cayley_lut *lut,
                                               __u8 cap, __u8 cur)
{
    __u8 a = (cap >= 128U) ? ISTAR_TRAP_OVERFLOW : cap;
    __u8 b = (cur >= 128U) ? ISTAR_TRAP_OVERFLOW : cur;
    __u32 idx = (((__u32)a & 0x7FU) << 7) | ((__u32)b & 0x7FU);
    return lut->tbl[idx & (ISTAR_TABLE_SIZE - 1U)];
}

/* Constant-time 8-lane monotonic attenuation: H_next = cap * H_cur */
static __always_inline int istar_attenuate_state(struct istar_task_state *st,
                                                 __u64 cap_vec)
{
    __u32 zero = 0;
    const struct istar_cayley_lut *lut = bpf_map_lookup_elem(&istar_cayley_map, &zero);
    if (!lut)
        return 0; /* Fail-open before userspace loads Cayley table */

    __u64 cur = st->holonomy;
    __u64 next = 0;
    __u8 tmask = 0;

#pragma clang loop unroll(full)
    for (int lane = 0; lane < 8; lane++) {
        __u8 c = (__u8)((cap_vec >> (lane * 8)) & 0xFFU);
        __u8 h = (__u8)((cur >> (lane * 8)) & 0xFFU);
        __u8 y = istar_mul_lane_bpf(lut, c, h);
        next |= ((__u64)y << (lane * 8));
        if (y >= ISTAR_TRAP_BASE)
            tmask |= (__u8)(1U << lane);
    }

    st->holonomy = next;
    st->trap_mask = tmask;
    st->generation += 1U;
    return (tmask != 0U && st->enforcing) ? -EPERM : 0;
}

static __always_inline __u64 istar_get_hook_cap(__u32 hook_id)
{
    __u64 *cap = bpf_map_lookup_elem(&istar_hook_policy, &hook_id);
    return cap ? *cap : 0ULL; /* Identity (0) in all 8 lanes if unset */
}

/* -------------------------------------------------------------------------
 * LSM Hook 1: task_alloc — inherit parent holonomy and attenuate child
 * ------------------------------------------------------------------------- */
SEC("lsm/task_alloc")
int BPF_PROG(istar_task_alloc, struct task_struct *task,
             unsigned long clone_flags, int ret)
{
    (void)clone_flags;
    if (ret != 0)
        return ret;

    struct task_struct *parent = bpf_get_current_task_btf();
    struct istar_task_state *p_st =
        bpf_task_storage_get(&istar_task_map, parent, 0, 0);
    if (!p_st)
        return 0;

    struct istar_task_state init_child = {
        .holonomy   = p_st->holonomy,
        .generation = p_st->generation,
        .trap_mask  = p_st->trap_mask,
        .enforcing  = p_st->enforcing,
        .reserved   = 0,
    };

    struct istar_task_state *c_st =
        bpf_task_storage_get(&istar_task_map, task, &init_child,
                             BPF_LOCAL_STORAGE_GET_F_CREATE);
    if (!c_st)
        return -ENOMEM;

    return istar_attenuate_state(c_st, istar_get_hook_cap(ISTAR_HOOK_TASK_ALLOC));
}

/* -------------------------------------------------------------------------
 * LSM Hook 2: bprm_check_security — attenuate holonomy across execve()
 * ------------------------------------------------------------------------- */
SEC("lsm/bprm_check_security")
int BPF_PROG(istar_bprm_check_security, struct linux_binprm *bprm, int ret)
{
    (void)bprm;
    if (ret != 0)
        return ret;

    struct task_struct *cur = bpf_get_current_task_btf();
    struct istar_task_state *st =
        bpf_task_storage_get(&istar_task_map, cur, 0, 0);
    if (!st)
        return 0;

    int rc = istar_attenuate_state(st, istar_get_hook_cap(ISTAR_HOOK_BPRM_CHECK));
    return (rc != 0) ? -EACCES : 0;
}

/* -------------------------------------------------------------------------
 * LSM Hook 3: file_open — enforce FS capability lane on open()
 * ------------------------------------------------------------------------- */
SEC("lsm/file_open")
int BPF_PROG(istar_file_open, struct file *file, int ret)
{
    (void)file;
    if (ret != 0)
        return ret;

    struct task_struct *cur = bpf_get_current_task_btf();
    struct istar_task_state *st =
        bpf_task_storage_get(&istar_task_map, cur, 0, 0);
    if (!st)
        return 0;

    int rc = istar_attenuate_state(st, istar_get_hook_cap(ISTAR_HOOK_FILE_OPEN));
    if (rc != 0 || ((st->trap_mask & (1U << ISTAR_LANE_FS)) && st->enforcing))
        return -EACCES;
    return 0;
}

/* -------------------------------------------------------------------------
 * LSM Hook 4: io_uring_override_creds — block io_uring credential escalation
 * ------------------------------------------------------------------------- */
SEC("lsm/io_uring_override_creds")
int BPF_PROG(istar_io_uring_override_creds, const struct cred *new_cred, int ret)
{
    (void)new_cred;
    if (ret != 0)
        return ret;

    struct task_struct *cur = bpf_get_current_task_btf();
    struct istar_task_state *st =
        bpf_task_storage_get(&istar_task_map, cur, 0, 0);
    if (!st)
        return 0;

    int rc = istar_attenuate_state(st, istar_get_hook_cap(ISTAR_HOOK_IO_URING_OVERRIDE_CRED));
    if (rc != 0 || ((st->trap_mask & (1U << ISTAR_LANE_IO_URING)) && st->enforcing))
        return -EPERM;
    return 0;
}
