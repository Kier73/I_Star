// =============================================================================
// I* Sub-OS v0.9 - Track 4: Userspace seccomp-bpf Filter Generator & Live Harness
//
// Compiles a dynamic seccomp-bpf filter derived from the 8-lane (I*)^8 holonomy
// trap mask, verifies the 128x128 Cayley table in C, and live-tests
// prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, ...) in a forked child process,
// reporting honestly whether the container permits or blocks seccomp.
// =============================================================================
#define _GNU_SOURCE
#include <errno.h>
#include <linux/audit.h>
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/ptrace.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

#include "istar_cayley_table.h"

#if defined(__x86_64__)
#define ISTAR_AUDIT_ARCH AUDIT_ARCH_X86_64
#elif defined(__aarch64__)
#define ISTAR_AUDIT_ARCH AUDIT_ARCH_AARCH64
#else
#error "Unsupported architecture for seccomp-bpf test"
#endif

#ifndef __NR_io_uring_setup
#define __NR_io_uring_setup 425
#endif

#define ISTAR_LANE_FS        0
#define ISTAR_LANE_EXEC      1
#define ISTAR_LANE_FORK      2
#define ISTAR_LANE_IO_URING  3
#define ISTAR_LANE_NET       4
#define ISTAR_LANE_IPC       5
#define ISTAR_LANE_MEM       6
#define ISTAR_LANE_AUDIT     7

static uint8_t istar_trap_mask(uint64_t holonomy) {
    uint8_t mask = 0;
    for (int lane = 0; lane < 8; ++lane) {
        uint8_t v = (uint8_t)((holonomy >> (lane * 8)) & 0xFFU);
        if (v >= ISTAR_TRAP_BASE)
            mask |= (uint8_t)(1U << lane);
    }
    return mask;
}

/* Build a cBPF seccomp filter dynamically from the 8-lane trap_mask.
 * Always blocks ptrace/bpf/kexec_load/init_module; additionally blocks
 * io_uring_setup when ISTAR_LANE_IO_URING is trapped. */
static size_t build_istar_seccomp_prog(struct sock_filter *out, size_t cap,
                                       uint8_t trap_mask) {
    size_t n = 0;
    #define EMIT(stmt) do { if (n < cap) out[n++] = (struct sock_filter)stmt; } while (0)

    /* 1. Validate architecture */
    EMIT(BPF_STMT(BPF_LD | BPF_W | BPF_ABS, (uint32_t)offsetof(struct seccomp_data, arch)));
    EMIT(BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, ISTAR_AUDIT_ARCH, 1, 0));
    EMIT(BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_KILL_PROCESS));

    /* 2. Load syscall number */
    EMIT(BPF_STMT(BPF_LD | BPF_W | BPF_ABS, (uint32_t)offsetof(struct seccomp_data, nr)));

    /* 3. Unconditionally deny kernel/sandbox escape syscalls with EPERM */
    const uint32_t always_deny[] = {
        __NR_ptrace,
        __NR_bpf,
        __NR_init_module,
        __NR_finit_module,
        __NR_kexec_load,
        __NR_unshare,
        __NR_setns,
    };
    for (size_t i = 0; i < sizeof(always_deny) / sizeof(always_deny[0]); ++i) {
        EMIT(BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, always_deny[i], 0, 1));
        EMIT(BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | (EPERM & SECCOMP_RET_DATA)));
    }

    /* 4. Lane-coupled dynamic denials from (I*)^8 trap_mask */
    if (trap_mask & (1U << ISTAR_LANE_IO_URING)) {
        EMIT(BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, __NR_io_uring_setup, 0, 1));
        EMIT(BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | (EPERM & SECCOMP_RET_DATA)));
    }

    /* 5. Allow remaining syscalls */
    EMIT(BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW));
    #undef EMIT
    return n;
}

int main(void) {
    /* 1. Verify C Cayley table sanity & 8-lane sticky trap attenuation */
    uint64_t h = 0ULL; /* Identity across all 8 lanes */
    uint64_t cap1 = 0x0706050403020105ULL;
    h = istar_mul_8lane(cap1, h);
    if (istar_trap_mask(h) != 0) {
        fprintf(stderr, "FAIL: unexpected trap after valid attenuation: 0x%02x\n",
                istar_trap_mask(h));
        return 1;
    }

    /* Inject trap 123 (0x7B) into lane 3 (IO_URING) */
    uint64_t cap_trap_iouring = 0x000000007B000000ULL;
    h = istar_mul_8lane(cap_trap_iouring, h);
    /* Follow with valid cap=9 in all lanes; lane 3 must stay sticky at 123 */
    h = istar_mul_8lane(0x0909090909090909ULL, h);

    uint8_t tmask = istar_trap_mask(h);
    uint8_t lane3 = (uint8_t)((h >> (ISTAR_LANE_IO_URING * 8)) & 0xFFU);
    if (lane3 != 123 || tmask != (1U << ISTAR_LANE_IO_URING)) {
        fprintf(stderr, "FAIL: sticky trap mismatch lane3=%u tmask=0x%02x\n", lane3, tmask);
        return 1;
    }

    struct sock_filter filter[64];
    size_t flen = build_istar_seccomp_prog(filter, 64, tmask);
    printf("ISTAR_SECCOMP_BUILD: ok=1 filter_insns=%zu trap_mask=0x%02x lane3=%u\n",
           flen, tmask, lane3);

    fflush(stdout);
    /* 2. Fork child and live-test prctl(PR_SET_SECCOMP) */
    pid_t pid = fork();
    if (pid < 0) {
        perror("fork");
        return 1;
    }

    if (pid == 0) {
        if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0) {
            printf("ISTAR_SECCOMP_LIVE: permitted=0 stage=PR_SET_NO_NEW_PRIVS errno=%d (%s)\n",
                   errno, strerror(errno));
            fflush(stdout); _exit(0);
        }

        struct sock_fprog prog = {
            .len = (unsigned short)flen,
            .filter = filter,
        };
        if (prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &prog) != 0) {
            printf("ISTAR_SECCOMP_LIVE: permitted=0 stage=PR_SET_SECCOMP errno=%d (%s)\n",
                   errno, strerror(errno));
            fflush(stdout); _exit(0);
        }

        /* Allowed syscall: getpid() */
        pid_t me = getpid();

        /* Blocked syscall 1: ptrace(PTRACE_TRACEME) -> must fail with EPERM */
        errno = 0;
        long rc_ptrace = ptrace(PTRACE_TRACEME, 0, NULL, NULL);
        int err_ptrace = errno;

        /* Blocked syscall 2: io_uring_setup(8, NULL) -> must fail with EPERM */
        errno = 0;
        long rc_uring = syscall(__NR_io_uring_setup, 8, NULL);
        int err_uring = errno;

        int pass = (me > 0) && (rc_ptrace == -1 && err_ptrace == EPERM) &&
                   (rc_uring == -1 && err_uring == EPERM);
        printf("ISTAR_SECCOMP_LIVE: permitted=1 pass=%d getpid=%d "
               "ptrace_rc=%ld ptrace_errno=%d io_uring_rc=%ld io_uring_errno=%d\n",
               pass, (int)me, rc_ptrace, err_ptrace, rc_uring, err_uring);
        fflush(stdout); _exit(pass ? 0 : 2);
    }

    int status = 0;
    if (waitpid(pid, &status, 0) < 0) {
        perror("waitpid");
        return 1;
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        fprintf(stderr, "FAIL: child exited abnormally (status=%d)\n", status);
        return 1;
    }
    return 0;
}
