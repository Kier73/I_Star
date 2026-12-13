#define _GNU_SOURCE
#include "istar_lane8.h"
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int (*real_open)(const char *, int, ...) = NULL;
static int (*real_openat)(int, const char *, int, ...) = NULL;
static ssize_t (*real_read)(int, void *, size_t) = NULL;
static ssize_t (*real_write)(int, const void *, size_t) = NULL;
static int (*real_close)(int) = NULL;

static istar_vcpu_ctx_t g_ctx;
static bool g_inited = false;
static const char *g_auth_path = NULL;
static const char *g_vault_path = NULL;
static int g_auth_fd = -1;
static int g_vault_fd = -1;

static istar8_t G_OPEN_AUTH;
static istar8_t G_READ_AUTH;
static istar8_t G_OPEN_VAULT;
static istar8_t H_EXPECTED_PRE_WRITE;

static void istar_preload_init(void) {
    if (g_inited) return;
    real_open   = dlsym(RTLD_NEXT, "open");
    real_openat = dlsym(RTLD_NEXT, "openat");
    real_read   = dlsym(RTLD_NEXT, "read");
    real_write  = dlsym(RTLD_NEXT, "write");
    real_close  = dlsym(RTLD_NEXT, "close");

    istar_ctx_init(&g_ctx);
    G_OPEN_AUTH  = istar8_gen_from_id(10u);
    G_READ_AUTH  = istar8_gen_from_id(20u);
    G_OPEN_VAULT = istar8_gen_from_id(30u);
    H_EXPECTED_PRE_WRITE = istar8_mul(G_OPEN_VAULT, istar8_mul(G_READ_AUTH, G_OPEN_AUTH));

    g_auth_path  = getenv("ISTAR_AUTH_PATH");
    g_vault_path = getenv("ISTAR_VAULT_PATH");
    g_inited = true;
}

__attribute__((constructor))
static void istar_ctor(void) {
    istar_preload_init();
}

static void on_open_path(const char *path, int fd) {
    if (fd < 0 || !path) return;
    if (g_auth_path && strcmp(path, g_auth_path) == 0) {
        g_auth_fd = fd;
        istar_ctx_step(&g_ctx, G_OPEN_AUTH);
    } else if (g_vault_path && strcmp(path, g_vault_path) == 0) {
        g_vault_fd = fd;
        istar_ctx_step(&g_ctx, G_OPEN_VAULT);
    }
}

int open(const char *pathname, int flags, ...) {
    istar_preload_init();
    mode_t mode = 0;
    if (flags & O_CREAT) {
        va_list ap;
        va_start(ap, flags);
        mode = (mode_t)va_arg(ap, int);
        va_end(ap);
    }
    int fd = real_open(pathname, flags, mode);
    on_open_path(pathname, fd);
    return fd;
}

int openat(int dirfd, const char *pathname, int flags, ...) {
    istar_preload_init();
    mode_t mode = 0;
    if (flags & O_CREAT) {
        va_list ap;
        va_start(ap, flags);
        mode = (mode_t)va_arg(ap, int);
        va_end(ap);
    }
    int fd = real_openat(dirfd, pathname, flags, mode);
    on_open_path(pathname, fd);
    return fd;
}

ssize_t read(int fd, void *buf, size_t count) {
    istar_preload_init();
    ssize_t rc = real_read(fd, buf, count);
    if (rc > 0 && fd == g_auth_fd) {
        istar_ctx_step(&g_ctx, G_READ_AUTH);
    }
    return rc;
}

ssize_t write(int fd, const void *buf, size_t count) {
    istar_preload_init();
    if (fd >= 0 && fd == g_vault_fd) {
        if (g_ctx.trap_sticky || g_ctx.h8 != H_EXPECTED_PRE_WRITE) {
            istar8_t bad_h8 = g_ctx.h8;
            istar_ctx_rollback(&g_ctx);
            g_ctx.trap_sticky = ISTAR_TRAP_HOLONOMY;
            char msg[192];
            int n = snprintf(msg, sizeof(msg),
                "[ISTAR_ENFORCER] TRAP_HOLONOMY_MISMATCH (122) blocked vault write! "
                "got_h8=0x%016llx want_h8=0x%016llx rolled_back_h8=0x%016llx\n",
                (unsigned long long)bad_h8,
                (unsigned long long)H_EXPECTED_PRE_WRITE,
                (unsigned long long)g_ctx.h8);
            if (n > 0) {
                ssize_t ign = real_write(2, msg, (size_t)n);
                (void)ign;
            }
            errno = EPERM;
            return -1;
        }
    }
    /* Per-syscall fast-path 8-lane I* holonomy transition */
    g_ctx.h8 = istar8_mul(G_OPEN_AUTH, g_ctx.h8);
    return real_write(fd, buf, count);
}

int close(int fd) {
    istar_preload_init();
    if (fd == g_auth_fd) g_auth_fd = -1;
    if (fd == g_vault_fd) g_vault_fd = -1;
    return real_close(fd);
}
