#define _POSIX_C_SOURCE 199309L
#include <fcntl.h>
#include <stdio.h>
#include <stdint.h>
#include <time.h>
#include <unistd.h>

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

int main(void) {
    int fd = open("/dev/null", O_WRONLY);
    if (fd < 0) return 1;
    const char c = 'x';
    const int N = 200000;
    for (int i = 0; i < 2000; ++i) { ssize_t r = write(fd, &c, 1); (void)r; }
    uint64_t t0 = now_ns();
    for (int i = 0; i < N; ++i) {
        ssize_t r = write(fd, &c, 1);
        if (r != 1) return 2;
    }
    uint64_t t1 = now_ns();
    close(fd);
    printf("SYSCALL_BENCH n=%d total_ns=%llu ns_per_call=%.2f\n",
           N, (unsigned long long)(t1 - t0), (double)(t1 - t0) / (double)N);
    return 0;
}
