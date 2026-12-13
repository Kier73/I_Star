#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    const char *auth_path = argv[1];
    const char *vault_path = argv[2];
    char tok[32] = {0};

    int fd_a = open(auth_path, O_RDONLY);
    if (fd_a < 0) return 3;
    ssize_t n = read(fd_a, tok, sizeof(tok) - 1);
    close(fd_a);
    if (n <= 0) return 4;

    int fd_v = open(vault_path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd_v < 0) return 5;
    const char *payload = "COMMITTED_AUTHORIZED_RECORD\n";
    ssize_t w = write(fd_v, payload, strlen(payload));
    close(fd_v);
    if (w != (ssize_t)strlen(payload)) {
        fprintf(stderr, "APP_WRITE_DENIED\n");
        return 10;
    }
    printf("UNMODIFIED_LINUX_APP_OK\n");
    return 0;
}
