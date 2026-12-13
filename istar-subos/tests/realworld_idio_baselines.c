#define _POSIX_C_SOURCE 199309L
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

uint64_t idio_utf8_validate(const uint8_t *buf, size_t len, uint32_t *valid_out) {
    uint64_t t0 = now_ns();
    size_t i = 0;
    int ok = 1;
    while (i < len) {
        uint8_t c = buf[i];
        if (c < 0x80u) { i += 1; }
        else if ((c & 0xE0u) == 0xC0u) {
            if (i + 1 >= len || c < 0xC2u || (buf[i+1] & 0xC0u) != 0x80u) { ok = 0; break; }
            i += 2;
        } else if ((c & 0xF0u) == 0xE0u) {
            if (i + 2 >= len) { ok = 0; break; }
            uint8_t c1 = buf[i+1], c2 = buf[i+2];
            if ((c1 & 0xC0u) != 0x80u || (c2 & 0xC0u) != 0x80u ||
                (c == 0xE0u && c1 < 0xA0u) || (c == 0xEDu && c1 >= 0xA0u)) { ok = 0; break; }
            i += 3;
        } else if ((c & 0xF8u) == 0xF0u) {
            if (i + 3 >= len) { ok = 0; break; }
            uint8_t c1 = buf[i+1], c2 = buf[i+2], c3 = buf[i+3];
            if ((c1 & 0xC0u) != 0x80u || (c2 & 0xC0u) != 0x80u || (c3 & 0xC0u) != 0x80u ||
                (c == 0xF0u && c1 < 0x90u) || (c == 0xF4u && c1 >= 0x90u) || c > 0xF4u) { ok = 0; break; }
            i += 4;
        } else { ok = 0; break; }
    }
    uint64_t t1 = now_ns();
    *valid_out = (uint32_t)ok;
    return t1 - t0;
}

uint64_t idio_csv_index(const uint8_t *buf, size_t len, uint64_t *rows_out) {
    size_t n_words = (len + 63u) / 64u;
    uint64_t *mask = (uint64_t *)calloc(n_words, sizeof(uint64_t));
    if (!mask) return 0;
    uint64_t t0 = now_ns();
    int in_q = 0, at_start = 1, maybe_end = 0;
    uint64_t rows = 0;
    for (size_t w = 0; w < n_words; ++w) {
        size_t base = w * 64u, lim = (base + 64u <= len) ? 64u : (len - base);
        uint64_t m = 0ULL;
        for (size_t k = 0; k < lim; ++k) {
            uint8_t b = buf[base + k];
            if (maybe_end) {
                maybe_end = 0;
                if (b == '"') { in_q = 1; continue; }
                in_q = 0;
            }
            if (in_q) {
                if (b == '"') maybe_end = 1;
            } else if (at_start && b == '"') {
                in_q = 1; at_start = 0;
            } else if (b == ',') {
                at_start = 1;
            } else if (b == '\n') {
                m |= (1ULL << k); rows++; at_start = 1;
            } else {
                at_start = 0;
            }
        }
        mask[w] = m;
    }
    uint64_t t1 = now_ns();
    *rows_out = rows;
    free(mask);
    return t1 - t0;
}

uint64_t idio_json_index(const uint8_t *buf, size_t len, uint64_t *cnt_out) {
    size_t n_words = (len + 63u) / 64u;
    uint64_t *mask = (uint64_t *)calloc(n_words, sizeof(uint64_t));
    if (!mask) return 0;
    uint64_t t0 = now_ns();
    int in_str = 0, esc = 0;
    uint64_t cnt = 0;
    for (size_t w = 0; w < n_words; ++w) {
        size_t base = w * 64u, lim = (base + 64u <= len) ? 64u : (len - base);
        uint64_t m = 0ULL;
        for (size_t k = 0; k < lim; ++k) {
            uint8_t b = buf[base + k];
            if (in_str) {
                if (esc) esc = 0;
                else if (b == '\\') esc = 1;
                else if (b == '"') in_str = 0;
            } else {
                if (b == '"') in_str = 1;
                else if (b == '{' || b == '}' || b == '[' || b == ']' || b == ':' || b == ',') {
                    m |= (1ULL << k); cnt++;
                }
            }
        }
        mask[w] = m;
    }
    uint64_t t1 = now_ns();
    *cnt_out = cnt;
    free(mask);
    return t1 - t0;
}

uint64_t idio_http_frame(const uint8_t *buf, size_t len, uint64_t *reqs_out) {
    size_t n_words = (len + 63u) / 64u;
    uint64_t *mask = (uint64_t *)calloc(n_words, sizeof(uint64_t));
    if (!mask) return 0;
    uint64_t t0 = now_ns();
    int s = 0;
    uint64_t reqs = 0;
    for (size_t w = 0; w < n_words; ++w) {
        size_t base = w * 64u, lim = (base + 64u <= len) ? 64u : (len - base);
        uint64_t m = 0ULL;
        for (size_t k = 0; k < lim; ++k) {
            uint8_t b = buf[base + k];
            switch (s) {
                case 0: case 20: s = (b >= 'A' && b <= 'Z') ? 1 : 21; break;
                case 1: s = (b >= 'A' && b <= 'Z') ? 1 : (b == ' ' ? 2 : 21); break;
                case 2: s = (b == '/') ? 3 : 21; break;
                case 3: s = (b == ' ') ? 4 : ((b >= 33 && b <= 126) ? 3 : 21); break;
                case 4: s = (b == 'H') ? 5 : 21; break;
                case 5: s = (b == 'T') ? 6 : 21; break;
                case 6: s = (b == 'T') ? 7 : 21; break;
                case 7: s = (b == 'P') ? 8 : 21; break;
                case 8: s = (b == '/') ? 9 : 21; break;
                case 9: s = (b >= '0' && b <= '9') ? 10 : 21; break;
                case 10: s = (b == '.') ? 11 : 21; break;
                case 11: s = (b >= '0' && b <= '9') ? 12 : 21; break;
                case 12: s = (b == '\r') ? 13 : 21; break;
                case 13: s = (b == '\n') ? 14 : 21; break;
                case 14:
                    if (b == '\r') s = 19;
                    else if ((b>='A'&&b<='Z')||(b>='a'&&b<='z')||(b>='0'&&b<='9')||b=='-') s = 15;
                    else s = 21;
                    break;
                case 15:
                    if (b == ':') s = 16;
                    else if ((b>='A'&&b<='Z')||(b>='a'&&b<='z')||(b>='0'&&b<='9')||b=='-') s = 15;
                    else s = 21;
                    break;
                case 16: s = (b == '\r') ? 17 : ((b >= 32 && b <= 126) ? 16 : 21); break;
                case 17: s = (b == '\n') ? 18 : 21; break;
                case 18:
                    if (b == '\r') s = 19;
                    else if ((b>='A'&&b<='Z')||(b>='a'&&b<='z')||(b>='0'&&b<='9')||b=='-') s = 15;
                    else s = 21;
                    break;
                case 19:
                    if (b == '\n') { s = 20; m |= (1ULL << k); reqs++; } else s = 21;
                    break;
                default: s = 21; break;
            }
        }
        mask[w] = m;
    }
    uint64_t t1 = now_ns();
    *reqs_out = reqs;
    free(mask);
    return t1 - t0;
}
