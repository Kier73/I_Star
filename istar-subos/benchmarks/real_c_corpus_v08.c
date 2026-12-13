#include <stdint.h>
#include <stddef.h>

/* 1. Unmodified zlib-style Adler-32 loop */
uint32_t zlib_adler32(const uint8_t *buf, size_t n) {
    uint32_t s1 = 1u, s2 = 0u;
    for (size_t i = 0; i < n; ++i) {
        s1 = (s1 + buf[i]) % 65521u;
        s2 = (s2 + s1) % 65521u;
    }
    return (s2 << 16) | s1;
}

/* 2. Unmodified jq-style RFC 8259 JSON structural scanner (with cnt++ accumulator!) */
uint64_t jq_json_scan(const uint8_t *buf, size_t n, uint8_t *out) {
    int in_str = 0, esc = 0;
    uint64_t cnt = 0;
    for (size_t i = 0; i < n; ++i) {
        uint8_t b = buf[i];
        uint8_t em = 0;
        if (in_str) {
            if (esc) esc = 0;
            else if (b == '\\') esc = 1;
            else if (b == '"') in_str = 0;
        } else {
            if (b == '"') in_str = 1;
            else if (b == '{' || b == '}' || b == '[' || b == ']' || b == ':' || b == ',') {
                em = 1; cnt++;
            }
        }
        out[i] = em;
    }
    return cnt;
}

/* 3. Unmodified RFC 4180 CSV quoted-row indexer */
uint64_t csv_row_scan(const uint8_t *buf, size_t n, uint8_t *out) {
    int in_q = 0, at_start = 1, maybe_end = 0;
    uint64_t rows = 0;
    for (size_t i = 0; i < n; ++i) {
        uint8_t b = buf[i];
        uint8_t em = 0;
        if (maybe_end) {
            maybe_end = 0;
            if (b == '"') { in_q = 1; out[i] = 0; continue; }
            in_q = 0;
        }
        if (in_q) {
            if (b == '"') maybe_end = 1;
        } else if (at_start && b == '"') {
            in_q = 1; at_start = 0;
        } else if (b == ',') {
            at_start = 1;
        } else if (b == '\n') {
            em = 1; rows++; at_start = 1;
        } else {
            at_start = 0;
        }
        out[i] = em;
    }
    return rows;
}

/* 4. Unmodified Kadane max-subarray DP loop */
int64_t kadane_tail_i64(const int8_t *buf, size_t n) {
    int64_t cur = 0;
    for (size_t i = 0; i < n; ++i) {
        int64_t s = cur + (int64_t)buf[i];
        cur = (s > 0) ? s : 0;
    }
    return cur;
}

/* 5. Unmodified 2nd-order Linear Recurrence / AR(2) Ring Filter */
uint64_t ar2_ring_u64(const uint8_t *buf, size_t n) {
    uint64_t y1 = 1ULL, y2 = 0ULL;
    for (size_t i = 0; i < n; ++i) {
        uint64_t yn = 3ULL * y1 + 5ULL * y2 + (uint64_t)buf[i] + 7ULL;
        y2 = y1;
        y1 = yn;
    }
    return y1;
}

/* 6. Unmodified 64-bit Rolling Polynomial Hash */
uint64_t poly_hash_u64(const uint8_t *buf, size_t n) {
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; ++i) {
        h = h * 6364136223846793005ULL + (uint64_t)buf[i] + 1442695040888963407ULL;
    }
    return h;
}

/* 7. Negative Test A: Non-associative IEEE-754 float loop (MUST REFUSE!) */
double bad_float_iir(const uint8_t *buf, size_t n) {
    double y = 0.0;
    for (size_t i = 0; i < n; ++i) {
        y = 0.9 * y + (double)buf[i];
    }
    return y;
}

/* 8. Negative Test B: Nonlinear ARX-64 mixer (MUST REFUSE!) */
uint64_t arx64_mixer(const uint8_t *buf, size_t n) {
    uint64_t h = 1ULL;
    for (size_t i = 0; i < n; ++i) {
        uint64_t t = (h ^ (uint64_t)buf[i]) * 11400714819323198485ULL;
        h = t ^ (t >> 31);
    }
    return h;
}


/* 9. Unmodified picohttpparser-style RFC 9112 HTTP/1.1 request framer (real C switch!) */
uint64_t pico_http11_frame(const uint8_t *buf, size_t n, uint8_t *out) {
    int s = 0;
    uint64_t reqs = 0;
    for (size_t i = 0; i < n; ++i) {
        uint8_t b = buf[i];
        uint8_t em = 0;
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
                if (b == '\n') { s = 20; em = 1; reqs++; }
                else s = 21;
                break;
            default: s = 21; break;
        }
        out[i] = em;
    }
    return reqs;
}
