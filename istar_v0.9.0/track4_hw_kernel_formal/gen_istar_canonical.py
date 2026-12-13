#!/usr/bin/env python3
"""
Canonical 120-element Binary Icosahedral Group I* < SU(2) over (1/4)Z[sqrt(5)]^4
plus 8 absorbing TRAP states (120..127).

Exports:
  - istar_cayley_128x128.hex  (16,384 entries for Verilog $readmemh)
  - istar_cayley_table.h      (C header for userspace / seccomp verification)
  - istar_canonical_table.json (canonical elements + algebraic invariants)
"""
import hashlib
import itertools
import json
from pathlib import Path

OUT_DIR = Path("/tmp/istar_v09_track4")


# --- Z[sqrt(5)] arithmetic: (a, b) represents a + b*sqrt(5) ---
def z5_add(x, y):
    return (x[0] + y[0], x[1] + y[1])


def z5_sub(x, y):
    return (x[0] - y[0], x[1] - y[1])


def z5_neg(x):
    return (-x[0], -x[1])


def z5_mul(x, y):
    return (x[0] * y[0] + 5 * x[1] * y[1], x[0] * y[1] + x[1] * y[0])


def z5_div4(x):
    assert x[0] % 4 == 0 and x[1] % 4 == 0, f"Not divisible by 4: {x}"
    return (x[0] // 4, x[1] // 4)


# --- Quaternion arithmetic in (1/4)Z[sqrt(5)]^4 ---
def q_mul(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    # w = w1*w2 - x1*x2 - y1*y2 - z1*z2
    w = z5_sub(z5_sub(z5_sub(z5_mul(w1, w2), z5_mul(x1, x2)), z5_mul(y1, y2)), z5_mul(z1, z2))
    # x = w1*x2 + x1*w2 + y1*z2 - z1*y2
    x = z5_sub(z5_add(z5_add(z5_mul(w1, x2), z5_mul(x1, w2)), z5_mul(y1, z2)), z5_mul(z1, y2))
    # y = w1*y2 - x1*z2 + y1*w2 + z1*x2
    y = z5_add(z5_add(z5_sub(z5_mul(w1, y2), z5_mul(x1, z2)), z5_mul(y1, w2)), z5_mul(z1, x2))
    # z = w1*z2 + x1*y2 - y1*x2 + z1*w2
    z = z5_add(z5_sub(z5_add(z5_mul(w1, z2), z5_mul(x1, y2)), z5_mul(y1, x2)), z5_mul(z1, w2))
    return (z5_div4(w), z5_div4(x), z5_div4(y), z5_div4(z))


def q_conj(q):
    w, x, y, z = q
    return (w, z5_neg(x), z5_neg(y), z5_neg(z))


def q_norm_sq(q):
    # Norm squared of 4*q is 16 in Z[sqrt(5)], i.e. (16, 0)
    res = (0, 0)
    for c in q:
        res = z5_add(res, z5_mul(c, c))
    return res


def is_even_perm(p):
    inv = 0
    for i in range(len(p)):
        for j in range(i + 1, len(p)):
            if p[i] > p[j]:
                inv += 1
    return (inv % 2) == 0


def generate_istar():
    Z0 = (0, 0)
    Z2 = (2, 0)
    Z4 = (4, 0)
    # 2*phi = 1 + sqrt(5), 2*phi^-1 = -1 + sqrt(5)
    PHI2 = (1, 1)
    INVPHI2 = (-1, 1)

    elems = set()

    # 1) 8 axis unit quaternions: permutations of (+/-4, 0, 0, 0)
    for pos in range(4):
        for s in (1, -1):
            q = [Z0, Z0, Z0, Z0]
            q[pos] = (4 * s, 0)
            elems.add(tuple(q))

    # 2) 16 half-integer unit quaternions: (+/-2, +/-2, +/-2, +/-2)
    for signs in itertools.product((1, -1), repeat=4):
        elems.add(tuple((2 * s, 0) for s in signs))

    # 3) 96 golden unit quaternions: even permutations of (0, +/-2, +/-(1+sqrt5), +/-(-1+sqrt5))
    base_vals = [Z0, Z2, PHI2, INVPHI2]
    even_perms = [p for p in itertools.permutations(range(4)) if is_even_perm(p)]
    assert len(even_perms) == 12
    for p in even_perms:
        for signs in itertools.product((1, -1), repeat=3):
            signed = [
                Z0,
                (signs[0] * Z2[0], signs[0] * Z2[1]),
                (signs[1] * PHI2[0], signs[1] * PHI2[1]),
                (signs[2] * INVPHI2[0], signs[2] * INVPHI2[1]),
            ]
            q = tuple(signed[p[i]] for i in range(4))
            elems.add(q)

    assert len(elems) == 120, f"Expected 120 elements, got {len(elems)}"

    plus_one = ((4, 0), (0, 0), (0, 0), (0, 0))
    minus_one = ((-4, 0), (0, 0), (0, 0), (0, 0))
    assert plus_one in elems and minus_one in elems

    rest = sorted(elems - {plus_one, minus_one})
    ordered = [plus_one, minus_one] + rest
    assert len(ordered) == 120
    return ordered


def main():
    elems = generate_istar()
    idx_of = {q: i for i, q in enumerate(elems)}

    # Verify unit norm for all 120 elements
    for i, q in enumerate(elems):
        assert q_norm_sq(q) == (16, 0), f"Element {i} norm != 16: {q_norm_sq(q)}"

    # Build 128x128 Cayley + absorbing TRAP table (120..127 sticky, left-biased)
    cayley = [[0] * 128 for _ in range(128)]
    for a in range(128):
        for b in range(128):
            if a >= 120:
                cayley[a][b] = a
            elif b >= 120:
                cayley[a][b] = b
            else:
                prod = q_mul(elems[a], elems[b])
                assert prod in idx_of, f"Closure failed for {a} * {b}"
                cayley[a][b] = idx_of[prod]

    # Verify identity at 0
    for a in range(120):
        assert cayley[0][a] == a and cayley[a][0] == a

    # Verify inverses for 0..119
    inverses = []
    for a in range(120):
        inv_q = q_conj(elems[a])
        inv_i = idx_of[inv_q]
        assert cayley[a][inv_i] == 0 and cayley[inv_i][a] == 0
        inverses.append(inv_i)

    # Verify center Z(I*) == {0, 1}
    center = [a for a in range(120) if all(cayley[a][b] == cayley[b][a] for b in range(120))]
    assert center == [0, 1], f"Unexpected center: {center}"

    # Verify full associativity across all 128^3 = 2,097,152 triples
    # (Fast list-comprehension inner loop takes ~0.2s in Python 3.11)
    for a in range(128):
        row_a = cayley[a]
        for b in range(128):
            ab = row_a[b]
            row_ab = cayley[ab]
            row_b = cayley[b]
            for c in range(128):
                if row_ab[c] != row_a[row_b[c]]:
                    raise AssertionError(f"Associativity failed at ({a},{b},{c})")

    # Export Verilog $readmemh hex file (16,384 entries, address = {a[6:0], b[6:0]})
    hex_path = OUT_DIR / "istar_cayley_128x128.hex"
    hex_lines = []
    raw_bytes = bytearray()
    for a in range(128):
        for b in range(128):
            val = cayley[a][b]
            hex_lines.append(f"{val:02x}")
            raw_bytes.append(val)
    hex_path.write_text("\n".join(hex_lines) + "\n")
    cayley_sha256 = hashlib.sha256(bytes(raw_bytes)).hexdigest()

    # Export C header for userspace / seccomp verification
    h_path = OUT_DIR / "istar_cayley_table.h"
    h_lines = [
        "/* Auto-generated canonical I* (120 elements) + 8 absorbing TRAPs (120..127) */",
        "#ifndef ISTAR_CAYLEY_TABLE_H",
        "#define ISTAR_CAYLEY_TABLE_H",
        "#include <stdint.h>",
        "",
        "#define ISTAR_ORDER 120",
        "#define ISTAR_TRAP_BASE 120",
        "#define ISTAR_TABLE_DIM 128",
        "",
        "static const uint8_t ISTAR_CAYLEY[128][128] = {",
    ]
    for a in range(128):
        row_str = ", ".join(f"{v:3d}" for v in cayley[a])
        h_lines.append(f"    {{{row_str}}},")
    h_lines.append("};")
    h_lines.append("")
    h_lines.append("static inline uint8_t istar_mul_lane(uint8_t a, uint8_t b) {")
    h_lines.append("    if (a >= 120) return (a < 128) ? a : 127;")
    h_lines.append("    if (b >= 120) return (b < 128) ? b : 127;")
    h_lines.append("    return ISTAR_CAYLEY[a & 0x7F][b & 0x7F];")
    h_lines.append("}")
    h_lines.append("")
    h_lines.append("static inline uint64_t istar_mul_8lane(uint64_t a, uint64_t b) {")
    h_lines.append("    uint64_t out = 0;")
    h_lines.append("    for (int lane = 0; lane < 8; ++lane) {")
    h_lines.append("        uint8_t la = (uint8_t)((a >> (lane * 8)) & 0xFF);")
    h_lines.append("        uint8_t lb = (uint8_t)((b >> (lane * 8)) & 0xFF);")
    h_lines.append("        uint8_t ly = istar_mul_lane(la, lb);")
    h_lines.append("        out |= ((uint64_t)ly << (lane * 8));")
    h_lines.append("    }")
    h_lines.append("    return out;")
    h_lines.append("}")
    h_lines.append("#endif /* ISTAR_CAYLEY_TABLE_H */")
    h_path.write_text("\n".join(h_lines) + "\n")

    # Export canonical JSON
    json_path = OUT_DIR / "istar_canonical_table.json"
    meta = {
        "group": "I* (Binary Icosahedral Group) < SU(2) over (1/4)Z[sqrt(5)]^4",
        "order": 120,
        "trap_states": list(range(120, 128)),
        "center_indices": center,
        "associativity_verified_triples": 128 ** 3,
        "cayley_128x128_raw_sha256": cayley_sha256,
        "elements_120": [
            {"index": i, "q": [[c[0], c[1]] for c in q], "inverse": inverses[i]}
            for i, q in enumerate(elems)
        ],
    }
    json_path.write_text(json.dumps(meta, indent=2) + "\n")

    print(f"OK: Generated canonical I* (order={len(elems)}, center={center})")
    print(f"OK: Verified associativity over all {128**3:,} triples (128^3)")
    print(f"OK: Cayley 128x128 raw SHA-256 = {cayley_sha256}")


if __name__ == "__main__":
    main()
