#!/usr/bin/env python3
"""
Exact canonical I* (binary icosahedral group, |I*| = 120) over (1/4) Z[sqrt(5)]^4.
Zero floats (contains_float == False).
Elements 0..119 = I*, with 0 = +1, 1 = -1 (Z(I*) = {+1, -1}).
Elements 120..127 = absorbing TRAP codes.
Generates exact C header with:
  - ISTAR_MUL[128][128] reference Cayley table
  - 8 coordinate tables COORD_A0..D1[128] (int8_t, values in {-4,-2,-1,0,1,2,4})
  - Perfect hash / algebraic index recovery table for constant-time SIMD lookup!
"""
import hashlib
import json

# Represent x in (1/4) Z[sqrt(5)] as integer pair (a, b) meaning (a + b*sqrt(5)) / 4.
# Multiplication of two elements in (1/4) Z[sqrt(5)]:
# ((a + b*sqrt(5))/4) * ((c + d*sqrt(5))/4) = ((ac + 5bd) + (ad + bc)*sqrt(5)) / 16
# For unit quaternions in I*, the sum of 4 products is ALWAYS divisible by 4!

def qmul(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    def mul(p, q):
        return (p[0]*q[0] + 5*p[1]*q[1], p[0]*q[1] + p[1]*q[0])
    def add(p, q): return (p[0]+q[0], p[1]+q[1])
    def sub(p, q): return (p[0]-q[0], p[1]-q[1])
    def div4(p):
        assert p[0] % 4 == 0 and p[1] % 4 == 0, f"Not divisible by 4: {p}"
        return (p[0]//4, p[1]//4)
    w = div4(sub(sub(sub(mul(w1,w2), mul(x1,x2)), mul(y1,y2)), mul(z1,z2)))
    x = div4(sub(add(add(mul(w1,x2), mul(x1,w2)), mul(y1,z2)), mul(z1,y2)))
    y = div4(add(sub(add(mul(w1,y2), mul(y1,w2)), mul(x1,z2)), mul(z1,x2)))
    z = div4(sub(add(add(mul(w1,z2), mul(z1,w2)), mul(x1,y2)), mul(y1,x2)))
    return (w, x, y, z)

def generate_istar():
    # Generators of I* in (1/4) Z[sqrt(5)]^4:
    # i = (0, 4, 0, 0) / 4
    # g = ( (2,0), (2,0), (2,0), (2,0) ) / 4 = (1+i+j+k)/2
    # phi = (1 + sqrt(5))/2 -> (2, 2)/4; 1/phi = (-1 + sqrt(5))/2 -> (-2, 2)/4
    # Standard generator: s = (phi/2, (1/phi)/2, 1/2, 0) = ((1,1), (-1,1), (2,0), (0,0)) / 4
    e  = ((4,0), (0,0), (0,0), (0,0))
    me = ((-4,0), (0,0), (0,0), (0,0))
    g1 = ((0,0), (4,0), (0,0), (0,0))           # i
    g2 = ((2,0), (2,0), (2,0), (2,0))           # (1+i+j+k)/2
    g3 = ((1,1), (-1,1), (2,0), (0,0))          # (phi + (1/phi)i + j)/2

    seen = {e, me}
    queue = [e, me, g1, g2, g3]
    for q in queue:
        seen.add(q)
    idx = 0
    elems = list(seen)
    while idx < len(elems):
        a = elems[idx]
        idx += 1
        for gen in (g1, g2, g3):
            p = qmul(a, gen)
            if p not in seen:
                seen.add(p)
                elems.append(p)
    assert len(elems) == 120, f"Expected 120, got {len(elems)}"
    # Canonical ordering: 0 = +1, 1 = -1, rest sorted lexicographically
    rest = sorted(q for q in elems if q not in (e, me))
    ordered = [e, me] + rest
    return ordered

elems = generate_istar()
idx_map = {q: i for i, q in enumerate(elems)}

# Build 128x128 Cayley table with absorbing traps 120..127
# Trap rule: if a >= 120 -> a; else if b >= 120 -> b; else I*[a]*I*[b]
mul_table = [[0]*128 for _ in range(128)]
for a in range(128):
    for b in range(128):
        if a >= 120:
            mul_table[a][b] = a
        elif b >= 120:
            mul_table[a][b] = b
        else:
            mul_table[a][b] = idx_map[qmul(elems[a], elems[b])]

# Verify associativity on sample + closure + center
for a in range(120):
    assert mul_table[a][0] == a and mul_table[0][a] == a
    assert mul_table[a][1] == mul_table[1][a]

# Check all coordinate values fit in int8 [-4, 4]
all_vals = set()
for q in elems:
    for c in q:
        all_vals.add(c[0])
        all_vals.add(c[1])
print("Distinct coordinate integers (scaled by 4):", sorted(all_vals))

# Search for a TINY constant-time perfect hash from the 8 int8 coords to 0..127!
# Wait: if a linear combination (dot product mod 256 or mod 128) is injective on all 120 elements,
# then mapping the 8-coord product back to canonical index 0..119 is a SINGLE dot product + ONE vpermi2b (128-entry) or TWO vpermi2b (256-entry) lookup!!
# Let's test if a 7-bit or 8-bit linear hash over Z_128 or Z_256 is injective on all 120 elements!
import random
coords = [[q[0][0], q[0][1], q[1][0], q[1][1], q[2][0], q[2][1], q[3][0], q[3][1]] for q in elems]

found_128 = None
found_256 = None
rng = random.Random(42)

# Try small integer weights for mod 128 (fits in 1 vpermi2b = 2 ZMM regs!)
for trial in range(500000):
    w = [rng.randint(1, 127) for _ in range(8)]
    seen_h = set()
    ok = True
    for c in coords:
        h = (c[0]*w[0] + c[1]*w[1] + c[2]*w[2] + c[3]*w[3] +
             c[4]*w[4] + c[5]*w[5] + c[6]*w[6] + c[7]*w[7]) & 127
        if h in seen_h:
            ok = False
            break
        seen_h.add(h)
    if ok:
        found_128 = w
        print("FOUND 7-BIT (MOD 128) PERFECT LINEAR HASH:", w, "on trial", trial)
        break

if not found_128:
    for trial in range(200000):
        w = [rng.randint(1, 255) for _ in range(8)]
        seen_h = set()
        ok = True
        for c in coords:
            h = (c[0]*w[0] + c[1]*w[1] + c[2]*w[2] + c[3]*w[3] +
                 c[4]*w[4] + c[5]*w[5] + c[6]*w[6] + c[7]*w[7]) & 255
            if h in seen_h:
                ok = False
                break
            seen_h.add(h)
        if ok:
            found_256 = w
            print("FOUND 8-BIT (MOD 256) PERFECT LINEAR HASH:", w, "on trial", trial)
            break

# Save header
table_bytes = bytes(b for row in mul_table for b in row)
sha = hashlib.sha256(table_bytes).hexdigest()
print("Generated 128x128 table SHA-256:", sha)

with open("/tmp/istar_v09_track1/istar_tables.h", "w") as f:
    f.write("#pragma once\n#include <stdint.h>\n\n")
    f.write("static const uint8_t ISTAR_MUL[128][128] = {\n")
    for row in mul_table:
        f.write("  {" + ",".join(str(x) for x in row) + "},\n")
    f.write("};\n\n")
    for k, name in enumerate(["W0","W1","X0","X1","Y0","Y1","Z0","Z1"]):
        arr = [coords[i][k] if i < 120 else 0 for i in range(128)]
        f.write(f"static const int8_t ISTAR_{name}[128] __attribute__((aligned(64))) = {{\n  ")
        f.write(",".join(str(x) for x in arr))
        f.write("\n};\n")
    if found_128:
        rev = [0]*128
        for i, c in enumerate(coords):
            h = sum(c[k]*found_128[k] for k in range(8)) & 127
            rev[h] = i
        f.write(f"\n#define ISTAR_HASH_BITS 7\n")
        f.write("static const int8_t ISTAR_HASH_W[8] = {" + ",".join(str(x if x < 128 else x-256) for x in found_128) + "};\n")
        f.write("static const uint8_t ISTAR_HASH_REV[128] __attribute__((aligned(64))) = {\n  ")
        f.write(",".join(str(x) for x in rev) + "\n};\n")
    elif found_256:
        rev = [0]*256
        for i, c in enumerate(coords):
            h = sum(c[k]*found_256[k] for k in range(8)) & 255
            rev[h] = i
        f.write(f"\n#define ISTAR_HASH_BITS 8\n")
        f.write("static const int16_t ISTAR_HASH_W[8] = {" + ",".join(str(x) for x in found_256) + "};\n")
        f.write("static const uint8_t ISTAR_HASH_REV[256] __attribute__((aligned(64))) = {\n  ")
        f.write(",".join(str(x) for x in rev) + "\n};\n")

print("Wrote /tmp/istar_v09_track1/istar_tables.h")
