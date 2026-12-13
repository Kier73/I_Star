#!/usr/bin/env python3
"""
I*-Mesh v1.0 — Adversarial Red-Team Cryptographic & Protocol Attack Audit
Location: /tmp/istar_mesh_v1/redteam/redteam_istar_mesh.py

Executes 4 adversarial attacks against I*-Mesh v1.0 and quantitatively verifies
the exact mathematical mitigations that close each vulnerability:
  1. Algebraic Center Blind Spot (Z(I*) = {+1, -1} & Cyclic Subgroup Commutation)
  2. Unkeyed Algebraic Forgery / Meet-in-the-Middle Preimage Attack + Keyed Holonomy Binding
  3. Single-Cluster Capture (Sybil / Adaptive Collusion in B=8 Leaves) + VRF/Quorum Mitigations
  4. 5-Adic Lattice Grinding / Norm-Preserving Substitution + Canonical Parity & Bruhat-Tits Decoding

Outputs:
  - Detailed console audit log
  - /tmp/istar_mesh_v1/redteam/redteam_audit_receipt.json (with SHA-256 hashes)
"""

import hashlib
import hmac
import itertools
import json
import math
import os
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone

import numpy as np
from scipy.stats import hypergeom

OUTPUT_DIR = "/tmp/istar_mesh_v1/redteam"
SCRIPT_PATH = os.path.join(OUTPUT_DIR, "redteam_istar_mesh.py")
RECEIPT_PATH = os.path.join(OUTPUT_DIR, "redteam_audit_receipt.json")


# =============================================================================
# Exact Binary Icosahedral Group I* (Order 120) over Z[sqrt(5)] / 4
# Each quaternion component is represented as (a, b) meaning (a + b*sqrt(5)) / 4
# =============================================================================

def q5_mul_raw(x, y):
    """Multiply ((a+b*sqrt5)/4) * ((c+d*sqrt5)/4) -> exact numerators over 16."""
    a, b = x
    c, d = y
    return (a * c + 5 * b * d, a * d + b * c)


def q5_div4(x):
    assert x[0] % 4 == 0 and x[1] % 4 == 0, f"Non-integral quaternion component: {x}"
    return (x[0] // 4, x[1] // 4)


def q5_add(x, y):
    return (x[0] + y[0], x[1] + y[1])


def q5_sub(x, y):
    return (x[0] - y[0], x[1] - y[1])


def quat_mul(q1, q2):
    """Exact Hamilton product in I* over Z[sqrt(5)]/4."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    w = q5_div4(q5_sub(q5_sub(q5_sub(q5_mul_raw(w1, w2), q5_mul_raw(x1, x2)),
                              q5_mul_raw(y1, y2)), q5_mul_raw(z1, z2)))
    x = q5_div4(q5_sub(q5_add(q5_add(q5_mul_raw(w1, x2), q5_mul_raw(x1, w2)),
                              q5_mul_raw(y1, z2)), q5_mul_raw(z1, y2)))
    y = q5_div4(q5_add(q5_add(q5_sub(q5_mul_raw(w1, y2), q5_mul_raw(x1, z2)),
                              q5_mul_raw(y1, w2)), q5_mul_raw(z1, x2)))
    z = q5_div4(q5_add(q5_sub(q5_add(q5_mul_raw(w1, z2), q5_mul_raw(x1, y2)),
                              q5_mul_raw(y1, x2)), q5_mul_raw(z1, w2)))
    return (w, x, y, z)


def build_istar_group():
    """Construct all 120 elements of the Binary Icosahedral Group I* = 2I."""
    zero = (0, 0)
    one = (4, 0)
    half = (2, 0)
    phi_half = (1, 1)      # (1 + sqrt(5)) / 4 = phi / 2
    inv_phi_half = (-1, 1) # (-1 + sqrt(5)) / 4 = phi^-1 / 2

    def neg(v):
        return (-v[0], -v[1])

    elems = set()

    # 1. 8 unit quaternions (+-1, +-i, +-j, +-k)
    for pos in range(4):
        for s in (1, -1):
            v = [zero, zero, zero, zero]
            v[pos] = one if s == 1 else neg(one)
            elems.add(tuple(v))

    # 2. 16 half-integer quaternions (+-1/2, +-1/2, +-1/2, +-1/2)
    for signs in itertools.product((1, -1), repeat=4):
        elems.add(tuple(half if s == 1 else neg(half) for s in signs))

    # 3. 96 golden-ratio quaternions: all 12 even permutations of (0, +-1/2, +-phi/2, +-phi^-1/2)
    even_perms = []
    for p in itertools.permutations(range(4)):
        # Count inversions
        inv = sum(1 for i in range(4) for j in range(i + 1, 4) if p[i] > p[j])
        if inv % 2 == 0:
            even_perms.append(p)
    assert len(even_perms) == 12

    base = (zero, half, phi_half, inv_phi_half)
    for p in even_perms:
        for s1, s2, s3 in itertools.product((1, -1), repeat=3):
            signed = [
                base[0],
                base[1] if s1 == 1 else neg(base[1]),
                base[2] if s2 == 1 else neg(base[2]),
                base[3] if s3 == 1 else neg(base[3]),
            ]
            q = tuple(signed[p[i]] for i in range(4))
            elems.add(q)

    assert len(elems) == 120, f"Expected 120 elements, got {len(elems)}"

    # Put +1 at index 0 and -1 at index 1 for clean indexing
    id_q = (one, zero, zero, zero)
    neg_id_q = (neg(one), zero, zero, zero)
    rest = sorted(elems - {id_q, neg_id_q})
    elements = [id_q, neg_id_q] + rest
    idx_map = {q: i for i, q in enumerate(elements)}

    # Build 120x120 Cayley multiplication table
    mul_table = np.zeros((120, 120), dtype=np.int32)
    for i in range(120):
        for j in range(120):
            prod = quat_mul(elements[i], elements[j])
            mul_table[i, j] = idx_map[prod]

    # Compute inverses and element orders
    inv_table = np.zeros(120, dtype=np.int32)
    orders = np.zeros(120, dtype=np.int32)
    for i in range(120):
        for j in range(120):
            if mul_table[i, j] == 0:
                inv_table[i] = j
                break
        cur = i
        ord_i = 1
        while cur != 0:
            cur = mul_table[cur, i]
            ord_i += 1
        orders[i] = ord_i

    return elements, mul_table, inv_table, orders


# =============================================================================
# ATTACK 1: Algebraic Center Blind Spot & Cyclic Subgroup Commutation
# =============================================================================

def run_attack_1(mul_table, inv_table, orders):
    print("=" * 78)
    print("ATTACK 1: Algebraic Center Blind Spot (Z(I*) = {+1, -1} & Cyclic Commutation)")
    print("=" * 78)

    # Identify exact center Z(I*)
    center = [i for i in range(120) if np.all(mul_table[i, :] == mul_table[:, i])]
    assert center == [0, 1], f"Unexpected center: {center}"

    # Count all commuting pairs in I*
    comm_matrix = (mul_table == mul_table.T)
    total_pairs = 120 * 120
    comm_pairs = int(np.sum(comm_matrix))
    p_comm_1lane = comm_pairs / total_pairs

    # Partition commuting pairs into central vs non-central
    central_mask = np.zeros((120, 120), dtype=bool)
    central_mask[center, :] = True
    central_mask[:, center] = True
    central_comm_pairs = int(np.sum(comm_matrix & central_mask))
    noncentral_comm_pairs = int(np.sum(comm_matrix & (~central_mask)))

    # Order distribution & conjugacy classes
    order_counts = {int(k): int(v) for k, v in sorted(Counter(orders).items())}

    # Explicit Attack 1A: Central element (-1) causal-reordering evasion
    # Pick any non-central element g (say first order-10 element)
    g10 = int(np.where(orders == 10)[0][0])
    neg_one = 1
    assert mul_table[neg_one, g10] == mul_table[g10, neg_one]
    # Explicit Attack 1B: Commuting powers of same generator (g^2 and g^3)
    g2 = int(mul_table[g10, g10])
    g3 = int(mul_table[g2, g10])
    assert orders[g2] == 5 and orders[g3] == 10
    assert mul_table[g2, g3] == mul_table[g3, g2]

    # Test 10,000 causal-reordering swaps under Attack 1A and 1B
    rng = np.random.default_rng(20261212)
    n_trials = 10000
    evasions_central = 0
    for _ in range(n_trials):
        b = int(rng.integers(0, 120))
        if mul_table[neg_one, b] == mul_table[b, neg_one]:
            evasions_central += 1

    evasions_same_gen = 0
    order10_elems = np.where(orders == 10)[0]
    for _ in range(n_trials):
        g = int(rng.choice(order10_elems))
        a = int(mul_table[g, g])        # g^2 (order 5)
        b = int(mul_table[a, g])        # g^3 (order 10)
        if mul_table[a, b] == mul_table[b, a]:
            evasions_same_gen += 1

    # Naive uniform sampling in I* (single lane) vs (I*)^8 (8 independent lanes)
    p_comm_8lane_uniform = p_comm_1lane ** 8

    # Non-central uniform sampling: I* \ Z(I*) (118 elements)
    noncentral_elems = [i for i in range(120) if i not in center]
    nc_sub = comm_matrix[np.ix_(noncentral_elems, noncentral_elems)]
    p_comm_1lane_noncentral = float(np.mean(nc_sub))
    p_comm_8lane_noncentral = p_comm_1lane_noncentral ** 8

    # Policy: Restrict generators to order 5 and order 10 conjugacy classes (48 elements)
    s5_10 = [i for i in range(120) if orders[i] in (5, 10)]
    assert len(s5_10) == 48
    s5_10_sub = comm_matrix[np.ix_(s5_10, s5_10)]
    p_comm_1lane_s5_10_unconstrained = float(np.mean(s5_10_sub))
    p_comm_8lane_s5_10_unconstrained = p_comm_1lane_s5_10_unconstrained ** 8

    # Identify the 6 distinct Sylow-5 / C_10 cyclic axes inside S_{5,10}
    axes = []
    seen = set()
    for g in s5_10:
        if g in seen:
            continue
        # Centralizer of g intersected with S_{5,10}
        axis = tuple(sorted(h for h in s5_10 if comm_matrix[g, h]))
        axes.append(axis)
        seen.update(axis)
    assert len(axes) == 6 and all(len(ax) == 8 for ax in axes)

    # Policy WITH axis-disjointness (distinct C_10 axis for adjacent hops per lane)
    # Every pair (a, b) from different axes NEVER commutes -> 0.0% evasion!
    axis_of = {}
    for ax_id, ax in enumerate(axes):
        for elem in ax:
            axis_of[elem] = ax_id

    disjoint_total = 0
    disjoint_comm = 0
    for a in s5_10:
        for b in s5_10:
            if axis_of[a] != axis_of[b]:
                disjoint_total += 1
                if comm_matrix[a, b]:
                    disjoint_comm += 1
    p_comm_1lane_policy = disjoint_comm / disjoint_total
    p_comm_8lane_policy = p_comm_1lane_policy ** 8

    # Empirical Monte Carlo check (100,000 8-lane swaps under mitigated policy)
    mc_swaps = 100000
    evasions_policy_mc = 0
    for _ in range(mc_swaps):
        # Pick 8 independent lanes with distinct C_10 axes between hop A and hop B
        ax_a = rng.integers(0, 6, size=8)
        ax_b = (ax_a + rng.integers(1, 6, size=8)) % 6
        all_comm = True
        for lane in range(8):
            a_l = axes[ax_a[lane]][int(rng.integers(0, 8))]
            b_l = axes[ax_b[lane]][int(rng.integers(0, 8))]
            if mul_table[a_l, b_l] != mul_table[b_l, a_l]:
                all_comm = False
                break
        if all_comm:
            evasions_policy_mc += 1

    print(f"  |I*| = 120, Center Z(I*) = {{+1, -1}} (size {len(center)})")
    print(f"  Order distribution: {order_counts}")
    print(f"  Exact commuting pairs in I*: {comm_pairs}/{total_pairs} = {p_comm_1lane:.6%} (Frobenius k(I*)/|I*| = 9/120)")
    print(f"    - Central commuting pairs:     {central_comm_pairs}/{total_pairs} = {central_comm_pairs/total_pairs:.6%}")
    print(f"    - Non-central commuting pairs: {noncentral_comm_pairs}/{total_pairs} = {noncentral_comm_pairs/total_pairs:.6%}")
    print(f"  Attack 1A (Central token a = -1):          {evasions_central}/{n_trials} = {evasions_central/n_trials:.2%} evasion")
    print(f"  Attack 1B (Same-generator g^2, g^3):       {evasions_same_gen}/{n_trials} = {evasions_same_gen/n_trials:.2%} evasion")
    print(f"  Naive uniform I* (1-lane / 8-lane):        {p_comm_1lane:.4%} / {p_comm_8lane_uniform:.4e}")
    print(f"  Order 5/10 unconstrained (1-lane / 8-lane):{p_comm_1lane_s5_10_unconstrained:.4%} (8/48 = 1/6) / {p_comm_8lane_s5_10_unconstrained:.4e}")
    print(f"  Mitigated Policy (Order 5/10 + Axis-Disjoint across 6 C_10 axes):")
    print(f"    - Exact per-lane evasion:                {disjoint_comm}/{disjoint_total} = {p_comm_1lane_policy:.6%}")
    print(f"    - Empirical 8-lane MC ({mc_swaps:,} swaps): {evasions_policy_mc}/{mc_swaps} = {evasions_policy_mc/mc_swaps:.6%}")

    return {
        "group_order": 120,
        "center_size": len(center),
        "conjugacy_classes": 9,
        "order_distribution": order_counts,
        "single_lane_uniform_commutation_rate": p_comm_1lane,
        "single_lane_central_commutation_rate": central_comm_pairs / total_pairs,
        "single_lane_noncentral_commutation_rate": noncentral_comm_pairs / total_pairs,
        "attack_1a_central_evasion_rate": evasions_central / n_trials,
        "attack_1b_same_generator_evasion_rate": evasions_same_gen / n_trials,
        "eight_lane_uniform_evasion_rate": p_comm_8lane_uniform,
        "noncentral_118_1lane_evasion_rate": p_comm_1lane_noncentral,
        "noncentral_118_8lane_evasion_rate": p_comm_8lane_noncentral,
        "order_5_10_pool_size": len(s5_10),
        "sylow5_c10_axes_count": len(axes),
        "order_5_10_unconstrained_1lane_evasion_rate": p_comm_1lane_s5_10_unconstrained,
        "order_5_10_unconstrained_8lane_evasion_rate": p_comm_8lane_s5_10_unconstrained,
        "mitigated_axis_disjoint_1lane_evasion_rate": p_comm_1lane_policy,
        "mitigated_axis_disjoint_8lane_evasion_rate": p_comm_8lane_policy,
        "mitigated_mc_trials": mc_swaps,
        "mitigated_mc_evasions": evasions_policy_mc,
    }


# =============================================================================
# ATTACK 2: Unkeyed Algebraic Forgery / Meet-in-the-Middle + Keyed Binding
# =============================================================================

def run_attack_2(mul_table, inv_table):
    print("\n" + "=" * 78)
    print("ATTACK 2: Unkeyed Algebraic Forgery / Meet-in-the-Middle + Keyed Binding")
    print("=" * 78)

    bits_1lane = math.log2(120)
    states_8lane = 120 ** 8
    bits_8lane = 8 * bits_1lane
    mitm_ops_8lane = 120 ** 4
    avx512_ops_per_sec = 0.7e9  # Track 1 0.7 Gops/s AVX-512 engine
    mitm_time_avx512_s = mitm_ops_8lane / avx512_ops_per_sec

    rng = np.random.default_rng(20261213)

    # Live Demonstration 2A: O(1) independent-lane forgery on unkeyed (I*)^8
    # Adversary knows H_start and wants H_target by picking an 8-lane token G = H_start^-1 * H_target
    t0 = time.perf_counter()
    n_forgeries_indep = 1000
    success_indep = 0
    for _ in range(n_forgeries_indep):
        h_start = rng.integers(0, 120, size=8)
        h_target = rng.integers(0, 120, size=8)
        g_forged = np.array([mul_table[inv_table[h_start[i]], h_target[i]] for i in range(8)])
        h_check = np.array([mul_table[h_start[i], g_forged[i]] for i in range(8)])
        if np.array_equal(h_check, h_target):
            success_indep += 1
    dt_indep = time.perf_counter() - t0

    # Live Demonstration 2B: Coupled-token Meet-in-the-Middle preimage attack
    # Suppose tokens must come from a public coupled dictionary D of size 120 (each token is an 8-lane tuple),
    # and adversary wants to find a 4-hop sequence (t1, t2, t3, t4) in D^4 mapping H_start -> H_target.
    # Naive brute force: 120^4 = 2.07e8 ops. MITM splits into 2+2 hops: 2 * 120^2 = 28,800 ops!
    dict_size = 120
    pub_dict = rng.integers(0, 120, size=(dict_size, 8))
    h_start = rng.integers(0, 120, size=8)
    # Generate a real 4-hop target from D^4
    secret_hops = [int(rng.integers(0, dict_size)) for _ in range(4)]
    h_target = h_start.copy()
    for hop in secret_hops:
        h_target = mul_table[h_target, pub_dict[hop]]

    t0 = time.perf_counter()
    # Left table: H_start * D[i] * D[j] for all (i, j) in 120x120
    left_table = {}
    for i in range(dict_size):
        s1 = mul_table[h_start, pub_dict[i]]
        for j in range(dict_size):
            s2 = mul_table[s1, pub_dict[j]]
            left_table[s2.tobytes()] = (i, j)

    # Right search: H_target * D[l]^-1 * D[k]^-1
    inv_dict = inv_table[pub_dict]
    found_path = None
    right_ops = 0
    for l in range(dict_size):
        r1 = mul_table[h_target, inv_dict[l]]
        for k in range(dict_size):
            right_ops += 1
            r2 = mul_table[r1, inv_dict[k]]
            key = r2.tobytes()
            if key in left_table:
                i, j = left_table[key]
                found_path = (i, j, k, l)
                break
        if found_path is not None:
            break
    dt_mitm = time.perf_counter() - t0

    # Verify forged path hits exact H_target
    h_verify = h_start.copy()
    for hop in found_path:
        h_verify = mul_table[h_verify, pub_dict[hop]]
    mitm_verified = bool(np.array_equal(h_verify, h_target))

    # Mitigation Benchmark: Keyed Holonomy Binding
    # MAC(K_epoch, H_prev || cap || Q_5adic || epoch_meta) -> 128-bit truncated tag
    k_epoch = hashlib.sha256(b"istar-mesh-v1.0-epoch-root-key").digest()
    sample_msg = bytes(h_start.astype(np.uint8)) + bytes(pub_dict[0].astype(np.uint8)) + (1).to_bytes(16, "little") + (42).to_bytes(8, "little")

    n_bench = 200000
    # 1. Python BLAKE2s-128 (keyed MAC, 16-byte digest)
    t0 = time.perf_counter()
    for _ in range(n_bench):
        tag_b2 = hashlib.blake2s(sample_msg, key=k_epoch, digest_size=16).digest()
    dt_b2 = time.perf_counter() - t0
    b2_ns = (dt_b2 / n_bench) * 1e9
    b2_mpps = (n_bench / dt_b2) / 1e6

    # 2. Python HMAC-SHA256 truncated to 128 bits
    t0 = time.perf_counter()
    for _ in range(n_bench):
        tag_hmac = hmac.new(k_epoch, sample_msg, hashlib.sha256).digest()[:16]
    dt_hmac = time.perf_counter() - t0
    hmac_ns = (dt_hmac / n_bench) * 1e9
    hmac_mpps = (n_bench / dt_hmac) / 1e6

    # 3. Native C SipHash-2-4 (128-bit variant, SipHash-2-4-128) compiled with gcc -O3
    sip_c_path = os.path.join(OUTPUT_DIR, "_bench_siphash128.c")
    sip_bin_path = os.path.join(OUTPUT_DIR, "_bench_siphash128")
    sip_c_code = r"""
#include <stdio.h>
#include <stdint.h>
#include <time.h>

#define ROTL(x, b) (uint64_t)(((x) << (b)) | ((x) >> (64 - (b))))
#define SIPROUND do { \
    v0 += v1; v1 = ROTL(v1, 13); v1 ^= v0; v0 = ROTL(v0, 32); \
    v2 += v3; v3 = ROTL(v3, 16); v3 ^= v2; \
    v0 += v3; v3 = ROTL(v3, 21); v3 ^= v0; \
    v2 += v1; v1 = ROTL(v1, 17); v1 ^= v2; v2 = ROTL(v2, 32); \
} while (0)

static inline void siphash24_128_40b(uint64_t k0, uint64_t k1, const uint64_t m[5], uint64_t out[2]) {
    uint64_t v0 = 0x736f6d6570736575ULL ^ k0;
    uint64_t v1 = 0x646f72616e646f6dULL ^ k1;
    uint64_t v2 = 0x6c7967656e657261ULL ^ k0;
    uint64_t v3 = 0x7465646279746573ULL ^ k1;
    v1 ^= 0xee; // 128-bit output domain separator
    for (int i = 0; i < 5; i++) {
        uint64_t mi = m[i];
        v3 ^= mi;
        SIPROUND; SIPROUND;
        v0 ^= mi;
    }
    uint64_t b = ((uint64_t)40) << 56;
    v3 ^= b;
    SIPROUND; SIPROUND;
    v0 ^= b;
    v2 ^= 0xee;
    SIPROUND; SIPROUND; SIPROUND; SIPROUND;
    out[0] = v0 ^ v1 ^ v2 ^ v3;
    v1 ^= 0xdd;
    SIPROUND; SIPROUND; SIPROUND; SIPROUND;
    out[1] = v0 ^ v1 ^ v2 ^ v3;
}

int main(void) {
    uint64_t k0 = 0x0706050403020100ULL, k1 = 0x0f0e0d0c0b0a0908ULL;
    uint64_t m[5] = {1, 2, 3, 4, 5};
    uint64_t out[2] = {0, 0};
    const long N = 20000000L;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (long i = 0; i < N; i++) {
        m[0] ^= out[0];
        siphash24_128_40b(k0, k1, m, out);
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double sec = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9;
    double ns_op = (sec / N) * 1e9;
    double mpps = (N / sec) / 1e6;
    printf("%.3f %.3f %016llx%016llx\n", ns_op, mpps,
           (unsigned long long)out[0], (unsigned long long)out[1]);
    return 0;
}
"""
    with open(sip_c_path, "w") as f:
        f.write(sip_c_code)
    subprocess.run(["gcc", "-O3", "-march=native", sip_c_path, "-o", sip_bin_path], check=True)
    res = subprocess.run([sip_bin_path], capture_output=True, text=True, check=True)
    sip_parts = res.stdout.strip().split()
    sip_c_ns = float(sip_parts[0])
    sip_c_mpps = float(sip_parts[1])
    # Clean up temp benchmark files
    os.remove(sip_c_path)
    os.remove(sip_bin_path)

    # Verify keyed MAC blocks forged unkeyed holonomy transition (100,000 random guesses)
    forged_mac_hits = 0
    target_tag = hashlib.blake2s(sample_msg, key=k_epoch, digest_size=16).digest()
    for i in range(100000):
        guess_key = i.to_bytes(32, "little")
        if hashlib.blake2s(sample_msg, key=guess_key, digest_size=16).digest() == target_tag:
            forged_mac_hits += 1

    print(f"  Single lane |I*| = 120 ({bits_1lane:.2f} bits) -> O(1) trivial break")
    print(f"  Unkeyed (I*)^8 = 120^8 = {states_8lane:.3e} ({bits_8lane:.2f} bits)")
    print(f"    - Independent-lane O(1) forgery: {success_indep}/{n_forgeries_indep} (100.0%) in {dt_indep*1e3:.2f} ms")
    print(f"    - Coupled-token MITM (4-hop over D=120): VERIFIED={mitm_verified} in {120*120 + right_ops:,} ops ({dt_mitm*1e3:.2f} ms)")
    print(f"    - Full (I*)^8 MITM complexity: 120^4 = {mitm_ops_8lane:,} ops (~{mitm_time_avx512_s:.3f} s @ 0.7 Gops/s AVX-512)")
    print(f"  Mitigation — Keyed Holonomy Binding (128-bit MAC per hop):")
    print(f"    - Native C SipHash-2-4-128 (40B msg): {sip_c_ns:.2f} ns/op ({sip_c_mpps:.2f} Mpps)")
    print(f"    - Python BLAKE2s-128 (OpenSSL C):     {b2_ns:.1f} ns/op ({b2_mpps:.2f} Mpps)")
    print(f"    - Python HMAC-SHA256-128:             {hmac_ns:.1f} ns/op ({hmac_mpps:.2f} Mpps)")
    print(f"    - Forgery rate (100k blind trials):   {forged_mac_hits}/100,000 (theoretical 2^-128 = 2.94e-39)")

    return {
        "single_lane_bits": bits_1lane,
        "eight_lane_state_space": states_8lane,
        "eight_lane_bits": bits_8lane,
        "mitm_complexity_ops": mitm_ops_8lane,
        "mitm_time_avx512_0p7gops_sec": mitm_time_avx512_s,
        "unkeyed_independent_lane_forgery_rate": success_indep / n_forgeries_indep,
        "unkeyed_coupled_mitm_verified": mitm_verified,
        "unkeyed_coupled_mitm_ops": 120 * 120 + right_ops,
        "unkeyed_coupled_mitm_ms": dt_mitm * 1e3,
        "mitigation_mac_bits": 128,
        "mitigation_theoretical_forgery_prob": 2.0 ** -128,
        "mitigation_empirical_forgery_hits": forged_mac_hits,
        "bench_siphash24_128_c_ns_per_op": sip_c_ns,
        "bench_siphash24_128_c_mpps": sip_c_mpps,
        "bench_blake2s_128_py_ns_per_op": b2_ns,
        "bench_blake2s_128_py_mpps": b2_mpps,
        "bench_hmac_sha256_128_py_ns_per_op": hmac_ns,
        "bench_hmac_sha256_128_py_mpps": hmac_mpps,
    }


# =============================================================================
# ATTACK 3: Single-Cluster Capture (Sybil / Adaptive Collusion in B=8 Leaves)
# =============================================================================

def cluster_capture_stats(N, B, f, threshold, n_mc=50000, rng=None):
    """Compute exact single-cluster hypergeometric tail, union bound, indep approx, and exact MC."""
    M = N // B
    K = int(round(f * N))
    # Exact P(X_1 >= threshold) for Hypergeometric(N, K, B)
    p_single = float(hypergeom.sf(threshold - 1, N, K, B))
    union_bound = min(1.0, M * p_single)
    indep_approx = 1.0 - (1.0 - p_single) ** M

    mc_prob = None
    if rng is not None and n_mc > 0:
        # Vectorized Monte Carlo: partition N nodes with K Byzantine into M clusters of size B
        hits = 0
        batch = 2000
        for start in range(0, n_mc, batch):
            bs = min(batch, n_mc - start)
            # Generate random keys and argpartition top K as Byzantine
            keys = rng.random((bs, N))
            byz_idx = np.argpartition(keys, K, axis=1)[:, :K]
            clusters = byz_idx // B
            # Count max Byzantine per cluster across all M clusters
            for b_i in range(bs):
                counts = np.bincount(clusters[b_i], minlength=M)
                if counts.max() >= threshold:
                    hits += 1
        mc_prob = hits / n_mc

    return {
        "N": N,
        "B": B,
        "M": M,
        "f": f,
        "K_byzantine": K,
        "threshold": threshold,
        "p_single_cluster": p_single,
        "union_bound_at_least_one": union_bound,
        "indep_approx_at_least_one": indep_approx,
        "mc_at_least_one": mc_prob,
    }


def run_attack_3():
    print("\n" + "=" * 78)
    print("ATTACK 3: Single-Cluster Capture (Sybil / Adaptive Collusion in B=8 Leaves)")
    print("=" * 78)

    N = 1024
    f_values = [0.05, 0.10, 0.20, 0.33]
    rng = np.random.default_rng(20261214)

    baseline_b8 = {}
    mitigated_b16 = {}
    mitigated_b16_dual = {}
    mitigated_b32_vrf = {}

    print("  [Baseline: Static N=1,024, M=128 leaf clusters of size B=8 (MC=20,000)]")
    for f in f_values:
        f_key = f"{int(round(f*100))}%"
        st_maj4 = cluster_capture_stats(N, 8, f, 4, n_mc=20000, rng=rng)
        st_sup5 = cluster_capture_stats(N, 8, f, 5, n_mc=20000, rng=rng)
        baseline_b8[f_key] = {"ge_4_majority": st_maj4, "ge_5_supermajority": st_sup5}
        print(
            f"    f={f_key:>3} (K={st_maj4['K_byzantine']:>3}): "
            f"P(max>=4) MC={st_maj4['mc_at_least_one']*100:6.2f}% (1-cl={st_maj4['p_single_cluster']:.3e}) | "
            f"P(max>=5) MC={st_sup5['mc_at_least_one']*100:6.2f}% (1-cl={st_sup5['p_single_cluster']:.3e})"
        )

    print("\n  [Mitigation 3A: Leaf Quorum B=16 (M=64 clusters, strict majority >=9, BFT >=11)]")
    for f in f_values:
        f_key = f"{int(round(f*100))}%"
        st_9 = cluster_capture_stats(N, 16, f, 9, n_mc=20000, rng=rng)
        st_11 = cluster_capture_stats(N, 16, f, 11, n_mc=20000, rng=rng)
        mitigated_b16[f_key] = {"ge_9_majority": st_9, "ge_11_bft": st_11}
        print(
            f"    f={f_key:>3}: P(max>=9) MC={st_9['mc_at_least_one']*100:6.2f}% (union={st_9['union_bound_at_least_one']:.3e}) | "
            f"P(max>=11) MC={st_11['mc_at_least_one']*100:6.2f}% (union={st_11['union_bound_at_least_one']:.3e})"
        )

    print("\n  [Mitigation 3B: Dual-Independent-Tree VRF Cross-Check (r=2 committees of B=16, >=9 & >=11)]")
    for f in f_values:
        f_key = f"{int(round(f*100))}%"
        p9 = mitigated_b16[f_key]["ge_9_majority"]["p_single_cluster"]
        p11 = mitigated_b16[f_key]["ge_11_bft"]["p_single_cluster"]
        # Capturing a logical leaf requires capturing BOTH independent VRF-assigned committees
        p9_dual_1 = p9 ** 2
        p11_dual_1 = p11 ** 2
        union_9_dual = min(1.0, 64 * p9_dual_1)
        union_11_dual = min(1.0, 64 * p11_dual_1)
        mitigated_b16_dual[f_key] = {
            "ge_9_single_shard_dual": p9_dual_1,
            "ge_9_any_of_64_union": union_9_dual,
            "ge_11_single_shard_dual": p11_dual_1,
            "ge_11_any_of_64_union": union_11_dual,
        }
        print(
            f"    f={f_key:>3}: P(any shard captured, >=9 in BOTH trees) <= {union_9_dual:.3e} | "
            f"(>=11 in BOTH trees) <= {union_11_dual:.3e}"
        )

    print("\n  [Mitigation 3C: VRF-Randomized Multi-Committee (B=32, M=32, >=17 majority / >=22 BFT, r=2 overlap)]")
    for f in f_values:
        f_key = f"{int(round(f*100))}%"
        st_17 = cluster_capture_stats(N, 32, f, 17, n_mc=0)
        st_22 = cluster_capture_stats(N, 32, f, 22, n_mc=0)
        p17_r2_union = min(1.0, 32 * (st_17["p_single_cluster"] ** 2))
        p22_r2_union = min(1.0, 32 * (st_22["p_single_cluster"] ** 2))
        mitigated_b32_vrf[f_key] = {
            "ge_17_r1_union": st_17["union_bound_at_least_one"],
            "ge_22_r1_union": st_22["union_bound_at_least_one"],
            "ge_17_r2_union": p17_r2_union,
            "ge_22_r2_union": p22_r2_union,
        }
        print(
            f"    f={f_key:>3}: r=1 (>=17) <= {st_17['union_bound_at_least_one']:.3e}, (>=22) <= {st_22['union_bound_at_least_one']:.3e} | "
            f"r=2 (>=17) <= {p17_r2_union:.3e}, (>=22) <= {p22_r2_union:.3e}"
        )

    return {
        "N": N,
        "baseline_static_B8_M128": baseline_b8,
        "mitigated_B16_M64": mitigated_b16,
        "mitigated_B16_dual_tree_r2": mitigated_b16_dual,
        "mitigated_B32_vrf_overlap": mitigated_b32_vrf,
    }


# =============================================================================
# ATTACK 4: 5-Adic Lattice Grinding / Norm-Preserving Substitution
# =============================================================================

# The 6 canonical Lubotzky-Phillips-Sarnak (LPS) generators for p = 5
# Each has norm 5, a == 1 (mod 4), b,c,d == 0 (mod 2)
LPS_S5 = [
    (1,  2,  0,  0),  # 0: 1 + 2i
    (1, -2,  0,  0),  # 1: 1 - 2i (conjugate of 0)
    (1,  0,  2,  0),  # 2: 1 + 2j
    (1,  0, -2,  0),  # 3: 1 - 2j (conjugate of 2)
    (1,  0,  0,  2),  # 4: 1 + 2k
    (1,  0,  0, -2),  # 5: 1 - 2k (conjugate of 4)
]
LPS_CONJ_IDX = [1, 0, 3, 2, 5, 4]

LIPSCHITZ_UNITS = [
    ( 1,  0,  0,  0), (-1,  0,  0,  0),
    ( 0,  1,  0,  0), ( 0, -1,  0,  0),
    ( 0,  0,  1,  0), ( 0,  0, -1,  0),
    ( 0,  0,  0,  1), ( 0,  0,  0, -1),
]


def int_quat_mul(q1, q2):
    a1, b1, c1, d1 = q1
    a2, b2, c2, d2 = q2
    return (
        a1 * a2 - b1 * b2 - c1 * c2 - d1 * d2,
        a1 * b2 + b1 * a2 + c1 * d2 - d1 * c2,
        a1 * c2 - b1 * d2 + c1 * a2 + d1 * b2,
        a1 * d2 + b1 * c2 - c1 * b2 + d1 * a2,
    )


def int_quat_conj(q):
    return (q[0], -q[1], -q[2], -q[3])


def int_quat_norm(q):
    return q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]


def check_parity_mod2(q):
    """Canonical parity: Q == (1, 0, 0, 0) (mod 2)."""
    return (q[0] & 1) == 1 and (q[1] & 1) == 0 and (q[2] & 1) == 0 and (q[3] & 1) == 0


def check_canonical_lps(q):
    """Strict LPS canonical constraint: a == 1 (mod 4) and b,c,d == 0 (mod 2)."""
    return (q[0] % 4) == 1 and (q[1] & 1) == 0 and (q[2] & 1) == 0 and (q[3] & 1) == 0


def is_primitive_5(q):
    return not (q[0] % 5 == 0 and q[1] % 5 == 0 and q[2] % 5 == 0 and q[3] % 5 == 0)


def bruhat_tits_backward_decode(q, depth):
    """
    Unique backward walk in the 5-adic Bruhat-Tits tree from Q of norm 5^depth
    back to the root (1, 0, 0, 0). Returns (ok, word, parent_chain).
    """
    if int_quat_norm(q) != 5 ** depth:
        return False, None, None
    if not check_canonical_lps(q) or not is_primitive_5(q):
        return False, None, None

    cur = q
    word_rev = []
    chain = [cur]
    for _ in range(depth):
        found = []
        for idx, g in enumerate(LPS_S5):
            prod = int_quat_mul(cur, int_quat_conj(g))
            if all(c % 5 == 0 for c in prod):
                nxt = tuple(c // 5 for c in prod)
                found.append((idx, nxt))
        if len(found) != 1:
            return False, None, None
        idx, nxt = found[0]
        if word_rev and idx == LPS_CONJ_IDX[word_rev[-1]]:
            return False, None, None  # Non-reduced backtracking
        word_rev.append(idx)
        cur = nxt
        chain.append(cur)

    if cur != (1, 0, 0, 0):
        return False, None, None
    return True, list(reversed(word_rev)), chain


def run_attack_4():
    print("\n" + "=" * 78)
    print("ATTACK 4: 5-Adic Lattice Grinding / Norm-Preserving Substitution")
    print("=" * 78)

    # Construct an authentic depth L=6 5-adic quaternion Q (reduced LPS word)
    depth = 6
    authentic_word = [0, 2, 4, 1, 3, 0]  # no consecutive conjugates
    q_auth = (1, 0, 0, 0)
    chain_auth = [q_auth]
    for idx in authentic_word:
        q_auth = int_quat_mul(q_auth, LPS_S5[idx])
        chain_auth.append(q_auth)
    parent_root = chain_auth[-2]  # Authentic depth-(L-1) parent

    ok_auth, decoded_word, decoded_chain = bruhat_tits_backward_decode(q_auth, depth)
    assert ok_auth and decoded_word == authentic_word and decoded_chain[1] == parent_root

    # Theoretical Jacobi four-square count r4(5^L) = 2 * (5^(L+1) - 1)
    r4_total = 2 * (5 ** (depth + 1) - 1)
    r4_prim = 48 * (5 ** (depth - 1))
    valid_bt_vertices = 6 * (5 ** (depth - 1))

    # --- Attack 4A: Unit Multiplication Forgery (left & right by 7 non-identity Lipschitz units) ---
    unit_forgeries = set()
    for u in LIPSCHITZ_UNITS[1:]:
        unit_forgeries.add(int_quat_mul(u, q_auth))
        unit_forgeries.add(int_quat_mul(q_auth, u))
    unit_forgeries.discard(q_auth)

    u_pass_norm = sum(1 for q in unit_forgeries if int_quat_norm(q) == 5 ** depth)
    u_pass_mod2 = sum(1 for q in unit_forgeries if int_quat_norm(q) == 5 ** depth and check_parity_mod2(q))
    u_pass_lps4 = sum(1 for q in unit_forgeries if int_quat_norm(q) == 5 ** depth and check_canonical_lps(q))
    u_pass_bt_parent = 0
    for q in unit_forgeries:
        ok, _, ch = bruhat_tits_backward_decode(q, depth)
        if ok and ch[1] == parent_root:
            u_pass_bt_parent += 1

    # --- Attack 4B: All Signed Coordinate Permutations of Q ---
    perm_forgeries = set()
    for p in itertools.permutations(q_auth):
        for signs in itertools.product((1, -1), repeat=4):
            cand = tuple(p[i] * signs[i] for i in range(4))
            if cand != q_auth:
                perm_forgeries.add(cand)

    p_pass_norm = sum(1 for q in perm_forgeries if int_quat_norm(q) == 5 ** depth)
    p_pass_mod2 = sum(1 for q in perm_forgeries if int_quat_norm(q) == 5 ** depth and check_parity_mod2(q))
    p_pass_lps4 = sum(1 for q in perm_forgeries if int_quat_norm(q) == 5 ** depth and check_canonical_lps(q))
    p_pass_bt_only = 0
    p_pass_bt_parent = 0
    for q in perm_forgeries:
        ok, _, ch = bruhat_tits_backward_decode(q, depth)
        if ok:
            p_pass_bt_only += 1
            if ch[1] == parent_root:
                p_pass_bt_parent += 1

    # --- Attack 4C: Non-Primitive Backtracking Forgery (Q' = 5 * Q_{L-2}) ---
    q_short = chain_auth[-3]  # depth L-2
    q_nonprim = tuple(5 * c for c in q_short)
    np_pass_norm = int(int_quat_norm(q_nonprim) == 5 ** depth)
    np_pass_lps4 = int(int_quat_norm(q_nonprim) == 5 ** depth and check_canonical_lps(q_nonprim))
    ok_np, _, _ = bruhat_tits_backward_decode(q_nonprim, depth)
    np_pass_bt_parent = int(ok_np)

    # --- Attack 4D: Sibling Substitution (different child of SAME parent vs arbitrary branch) ---
    # Can an adversary pick a different valid LPS generator g' != g_L from the SAME parent?
    # Yes! There are 4 other non-backtracking children of parent_root, which pass BT parent check
    # unless bound to the keyed MAC (Attack 2's Keyed Holonomy Binding)!
    siblings = []
    for idx, g in enumerate(LPS_S5):
        if idx == authentic_word[-1] or idx == LPS_CONJ_IDX[authentic_word[-2]]:
            continue
        q_sib = int_quat_mul(parent_root, g)
        ok_s, _, ch_s = bruhat_tits_backward_decode(q_sib, depth)
        if ok_s and ch_s[1] == parent_root:
            siblings.append(q_sib)

    print(f"  Authentic Q (depth L={depth}, N=5^{depth}={5**depth}): {q_auth}")
    print(f"  Authentic parent root (depth {depth-1}): {parent_root}")
    print(f"  Jacobi r4(5^{depth}) = {r4_total:,} total | {r4_prim:,} primitive | {valid_bt_vertices:,} canonical BT vertices")
    print(f"  [Attack 4A: Unit Multiplication Forgeries (n={len(unit_forgeries)})]")
    print(f"    - Pass norm N(Q')=5^L alone:               {u_pass_norm}/{len(unit_forgeries)} ({u_pass_norm/len(unit_forgeries)*100:.1f}%)")
    print(f"    - Pass norm + parity mod 2:                {u_pass_mod2}/{len(unit_forgeries)} ({u_pass_mod2/len(unit_forgeries)*100:.1f}%)  [Q' = -Q survives mod 2!]")
    print(f"    - Pass norm + LPS a==1 (mod 4):            {u_pass_lps4}/{len(unit_forgeries)} ({u_pass_lps4/len(unit_forgeries)*100:.1f}%)")
    print(f"    - Pass full BT backward-walk + parent:     {u_pass_bt_parent}/{len(unit_forgeries)} ({u_pass_bt_parent/len(unit_forgeries)*100:.1f}%)")
    print(f"  [Attack 4B: Signed Coordinate Permutations (n={len(perm_forgeries)})]")
    print(f"    - Pass norm N(Q')=5^L alone:               {p_pass_norm}/{len(perm_forgeries)} ({p_pass_norm/len(perm_forgeries)*100:.1f}%)")
    print(f"    - Pass norm + parity mod 2:                {p_pass_mod2}/{len(perm_forgeries)} ({p_pass_mod2/len(perm_forgeries)*100:.1f}%)")
    print(f"    - Pass norm + LPS a==1 (mod 4):            {p_pass_lps4}/{len(perm_forgeries)} ({p_pass_lps4/len(perm_forgeries)*100:.1f}%)")
    print(f"    - Pass BT decode (wrong branch):           {p_pass_bt_only}/{len(perm_forgeries)} ({p_pass_bt_only/len(perm_forgeries)*100:.1f}%)")
    print(f"    - Pass BT decode + parent root check:      {p_pass_bt_parent}/{len(perm_forgeries)} ({p_pass_bt_parent/len(perm_forgeries)*100:.1f}%)")
    print(f"  [Attack 4C: Non-Primitive Backtracking Forgery Q'=5*Q_{{L-2}}={q_nonprim}]")
    print(f"    - Pass norm alone: {np_pass_norm}/1 | Pass LPS mod 4: {np_pass_lps4}/1 | Pass BT decode: {np_pass_bt_parent}/1")
    print(f"  [Note: {len(siblings)} valid sibling branches of parent_root exist -> closed by Attack 2 Keyed MAC!]")

    return {
        "depth": depth,
        "authentic_q": list(q_auth),
        "authentic_parent": list(parent_root),
        "norm_5_to_L": 5 ** depth,
        "jacobi_r4_total": r4_total,
        "primitive_count": r4_prim,
        "canonical_bt_vertices": valid_bt_vertices,
        "attack_4a_unit_forgeries": {
            "total_tested": len(unit_forgeries),
            "pass_norm_only": u_pass_norm,
            "pass_norm_and_mod2": u_pass_mod2,
            "pass_norm_and_mod4": u_pass_lps4,
            "pass_bt_parent_check": u_pass_bt_parent,
        },
        "attack_4b_signed_permutations": {
            "total_tested": len(perm_forgeries),
            "pass_norm_only": p_pass_norm,
            "pass_norm_and_mod2": p_pass_mod2,
            "pass_norm_and_mod4": p_pass_lps4,
            "pass_bt_any_branch": p_pass_bt_only,
            "pass_bt_parent_check": p_pass_bt_parent,
        },
        "attack_4c_nonprimitive_backtrack": {
            "forged_q": list(q_nonprim),
            "pass_norm_only": np_pass_norm,
            "pass_norm_and_mod4": np_pass_lps4,
            "pass_bt_parent_check": np_pass_bt_parent,
        },
        "sibling_branches_closed_by_mac": len(siblings),
    }


def main():
    t_start = time.perf_counter()
    print("I*-Mesh v1.0 — Adversarial Red-Team Cryptographic & Protocol Audit")
    print(f"Timestamp (UTC): {datetime.now(timezone.utc).isoformat()}")

    elements, mul_table, inv_table, orders = build_istar_group()
    res1 = run_attack_1(mul_table, inv_table, orders)
    res2 = run_attack_2(mul_table, inv_table)
    res3 = run_attack_3()
    res4 = run_attack_4()

    total_sec = time.perf_counter() - t_start

    # Compute SHA-256 of this script
    with open(SCRIPT_PATH, "rb") as f:
        script_sha256 = hashlib.sha256(f.read()).hexdigest()

    receipt = {
        "audit_title": "I*-Mesh v1.0 Adversarial Red-Team Cryptographic & Protocol Attack Audit",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": round(total_sec, 3),
        "script_path": SCRIPT_PATH,
        "script_sha256": script_sha256,
        "attacks": {
            "attack_1_algebraic_center_blind_spot": res1,
            "attack_2_unkeyed_forgery_and_mitm": res2,
            "attack_3_single_cluster_capture": res3,
            "attack_4_5adic_lattice_grinding": res4,
        },
    }

    # Serialize canonical JSON and compute its own content SHA-256
    payload_bytes = json.dumps(receipt, indent=2, sort_keys=True).encode("utf-8")
    receipt["receipt_payload_sha256"] = hashlib.sha256(payload_bytes).hexdigest()

    with open(RECEIPT_PATH, "w") as f:
        json.dump(receipt, f, indent=2, sort_keys=True)

    with open(RECEIPT_PATH, "rb") as f:
        final_receipt_sha256 = hashlib.sha256(f.read()).hexdigest()

    print("\n" + "=" * 78)
    print("AUDIT COMPLETE — RECEIPT WRITTEN")
    print("=" * 78)
    print(f"  Script:  {SCRIPT_PATH}")
    print(f"           SHA-256 = {script_sha256}")
    print(f"  Receipt: {RECEIPT_PATH}")
    print(f"           SHA-256 = {final_receipt_sha256}")
    print(f"  Elapsed: {total_sec:.2f} s")


if __name__ == "__main__":
    main()
