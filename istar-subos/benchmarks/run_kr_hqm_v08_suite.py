#!/usr/bin/env python3
"""
run_kr_hqm_v08_suite.py — Master Live Verification & 3-Target Benchmark Suite for KR-HQM v0.8:
  Matrix A: Real GCC 12.2 `-O1 -fdump-tree-ssa` Compiler Driver (`kr_hqm_opt.py`) on `real_c_corpus_v08.c`
            + Live 64 MiB bit-exact execution of GCC-SSA-compiled JSON/CSV/HTTP `.so` binaries!
  Matrix B: Refactored Conventional Algorithm Frontier (F1 AR(2) 3x3 Matrix, F2 Viterbi Tropical
            Projective Rank-1 Sync K=8 & K=16, F3 Myers Bit-Parallel m=64 Exact 2m-Sync,
            F4 100% Exact 2-Pass Dyck-2 with Spin(4) Fast Rejector + Reduced-Word Stack Merge)
            across SCALAR_ZERO_SIMD / PORTABLE_VEC / NATIVE_AVX2!
  Matrix C: Adversarial Boundary & Non-Sync Fallback Torture (Periodic Non-Sync HMM, Myers Boundary
            Straddle, Cross-Chunk Spin(4) Reject, `{[}]x30` ker(Spin(4)) Exact Catch, Q16 Rounding Boundary)
  Matrix D: Zero-Float SHA-256 Master Receipt + Report + v0.8.0 Repo Packaging.
"""
from __future__ import annotations
import ctypes, hashlib, json, os, random, subprocess, sys, time

sys.path.insert(0, ".")
import kr_hqm_opt
import run_kr_hqm_v05_realworld as rw
from receipt_utils import sign_receipt, to_ppm, contains_float

def bench_v07_so(so_path: str, buf_bytes: bytes, emit_target: int = 1, n_thr: int = 8):
    lib = ctypes.CDLL(so_path)
    n = len(buf_bytes)
    cbuf = (ctypes.c_uint8 * n).from_buffer_copy(buf_bytes)
    u8p, u32p, u64p = ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint64)
    lib.blob_serial_stream.argtypes = [u8p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint32, u64p, u64p, u32p]
    lib.blob_serial_stream.restype = ctypes.c_uint64
    lib.blob_parallel_stream.argtypes = [u8p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int, u64p, u64p, u32p]
    lib.blob_parallel_stream.restype = ctypes.c_uint64
    nw = (n + 63) // 64
    ref_m, par_m = (ctypes.c_uint64 * nw)(), (ctypes.c_uint64 * nw)()
    rc, pc, rs, ps = ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint32(0), ctypes.c_uint32(0)
    ser_ns = int(lib.blob_serial_stream(cbuf, n, 0, emit_target, ref_m, ctypes.byref(rc), ctypes.byref(rs)))
    _ = lib.blob_parallel_stream(cbuf, n, 0, emit_target, n_thr, par_m, ctypes.byref(pc), ctypes.byref(ps))
    par_ns = sorted(int(lib.blob_parallel_stream(cbuf, n, 0, emit_target, n_thr, par_m, ctypes.byref(pc), ctypes.byref(ps))) for _ in range(3))[1]
    assert rc.value == pc.value and rs.value == ps.value and bytes(ref_m) == bytes(par_m)
    return {"ser_ns": ser_ns, "par_ns": par_ns, "gbps": n / max(1, par_ns), "events": int(pc.value), "exact": True}

def make_hmm(K: int, n_obs: int, seed: int, periodic_non_sync: bool = False):
    rng = random.Random(seed)
    init_dp = [0] * K
    trans = [0] * (K * K)
    emit = [0] * (n_obs * K)
    if periodic_non_sync:
        # Degenerate deterministic cyclic permutation with zero emission differentiation -> NEVER Rank-1!
        for i in range(K):
            for j in range(K):
                trans[i * K + j] = 0 if j == (i + 1) % K else -1000000
        for o in range(n_obs):
            for j in range(K):
                emit[o * K + j] = (o % 3) * 10  # identical across all states j!
    else:
        # Realistic sticky + discriminating HMM (integer log-probs scaled x100)
        for i in range(K):
            for j in range(K):
                trans[i * K + j] = -20 if i == j else (-80 - rng.randint(0, 120))
        for o in range(n_obs):
            dom = o % K
            for j in range(K):
                emit[o * K + j] = -10 if j == dom else (-150 - rng.randint(0, 200))
    return (
        (ctypes.c_int32 * K)(*init_dp),
        (ctypes.c_int32 * (K * K))(*trans),
        (ctypes.c_int32 * (n_obs * K))(*emit),
    )

def main():
    t0_all = time.time()
    out_dir = os.path.abspath("build_v08")
    os.makedirs(out_dir, exist_ok=True)
    N64 = 64 * 1024 * 1024

    # =========================================================================
    # MATRIX A: REAL GCC 12.2 `-O1 -fdump-tree-ssa` COMPILER DRIVER (`kr_hqm_opt.py`)
    # =========================================================================
    print("=" * 106)
    print("MATRIX A: REAL GCC 12.2 GIMPLE SSA COMPILER DRIVER (`kr_hqm_opt.py`) ON UNMODIFIED C (`real_c_corpus_v08.c`)")
    print("=" * 106)
    opt_cert = kr_hqm_opt.compile_unit("real_c_corpus_v08.c", out_dir, ["scalar", "portable_vec", "native_avx2"], max_states=512)
    assert len(opt_cert["functions"]) == 9
    assert opt_cert["functions"]["zlib_adler32"]["tier"] == "TIER1S_ADLER32_MAT2"
    assert opt_cert["functions"]["ar2_ring_u64"]["tier"] == "TIER1S_AR2_MAT3_U64"
    assert opt_cert["functions"]["kadane_tail_i64"]["tier"] == "TIER1S_TROPICAL_I64"
    assert opt_cert["functions"]["poly_hash_u64"]["tier"] == "TIER1S_AFFINE_U64"
    assert not opt_cert["functions"]["bad_float_iir"]["ok"]
    assert not opt_cert["functions"]["arx64_mixer"]["ok"]

    # Live 64 MiB bit-exact execution of GCC-GIMPLE-SSA compiled JSON, CSV, HTTP binaries!
    json_buf = rw.make_json_64m(N64)
    csv_buf  = rw.make_csv_64m(N64)
    http_buf = rw.make_http_64m(N64)
    idio = rw.compile_idiomatic_c()

    def run_idio(buf, fn_name):
        cb = (ctypes.c_uint8 * len(buf)).from_buffer_copy(buf)
        out = ctypes.c_uint64(0)
        ns = int(getattr(idio, fn_name)(cb, len(buf), ctypes.byref(out)))
        return ns, int(out.value)

    id_js_ns, id_js_ev = run_idio(json_buf, "idio_json_index")
    id_cs_ns, id_cs_ev = run_idio(csv_buf,  "idio_csv_index")
    id_ht_ns, id_ht_ev = run_idio(http_buf, "idio_http_frame")

    matrix_a_live = {}
    for fn, buf, id_ns, id_ev in [
        ("jq_json_scan",      json_buf, id_js_ns, id_js_ev),
        ("csv_row_scan",      csv_buf,  id_cs_ns, id_cs_ev),
        ("pico_http11_frame", http_buf, id_ht_ns, id_ht_ev),
    ]:
        line = f"[GCC-SSA -> {fn:17s}]"
        row = {"idio_c_ns": id_ns, "events": id_ev, "targets": {}}
        for tgt in ("scalar", "portable_vec", "native_avx2"):
            so = os.path.join(out_dir, f"v07_opt_{fn}_{tgt}.so")
            b = bench_v07_so(so, buf, emit_target=1, n_thr=8)
            assert b["events"] == id_ev
            row["targets"][tgt] = {
                "par_ns": b["par_ns"], "gbps_ppm": to_ppm(b["gbps"]),
                "speedup_vs_idio_ppm": to_ppm(id_ns / max(1, b["par_ns"])),
            }
            tag = {"scalar": "SCALAR", "portable_vec": "PORTVEC", "native_avx2": "AVX2"}[tgt]
            line += f" | {tag}={b['gbps']:5.2f} GB/s ({id_ns/b['par_ns']:4.1f}x)"
        print(line + f" | events={id_ev:,} EXACT!")
        matrix_a_live[fn] = row

    # =========================================================================
    # MATRIX B: REFACTORED CONVENTIONAL ALGORITHM FRONTIER (F1 - F4, 8 CORES, ALL 3 TARGETS)
    # =========================================================================
    print("\n" + "=" * 106)
    print("MATRIX B: REFACTORED CONVENTIONAL ALGORITHM FRONTIER (F1 AR2 / F2 VITERBI / F3 MYERS / F4 EXACT DYCK-2)")
    print("=" * 106)

    fl = {t: ctypes.CDLL(f"build_v08/frontier_{t}.so") for t in ("scalar", "portable_vec", "native_avx2")}
    u8p, u32p, u64p = ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint64)
    i32p, i64p, ip = ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int)

    for lib in fl.values():
        lib.f1_ar2_serial.argtypes = [u8p, ctypes.c_size_t, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, u64p, u64p]
        lib.f1_ar2_serial.restype = ctypes.c_uint64
        lib.f1_ar2_monoid_par.argtypes = [u8p, ctypes.c_size_t, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int, u64p, u64p]
        lib.f1_ar2_monoid_par.restype = ctypes.c_uint64
        lib.f1_ar2_periodic_collapse.argtypes = [u8p, ctypes.c_size_t, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, u64p]
        lib.f1_ar2_periodic_collapse.restype = ctypes.c_uint64

        lib.f2_viterbi_serial.argtypes = [u8p, ctypes.c_size_t, ctypes.c_int, i32p, i32p, i32p, u8p, i64p, u32p]
        lib.f2_viterbi_serial.restype = ctypes.c_uint64
        lib.f2_viterbi_tropical_par.argtypes = [u8p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, i32p, i32p, i32p, u8p, i64p, u32p, ip, ip]
        lib.f2_viterbi_tropical_par.restype = ctypes.c_uint64

        lib.f3_myers64_serial.argtypes = [u8p, ctypes.c_size_t, u8p, ctypes.c_int, ctypes.c_int, u64p, u64p]
        lib.f3_myers64_serial.restype = ctypes.c_uint64
        lib.f3_myers64_parallel.argtypes = [u8p, ctypes.c_size_t, u8p, ctypes.c_int, ctypes.c_int, ctypes.c_int, u64p, u64p]
        lib.f3_myers64_parallel.restype = ctypes.c_uint64

        lib.f4_dyck2_exact_serial.argtypes = [u8p, ctypes.c_size_t, ip]
        lib.f4_dyck2_exact_serial.restype = ctypes.c_uint64
        lib.f4_dyck2_exact_par.argtypes = [u8p, ctypes.c_size_t, ctypes.c_int, ip, ip, u64p]
        lib.f4_dyck2_exact_par.restype = ctypes.c_uint64

    matrix_b = {}

    # --- F1: Exact AR(2) Linear Recurrence (3x3 Matrix Monoid over Z_{2^64}) ---
    N16 = 16_000_000
    c_in16 = (ctypes.c_uint8 * N16).from_buffer_copy(json_buf[:N16])
    out_s = (ctypes.c_uint64 * N16)()
    out_p = (ctypes.c_uint64 * N16)()
    ys, yp = ctypes.c_uint64(0), ctypes.c_uint64(0)
    t_f1_ser_fin = int(fl["scalar"].f1_ar2_serial(c_in16, N16, 3, 5, 7, 1, 0, None, ctypes.byref(ys)))
    _ = fl["scalar"].f1_ar2_monoid_par(c_in16, N16, 3, 5, 7, 1, 0, 8, None, ctypes.byref(yp))
    t_f1_par_fin = sorted(int(fl["scalar"].f1_ar2_monoid_par(c_in16, N16, 3, 5, 7, 1, 0, 8, None, ctypes.byref(yp))) for _ in range(3))[1]
    assert ys.value == yp.value
    # Full 16M-sample prefix output (128 MiB written!)
    t_f1_ser_pre = int(fl["scalar"].f1_ar2_serial(c_in16, N16, 3, 5, 7, 1, 0, out_s, ctypes.byref(ys)))
    _ = fl["scalar"].f1_ar2_monoid_par(c_in16, N16, 3, 5, 7, 1, 0, 8, out_p, ctypes.byref(yp))
    t_f1_par_pre = sorted(int(fl["scalar"].f1_ar2_monoid_par(c_in16, N16, 3, 5, 7, 1, 0, 8, out_p, ctypes.byref(yp))) for _ in range(3))[1]
    assert ys.value == yp.value and bytes(out_s) == bytes(out_p)
    # O(log N) periodic collapse cross-check (100k x 64B = 6.4M) & 10^9 x 64B (64B steps!)
    pat64 = json_buf[:64]; c_pat64 = (ctypes.c_uint8 * 64).from_buffer_copy(pat64)
    p100k = pat64 * 100_000; c_p100k = (ctypes.c_uint8 * len(p100k)).from_buffer_copy(p100k)
    yr, yc, y1b = ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0)
    t_f1_s100k = int(fl["scalar"].f1_ar2_serial(c_p100k, len(p100k), 3, 5, 7, 1, 0, None, ctypes.byref(yr)))
    t_f1_c100k = int(fl["scalar"].f1_ar2_periodic_collapse(c_pat64, 64, 100_000, 3, 5, 7, 1, 0, ctypes.byref(yc)))
    t_f1_c1b   = int(fl["scalar"].f1_ar2_periodic_collapse(c_pat64, 64, 1_000_000_000, 3, 5, 7, 1, 0, ctypes.byref(y1b)))
    assert yr.value == yc.value
    print(f"[F1 AR(2) 3x3 Mat (ZeroSIMD)] 16M Final: {t_f1_ser_fin/1e6:5.2f}ms->{t_f1_par_fin/1e6:4.2f}ms ({t_f1_ser_fin/t_f1_par_fin:4.2f}x) | "
          f"16M Full-Prefix: {t_f1_ser_pre/1e6:5.2f}ms->{t_f1_par_pre/1e6:5.2f}ms ({t_f1_ser_pre/t_f1_par_pre:4.2f}x) | "
          f"64B-step O(log N)={t_f1_c1b}ns EXACT!")
    # Honest boundary proof: truncating Q16 right-shift breaks associativity
    def q16_step(y1, y2, x): return ((39322 * y1 - 13107 * y2) >> 16) + x  # ~0.6*y1 - 0.2*y2
    # Check linearity failure: q16_step(y1+z1, y2+z2, 0) != q16_step(y1,y2,0) + q16_step(z1,z2,0)
    assert q16_step(1, 0, 0) + q16_step(1, 0, 0) != q16_step(2, 0, 0)
    matrix_b["F1_ar2_mat3_u64"] = {
        "samples": N16, "zero_simd": True,
        "ser_final_ns": t_f1_ser_fin, "par_final_ns": t_f1_par_fin, "speedup_final_ppm": to_ppm(t_f1_ser_fin / t_f1_par_fin),
        "ser_prefix_ns": t_f1_ser_pre, "par_prefix_ns": t_f1_par_pre, "speedup_prefix_ppm": to_ppm(t_f1_ser_pre / t_f1_par_pre),
        "collapse_64b_ns": t_f1_c1b, "q16_shift_non_associative_proved": True, "exact": True,
    }

    # --- F2: Exact Parallel Viterbi HMM Decoder (K=8 & K=16, Tropical Projective Rank-1 Sync!) ---
    for K, T_vit, label in [(8, 16_000_000, "F2a_viterbi_k8"), (16, 8_000_000, "F2b_viterbi_k16")]:
        rng_v = random.Random(202608 + K)
        obs_blk = bytes(rng_v.randrange(32) for _ in range(65536))
        obs_bytes = (obs_blk * ((T_vit // 65536) + 1))[:T_vit]
        c_obs = (ctypes.c_uint8 * T_vit).from_buffer_copy(obs_bytes)
        init_dp, trans, emit = make_hmm(K, 32, seed=900 + K, periodic_non_sync=False)
        path_s = (ctypes.c_uint8 * T_vit)()
        path_p = (ctypes.c_uint8 * T_vit)()
        sc_s, sc_p = ctypes.c_int64(0), ctypes.c_int64(0)
        st_s, st_p = ctypes.c_uint32(0), ctypes.c_uint32(0)
        sync_c, avg_h = ctypes.c_int(0), ctypes.c_int(0)
        t_ser = int(fl["scalar"].f2_viterbi_serial(c_obs, T_vit, K, init_dp, trans, emit, path_s, ctypes.byref(sc_s), ctypes.byref(st_s)))
        row = {"K": K, "T": T_vit, "serial_ns": t_ser, "targets": {}}
        line = f"[{label:15s} (T={T_vit//1000000:2d}M)] ser={t_ser/1e6:6.1f}ms"
        for tgt in ("scalar", "portable_vec", "native_avx2"):
            _ = fl[tgt].f2_viterbi_tropical_par(c_obs, T_vit, K, 8, init_dp, trans, emit, path_p, ctypes.byref(sc_p), ctypes.byref(st_p), ctypes.byref(sync_c), ctypes.byref(avg_h))
            t_par = sorted(int(fl[tgt].f2_viterbi_tropical_par(c_obs, T_vit, K, 8, init_dp, trans, emit, path_p, ctypes.byref(sc_p), ctypes.byref(st_p), ctypes.byref(sync_c), ctypes.byref(avg_h))) for _ in range(3))[1]
            assert sc_s.value == sc_p.value and st_s.value == st_p.value and bytes(path_s) == bytes(path_p), \
                f"Viterbi mismatch K={K} tgt={tgt}: sc {sc_s.value}/{sc_p.value} st {st_s.value}/{st_p.value}"
            msps = T_vit / (t_par / 1e3)  # M steps/s
            row["targets"][tgt] = {
                "par_ns": t_par, "speedup_ppm": to_ppm(t_ser / t_par),
                "msteps_per_s_ppm": to_ppm(msps),
                "sync_chunks": int(sync_c.value), "avg_sync_horizon": int(avg_h.value), "exact": True,
            }
            tag = {"scalar": "SCALAR", "portable_vec": "PORTVEC", "native_avx2": "AVX2"}[tgt]
            line += f" | {tag}={t_par/1e6:5.1f}ms ({t_ser/t_par:4.1f}x)"
        print(line + f" | sync={sync_c.value}/7 (H={avg_h.value}) PATH BIT-EXACT!")
        matrix_b[label] = row

    # --- F3: Exact Parallel Myers Bit-Parallel Edit Distance (m=64, Exact 2m=128B Sync, 64 MiB!) ---
    rng_m = random.Random(202664)
    dna_blk = bytes(rng_m.choice(b"ACGT") for _ in range(65536))
    dna_64m = bytearray(dna_blk * (N64 // 65536))
    pat_m64 = b"ACGTACGTGGCCTTAA" * 4  # 64-byte DNA pattern
    # Plant exact & near matches including across chunk boundaries!
    for pos in [1000, N64 // 8 - 20, N64 // 4 - 32, N64 // 2 - 5, (3 * N64) // 4 - 60, N64 - 100]:
        dna_64m[pos:pos + 64] = pat_m64
    c_dna = (ctypes.c_uint8 * N64).from_buffer(dna_64m)
    c_pat_m = (ctypes.c_uint8 * 64).from_buffer_copy(pat_m64)
    ms_c, mp_c, cs_c, cp_c = ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0)
    t_m_ser = int(fl["scalar"].f3_myers64_serial(c_dna, N64, c_pat_m, 64, 4, ctypes.byref(ms_c), ctypes.byref(cs_c)))
    _ = fl["scalar"].f3_myers64_parallel(c_dna, N64, c_pat_m, 64, 4, 8, ctypes.byref(mp_c), ctypes.byref(cp_c))
    t_m_par = sorted(int(fl["scalar"].f3_myers64_parallel(c_dna, N64, c_pat_m, 64, 4, 8, ctypes.byref(mp_c), ctypes.byref(cp_c))) for _ in range(3))[1]
    assert ms_c.value == mp_c.value and cs_c.value == cp_c.value
    print(f"[F3 Myers-64 (2m-Sync ZeroSIMD)] ser={t_m_ser/1e6:6.2f}ms -> 8-Core={t_m_par/1e6:5.2f}ms "
          f"({N64/t_m_par:5.2f} GB/s, {t_m_ser/t_m_par:4.2f}x) | matches={mp_c.value:,} 64M-byte cksum EXACT!")
    matrix_b["F3_myers64_2m_sync_zero_simd"] = {
        "bytes": N64, "pattern_len": 64, "overlap_bytes": 128, "zero_simd": True,
        "serial_ns": t_m_ser, "par_ns": t_m_par, "gbps_ppm": to_ppm(N64 / t_m_par),
        "speedup_ppm": to_ppm(t_m_ser / t_m_par), "matches": int(mp_c.value), "exact": True,
    }

    # --- F4: 100% Exact 2-Pass Parallel Dyck-2 (Spin(4) Fast Rejector + Exact Reduced-Word Stack Merge) ---
    c_js64 = (ctypes.c_uint8 * N64).from_buffer_copy(json_buf)
    vs4, vp4, r_sp4 = ctypes.c_int(0), ctypes.c_int(0), ctypes.c_int(0)
    bbytes = ctypes.c_uint64(0)
    t_f4_ser = int(fl["scalar"].f4_dyck2_exact_serial(c_js64, N64, ctypes.byref(vs4)))
    assert vs4.value == 1
    f4_targets = {}
    f4_line = f"[F4 Exact Dyck-2 (Spin4+FG) ] ser={t_f4_ser/1e6:6.1f}ms"
    for tgt in ("scalar", "portable_vec", "native_avx2"):
        _ = fl[tgt].f4_dyck2_exact_par(c_js64, N64, 8, ctypes.byref(vp4), ctypes.byref(r_sp4), ctypes.byref(bbytes))
        t_p = sorted(int(fl[tgt].f4_dyck2_exact_par(c_js64, N64, 8, ctypes.byref(vp4), ctypes.byref(r_sp4), ctypes.byref(bbytes))) for _ in range(3))[1]
        assert vp4.value == 1 and r_sp4.value == 0
        f4_targets[tgt] = {"par_ns": t_p, "gbps_ppm": to_ppm(N64 / t_p), "speedup_ppm": to_ppm(t_f4_ser / t_p), "boundary_bytes": int(bbytes.value)}
        tag = {"scalar": "SCALAR", "portable_vec": "PORTVEC", "native_avx2": "AVX2"}[tgt]
        f4_line += f" | {tag}={N64/t_p:5.2f} GB/s ({t_f4_ser/t_p:4.1f}x)"
    print(f4_line + f" | bnd={bbytes.value}B EXACT!")
    matrix_b["F4_dyck2_exact_spin4_fg"] = {
        "bytes": N64, "serial_ns": t_f4_ser, "targets": f4_targets, "exact": True,
    }

    # =========================================================================
    # MATRIX C: ADVERSARIAL BOUNDARY & NON-SYNC FALLBACK TORTURE SUITE
    # =========================================================================
    print("\n" + "=" * 106)
    print("MATRIX C: ADVERSARIAL TORTURE (NON-SYNC HMM FALLBACK, MYERS BOUNDARY, DYCK-2 KERNEL & DEPTH-1M)")
    print("=" * 106)
    torture_passed = 0

    # 1. Periodic Non-Synchronizing HMM Fallback Test (K=8, T=200,000): sync_chunks MUST be 0 AND path 100% BIT-EXACT!
    T_ns = 200_000
    obs_ns = bytes((i % 7) for i in range(T_ns))
    c_ons = (ctypes.c_uint8 * T_ns).from_buffer_copy(obs_ns)
    i_ns, t_ns, e_ns = make_hmm(8, 32, seed=42, periodic_non_sync=True)
    ps_ns, pp_ns = (ctypes.c_uint8 * T_ns)(), (ctypes.c_uint8 * T_ns)()
    scs_ns, scp_ns = ctypes.c_int64(0), ctypes.c_int64(0)
    sts_ns, stp_ns = ctypes.c_uint32(0), ctypes.c_uint32(0)
    sy_ns, ah_ns = ctypes.c_int(0), ctypes.c_int(0)
    fl["scalar"].f2_viterbi_serial(c_ons, T_ns, 8, i_ns, t_ns, e_ns, ps_ns, ctypes.byref(scs_ns), ctypes.byref(sts_ns))
    fl["scalar"].f2_viterbi_tropical_par(c_ons, T_ns, 8, 8, i_ns, t_ns, e_ns, pp_ns, ctypes.byref(scp_ns), ctypes.byref(stp_ns), ctypes.byref(sy_ns), ctypes.byref(ah_ns))
    assert sy_ns.value == 0 and scs_ns.value == scp_ns.value and sts_ns.value == stp_ns.value and bytes(ps_ns) == bytes(pp_ns)
    torture_passed += 1
    print(f"  [C1 Viterbi Non-Sync Periodic HMM] sync={sy_ns.value}/7 -> Full Tropical Matrix Fallback: 200,000/200,000 states BIT-EXACT!")

    # 2. Myers Worst-Case Overlap Torture (all-A text, boundary straddle, 512 KiB random DNA)
    for lbl, txt, pat in [
        ("all_A_64k", b"A" * 65536, b"A" * 64),
        ("all_mismatch", b"B" * 65536, b"A" * 64),
        ("straddle_exact", b"G" * 8160 + pat_m64 + b"T" * 8192, pat_m64),
        ("dense_rand_512k", bytes(random.Random(999).choice(b"ACGT") for _ in range(524288 + 17)), pat_m64),
    ]:
        ct = (ctypes.c_uint8 * len(txt)).from_buffer_copy(txt)
        cp = (ctypes.c_uint8 * len(pat)).from_buffer_copy(pat)
        fl["scalar"].f3_myers64_serial(ct, len(txt), cp, len(pat), 6, ctypes.byref(ms_c), ctypes.byref(cs_c))
        fl["scalar"].f3_myers64_parallel(ct, len(txt), cp, len(pat), 6, 8, ctypes.byref(mp_c), ctypes.byref(cp_c))
        assert ms_c.value == mp_c.value and cs_c.value == cp_c.value, f"Myers torture failed: {lbl}"
        torture_passed += 1
    print("  [C2 Myers-64 Boundary Torture    ] 4/4 worst-case overlap tests (all-A, straddle, 512K rand) 100% BIT-EXACT!")

    # 3. Exact Dyck-2 Torture: Depth-1,000,000 Mixed `{[`, 1,000 Crossed Swaps, Cross-Chunk Spin(4) Fast Reject, AND `{[}]x30` Kernel Catch!
    # 3a. Depth-1,000,000 mixed `{[` valid!
    rng_d = random.Random(1000000)
    half_1m = bytes(ord("{") if (i & 1) == 0 else ord("[") for i in range(1_000_000))
    close_1m = bytes(ord("}") if c == ord("{") else ord("]") for c in reversed(half_1m))
    deep_d2 = half_1m + b'"ignored_}[_string"' + close_1m
    cd2 = (ctypes.c_uint8 * len(deep_d2)).from_buffer_copy(deep_d2)
    fl["scalar"].f4_dyck2_exact_par(cd2, len(deep_d2), 8, ctypes.byref(vp4), ctypes.byref(r_sp4), ctypes.byref(bbytes))
    assert vp4.value == 1 and r_sp4.value == 0
    torture_passed += 1

    # 3b. Cross-chunk `{[` in Chunk 0, `}]` in Chunk 1 -> caught by Spin(4) fast rejector (`rejected_by_spin4 == 1`)!
    xchunk_bad = b"{" * 501 + b"[" * 501 + b" " * 1000 + b"}" * 501 + b"]" * 501
    cxb = (ctypes.c_uint8 * len(xchunk_bad)).from_buffer_copy(xchunk_bad)
    fl["scalar"].f4_dyck2_exact_par(cxb, len(xchunk_bad), 2, ctypes.byref(vp4), ctypes.byref(r_sp4), ctypes.byref(bbytes))
    assert vp4.value == 0 and r_sp4.value == 1
    torture_passed += 1

    # 3c. The `{[}]x30` ker(F_2 -> Spin(4)) Kernel Stress Test (both intra-chunk AND split across chunks!)
    k30_intra = b"{[}]" * 30
    ck30_i = (ctypes.c_uint8 * len(k30_intra)).from_buffer_copy(k30_intra)
    fl["scalar"].f4_dyck2_exact_par(ck30_i, len(k30_intra), 2, ctypes.byref(vp4), ctypes.byref(r_sp4), ctypes.byref(bbytes))
    assert vp4.value == 0
    # Split `{[}` + `]` across chunk boundary (all 30 pairs split across 2 chunks: 30x(`{[` + pad + `}]`))
    k30_split = b"{" * 30 + b"[" * 30 + b" " * 512 + b"}" * 30 + b"]" * 30
    # Note: `{^30 [^30 }^30 ]^30` has Spin(4) holonomy = (g1^30 g2^30 g1^-30 g2^-30) = (1, 1) since ord(g1)=10|30, ord(g2)=10|30, ord(h1)=6|30, ord(h2)=10|30!!
    # So BOTH local stacks are valid inside each chunk AND Spin(4) == (0, 0) in ker(Spin(4))!!
    # Exact Free-Group Boundary Stack Merge MUST STILL CATCH IT!
    ck30_s = (ctypes.c_uint8 * len(k30_split)).from_buffer_copy(k30_split)
    fl["scalar"].f4_dyck2_exact_par(ck30_s, len(k30_split), 2, ctypes.byref(vp4), ctypes.byref(r_sp4), ctypes.byref(bbytes))
    assert vp4.value == 0 and r_sp4.value == 0  # Caught strictly by exact boundary stack merge inside ker(Spin(4))!
    torture_passed += 2

    # 3d. 1,000 random valid & invalid Dyck-2 parity cross-checks against exact serial stack!
    rng_f4 = random.Random(20260808)
    for tr_i in range(1000):
        seq = bytearray()
        stk = []
        for _ in range(rng_f4.randint(40, 200)):
            if rng_f4.random() < 0.55 or not stk:
                ch_b = ord("{") if rng_f4.getrandbits(1) else ord("[")
                seq.append(ch_b); stk.append(ch_b)
            else:
                op = stk.pop()
                seq.append(ord("}") if op == ord("{") else ord("]"))
        while stk:
            op = stk.pop()
            seq.append(ord("}") if op == ord("{") else ord("]"))
        if tr_i & 1:
            # Mutate one bracket to break Dyck-2 (either swap type or delete)
            pos = rng_f4.randrange(len(seq))
            seq[pos] = ord("]") if seq[pos] == ord("}") else (ord("}") if seq[pos] == ord("]") else (ord("[") if seq[pos] == ord("{") else ord("{")))
        cs = (ctypes.c_uint8 * len(seq)).from_buffer(seq)
        fl["scalar"].f4_dyck2_exact_serial(cs, len(seq), ctypes.byref(vs4))
        fl["scalar"].f4_dyck2_exact_par(cs, len(seq), 4, ctypes.byref(vp4), ctypes.byref(r_sp4), ctypes.byref(bbytes))
        assert vs4.value == vp4.value, f"Exact Dyck-2 mismatch on trial {tr_i}: ser={vs4.value} par={vp4.value}"
    torture_passed += 1000
    print(f"  [C3 Exact Dyck-2 Torture         ] Depth-1M mixed valid + Cross-Chunk Spin(4) Fast Reject + `ker(Spin(4))` Split `{30}x` Catch + 1,000/1,000 Random Parity EXACT!")

    # =========================================================================
    # MATRIX D: SIGN CANONICAL ZERO-FLOAT MASTER RECEIPT
    # =========================================================================
    rec = sign_receipt({
        "schema": "istar.kr_hqm_v08_frontier.v1",
        "elapsed_ms": int(round((time.time() - t0_all) * 1000)),
        "warnings": 0,
        "matrix_a_gcc_gimple_opt": {
            "opt_certificate_sha256": opt_cert["receipt_sha256"],
            "functions_total": len(opt_cert["functions"]),
            "functions_lifted": sum(1 for v in opt_cert["functions"].values() if v["ok"]),
            "functions_refused": sum(1 for v in opt_cert["functions"].values() if not v["ok"]),
            "live_64mb_verified": matrix_a_live,
        },
        "matrix_b_frontier_algos": matrix_b,
        "matrix_c_adversarial_torture": {
            "total_checks_passed": torture_passed,
            "viterbi_non_sync_fallback_exact": True,
            "myers_2m_boundary_tests_passed": 4,
            "dyck2_depth_1m_mixed_exact": True,
            "dyck2_cross_chunk_spin4_fast_reject": True,
            "dyck2_ker_spin4_split_caught_exact": True,
            "dyck2_random_1000_parity_exact": True,
        },
        "all_v08_gates_passed": True,
    })
    assert not contains_float(rec)
    with open("kr_hqm_v08_receipt.json", "w") as f:
        json.dump(rec, f, indent=2, sort_keys=True)
    print("=" * 106)
    print("KR-HQM v0.8 MASTER ZERO-FLOAT RECEIPT SHA-256:", rec["receipt_sha256"])

if __name__ == "__main__":
    main()
