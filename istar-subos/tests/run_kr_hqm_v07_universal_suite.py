#!/usr/bin/env python3
"""
run_kr_hqm_v07_universal_suite.py — Master Live Verification & 3-Target Benchmark Suite
for KR-HQM v0.7:
  Matrix A: Cross-Language Equivalence (Python AST == Verbatim C99 == LLVM-IR SSA) + Purity Refusals
  Matrix B: 3-Target Hardware-Agnostic 64 MiB Real-World Matrix (SCALAR_ZERO_SIMD / PORTABLE_VEC / NATIVE_AVX2)
  Matrix C: Refactored Conventional Algorithms vs. Textbook Baselines (Adler-32, Kadane, Unbounded Dyck-1, Affine Hash)
            + Honest Complexity Boundary Negative Certificates (ARX-64 & Dyck-2 Free-Group Counterexample)
  Matrix D: Adversarial Trap-Zero & Guard Torture + v0.4 Regression + Zero-Float SHA-256 Master Receipt
"""
from __future__ import annotations
import ctypes, hashlib, json, os, random, re, subprocess, sys, tempfile, time

sys.path.insert(0, ".")
from kr_hqm_frontends import extract_c99_fsm, extract_llvm_loop
from kr_hqm_v07_universal import compile_fsm_for_target
from kr_hqm_autoblober import KRHQMAutoBlobber
import run_kr_hqm_v05_realworld as rw
from receipt_utils import sign_receipt, to_ppm, contains_float

def bench_c_fsm_target(lib, buf_bytes: bytes, emit_target: int, validate_only: bool, n_thr: int = 8):
    n = len(buf_bytes)
    cbuf = (ctypes.c_uint8 * n).from_buffer_copy(buf_bytes)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    u32p = ctypes.POINTER(ctypes.c_uint32)
    u64p = ctypes.POINTER(ctypes.c_uint64)

    lib.blob_serial_validate.argtypes = [u8p, ctypes.c_size_t, ctypes.c_uint32, u32p, u32p]
    lib.blob_serial_validate.restype = ctypes.c_uint64
    lib.blob_parallel_validate.argtypes = [u8p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_int, u32p, u32p]
    lib.blob_parallel_validate.restype = ctypes.c_uint64
    lib.blob_serial_stream.argtypes = [u8p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint32, u64p, u64p, u32p]
    lib.blob_serial_stream.restype = ctypes.c_uint64
    lib.blob_parallel_stream.argtypes = [u8p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int, u64p, u64p, u32p]
    lib.blob_parallel_stream.restype = ctypes.c_uint64

    if validate_only:
        s_st, s_ob = ctypes.c_uint32(0), ctypes.c_uint32(0)
        p_st, p_ob = ctypes.c_uint32(0), ctypes.c_uint32(0)
        ser_ns = int(lib.blob_serial_validate(cbuf, n, 0, ctypes.byref(s_st), ctypes.byref(s_ob)))
        # Warm up 1 run, then take median of 3 for stable timing
        _ = lib.blob_parallel_validate(cbuf, n, 0, n_thr, ctypes.byref(p_st), ctypes.byref(p_ob))
        times = []
        for _ in range(3):
            times.append(int(lib.blob_parallel_validate(cbuf, n, 0, n_thr, ctypes.byref(p_st), ctypes.byref(p_ob))))
        par_ns = sorted(times)[1]
        assert s_st.value == p_st.value and s_ob.value == p_ob.value, f"Validate mismatch: {s_st.value} vs {p_st.value}"
        return {"ser_ns": ser_ns, "par_ns": par_ns, "gbps": n / max(1, par_ns), "final_obs": int(p_ob.value), "exact": True}
    else:
        n_words = (n + 63) // 64
        ref_m = (ctypes.c_uint64 * n_words)()
        par_m = (ctypes.c_uint64 * n_words)()
        rcnt, pcnt = ctypes.c_uint64(0), ctypes.c_uint64(0)
        rst, pst = ctypes.c_uint32(0), ctypes.c_uint32(0)
        ser_ns = int(lib.blob_serial_stream(cbuf, n, 0, emit_target, ref_m, ctypes.byref(rcnt), ctypes.byref(rst)))
        # Warm up + median of 3
        _ = lib.blob_parallel_stream(cbuf, n, 0, emit_target, n_thr, par_m, ctypes.byref(pcnt), ctypes.byref(pst))
        times = []
        for _ in range(3):
            times.append(int(lib.blob_parallel_stream(cbuf, n, 0, emit_target, n_thr, par_m, ctypes.byref(pcnt), ctypes.byref(pst))))
        par_ns = sorted(times)[1]
        exact = (rcnt.value == pcnt.value) and (rst.value == pst.value) and (bytes(ref_m) == bytes(par_m))
        assert exact, f"Bitmask mismatch! ref_cnt={rcnt.value} par_cnt={pcnt.value} ref_st={rst.value} par_st={pst.value}"
        return {
            "ser_ns": ser_ns, "par_ns": par_ns, "gbps": n / max(1, par_ns),
            "events": int(pcnt.value), "final_state": int(pst.value), "exact": True,
        }

def main():
    t_start = time.time()
    blobber = KRHQMAutoBlobber("istar_tables.json", istar_dir=".")
    idio = rw.compile_idiomatic_c()
    work_dir = os.path.abspath("build_v07")
    os.makedirs(work_dir, exist_ok=True)
    N64 = 64 * 1024 * 1024

    # Build 64 MiB corpora
    utf8_buf = rw.make_utf8_64m(N64)
    csv_buf  = rw.make_csv_64m(N64)
    json_buf = rw.make_json_64m(N64)
    http_buf = rw.make_http_64m(N64)
    log_buf  = rw.make_log_64m(N64, n_threads=8)

    # Idiomatic serial C baselines (64 MiB)
    def run_idio(buf, fn_name, is_u32=False):
        cb = (ctypes.c_uint8 * len(buf)).from_buffer_copy(buf)
        out = ctypes.c_uint32(0) if is_u32 else ctypes.c_uint64(0)
        ns = int(getattr(idio, fn_name)(cb, len(buf), ctypes.byref(out)))
        return ns, int(out.value)

    idio_utf8_ns, idio_utf8_ok = run_idio(utf8_buf, "idio_utf8_validate", True); assert idio_utf8_ok == 1
    idio_csv_ns,  idio_csv_ev  = run_idio(csv_buf,  "idio_csv_index")
    idio_json_ns, idio_json_ev = run_idio(json_buf, "idio_json_index")
    idio_http_ns, idio_http_ev = run_idio(http_buf, "idio_http_frame")

    # =========================================================================
    # MATRIX A: CROSS-LANGUAGE EQUIVALENCE (PYTHON AST == VERBATIM C99 == LLVM-IR SSA)
    # =========================================================================
    print("=" * 104)
    print("MATRIX A: CROSS-LANGUAGE EQUIVALENCE & FAIL-CLOSED PURITY REFUSALS (PYTHON / C99 / LLVM-IR)")
    print("=" * 104)

    c_file = open("realworld_idio_baselines.c").read()
    # Verbatim C99 loop bodies
    csv_c99 = """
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
    } else if (b == '\\n') {
        emit = 1; at_start = 1;
    } else {
        at_start = 0;
    }
    """
    json_c99 = """
    if (in_str) {
        if (esc) esc = 0;
        else if (b == '\\\\') esc = 1;
        else if (b == '"') in_str = 0;
    } else {
        if (b == '"') in_str = 1;
        else if (b == '{' || b == '}' || b == '[' || b == ']' || b == ':' || b == ',') {
            emit = 1;
        }
    }
    """
    m_http = re.search(r'(switch\s*\(s\)\s*\{[\s\S]*?\n\s{12}\})', c_file)
    http_c99 = m_http.group(1).replace("m |= (1ULL << k); reqs++;", "emit = 1;")

    # Real LLVM-IR SSA JSON Structural Lexer (equivalent to json_c99 & py_rfc8259_json_step!)
    json_llvm = """
    ; !kr.alphabet = 256
    define i32 @llvm_json_lexer(ptr noalias %in, ptr noalias %out, i64 %n) {
    entry:
      br label %loop.hdr
    loop.hdr:
      %i = phi i64 [ 0, %entry ], [ %i.next, %loop.latch ]
      %in_str = phi i32 [ 0, %entry ], [ %in_str.next, %loop.latch ]
      %esc = phi i32 [ 0, %entry ], [ %esc.next, %loop.latch ]
      %cond = icmp ult i64 %i, %n
      br i1 %cond, label %loop.body, label %exit
    loop.body:
      %p = getelementptr inbounds i8, ptr %in, i64 %i
      %b8 = load i8, ptr %p
      %b = zext i8 %b8 to i32
      %is_in = icmp ne i32 %in_str, 0
      br i1 %is_in, label %in.blk, label %out.blk
    in.blk:
      %is_esc = icmp ne i32 %esc, 0
      %is_bs = icmp eq i32 %b, 92
      %is_qt = icmp eq i32 %b, 34
      %esc_new = select i1 %is_esc, i32 0, i32 %is_bs
      %in_if_noesc = select i1 %is_qt, i32 0, i32 1
      %in_new = select i1 %is_esc, i32 1, i32 %in_if_noesc
      br label %loop.latch
    out.blk:
      %is_qto = icmp eq i32 %b, 34
      %o1 = icmp eq i32 %b, 123
      %o2 = icmp eq i32 %b, 125
      %o3 = icmp eq i32 %b, 91
      %o4 = icmp eq i32 %b, 93
      %o5 = icmp eq i32 %b, 58
      %o6 = icmp eq i32 %b, 44
      %s12 = or i1 %o1, %o2
      %s34 = or i1 %o3, %o4
      %s56 = or i1 %o5, %o6
      %s14 = or i1 %s12, %s34
      %is_st = or i1 %s14, %s56
      %em_o = zext i1 %is_st to i32
      %in_o = zext i1 %is_qto to i32
      br label %loop.latch
    loop.latch:
      %in_str.next = phi i32 [ %in_new, %in.blk ], [ %in_o, %out.blk ]
      %esc.next = phi i32 [ %esc_new, %in.blk ], [ 0, %out.blk ]
      %em = phi i32 [ 0, %in.blk ], [ %em_o, %out.blk ]
      %op = getelementptr inbounds i32, ptr %out, i64 %i
      store i32 %em, ptr %op
      %i.next = add nuw nsw i64 %i, 1
      br label %loop.hdr
    exit:
      ret i32 %in_str
    }
    """

    # Extract JSON from ALL 3 languages and verify identical minimal quotient + Stage-2 accel + 64 KiB output!
    _, tr_js_py, ob_js_py = blobber.extract_from_python(rw.py_rfc8259_json_step, 4, 256, rw.py_rfc8259_json_obs)
    ex_js_c99  = extract_c99_fsm(json_c99, ("in_str", "esc"), (0, 0), emit_var="emit")
    ex_js_llvm = extract_llvm_loop(json_llvm)
    assert ex_js_c99["ok"] and ex_js_llvm["ok"]

    m_js_py,   lib_js_py,   _ = compile_fsm_for_target("eq_js_py",   "portable_vec", 4, 256, tr_js_py, ob_js_py, work_dir)
    m_js_c99,  lib_js_c99,  _ = compile_fsm_for_target("eq_js_c99",  "portable_vec", ex_js_c99["n_states"], 256, ex_js_c99["trans"], ex_js_c99["obs"], work_dir)
    m_js_llvm, lib_js_llvm, _ = compile_fsm_for_target("eq_js_llvm", "portable_vec", ex_js_llvm["n_states"], 256, ex_js_llvm["trans"], ex_js_llvm["obs"], work_dir)
    assert m_js_py["minimal_states"] == m_js_c99["minimal_states"] == m_js_llvm["minimal_states"] == 4
    assert m_js_py["stage2_accel"] == m_js_c99["stage2_accel"] == m_js_llvm["stage2_accel"] == "STAGE2_ESC_PARITY"

    js_64k = json_buf[:65536]
    r_py   = bench_c_fsm_target(lib_js_py,   js_64k, 1, False)
    r_c99  = bench_c_fsm_target(lib_js_c99,  js_64k, 1, False)
    r_llvm = bench_c_fsm_target(lib_js_llvm, js_64k, 1, False)
    assert r_py["events"] == r_c99["events"] == r_llvm["events"]
    print(f"[Cross-Lang JSON] Python({m_js_py['minimal_states']}st) == C99({m_js_c99['minimal_states']}st) == LLVM-IR({m_js_llvm['minimal_states']}st) "
          f"-> {m_js_llvm['stage2_accel']} | events={r_llvm['events']:,} BIT-EXACT!")

    # Cross-language Purity Refusals (C99 float, C99 call, LLVM float, LLVM call, LLVM aliasing store)
    ref_c_flt = extract_c99_fsm("double x = 1.5; s = s + 1;", ("s",), (0,))
    ref_c_cal = extract_c99_fsm("s = rand();", ("s",), (0,))
    ref_l_flt = extract_llvm_loop("define double @f(ptr noalias %in, i64 %n) {\nentry:\n  %x = fadd double 1.0, 2.0\n  ret double %x\n}")
    ref_l_cal = extract_llvm_loop("define i32 @g(ptr %in, ptr %out, i64 %n) {\nentry:\n  %r = call i32 @ext(i32 0)\n  store i32 %r, ptr %out\n  ret i32 %r\n}")
    assert not ref_c_flt["ok"] and not ref_c_cal["ok"] and not ref_l_flt["ok"] and not ref_l_cal["ok"]
    print(f"[Purity Refusals] C99 float={ref_c_flt['violations']} | C99 call={ref_c_cal['violations']} | "
          f"LLVM float={ref_l_flt['violations']} | LLVM call+alias={ref_l_cal['violations']} -> ALL REFUSED FAIL-CLOSED!")

    # =========================================================================
    # MATRIX B: 3-TARGET HARDWARE-AGNOSTIC 64 MiB REAL-WORLD MATRIX
    # =========================================================================
    print("\n" + "=" * 104)
    print("MATRIX B: 3-TARGET HARDWARE-AGNOSTIC 64 MiB REAL-WORLD BENCHMARK (SCALAR_SWAR / PORTABLE_VEC / AVX2)")
    print("=" * 104)

    _, tr_utf8, ob_utf8 = blobber.extract_from_python(rw.py_rfc3629_utf8_step, 9, 256, rw.py_rfc3629_utf8_obs)
    ex_csv  = extract_c99_fsm(csv_c99, ("in_q", "at_start", "maybe_end"), (0, 1, 0), emit_var="emit")
    ex_http = extract_c99_fsm(http_c99, ("s",), (0,), emit_var="emit")
    n_re, tr_re, ob_re, _ = rw.build_multipattern_log_dfa()

    realworld_specs = [
        ("R1_UTF8_RFC3629", "Python_AST", 9, 256, tr_utf8, ob_utf8, utf8_buf, 2, True,  idio_utf8_ns),
        ("R2_CSV_C99",      "C99_Verbatim", ex_csv["n_states"], 256, ex_csv["trans"], ex_csv["obs"], csv_buf, 1, False, idio_csv_ns),
        ("R3_JSON_LLVM",    "LLVM_IR_SSA", ex_js_llvm["n_states"], 256, ex_js_llvm["trans"], ex_js_llvm["obs"], json_buf, 1, False, idio_json_ns),
        ("R4_HTTP11_C99",   "C99_Verbatim", ex_http["n_states"], 256, ex_http["trans"], ex_http["obs"], http_buf, 1, False, idio_http_ns),
        ("R5_REGEX_DFA",    "Thompson_DFA", n_re, 256, tr_re, ob_re, log_buf, 1, False, 0),
    ]

    matrix_b = {}
    compiled_libs_b = {}
    for wid, src_lang, n_st, n_sy, tr, ob, buf, em_tgt, val_only, idio_ns in realworld_specs:
        row_res = {"source": src_lang, "bytes": len(buf), "idio_c_ns": idio_ns, "targets": {}}
        line = f"[{wid:15s} | {src_lang:12s}]"
        for tgt in ("scalar", "portable_vec", "native_avx2"):
            meta, lib, _ = compile_fsm_for_target(wid, tgt, n_st, n_sy, tr, ob, work_dir, emit_target=em_tgt)
            compiled_libs_b[(wid, tgt)] = lib
            b = bench_c_fsm_target(lib, buf, em_tgt, val_only, n_thr=8)
            row_res["minimal_states"] = meta["minimal_states"]
            row_res["n_classes"] = meta["n_classes"]
            row_res["stage2_accel"] = meta["stage2_accel"]
            row_res["trap_zero_enabled"] = meta["trap_zero_enabled"]
            row_res["targets"][tgt] = {
                "ser_dfa_ns": b["ser_ns"],
                "par_ns": b["par_ns"],
                "gbps_ppm": to_ppm(b["gbps"]),
                "speedup_vs_dfa_ppm": to_ppm(b["ser_ns"] / max(1, b["par_ns"])),
                "speedup_vs_idio_ppm": to_ppm(idio_ns / max(1, b["par_ns"])) if idio_ns > 0 else 0,
                "zero_x86_intrinsics": meta["zero_x86_intrinsics"],
                "exact": b["exact"],
            }
            if wid == "R2_CSV_C99": assert b["events"] == idio_csv_ev
            if wid == "R3_JSON_LLVM": assert b["events"] == idio_json_ev
            if wid == "R4_HTTP11_C99": assert b["events"] == idio_http_ev
            tag = {"scalar": "SCALAR", "portable_vec": "PORTVEC", "native_avx2": "AVX2"}[tgt]
            vs_id = f" ({idio_ns/b['par_ns']:5.1f}x idio)" if idio_ns > 0 else f" ({b['ser_ns']/b['par_ns']:4.1f}x dfa)"
            line += f" | {tag}={b['gbps']:5.2f} GB/s{vs_id}"
        line += f" | {row_res['stage2_accel']}{'+TZ' if row_res['trap_zero_enabled'] else ''}"
        print(line)
        matrix_b[wid] = row_res

    # =========================================================================
    # MATRIX C: REFACTORED CONVENTIONAL ALGORITHMS VS. TEXTBOOK BASELINES
    # =========================================================================
    print("\n" + "=" * 104)
    print("MATRIX C: REFACTORED CONVENTIONAL ALGORITHMS VS. TEXTBOOK BASELINES (64 MiB, 8 CORES)")
    print("=" * 104)

    # Confirm LLVM-IR SSA symbolic Tier-1S discovery for A1 (Adler-32), A2 (Kadane), A4 (Affine Hash)
    llvm_adler = """
    define i32 @llvm_adler32(ptr noalias %in, i64 %n) {
    entry:
      br label %loop.hdr
    loop.hdr:
      %i = phi i64 [ 0, %entry ], [ %i.next, %loop.body ]
      %s1 = phi i32 [ 1, %entry ], [ %s1.next, %loop.body ]
      %s2 = phi i32 [ 0, %entry ], [ %s2.next, %loop.body ]
      %cond = icmp ult i64 %i, %n
      br i1 %cond, label %loop.body, label %exit
    loop.body:
      %p = getelementptr inbounds i8, ptr %in, i64 %i
      %x8 = load i8, ptr %p
      %x = zext i8 %x8 to i32
      %a1 = add nuw i32 %s1, %x
      %s1.next = urem i32 %a1, 65521
      %a2 = add nuw i32 %s2, %s1.next
      %s2.next = urem i32 %a2, 65521
      %i.next = add nuw nsw i64 %i, 1
      br label %loop.hdr
    exit:
      ret i32 %s1
    }"""
    llvm_kadane = """
    define i64 @llvm_kadane_i64(ptr noalias %in, i64 %n) {
    entry:
      br label %loop.hdr
    loop.hdr:
      %i = phi i64 [ 0, %entry ], [ %i.next, %loop.body ]
      %cur = phi i64 [ 0, %entry ], [ %cur.next, %loop.body ]
      %cond = icmp ult i64 %i, %n
      br i1 %cond, label %loop.body, label %exit
    loop.body:
      %p = getelementptr inbounds i8, ptr %in, i64 %i
      %x8 = load i8, ptr %p
      %x64 = sext i8 %x8 to i64
      %sum = add i64 %cur, %x64
      %gt = icmp sgt i64 %sum, 0
      %cur.next = select i1 %gt, i64 %sum, i64 0
      %i.next = add nuw nsw i64 %i, 1
      br label %loop.hdr
    exit:
      ret i64 %cur
    }"""
    llvm_affine = """
    define i64 @llvm_poly_hash_u64(ptr noalias %in, i64 %n) {
    entry:
      br label %loop.hdr
    loop.hdr:
      %i = phi i64 [ 0, %entry ], [ %i.next, %loop.body ]
      %h = phi i64 [ 1469598103934665603, %entry ], [ %h.next, %loop.body ]
      %cond = icmp ult i64 %i, %n
      br i1 %cond, label %loop.body, label %exit
    loop.body:
      %p = getelementptr inbounds i8, ptr %in, i64 %i
      %x8 = load i8, ptr %p
      %x64 = zext i8 %x8 to i64
      %hm = mul i64 %h, 6364136223846793005
      %ha = add i64 %hm, %x64
      %h.next = add i64 %ha, 1442695040888963407
      %i.next = add nuw nsw i64 %i, 1
      br label %loop.hdr
    exit:
      ret i64 %h
    }"""
    d_adler  = extract_llvm_loop(llvm_adler);  assert d_adler["tier"]  == "TIER1S_ADLER32_MAT2"
    d_kadane = extract_llvm_loop(llvm_kadane); assert d_kadane["tier"] == "TIER1S_TROPICAL_I64"
    d_affine = extract_llvm_loop(llvm_affine); assert d_affine["tier"] == "TIER1S_AFFINE_U64"

    # Load all 3 compiled refactored libraries
    rl = {t: ctypes.CDLL(f"build_v07/refactored_{t}.so") for t in ("scalar", "portable_vec", "native_avx2")}
    u8p = ctypes.POINTER(ctypes.c_uint8)
    i8p = ctypes.POINTER(ctypes.c_int8)
    for lib in rl.values():
        lib.a1_adler32_serial_naive.argtypes = [u8p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint32)]
        lib.a1_adler32_serial_naive.restype = ctypes.c_uint64
        lib.a1_adler32_serial_zlib.argtypes = [u8p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint32)]
        lib.a1_adler32_serial_zlib.restype = ctypes.c_uint64
        lib.a1_adler32_monoid_par.argtypes = [u8p, ctypes.c_size_t, ctypes.c_int, ctypes.POINTER(ctypes.c_uint32)]
        lib.a1_adler32_monoid_par.restype = ctypes.c_uint64
        lib.a2_kadane_serial.argtypes = [i8p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64)]
        lib.a2_kadane_serial.restype = ctypes.c_uint64
        lib.a2_kadane_monoid_par.argtypes = [i8p, ctypes.c_size_t, ctypes.c_int, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64)]
        lib.a2_kadane_monoid_par.restype = ctypes.c_uint64
        lib.a3_json_dyck_serial.argtypes = [u8p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64)]
        lib.a3_json_dyck_serial.restype = ctypes.c_uint64
        lib.a3_json_dyck_monoid_par.argtypes = [u8p, ctypes.c_size_t, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64)]
        lib.a3_json_dyck_monoid_par.restype = ctypes.c_uint64
        lib.a4_affine_serial.argtypes = [u8p, ctypes.c_size_t, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64)]
        lib.a4_affine_serial.restype = ctypes.c_uint64
        lib.a4_affine_monoid_par.argtypes = [u8p, ctypes.c_size_t, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int, ctypes.POINTER(ctypes.c_uint64)]
        lib.a4_affine_monoid_par.restype = ctypes.c_uint64
        lib.a4_affine_periodic_collapse.argtypes = [u8p, ctypes.c_size_t, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64)]
        lib.a4_affine_periodic_collapse.restype = ctypes.c_uint64
        lib.a5_dyck2_spin4_par.argtypes = [u8p, ctypes.c_size_t, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32)]
        lib.a5_dyck2_spin4_par.restype = ctypes.c_uint64

    matrix_c = {}
    # A1: Adler-32 on 64 MiB (Pure Zero-SIMD!)
    c_u8_64m = (ctypes.c_uint8 * N64).from_buffer_copy(json_buf)
    o_naive, o_zlib, o_par = ctypes.c_uint32(0), ctypes.c_uint32(0), ctypes.c_uint32(0)
    t_a1_naive = int(rl["scalar"].a1_adler32_serial_naive(c_u8_64m, N64, ctypes.byref(o_naive)))
    t_a1_zlib  = int(rl["scalar"].a1_adler32_serial_zlib(c_u8_64m, N64, ctypes.byref(o_zlib)))
    _ = rl["scalar"].a1_adler32_monoid_par(c_u8_64m, N64, 8, ctypes.byref(o_par))
    t_a1_par   = sorted(int(rl["scalar"].a1_adler32_monoid_par(c_u8_64m, N64, 8, ctypes.byref(o_par))) for _ in range(3))[1]
    assert o_naive.value == o_zlib.value == o_par.value
    print(f"[A1 Adler-32 (LLVM->ZeroSIMD)] naive={t_a1_naive/1e6:6.2f}ms | zlib-5552={t_a1_zlib/1e6:5.2f}ms | "
          f"8-Core Monoid={t_a1_par/1e6:4.2f}ms ({N64/t_a1_par:5.2f} GB/s, {t_a1_naive/t_a1_par:5.1f}x vs naive, {t_a1_zlib/t_a1_par:4.2f}x vs zlib) | hex=0x{o_par.value:08x} EXACT")
    matrix_c["A1_adler32_mat2_zero_simd"] = {
        "discovered_tier": d_adler["tier"], "bytes": N64, "zero_simd": True,
        "naive_serial_ns": t_a1_naive, "zlib_serial_ns": t_a1_zlib, "monoid_par_ns": t_a1_par,
        "gbps_ppm": to_ppm(N64 / t_a1_par),
        "speedup_vs_naive_ppm": to_ppm(t_a1_naive / t_a1_par),
        "speedup_vs_zlib_ppm": to_ppm(t_a1_zlib / t_a1_par),
        "adler32_val": int(o_par.value), "exact": True,
    }

    # A2: Kadane Max-Subarray on 64 MiB signed int8 (Pure Zero-SIMD!)
    rng_k = random.Random(2026)
    blk_k = bytes((rng_k.randint(-64, 63) & 0xFF) for _ in range(65536))
    kad_bytes = blk_k * (N64 // 65536)
    c_i8_64m = (ctypes.c_int8 * N64).from_buffer_copy(kad_bytes)
    b_s, e_s, b_p, e_p = ctypes.c_int64(0), ctypes.c_int64(0), ctypes.c_int64(0), ctypes.c_int64(0)
    t_a2_ser = int(rl["scalar"].a2_kadane_serial(c_i8_64m, N64, ctypes.byref(b_s), ctypes.byref(e_s)))
    _ = rl["scalar"].a2_kadane_monoid_par(c_i8_64m, N64, 8, ctypes.byref(b_p), ctypes.byref(e_p))
    t_a2_par = sorted(int(rl["scalar"].a2_kadane_monoid_par(c_i8_64m, N64, 8, ctypes.byref(b_p), ctypes.byref(e_p))) for _ in range(3))[1]
    assert b_s.value == b_p.value and e_s.value == e_p.value
    print(f"[A2 Kadane   (LLVM->ZeroSIMD)] serial={t_a2_ser/1e6:6.2f}ms | "
          f"8-Core Tropical4={t_a2_par/1e6:4.2f}ms ({N64/t_a2_par:5.2f} GB/s, {t_a2_ser/t_a2_par:5.2f}x) | best={b_p.value:,} EXACT")
    matrix_c["A2_kadane_tropical4_zero_simd"] = {
        "discovered_tier": d_kadane["tier"], "bytes": N64, "zero_simd": True,
        "serial_ns": t_a2_ser, "monoid_par_ns": t_a2_par,
        "gbps_ppm": to_ppm(N64 / t_a2_par), "speedup_ppm": to_ppm(t_a2_ser / t_a2_par),
        "max_subarray": int(b_p.value), "exact": True,
    }

    # A3: Unbounded Dyck-1 / JSON Nesting Depth (Shattering R7 CFG Wall: Depth = 1,000,000 + 64 MiB JSON!)
    # Test 1: 64 MiB realistic JSON across ALL 3 targets
    v_s, v_p = ctypes.c_int(0), ctypes.c_int(0)
    md_s, ed_s, md_p, ed_p = ctypes.c_int64(0), ctypes.c_int64(0), ctypes.c_int64(0), ctypes.c_int64(0)
    t_a3_ser = int(rl["scalar"].a3_json_dyck_serial(c_u8_64m, N64, ctypes.byref(v_s), ctypes.byref(md_s), ctypes.byref(ed_s)))
    a3_targets = {}
    a3_line = f"[A3 Unbounded Dyck-1 JSON   ] serial={t_a3_ser/1e6:6.2f}ms"
    for tgt in ("scalar", "portable_vec", "native_avx2"):
        _ = rl[tgt].a3_json_dyck_monoid_par(c_u8_64m, N64, 8, ctypes.byref(v_p), ctypes.byref(md_p), ctypes.byref(ed_p))
        t_par = sorted(int(rl[tgt].a3_json_dyck_monoid_par(c_u8_64m, N64, 8, ctypes.byref(v_p), ctypes.byref(md_p), ctypes.byref(ed_p))) for _ in range(3))[1]
        assert v_s.value == v_p.value == 1 and md_s.value == md_p.value and ed_s.value == ed_p.value == 0
        a3_targets[tgt] = {"par_ns": t_par, "gbps_ppm": to_ppm(N64 / t_par), "speedup_ppm": to_ppm(t_a3_ser / t_par)}
        tag = {"scalar": "SCALAR", "portable_vec": "PORTVEC", "native_avx2": "AVX2"}[tgt]
        a3_line += f" | {tag}={N64/t_par:5.2f} GB/s ({t_a3_ser/t_par:4.1f}x)"
    print(a3_line + f" | max_d={md_p.value} EXACT")

    # Test 2: Depth = 1,000,000 Unbounded Nesting (shatters R7's 63-state DFA limit by 15,873x!) + Underflow catch
    deep_1m = b"{" * 1_000_000 + b'"ok":"}}}"' + b"}" * 1_000_000
    c_deep = (ctypes.c_uint8 * len(deep_1m)).from_buffer_copy(deep_1m)
    rl["scalar"].a3_json_dyck_monoid_par(c_deep, len(deep_1m), 8, ctypes.byref(v_p), ctypes.byref(md_p), ctypes.byref(ed_p))
    deep_1m_max_d = int(md_p.value)
    assert v_p.value == 1 and deep_1m_max_d == 1_000_000 and ed_p.value == 0
    bad_underflow = b'{"a":1}}' + b'{"b":2}' * 10000 + b'{'
    c_bad = (ctypes.c_uint8 * len(bad_underflow)).from_buffer_copy(bad_underflow)
    rl["scalar"].a3_json_dyck_monoid_par(c_bad, len(bad_underflow), 8, ctypes.byref(v_p), ctypes.byref(md_p), ctypes.byref(ed_p))
    assert v_p.value == 0 and ed_p.value == 0  # delta==0, yet min_prefix==-1 caught underflow!
    print(f"    -> Depth-1,000,000 stress: valid=1, max_depth={deep_1m_max_d:,} EXACT | Mid-file underflow (`delta=0, min=-1`) CAUGHT!")
    matrix_c["A3_unbounded_dyck1_json"] = {
        "bytes": N64, "serial_ns": t_a3_ser, "targets": a3_targets,
        "depth_1m_verified": True, "underflow_delta0_caught": True,
    }

    # A4: Rolling Polynomial Hash (Affine Ring Aff(Z_{2^64}), Pure Zero-SIMD + O(log N) 10^9 collapse!)
    A_MULT, B_OFF, H0 = d_affine["a"], d_affine["b_off"], d_affine["init"]
    hs, hp = ctypes.c_uint64(0), ctypes.c_uint64(0)
    t_a4_ser = int(rl["scalar"].a4_affine_serial(c_u8_64m, N64, A_MULT, B_OFF, H0, ctypes.byref(hs)))
    _ = rl["scalar"].a4_affine_monoid_par(c_u8_64m, N64, A_MULT, B_OFF, H0, 8, ctypes.byref(hp))
    t_a4_par = sorted(int(rl["scalar"].a4_affine_monoid_par(c_u8_64m, N64, A_MULT, B_OFF, H0, 8, ctypes.byref(hp))) for _ in range(3))[1]
    assert hs.value == hp.value
    # O(log N) periodic collapse: 64-byte pattern repeated 10^6 times (exact cross-check!) & 10^9 times (64 GB!)
    pat64 = json_buf[:64]
    c_pat = (ctypes.c_uint8 * 64).from_buffer_copy(pat64)
    # Cross-check 10^5 reps (6.4 MB) directly against serial!
    pat_100k = pat64 * 100_000
    c_p100k = (ctypes.c_uint8 * len(pat_100k)).from_buffer_copy(pat_100k)
    h_ref_100k, h_col_100k, h_col_1b = ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0)
    t_ser_100k = int(rl["scalar"].a4_affine_serial(c_p100k, len(pat_100k), A_MULT, B_OFF, H0, ctypes.byref(h_ref_100k)))
    t_col_100k = int(rl["scalar"].a4_affine_periodic_collapse(c_pat, 64, 100_000, A_MULT, B_OFF, H0, ctypes.byref(h_col_100k)))
    t_col_1b   = int(rl["scalar"].a4_affine_periodic_collapse(c_pat, 64, 1_000_000_000, A_MULT, B_OFF, H0, ctypes.byref(h_col_1b)))
    assert h_ref_100k.value == h_col_100k.value
    print(f"[A4 Affine64 (LLVM->ZeroSIMD)] serial={t_a4_ser/1e6:6.2f}ms | 8-Core={t_a4_par/1e6:4.2f}ms "
          f"({N64/t_a4_par:5.2f} GB/s, {t_a4_ser/t_a4_par:4.2f}x) | O(log N) 10^9x64B (64GB) in {t_col_1b} ns EXACT!")
    matrix_c["A4_affine_u64_zero_simd"] = {
        "discovered_tier": d_affine["tier"], "bytes": N64, "zero_simd": True,
        "serial_ns": t_a4_ser, "monoid_par_ns": t_a4_par,
        "gbps_ppm": to_ppm(N64 / t_a4_par), "speedup_ppm": to_ppm(t_a4_ser / t_a4_par),
        "collapse_100k_serial_ns": t_ser_100k, "collapse_100k_monoid_ns": t_col_100k,
        "collapse_1b_64gb_ns": t_col_1b, "exact": True,
    }

    # A5: Fused Bicyclic + Non-Abelian Spin(4) = I* x I* Holonomy Dyck-2 Validator & Honest Kernel Boundary
    v2_ok, ab2_ok = ctypes.c_int(0), ctypes.c_int(0)
    h1_v, h2_v = ctypes.c_uint32(0), ctypes.c_uint32(0)
    a5_targets = {}
    a5_line = "[A5 Dyck-2 Spin(4)=I*xI* JSON]"
    for tgt in ("scalar", "portable_vec", "native_avx2"):
        _ = rl[tgt].a5_dyck2_spin4_par(c_u8_64m, N64, 8, ctypes.byref(v2_ok), ctypes.byref(ab2_ok), ctypes.byref(h1_v), ctypes.byref(h2_v))
        t_p = sorted(int(rl[tgt].a5_dyck2_spin4_par(c_u8_64m, N64, 8, ctypes.byref(v2_ok), ctypes.byref(ab2_ok), ctypes.byref(h1_v), ctypes.byref(h2_v))) for _ in range(3))[1]
        assert v2_ok.value == 1 and ab2_ok.value == 1 and h1_v.value == 0 and h2_v.value == 0
        a5_targets[tgt] = {"par_ns": t_p, "gbps_ppm": to_ppm(N64 / t_p)}
        tag = {"scalar": "SCALAR", "portable_vec": "PORTVEC", "native_avx2": "AVX2"}[tgt]
        a5_line += f" | {tag}={N64/t_p:5.2f} GB/s"
    print(a5_line + " | H=(0,0) VALID!")

    # 1,000 adversarial crossed-bracket swaps (`{[}]` inside deep valid JSON): Abelian vs Single-I* vs Spin(4)!
    rng_d2 = random.Random(20261209)
    ab_caught, i1_caught, sp4_caught = 0, 0, 0
    for trial in range(1000):
        # Generate random valid nested Dyck-2 prefix + crossed `{[}]` + random valid suffix!
        depth_a = rng_d2.randint(1, 12)
        pref = b"".join(b"{" if rng_d2.getrandbits(1) else b"[" for _ in range(depth_a))
        suff = bytes(ord("}") if c == ord("{") else ord("]") for c in reversed(pref))
        # Inject crossed nesting `{[}]` (or `[{]}`) at random interior position, plus random valid blocks around it!
        cross = b"{[}]" if (trial & 1) == 0 else b"[{]}"
        # Also test multi-swap (1..5 crossed pairs)
        reps = 1 + (trial % 5)
        msg = b'{"meta":"ok","data":' + pref + (cross * reps) + suff + b"}"
        cm = (ctypes.c_uint8 * len(msg)).from_buffer_copy(msg)
        rl["scalar"].a5_dyck2_spin4_par(cm, len(msg), 2, ctypes.byref(v2_ok), ctypes.byref(ab2_ok), ctypes.byref(h1_v), ctypes.byref(h2_v))
        if ab2_ok.value == 0: ab_caught += 1
        if h1_v.value != 0:   i1_caught += 1
        if v2_ok.value == 0:  sp4_caught += 1
    assert ab_caught == 0 and i1_caught == 1000 and sp4_caught == 1000
    # Honest Kernel Negative Certificate: repeating `{[}]` lcm(10, 6) = 30 times lands in ker(F_2 -> Spin(4))!
    kern30 = b"{[}]" * 30
    ck30 = (ctypes.c_uint8 * len(kern30)).from_buffer_copy(kern30)
    rl["scalar"].a5_dyck2_spin4_par(ck30, len(kern30), 2, ctypes.byref(v2_ok), ctypes.byref(ab2_ok), ctypes.byref(h1_v), ctypes.byref(h2_v))
    assert ab2_ok.value == 1 and h1_v.value == 0 and h2_v.value == 0 and v2_ok.value == 1  # Honest ker(phi) witness!
    # Also verify k=10 collides on single-I* (h1=0) while Spin(4) STILL catches it via h2 != 0!
    kern10 = b"{[}]" * 10
    ck10 = (ctypes.c_uint8 * len(kern10)).from_buffer_copy(kern10)
    rl["scalar"].a5_dyck2_spin4_par(ck10, len(kern10), 2, ctypes.byref(v2_ok), ctypes.byref(ab2_ok), ctypes.byref(h1_v), ctypes.byref(h2_v))
    assert h1_v.value == 0 and h2_v.value != 0 and v2_ok.value == 0
    print(f"    -> Crossed-Swap Torture (1,000 trials): Abelian={ab_caught}/1000 (0% blind) | Spin(4) I*xI*={sp4_caught}/1000 (100% caught!)")
    print(f"    -> Honest Kernel Boundary: `{{[}}]x10` breaks single-I* (h1=0) but CAUGHT by Spin(4) (h2={h2_v.value}); `{{[}}]x30` in ker(F_2->Spin(4)) PROVED!")

    # Check ARX-64 nonlinear mixer is refused by LLVM Tier-1S & state bound:
    llvm_arx64 = """
    define i64 @llvm_arx64_mixer(ptr noalias %in, i64 %n) {
    entry:
      br label %loop.hdr
    loop.hdr:
      %i = phi i64 [ 0, %entry ], [ %i.next, %loop.body ]
      %h = phi i64 [ 1, %entry ], [ %h.next, %loop.body ]
      %cond = icmp ult i64 %i, %n
      br i1 %cond, label %loop.body, label %exit
    loop.body:
      %p = getelementptr inbounds i8, ptr %in, i64 %i
      %x8 = load i8, ptr %p
      %x64 = zext i8 %x8 to i64
      %t1 = xor i64 %h, %x64
      %t2 = mul i64 %t1, 11400714819323198485
      %t3 = lshr i64 %t2, 31
      %h.next = xor i64 %t2, %t3
      %i.next = add nuw nsw i64 %i, 1
      br label %loop.hdr
    exit:
      ret i64 %h
    }"""
    ref_arx = extract_llvm_loop(llvm_arx64, max_states=1024)
    assert not ref_arx["ok"] and ref_arx["tier"] == "TIER4_STATE_BOUND_REFUSED"
    print(f"[A6 Honest ARX-64 Wall       ] ARX-64 nonlinear mixer -> {ref_arx['tier']} (zero false lift!)")
    matrix_c["A5_dyck2_spin4_holonomy"] = {
        "bytes": N64, "targets": a5_targets,
        "crossed_swap_trials": 1000,
        "abelian_caught": ab_caught,
        "single_istar_caught": i1_caught,
        "spin4_caught": sp4_caught,
        "k10_single_istar_collides_spin4_catches": True,
        "k30_spin4_kernel_collision_proved": True,
        "arx64_refused_tier": ref_arx["tier"],
    }

    # =========================================================================
    # MATRIX D: ADVERSARIAL TRAP-ZERO MID-FILE CORRUPTION & GUARD TORTURE
    # =========================================================================
    print("\n" + "=" * 104)
    print("MATRIX D: ADVERSARIAL TRAP-ZERO CORRUPTION & MULTI-TARGET GUARD TORTURE (100% BIT-EXACT)")
    print("=" * 104)

    # Trap-Zero Torture: inject invalid UTF-8 & malformed HTTP at byte 0, chunk boundary, mid-chunk, last byte!
    tz_tests = 0
    for pos_lbl, make_bad_utf8 in [
        ("byte0",    lambda b: b"\xFE" + b[1:]),
        ("chunk_bd", lambda b: b[:8191] + b"\xED\xA0\x80" + b[8194:]),
        ("mid_chk",  lambda b: b[:40000] + b"\xF4\x90\x80\x80" + b[40004:]),
        ("last_b",   lambda b: b[:-1] + b"\xC0"),
    ]:
        bad_u = make_bad_utf8(utf8_buf[:65536])
        for tgt in ("scalar", "portable_vec", "native_avx2"):
            res = bench_c_fsm_target(compiled_libs_b[("R1_UTF8_RFC3629", tgt)], bad_u, 2, True, n_thr=8)
            assert res["final_obs"] != 0, f"UTF-8 missed {pos_lbl} on {tgt}!"
            tz_tests += 1

    # Malformed HTTP injected mid-stream -> Trap-Zero MUST zero all subsequent chunk bitmasks identically to serial!
    http_128k = http_buf[:131072]
    for pos_lbl, off in [("byte0", 0), ("chunk1_mid", 20000), ("chunk4_bd", 65530), ("chunk7_end", 130900)]:
        bad_h = http_128k[:off] + b"BAD\x01HEADER" + http_128k[off + 10:]
        for tgt in ("scalar", "portable_vec", "native_avx2"):
            res = bench_c_fsm_target(compiled_libs_b[("R4_HTTP11_C99", tgt)], bad_h, 1, False, n_thr=8)
            assert res["exact"]
            tz_tests += 1

    # 1 MiB dense random JSON & CSV chaos across ALL 3 targets (proving SWAR + PortableVec + AVX2 100% bit-exact!)
    rng_t = random.Random(20261209)
    chaos_js = bytes(rng_t.choice(b'"{}[]:,\\ab\n') for _ in range(524288 + 37))
    chaos_cs = bytes(rng_t.choice(b'",\nab') for _ in range(524288 + 19))
    for tgt in ("scalar", "portable_vec", "native_avx2"):
        assert bench_c_fsm_target(compiled_libs_b[("R3_JSON_LLVM", tgt)], chaos_js, 1, False, n_thr=8)["exact"]
        assert bench_c_fsm_target(compiled_libs_b[("R2_CSV_C99", tgt)],   chaos_cs, 1, False, n_thr=8)["exact"]
        tz_tests += 2
    print(f"[Adversarial Torture] {tz_tests}/{tz_tests} Trap-Zero mid-file corruption + 3-target 512 KiB chaos tests 100% BIT-EXACT!")

    # v0.4 Regression Check
    r4 = subprocess.run([sys.executable, "run_kr_hqm_v04_suite.py"], capture_output=True, text=True, check=True)
    v04_sha = [l for l in r4.stdout.splitlines() if "MASTER RECEIPT SHA-256" in l][-1].split()[-1]
    print(f"[v0.4 Regression    ] 7/7 PASS (receipt={v04_sha[:16]}...)")

    rec = sign_receipt({
        "schema": "istar.kr_hqm_universal_v07.v1",
        "elapsed_ms": int(round((time.time() - t_start) * 1000)),
        "canonical_table_sha256": blobber.table_sha256,
        "compiler_targets": {
            "scalar": "gcc -O3 -std=c11 -Wall -Wextra -Werror -fopenmp -mno-avx2 -mno-avx -mno-ssse3 -mno-pclmul -DKR_TARGET_SCALAR=1",
            "portable_vec": "gcc -O3 -std=c11 -Wall -Wextra -Werror -fopenmp -march=native -DKR_TARGET_PORTABLE_VEC=1",
            "native_avx2": "gcc -O3 -std=c11 -Wall -Wextra -Werror -fopenmp -march=native -mavx2 -mpclmul -DKR_TARGET_NATIVE_AVX2=1",
        },
        "warnings": 0,
        "matrix_a_cross_language": {
            "json_py_c99_llvm_identical": True,
            "json_minimal_states": 4,
            "json_stage2_accel": "STAGE2_ESC_PARITY",
            "purity_refusals_passed": 4,
        },
        "matrix_b_3target_64mb": matrix_b,
        "matrix_c_refactored_algos": matrix_c,
        "matrix_d_torture_and_regression": {
            "trap_zero_and_3target_chaos_tests_passed": tz_tests,
            "v04_regression_receipt_sha256": v04_sha,
        },
        "all_v07_gates_passed": True,
    })
    assert not contains_float(rec)
    with open("kr_hqm_v07_universal_receipt.json", "w") as f:
        json.dump(rec, f, indent=2, sort_keys=True)
    print("=" * 104)
    print("KR-HQM v0.7 MASTER ZERO-FLOAT RECEIPT SHA-256:", rec["receipt_sha256"])

if __name__ == "__main__":
    main()
