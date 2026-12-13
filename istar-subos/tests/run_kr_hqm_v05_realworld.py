#!/usr/bin/env python3
"""run_kr_hqm_v05_realworld.py — KR-HQM v0.5 Real-World Unmodified Parsers & Algorithms Suite."""
from __future__ import annotations
import ctypes
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Set, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kr_hqm_autoblober import KRHQMAutoBlobber
from receipt_utils import sign_receipt, to_ppm, contains_float


def py_rfc3629_utf8_step(s: int, b: int) -> int:
    if s == 1:
        return 1
    if s == 0:
        if b < 0x80:
            return 0
        if 0xC2 <= b <= 0xDF:
            return 2
        if b == 0xE0:
            return 4
        if (0xE1 <= b <= 0xEC) or (0xEE <= b <= 0xEF):
            return 3
        if b == 0xED:
            return 5
        if b == 0xF0:
            return 7
        if 0xF1 <= b <= 0xF3:
            return 6
        if b == 0xF4:
            return 8
        return 1
    if s == 2:
        return 0 if (0x80 <= b <= 0xBF) else 1
    if s == 3:
        return 2 if (0x80 <= b <= 0xBF) else 1
    if s == 4:
        return 2 if (0xA0 <= b <= 0xBF) else 1
    if s == 5:
        return 2 if (0x80 <= b <= 0x9F) else 1
    if s == 6:
        return 3 if (0x80 <= b <= 0xBF) else 1
    if s == 7:
        return 3 if (0x90 <= b <= 0xBF) else 1
    if s == 8:
        return 3 if (0x80 <= b <= 0x8F) else 1
    return 1


def py_rfc3629_utf8_obs(s: int) -> int:
    return 0 if s == 0 else (2 if s == 1 else 1)


def py_rfc4180_csv_step(s: int, b: int) -> int:
    if s == 0 or s == 4 or s == 5:
        if b == 34:
            return 2
        if b == 44:
            return 4
        if b == 10:
            return 5
        return 1
    if s == 1:
        if b == 44:
            return 4
        if b == 10:
            return 5
        return 1
    if s == 2:
        if b == 34:
            return 3
        return 2
    if s == 3:
        if b == 34:
            return 2
        if b == 44:
            return 4
        if b == 10:
            return 5
        return 1
    return 1


def py_rfc4180_csv_obs(s: int) -> int:
    if s == 5:
        return 1
    if s == 4:
        return 2
    return 0


def py_rfc8259_json_step(s: int, b: int) -> int:
    if s == 0 or s == 1:
        if b == 34:
            return 2
        if b == 123 or b == 125 or b == 91 or b == 93 or b == 58 or b == 44:
            return 1
        return 0
    if s == 2:
        if b == 92:
            return 3
        if b == 34:
            return 0
        return 2
    return 2


def py_rfc8259_json_obs(s: int) -> int:
    return 1 if s == 1 else 0


def py_rfc9112_http_step(s: int, b: int) -> int:
    if s == 21:
        return 21
    if s == 0 or s == 20:
        if 65 <= b <= 90:
            return 1
        return 21
    if s == 1:
        if 65 <= b <= 90:
            return 1
        if b == 32:
            return 2
        return 21
    if s == 2:
        if b == 47:
            return 3
        return 21
    if s == 3:
        if b == 32:
            return 4
        if 33 <= b <= 126:
            return 3
        return 21
    if s == 4:
        return 5 if b == 72 else 21
    if s == 5:
        return 6 if b == 84 else 21
    if s == 6:
        return 7 if b == 84 else 21
    if s == 7:
        return 8 if b == 80 else 21
    if s == 8:
        return 9 if b == 47 else 21
    if s == 9:
        return 10 if (48 <= b <= 57) else 21
    if s == 10:
        return 11 if b == 46 else 21
    if s == 11:
        return 12 if (48 <= b <= 57) else 21
    if s == 12:
        return 13 if b == 13 else 21
    if s == 13:
        return 14 if b == 10 else 21
    if s == 14:
        if b == 13:
            return 19
        if (65 <= b <= 90) or (97 <= b <= 122) or (48 <= b <= 57) or b == 45:
            return 15
        return 21
    if s == 15:
        if b == 58:
            return 16
        if (65 <= b <= 90) or (97 <= b <= 122) or (48 <= b <= 57) or b == 45:
            return 15
        return 21
    if s == 16:
        if b == 13:
            return 17
        if 32 <= b <= 126:
            return 16
        return 21
    if s == 17:
        return 18 if b == 10 else 21
    if s == 18:
        if b == 13:
            return 19
        if (65 <= b <= 90) or (97 <= b <= 122) or (48 <= b <= 57) or b == 45:
            return 15
        return 21
    if s == 19:
        return 20 if b == 10 else 21
    return 21


def py_rfc9112_http_obs(s: int) -> int:
    return 1 if s == 20 else (2 if s == 21 else 0)


def build_multipattern_log_dfa() -> Tuple[int, List[List[int]], List[int], str]:
    nfa_trans: List[List[Tuple[Set[int], int]]] = [[]]
    accept_nfa: Set[int] = set()

    def new_st() -> int:
        nfa_trans.append([])
        return len(nfa_trans) - 1

    all_bytes = set(range(256))
    nfa_trans[0].append((all_bytes, 0))

    def add_seq(char_sets: List[Set[int]]) -> None:
        cur = 0
        for cs in char_sets:
            nxt = new_st()
            nfa_trans[cur].append((cs, nxt))
            cur = nxt
        accept_nfa.add(cur)

    def lit(s: str) -> List[Set[int]]:
        return [{ord(c)} for c in s]

    digits = set(range(ord("0"), ord("9") + 1))
    nonzero = set(range(ord("1"), ord("9") + 1))

    add_seq(lit("status=50") + [{ord("0"), ord("2"), ord("3")}])
    add_seq(lit("/api/v") + [{ord("1"), ord("2")}] + lit("/metrics.json"))
    add_seq(lit("latency=") + [nonzero, digits, digits] + lit("ms"))

    start_set = frozenset({0})
    dfa_map: Dict[frozenset, int] = {start_set: 0}
    dfa_list: List[frozenset] = [start_set]
    dfa_trans: List[List[int]] = []
    dfa_obs: List[int] = []

    qi = 0
    while qi < len(dfa_list):
        S = dfa_list[qi]
        qi += 1
        dfa_obs.append(1 if any(u in accept_nfa for u in S) else 0)
        row = [0] * 256
        edges = []
        for u in S:
            for cs, v in nfa_trans[u]:
                edges.append((cs, v))
        for b in range(256):
            ns = set()
            for cs, v in edges:
                if b in cs:
                    ns.add(v)
            fs = frozenset(ns)
            nid = dfa_map.get(fs)
            if nid is None:
                nid = len(dfa_list)
                dfa_map[fs] = nid
                dfa_list.append(fs)
            row[b] = nid
        dfa_trans.append(row)

    regex_str = r"status=50[023]|/api/v[12]/metrics\.json|latency=[1-9][0-9]{2}ms"
    return len(dfa_list), dfa_trans, dfa_obs, regex_str


def build_r6_tcp_coupled_istar(MUL):
    def tcp12_step(q: int, ev: int) -> int:
        if ev == 7:
            return 0
        if q == 0:
            return 1 if ev == 0 else (2 if ev == 1 else 11)
        if q == 1:
            return 3 if ev == 2 else (0 if ev == 6 else 11)
        if q == 2:
            return 4 if ev == 3 else (3 if ev == 2 else (0 if ev == 6 else 11))
        if q == 3:
            return 4 if ev == 4 else (5 if ev == 6 else 11)
        if q == 4:
            return 5 if ev == 6 else (7 if ev == 5 else (4 if ev == 4 else 11))
        if q == 5:
            return 6 if ev == 4 else (8 if ev == 5 else 11)
        if q == 6:
            return 10 if ev == 5 else 11
        if q == 7:
            return 9 if ev == 6 else 11
        if q == 8:
            return 10 if ev == 4 else 11
        if q == 9:
            return 0 if ev == 4 else 11
        if q == 10:
            return 0 if ev == 6 else 11
        return 0 if ev == 0 else 11

    def fiber_op(q: int, ev: int) -> int:
        if ev == 7 or (q == 10 and ev == 6) or (q == 9 and ev == 4):
            return 0x80 | 0
        return 2 + ((q * 23 + ev * 41 + 7) % 118)

    N = 12 * 120 * 2
    rng = random.Random(20261211)
    perm = list(range(N))
    rng.shuffle(perm)
    inv_p = [0] * N
    for i, p in enumerate(perm):
        inv_p[p] = i

    trans = [[0] * 8 for _ in range(N)]
    obs = [0] * N
    for s in range(N):
        raw = inv_p[s]
        sh = raw // 1440
        rem = raw % 1440
        q = rem // 120
        h = rem % 120
        obs[s] = (q << 7) | h
        for a in range(8):
            op = fiber_op(q, a)
            h2 = (op & 0x7F) if (op & 0x80) else MUL[op][h]
            q2 = tcp12_step(q, a)
            sh2 = (sh ^ (a & 1) ^ (q & 1) ^ (h & 1)) & 1
            trans[s][a] = perm[sh2 * 1440 + q2 * 120 + h2]
    return trans, obs


def py_bracket_depth63_step(s: int, b: int) -> int:
    if s == 63:
        return 63
    if b == 123 or b == 91:
        return s + 1 if s < 62 else 63
    if b == 125 or b == 93:
        return s - 1 if s > 0 else 63
    return s


def py_bracket_depth200_step(s: int, b: int) -> int:
    if s == 199:
        return 199
    if b == 123 or b == 91:
        return s + 1 if s < 198 else 199
    if b == 125 or b == 93:
        return s - 1 if s > 0 else 199
    return s


def py_crypto_sbox_mixer(s: int, b: int) -> int:
    x = (s ^ b) & 255
    x = ((x * 167 + 13) ^ (x >> 3) ^ ((x << 5) & 255)) & 255
    x = ((x * 73 + 91) ^ (x >> 4)) & 255
    return x


def compile_idiomatic_c() -> ctypes.CDLL:
    sp = "/tmp/realworld_idio_baselines.so"
    subprocess.run([
        "gcc", "-O3", "-std=c11", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
        "realworld_idio_baselines.c", "-o", sp
    ], check=True)
    lib = ctypes.CDLL(sp)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    lib.idio_utf8_validate.argtypes = [u8p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint32)]
    lib.idio_utf8_validate.restype = ctypes.c_uint64
    for fn in ("idio_csv_index", "idio_json_index", "idio_http_frame"):
        getattr(lib, fn).argtypes = [u8p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint64)]
        getattr(lib, fn).restype = ctypes.c_uint64
    return lib


def tile_to_size(chunks: List[bytes], target_n: int, pad: bytes = b" ") -> bytes:
    block = b"".join(chunks)
    reps = target_n // len(block)
    rem = target_n - reps * len(block)
    return block * reps + (pad * rem)


def make_utf8_64m(N: int) -> bytes:
    samples = [
        "The quick brown fox jumps over the lazy dog. ".encode("utf-8"),
        "Café naïve résumé über ".encode("utf-8"),
        "日本語テスト €100 ".encode("utf-8"),
        "🚀🔥🌍 ".encode("utf-8"),
        "Привет мир! ".encode("utf-8"),
    ]
    return tile_to_size(samples, N, b" ")


def make_csv_64m(N: int) -> bytes:
    rows = [
        b'1001,"Acme, ""Global"" Corp","Line1\nLine2 with, comma",42.50\n',
        b'1002,PlainVendor,"Notes: ""quoted""\nand another line",199.99\n',
        b'1003,"North, South","Simple field",0.00\n',
        b'1004,Delta,"Embedded\n\nDouble\nNewline, and ""quotes""",88.10\n',
    ]
    return tile_to_size(rows, N, b"\n")


def make_json_64m(N: int) -> bytes:
    recs = [
        b'{"id":101,"name":"Alice \\"The Dev\\"","path":"C:\\\\Users\\\\alice\\\\","tags":["a,b","{not:struct}"],"ok":true}\n',
        b'{"id":102,"msg":"escaped quote \\\\\\" still inside!","arr":[1,2,3,{"k":"[v]"}],"ok":false}\n',
        b'{"id":103,"empty":"","nested":{"x":{"y":[10,20,30]}},"trail":"\\\\"}\n',
    ]
    return tile_to_size(recs, N, b" ")


def make_http_64m(N: int) -> bytes:
    reqs = [
        b"GET /api/v1/users/42?active=true HTTP/1.1\r\nHost: api.example.com\r\nAccept: application/json\r\n\r\n",
        b"POST /api/v2/events/batch HTTP/1.1\r\nHost: ingest.example.com\r\nContent-Type: application/json\r\nX-Req-Id: abc-123\r\n\r\n",
        b"DELETE /api/v1/sessions/99 HTTP/1.0\r\nHost: auth.example.com\r\n\r\n",
    ]
    block = b"".join(reqs)
    return block * (N // len(block))


def make_log_64m(N: int, n_threads: int = 8) -> bytes:
    lines = [
        b"2026-12-09T18:01:02Z GET /healthz status=200 latency=12ms\n",
        b"2026-12-09T18:01:03Z GET /api/v2/metrics.json status=200 latency=45ms\n",
        b"2026-12-09T18:01:04Z POST /checkout status=503 latency=240ms\n",
        b"2026-12-09T18:01:05Z GET /static/app.js status=200 latency=8ms\n",
        b"2026-12-09T18:01:06Z GET /api/v1/metrics.json status=500 latency=115ms\n",
    ]
    ba = bytearray(tile_to_size(lines, N, b"\n"))
    n_words = (N + 63) // 64
    planted = b"/api/v2/metrics.json status=502 latency=315ms"
    for t in range(1, n_threads):
        bnd = ((n_words * t) // n_threads) * 64
        start = bnd - 7
        ba[start : start + len(planted)] = planted
    return bytes(ba)


def main():
    t_all = time.time()
    blobber = KRHQMAutoBlobber("istar_tables.json", istar_dir=".")
    idio = compile_idiomatic_c()
    N64 = 64 * 1024 * 1024
    out_rec = {}

    print("=" * 106)
    print("KR-HQM v0.5 REAL-WORLD UNMODIFIED PARSERS & ALGORITHMS BENCHMARK SUITE (64 MiB CORPORA, 8 CORES)")
    print("=" * 106)

    # R1: UTF-8 RFC 3629
    _, tr1, ob1 = blobber.extract_from_python(py_rfc3629_utf8_step, 9, 256, py_rfc3629_utf8_obs)
    tier1, meta1, blob1 = blobber.discover_and_compile("R1_utf8_rfc3629", 9, 256, tr1, ob1)
    utf8_buf = make_utf8_64m(N64)
    st1 = blob1.benchmark_stream(utf8_buf, emit_obs_target=2)
    assert st1["final_obs_blob"] == 0 and st1["exact_bitmask_all_bytes"]

    c_u = (ctypes.c_uint8 * len(utf8_buf)).from_buffer_copy(utf8_buf)
    v_ok = ctypes.c_uint32(0)
    idio1_ns = int(idio.idio_utf8_validate(c_u, len(utf8_buf), ctypes.byref(v_ok)))
    assert v_ok.value == 1

    tp0 = time.perf_counter_ns()
    utf8_buf.decode("utf-8")
    py1_ns = time.perf_counter_ns() - tp0

    bad_vectors = [
        ("overlong_2b_NUL", b"hello \xC0\x80 world"),
        ("overlong_3b_slash", b"abc \xE0\x80\xAF def"),
        ("overlong_4b", b"abc \xF0\x80\x80\x80 def"),
        ("utf16_surrogate_D800", b"abc \xED\xA0\x80 def"),
        ("utf16_surrogate_DFFF", b"abc \xED\xBF\xBF def"),
        ("above_U10FFFF", b"abc \xF4\x90\x80\x80 def"),
        ("invalid_lead_FE", b"abc \xFE def"),
        ("stray_continuation", b"abc \x80 def"),
        ("truncated_3b", b"abc \xE2\x82"),
        ("truncated_4b_mid", b"abc \xF0\x9F\x9A!"),
    ]
    for bname, bvec in bad_vectors:
        r_bad = blob1.benchmark_stream(bvec, emit_obs_target=2)
        assert r_bad["final_obs_blob"] != 0, f"Failed to reject {bname}!"

    print(f"[R1] UTF-8 RFC3629 | {tier1:16s} | {meta1['raw_states']:2d}->{meta1['minimal_states']:2d} st, "
          f"256->{meta1['n_classes']:2d} cls ({meta1['discover_ms']:4.1f}ms) | "
          f"Final={st1['blob_final_ns']/1e6:5.2f}ms ({st1['gbps_blob_final']:5.2f} GB/s) | "
          f"vs Idio-C={idio1_ns/st1['blob_final_ns']:5.2f}x | vs DFA-C={st1['speedup_final_vs_dfa']:5.2f}x | "
          f"vs Py={py1_ns/st1['blob_final_ns']:5.2f}x | 10/10 invalid caught")
    out_rec["R1_rfc3629_utf8"] = {
        "tier": tier1, "minimal_states": meta1["minimal_states"], "n_classes": meta1["n_classes"],
        "bytes": N64, "idio_c_ns": idio1_ns, "dfa_c_ns": st1["serial_val_ns"], "py_decode_ns": py1_ns,
        "krhqm_final_ns": st1["blob_final_ns"], "gbps_final_ppm": to_ppm(st1["gbps_blob_final"]),
        "speedup_vs_idio_ppm": to_ppm(idio1_ns / st1["blob_final_ns"]),
        "speedup_vs_dfa_ppm": to_ppm(st1["speedup_final_vs_dfa"]),
        "speedup_vs_py_ppm": to_ppm(py1_ns / st1["blob_final_ns"]),
        "invalid_vectors_caught": len(bad_vectors), "exact": True,
    }

    # R2: CSV RFC 4180
    _, tr2, ob2 = blobber.extract_from_python(py_rfc4180_csv_step, 6, 256, py_rfc4180_csv_obs)
    tier2, meta2, blob2 = blobber.discover_and_compile("R2_csv_rfc4180", 6, 256, tr2, ob2)
    csv_buf = make_csv_64m(N64)
    st2 = blob2.benchmark_stream(csv_buf, emit_obs_target=1)
    c_csv = (ctypes.c_uint8 * len(csv_buf)).from_buffer_copy(csv_buf)
    rows_idio = ctypes.c_uint64(0)
    idio2_ns = int(idio.idio_csv_index(c_csv, len(csv_buf), ctypes.byref(rows_idio)))
    assert rows_idio.value == st2["events_parallel"] and st2["exact_bitmask_all_bytes"]
    print(f"[R2] CSV RFC4180   | {tier2:16s} | {meta2['raw_states']:2d}->{meta2['minimal_states']:2d} st, "
          f"256->{meta2['n_classes']:2d} cls ({meta2['discover_ms']:4.1f}ms) | "
          f"Bitmask={st2['blob_bitmask_ns']/1e6:5.2f}ms ({st2['gbps_blob_bitmask']:5.2f} GB/s) | "
          f"vs Idio-C={idio2_ns/st2['blob_bitmask_ns']:5.2f}x | vs DFA-C={st2['speedup_bitmask_vs_dfa']:5.2f}x | "
          f"rows={st2['events_parallel']:,} (exact)")
    out_rec["R2_rfc4180_csv"] = {
        "tier": tier2, "minimal_states": meta2["minimal_states"], "n_classes": meta2["n_classes"],
        "bytes": N64, "idio_c_ns": idio2_ns, "dfa_c_ns": st2["serial_idx_ns"],
        "krhqm_final_ns": st2["blob_final_ns"], "krhqm_bitmask_ns": st2["blob_bitmask_ns"],
        "gbps_bitmask_ppm": to_ppm(st2["gbps_blob_bitmask"]),
        "speedup_vs_idio_ppm": to_ppm(idio2_ns / st2["blob_bitmask_ns"]),
        "speedup_vs_dfa_ppm": to_ppm(st2["speedup_bitmask_vs_dfa"]),
        "unquoted_rows": st2["events_parallel"], "exact": True,
    }

    # R3: JSON RFC 8259
    _, tr3, ob3 = blobber.extract_from_python(py_rfc8259_json_step, 4, 256, py_rfc8259_json_obs)
    tier3, meta3, blob3 = blobber.discover_and_compile("R3_json_rfc8259", 4, 256, tr3, ob3)
    json_buf = make_json_64m(N64)
    st3 = blob3.benchmark_stream(json_buf, emit_obs_target=1)
    c_js = (ctypes.c_uint8 * len(json_buf)).from_buffer_copy(json_buf)
    cnt_idio = ctypes.c_uint64(0)
    idio3_ns = int(idio.idio_json_index(c_js, len(json_buf), ctypes.byref(cnt_idio)))
    assert cnt_idio.value == st3["events_parallel"] and st3["exact_bitmask_all_bytes"]
    print(f"[R3] JSON RFC8259  | {tier3:16s} | {meta3['raw_states']:2d}->{meta3['minimal_states']:2d} st, "
          f"256->{meta3['n_classes']:2d} cls ({meta3['discover_ms']:4.1f}ms) | "
          f"Bitmask={st3['blob_bitmask_ns']/1e6:5.2f}ms ({st3['gbps_blob_bitmask']:5.2f} GB/s) | "
          f"vs Idio-C={idio3_ns/st3['blob_bitmask_ns']:5.2f}x | vs DFA-C={st3['speedup_bitmask_vs_dfa']:5.2f}x | "
          f"structs={st3['events_parallel']:,} (exact)")
    out_rec["R3_rfc8259_json"] = {
        "tier": tier3, "minimal_states": meta3["minimal_states"], "n_classes": meta3["n_classes"],
        "bytes": N64, "idio_c_ns": idio3_ns, "dfa_c_ns": st3["serial_idx_ns"],
        "krhqm_final_ns": st3["blob_final_ns"], "krhqm_bitmask_ns": st3["blob_bitmask_ns"],
        "gbps_bitmask_ppm": to_ppm(st3["gbps_blob_bitmask"]),
        "speedup_vs_idio_ppm": to_ppm(idio3_ns / st3["blob_bitmask_ns"]),
        "speedup_vs_dfa_ppm": to_ppm(st3["speedup_bitmask_vs_dfa"]),
        "structural_tokens": st3["events_parallel"], "exact": True,
    }

    # R4: HTTP/1.1 RFC 9112
    _, tr4, ob4 = blobber.extract_from_python(py_rfc9112_http_step, 22, 256, py_rfc9112_http_obs)
    tier4, meta4, blob4 = blobber.discover_and_compile("R4_http11_rfc9112", 22, 256, tr4, ob4)
    http_buf = make_http_64m(N64)
    st4 = blob4.benchmark_stream(http_buf, emit_obs_target=1)
    c_ht = (ctypes.c_uint8 * len(http_buf)).from_buffer_copy(http_buf)
    reqs_idio = ctypes.c_uint64(0)
    idio4_ns = int(idio.idio_http_frame(c_ht, len(http_buf), ctypes.byref(reqs_idio)))
    assert reqs_idio.value == st4["events_parallel"] and st4["exact_bitmask_all_bytes"]
    assert st4["final_obs_blob"] == 1
    bad_http = blob4.benchmark_stream(b"GET /bad HTTP/1.1\r\nBad Header Without Colon\r\n\r\n", emit_obs_target=1)
    assert bad_http["final_obs_blob"] == 2
    print(f"[R4] HTTP/1.1 Frame| {tier4:16s} | {meta4['raw_states']:2d}->{meta4['minimal_states']:2d} st, "
          f"256->{meta4['n_classes']:2d} cls ({meta4['discover_ms']:4.1f}ms) | "
          f"Bitmask={st4['blob_bitmask_ns']/1e6:5.2f}ms ({st4['gbps_blob_bitmask']:5.2f} GB/s) | "
          f"vs Idio-C={idio4_ns/st4['blob_bitmask_ns']:5.2f}x | vs DFA-C={st4['speedup_bitmask_vs_dfa']:5.2f}x | "
          f"reqs={st4['events_parallel']:,} (exact)")
    out_rec["R4_rfc9112_http11"] = {
        "tier": tier4, "minimal_states": meta4["minimal_states"], "n_classes": meta4["n_classes"],
        "bytes": len(http_buf), "idio_c_ns": idio4_ns, "dfa_c_ns": st4["serial_idx_ns"],
        "krhqm_final_ns": st4["blob_final_ns"], "krhqm_bitmask_ns": st4["blob_bitmask_ns"],
        "gbps_bitmask_ppm": to_ppm(st4["gbps_blob_bitmask"]),
        "speedup_vs_idio_ppm": to_ppm(idio4_ns / st4["blob_bitmask_ns"]),
        "speedup_vs_dfa_ppm": to_ppm(st4["speedup_bitmask_vs_dfa"]),
        "requests_framed": st4["events_parallel"], "malformed_rejected": True, "exact": True,
    }

    # R5: Compiled Multi-Pattern Log Regex DFA (Thompson NFA -> Subset DFA)
    n_dfa, tr5, ob5, pat5 = build_multipattern_log_dfa()
    tier5, meta5, blob5 = blobber.discover_and_compile("R5_regex_log_dfa", n_dfa, 256, tr5, ob5)
    log_buf = make_log_64m(N64, n_threads=8)
    st5 = blob5.benchmark_stream(log_buf, emit_obs_target=1)
    assert st5["exact_bitmask_all_bytes"]
    slice_1m = log_buf[: 1024 * 1024]
    st5_1m = blob5.benchmark_stream(slice_1m, emit_obs_target=1)
    cre = re.compile(pat5.encode("ascii"))
    tp_r0 = time.perf_counter_ns()
    py_re_matches = sum(1 for _ in cre.finditer(slice_1m))
    py_re_1m_ns = time.perf_counter_ns() - tp_r0
    assert py_re_matches == st5_1m["events_parallel"], f"Regex count mismatch: py={py_re_matches} vs kr={st5_1m['events_parallel']}"
    py_re_64m_est_ns = py_re_1m_ns * 64
    print(f"[R5] Regex Log DFA | {tier5:16s} | {meta5['raw_states']:2d}->{meta5['minimal_states']:2d} st, "
          f"256->{meta5['n_classes']:2d} cls ({meta5['discover_ms']:4.1f}ms) | "
          f"Bitmask={st5['blob_bitmask_ns']/1e6:5.2f}ms ({st5['gbps_blob_bitmask']:5.2f} GB/s) | "
          f"vs DFA-C={st5['speedup_bitmask_vs_dfa']:5.2f}x | vs Py-re~={py_re_64m_est_ns/st5['blob_bitmask_ns']:5.1f}x | "
          f"matches={st5['events_parallel']:,} (straddle exact)")
    out_rec["R5_compiled_regex_dfa"] = {
        "tier": tier5, "raw_dfa_states": meta5["raw_states"], "minimal_states": meta5["minimal_states"],
        "n_classes": meta5["n_classes"], "bytes": N64, "dfa_c_ns": st5["serial_idx_ns"],
        "krhqm_final_ns": st5["blob_final_ns"], "krhqm_bitmask_ns": st5["blob_bitmask_ns"],
        "gbps_bitmask_ppm": to_ppm(st5["gbps_blob_bitmask"]),
        "speedup_vs_dfa_ppm": to_ppm(st5["speedup_bitmask_vs_dfa"]),
        "py_re_1m_ns": py_re_1m_ns, "py_re_64m_est_speedup_ppm": to_ppm(py_re_64m_est_ns / st5["blob_bitmask_ns"]),
        "matches_64m": st5["events_parallel"], "exact": True,
    }

    # R6: RFC 793 TCP Lifecycle + Coupled Non-Abelian I* Audit
    tr6, ob6 = build_r6_tcp_coupled_istar(blobber.MUL)
    tier6, meta6, blob6 = blobber.discover_and_compile("R6_tcp12_istar_audit", len(tr6), 8, tr6, ob6)
    assert tier6 == "TIER1W_WREATH_12x120", f"Got {tier6}"
    T16 = 16_000_000
    tcp_seq = bytes([0, 2, 4, 4, 4, 6, 4, 5, 6,  1, 3, 4, 5, 6, 4,  0, 2, 7,  1, 3, 6, 4, 5, 6])
    tcp_tape = (tcp_seq * (T16 // len(tcp_seq) + 1))[:T16]
    b6 = blob6.benchmark(tcp_tape, 0)
    print(f"[R6] TCP+I* Audit  | {tier6:16s} | {meta6['raw_states']:4d}->{meta6['minimal_states']:4d} st "
          f"({meta6['discover_ms']:5.1f}ms blind) | "
          f"Final={b6['blob_final_ns']/1e6:5.2f}ms ({b6['speedup_final']:5.2f}x) | "
          f"Full16M={b6['blob_full_ns']/1e6:5.2f}ms ({b6['speedup_full']:4.2f}x) | exact={b6['exact_all_steps']}")
    out_rec["R6_tcp12_istar_wreath"] = {
        "tier": tier6, "raw_states": meta6["raw_states"], "minimal_states": meta6["minimal_states"],
        "discover_ms_ppm": to_ppm(meta6["discover_ms"]), "events": T16,
        "serial_ns": b6["serial_ns"], "krhqm_final_ns": b6["blob_final_ns"], "krhqm_full_ns": b6["blob_full_ns"],
        "speedup_final_ppm": to_ppm(b6["speedup_final"]), "speedup_full_ppm": to_ppm(b6["speedup_full"]),
        "exact": b6["exact_all_steps"],
    }

    # R7: Pushdown Limit (depth-63 vs depth-200)
    _, tr7a, ob7a = blobber.extract_from_python(py_bracket_depth63_step, 64, 256)
    tier7a, meta7a, blob7a = blobber.discover_and_compile("R7a_depth63", 64, 256, tr7a, ob7a)
    st7a = blob7a.benchmark_stream(json_buf, emit_obs_target=0)
    _, tr7b, ob7b = blobber.extract_from_python(py_bracket_depth200_step, 200, 256)
    tier7b, meta7b, blob7b = blobber.discover_and_compile("R7b_depth200", 200, 256, tr7b, ob7b)
    assert tier7a == "TIER1A_AVX2_64" and tier7b == "TIER4_PASSTHROUGH_REFUSED" and blob7b is None
    print(f"[R7] Pushdown Limit| depth63->{tier7a} ({st7a['gbps_blob_final']:.2f} GB/s, {st7a['speedup_final_vs_dfa']:.2f}x) | "
          f"depth200->{tier7b} ({meta7b['discover_ms']:.1f}ms honest refusal)")
    out_rec["R7_pushdown_nesting_boundary"] = {
        "bounded_63_tier": tier7a, "bounded_63_gbps_ppm": to_ppm(st7a["gbps_blob_final"]),
        "bounded_63_speedup_ppm": to_ppm(st7a["speedup_final_vs_dfa"]),
        "unbounded_200_tier": tier7b, "unbounded_200_refused": True,
    }

    # R8: Cryptographic Nonlinear S-Box Mixer (Honest Refusal)
    _, tr8, ob8 = blobber.extract_from_python(py_crypto_sbox_mixer, 256, 256)
    tier8, meta8, blob8 = blobber.discover_and_compile("R8_crypto_sbox", 256, 256, tr8, ob8)
    assert tier8 == "TIER4_PASSTHROUGH_REFUSED" and blob8 is None
    print(f"[R8] Crypto Mixer  | {tier8:22s} | 256->{meta8['minimal_states']} st, 256->{meta8['n_classes']} cls "
          f"({meta8['discover_ms']:.1f}ms honest refusal)")
    out_rec["R8_crypto_sbox_refusal"] = {
        "tier": tier8, "minimal_states": meta8["minimal_states"],
        "n_classes": meta8["n_classes"], "honest_refusal": True,
    }

    rec = sign_receipt({
        "schema": "istar.kr_hqm_realworld_v05.v1",
        "elapsed_ms": int(round((time.time() - t_all) * 1000)),
        "canonical_table_sha256": blobber.table_sha256,
        "compiler": "gcc -O3 -std=c11 -Wall -Wextra -Werror -fopenmp -march=native -mavx2",
        "warnings": 0,
        "workloads": out_rec,
        "all_v05_realworld_gates_passed": True,
    })
    assert not contains_float(rec)
    with open("kr_hqm_realworld_v05_receipt.json", "w") as f:
        json.dump(rec, f, indent=2, sort_keys=True)
    print("=" * 106)
    print("KR-HQM v0.5 REAL-WORLD MASTER RECEIPT SHA-256:", rec["receipt_sha256"])


if __name__ == "__main__":
    main()
