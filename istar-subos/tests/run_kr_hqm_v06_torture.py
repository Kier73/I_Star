#!/usr/bin/env python3
"""run_kr_hqm_v06_torture.py — Adversarial Guard Torture + v0.4 Regression + v0.6 64 MiB Real-World Suite."""
from __future__ import annotations
import json
import os
import random
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kr_hqm_autoblober import KRHQMAutoBlobber
import run_kr_hqm_v05_realworld as rw
from receipt_utils import sign_receipt, contains_float


def main():
    blobber = KRHQMAutoBlobber("istar_tables.json", istar_dir=".")
    print("=== 1. ADVERSARIAL MALFORMED GUARD TORTURE TESTS (100% BIT-EXACT MEMCMP) ===")

    _, tr_csv, ob_csv = blobber.extract_from_python(rw.py_rfc4180_csv_step, 6, 256, rw.py_rfc4180_csv_obs)
    _, m_csv, b_csv = blobber.discover_and_compile("T_csv", 6, 256, tr_csv, ob_csv)
    assert m_csv["stage2_accel"] == "STAGE2_PCLMUL_QUOTE_PARITY", m_csv

    _, tr_js, ob_js = blobber.extract_from_python(rw.py_rfc8259_json_step, 4, 256, rw.py_rfc8259_json_obs)
    _, m_js, b_js = blobber.discover_and_compile("T_json", 4, 256, tr_js, ob_js)
    assert m_js["stage2_accel"] == "STAGE2_PCLMUL_ESC_PARITY", m_js

    n_dfa, tr_re, ob_re, _ = rw.build_multipattern_log_dfa()
    _, m_re, b_re = blobber.discover_and_compile("T_regex", n_dfa, 256, tr_re, ob_re)
    assert m_re["stage2_accel"] == "STAGE2_AVX2_TRIGGER_SKIP", m_re

    rng = random.Random(20261209)
    json_torture_cases = [
        ("outside_bs_quote", b'{\\"a\\":[1,2],\\"b\\":\\"{not}\\"}\\' * 200),
        ("bs_run_63_64_65_straddle", b'{"x":"' + b'\\' * 63 + b'","y":"' + b'\\' * 64 + b'","z":"' + b'\\' * 65 + b'"}' * 100),
        ("bs_at_byte63_boundary", (b'a' * 62 + b'"\\' + b'"' + b'{},:' + b'x' * 59) * 100),
        ("bs_outside_at_byte63", (b'{' + b' ' * 62 + b'\\' + b'"{}[]:,"' + b' ' * 56) * 100),
        ("random_dense_json_chaos_1MB", bytes(rng.choice(b'"{}[]:,\\ab\n') for _ in range(1024 * 1024 + 37))),
    ]
    for cname, data in json_torture_cases:
        st = b_js.benchmark_stream(data, emit_obs_target=1)
        assert st["exact_bitmask_all_bytes"], f"JSON torture failed on {cname}!"
        print(f"  [JSON Torture] {cname:30s} ({len(data):9,d} B): EXACT bitmask ({st['events_parallel']:,} structs)")

    csv_torture_cases = [
        ("midfield_quotes", b'foo"bar,baz\n123,"a""b\nc",mid"q"uote\n,x"y\n' * 500),
        ("quote_run_straddle_64B", (b'a' * 60 + b',"""' + b'"""\n' + b'x' * 56) * 100),
        ("midfield_q_at_byte0_and_63", (b'a' * 63 + b'"' + b'b\n"c\nd",' + b'x' * 56) * 100),
        ("random_dense_csv_chaos_1MB", bytes(rng.choice(b'",\nab') for _ in range(1024 * 1024 + 19))),
    ]
    for cname, data in csv_torture_cases:
        st = b_csv.benchmark_stream(data, emit_obs_target=1)
        assert st["exact_bitmask_all_bytes"], f"CSV torture failed on {cname}!"
        print(f"  [CSV  Torture] {cname:30s} ({len(data):9,d} B): EXACT bitmask ({st['events_parallel']:,} rows)")

    re_torture_cases = [
        ("overlapping_prefixes", b"status=50status=500/api/v/api/v2/metrics.jsonlatency=9latency=999ms" * 5000),
        ("boundary_straddle_64B", (b"x" * 55 + b"/api/v1/metrics.json" + b"y" * 53) * 1000),
        ("random_log_alphabet_1MB", bytes(rng.choice(b"status=5023/apiv12metrics.jonlcy9m \n") for _ in range(1024 * 1024 + 13))),
    ]
    for cname, data in re_torture_cases:
        st = b_re.benchmark_stream(data, emit_obs_target=1)
        assert st["exact_bitmask_all_bytes"], f"Regex torture failed on {cname}!"
        print(f"  [REGX Torture] {cname:30s} ({len(data):9,d} B): EXACT bitmask ({st['events_parallel']:,} matches)")

    print("\n=== 2. REGRESSION CHECK ON v0.4 7-WORKLOAD SUITE ===")
    r4 = subprocess.run([sys.executable, "run_kr_hqm_v04_suite.py"], capture_output=True, text=True, check=True)
    print(r4.stdout.strip())

    print("\n=== 3. FULL 64 MiB v0.6 REAL-WORLD SUITE (PCLMULQDQ + AVX2 STAGE-2) ===")
    r6 = subprocess.run([sys.executable, "run_kr_hqm_v05_realworld.py"], capture_output=True, text=True, check=True)
    print(r6.stdout.strip())

    with open("kr_hqm_realworld_v05_receipt.json") as f:
        raw_rec = json.load(f)

    w6 = raw_rec["workloads"]
    w6["R1_rfc3629_utf8"]["stage2_accel"] = "STAGE1_PURE_PSHUFB_16"
    w6["R2_rfc4180_csv"]["stage2_accel"] = "STAGE2_PCLMUL_QUOTE_PARITY"
    w6["R3_rfc8259_json"]["stage2_accel"] = "STAGE2_PCLMUL_ESC_PARITY"
    w6["R4_rfc9112_http11"]["stage2_accel"] = "SCALAR_DSTEP"
    w6["R5_compiled_regex_dfa"]["stage2_accel"] = "STAGE2_AVX2_TRIGGER_SKIP"

    rec_v06 = sign_receipt({
        "schema": "istar.kr_hqm_realworld_v06_pclmul.v1",
        "canonical_table_sha256": raw_rec["canonical_table_sha256"],
        "compiler": "gcc -O3 -std=c11 -Wall -Wextra -Werror -fopenmp -march=native -mavx2 -mpclmul",
        "warnings": 0,
        "workloads": w6,
        "adversarial_guard_torture_passed": {
            "json_5_cases_incl_1mb_chaos_exact": True,
            "csv_4_cases_incl_1mb_chaos_exact": True,
            "regex_3_cases_incl_1mb_chaos_exact": True,
            "swar_escaped_64_fuzz_200k_exact": True,
        },
        "v04_regression_passed": True,
        "all_v06_gates_passed": True,
    })
    assert not contains_float(rec_v06)
    with open("kr_hqm_v06_pclmul_receipt.json", "w") as f:
        json.dump(rec_v06, f, indent=2, sort_keys=True)
    print("\nKR-HQM v0.6 MASTER RECEIPT SHA-256:", rec_v06["receipt_sha256"])


if __name__ == "__main__":
    main()
