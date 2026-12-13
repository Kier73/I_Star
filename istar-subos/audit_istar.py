#!/usr/bin/env python3
"""audit_istar.py — Zero-import standalone cryptographic & zero-float auditor
for the istar-subos repository (Python stdlib only; no numpy/scipy/third-party deps).

Verifies:
  1. spec/istar_tables.json canonical SHA-256 & group axioms (identity, inverses,
     central Z_2 commutation, fail-closed trap absorption 120..127).
  2. rtl/istar_mul_rom.mem + rtl/istar_inv_rom.mem exact SHA-256 match.
  3. Every JSON receipt in receipts/ for:
       - Strict zero-float compliance (contains_float == False)
       - Exact canonical SHA-256 digest match
       - Canonical table SHA-256 lock match (when present)
"""
from __future__ import annotations
import glob
import hashlib
import json
import os
import sys


def contains_float(obj) -> bool:
    if isinstance(obj, float):
        return True
    if isinstance(obj, dict):
        return any(contains_float(k) or contains_float(v) for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        return any(contains_float(v) for v in obj)
    return False


def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def main() -> int:
    root = os.path.dirname(os.path.abspath(__file__))

    # 1. Audit canonical spec/istar_tables.json
    tbl_path = os.path.join(root, "spec", "istar_tables.json")
    with open(tbl_path) as f:
        tbl = json.load(f)
    assert not contains_float(tbl), "FAIL: float leaked into istar_tables.json!"
    mul_128 = tbl["mul_128"]
    inv_128 = tbl["inv_128"]
    assert len(mul_128) == 128 and all(len(r) == 128 for r in mul_128)
    assert len(inv_128) == 128

    flat_mul = bytes(v for r in mul_128 for v in r)
    flat_inv = bytes(inv_128)
    calc_sha = hashlib.sha256(flat_mul + flat_inv).hexdigest()
    assert calc_sha == tbl["table_sha256"], f"FAIL: table SHA mismatch {calc_sha} != {tbl['table_sha256']}"

    # Group axioms & fail-closed traps
    for a in range(128):
        if a < 120:
            assert mul_128[0][a] == a and mul_128[a][0] == a
            assert mul_128[a][inv_128[a]] == 0 and mul_128[inv_128[a]][a] == 0
            assert mul_128[1][a] == mul_128[a][1]
        else:
            assert inv_128[a] == a
        for b in range(128):
            p = mul_128[a][b]
            if a >= 120:
                assert p == a
            elif b >= 120:
                assert p == b
            else:
                assert 0 <= p < 120
    print(f"[AUDIT PASS] spec/istar_tables.json exact zero-float & axioms (SHA-256={calc_sha[:16]}...)")

    # 2. Audit Verilog ROM .mem files against canonical SHA-256
    mul_mem = os.path.join(root, "rtl", "istar_mul_rom.mem")
    inv_mem = os.path.join(root, "rtl", "istar_inv_rom.mem")
    with open(mul_mem) as f:
        rm = bytes(int(line.strip(), 16) for line in f if line.strip())
    with open(inv_mem) as f:
        ri = bytes(int(line.strip(), 16) for line in f if line.strip())
    assert len(rm) == 16384 and len(ri) == 128
    rom_sha = hashlib.sha256(rm + ri).hexdigest()
    assert rom_sha == calc_sha, f"FAIL: RTL ROM SHA mismatch {rom_sha} != {calc_sha}"
    print(f"[AUDIT PASS] rtl/*.mem ROMs bit-exact parity (SHA-256={rom_sha[:16]}...)")

    # 3. Audit every signed receipt in receipts/
    receipt_files = sorted(glob.glob(os.path.join(root, "receipts", "*.json")))
    assert len(receipt_files) > 0, "FAIL: no receipts found!"
    for rf in receipt_files:
        with open(rf) as f:
            rec = json.load(f)
        assert not contains_float(rec), f"FAIL: float found in {rf}"
        claimed = rec.get("receipt_sha256")
        assert isinstance(claimed, str) and len(claimed) == 64, f"FAIL: missing digest in {rf}"
        body = {k: v for k, v in rec.items() if k != "receipt_sha256"}
        actual = hashlib.sha256(canonical_json(body).encode("ascii")).hexdigest()
        assert actual == claimed, f"FAIL: SHA-256 tamper detected in {rf}: {actual} != {claimed}"
        for k in ("table_sha256", "canonical_table_sha256"):
            if k in rec:
                assert rec[k] == calc_sha, f"FAIL: table SHA drift in {rf}"
        print(f"[AUDIT PASS] receipts/{os.path.basename(rf):38s} (zero-float, SHA-256={claimed[:16]}...)")

    print(f"ALL AUDITS PASSED ({len(receipt_files)} receipts + canonical spec + RTL ROMs verified).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
