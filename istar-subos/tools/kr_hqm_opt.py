#!/usr/bin/env python3
"""
kr_hqm_opt.py — Standalone KR-HQM v0.8 Compiler Driver CLI.
Accepts unmodified `.c` files (via real GCC `-O1 -fdump-tree-ssa` GIMPLE SSA) or `.ll` files
(via LLVM-IR SSA), runs automatic purity auditing + algebraic monoid discovery (Tier 1S
word-monoids + Finite-State KR-HQM Stage-1/Stage-2 synthesis), compiles 3-target HAL `.so`
artifacts (`scalar` / `portable_vec` / `native_avx2`, 0 warnings under `-Wall -Wextra -Werror`),
and emits a strict zero-float SHA-256 compilation certificate.
"""
from __future__ import annotations
import argparse, json, os, sys, time
from typing import Any, Dict, List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kr_hqm_gimple_pass import extract_c_file_via_gcc_ssa
from kr_hqm_frontends import extract_llvm_loop
from kr_hqm_v07_universal import compile_fsm_for_target
from receipt_utils import sign_receipt, to_ppm, contains_float

def compile_unit(input_path: str, out_dir: str, targets: List[str], max_states: int = 512) -> Dict[str, Any]:
    t0 = time.perf_counter()
    os.makedirs(out_dir, exist_ok=True)
    ext = os.path.splitext(input_path)[1].lower()
    if ext == ".c":
        extracted = extract_c_file_via_gcc_ssa(input_path, max_states=max_states)
        frontend = "GCC_GIMPLE_SSA"
    elif ext == ".ll":
        ir_txt = open(input_path).read()
        ex = extract_llvm_loop(ir_txt, max_states=max_states)
        extracted = {ex.get("name", "llvm_fn"): ex}
        frontend = "LLVM_IR_SSA"
    else:
        raise ValueError(f"Unsupported input extension: {ext} (expected .c or .ll)")

    results: Dict[str, Any] = {}
    for fn_name, ex in extracted.items():
        if not ex["ok"]:
            results[fn_name] = {
                "ok": False, "frontend": frontend, "tier": ex["tier"],
                "violations": ex.get("violations", []),
            }
            continue
        if ex["tier"] == "FSM_EXTRACTED":
            tgt_meta = {}
            for tgt in targets:
                meta, _, c_path = compile_fsm_for_target(
                    f"opt_{fn_name}", tgt, ex["n_states"], ex["n_syms"],
                    ex["trans"], ex["obs"], out_dir, emit_target=1,
                )
                tgt_meta[tgt] = {
                    "minimal_states": meta["minimal_states"],
                    "n_classes": meta["n_classes"],
                    "stage2_accel": meta["stage2_accel"],
                    "trap_zero_enabled": meta["trap_zero_enabled"],
                    "zero_x86_intrinsics": meta["zero_x86_intrinsics"],
                    "c_file": os.path.basename(c_path),
                }
            results[fn_name] = {
                "ok": True, "frontend": frontend, "tier": "FSM_COMPILED_3TARGET",
                "raw_states": ex["n_states"], "targets": tgt_meta,
            }
        else:
            # Tier 1S Infinite-State Word-Monoid discovered!
            clean_params = {
                k: v for k, v in ex.items()
                if k not in ("ok", "frontend", "name", "tier", "parse_ms") and isinstance(v, (int, bool, str))
            }
            results[fn_name] = {
                "ok": True, "frontend": frontend, "tier": ex["tier"],
                "word_monoid_params": clean_params,
            }

    cert = sign_receipt({
        "schema": "istar.kr_hqm_opt_certificate.v1",
        "input_file": os.path.basename(input_path),
        "frontend": frontend,
        "targets_requested": targets,
        "elapsed_ms": int(round((time.perf_counter() - t0) * 1000.0)),
        "functions": results,
    })
    assert not contains_float(cert)
    cert_path = os.path.join(out_dir, f"{os.path.splitext(os.path.basename(input_path))[0]}_opt_cert.json")
    open(cert_path, "w").write(json.dumps(cert, indent=2, sort_keys=True))
    return cert

def main():
    ap = argparse.ArgumentParser(description="KR-HQM v0.8 Standalone Compiler Driver")
    ap.add_argument("--input", required=True, help="Input .c or .ll file")
    ap.add_argument("--out", default="build_v08", help="Output build directory")
    ap.add_argument("--target", default="all", choices=["scalar", "portable_vec", "native_avx2", "all"])
    ap.add_argument("--max-states", type=int, default=512)
    args = ap.parse_args()
    targets = ["scalar", "portable_vec", "native_avx2"] if args.target == "all" else [args.target]
    cert = compile_unit(args.input, args.out, targets, max_states=args.max_states)
    print(f"kr-hqm-opt [{cert['frontend']}] {cert['input_file']} -> {len(cert['functions'])} functions in {cert['elapsed_ms']} ms")
    for fn, info in cert["functions"].items():
        if info["ok"] and info["tier"] == "FSM_COMPILED_3TARGET":
            m0 = info["targets"][targets[0]]
            print(f"  + {fn:18s} -> {m0['minimal_states']:2d} st ({m0['n_classes']:2d} cls) | {m0['stage2_accel']}{'+TZ' if m0['trap_zero_enabled'] else ''} | targets={list(info['targets'].keys())}")
        elif info["ok"]:
            print(f"  + {fn:18s} -> {info['tier']} | {info['word_monoid_params']}")
        else:
            print(f"  - {fn:18s} -> REFUSED {info['tier']} ({info['violations']})")
    print("OPT CERTIFICATE SHA-256:", cert["receipt_sha256"])

if __name__ == "__main__":
    main()
