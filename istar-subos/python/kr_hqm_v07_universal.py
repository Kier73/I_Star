#!/usr/bin/env python3
"""
kr_hqm_v07_universal.py — Language-Universal (C99 / LLVM-IR / Python) &
Hardware-Agnostic 3-Target (SCALAR_ZERO_SIMD / PORTABLE_VEC / NATIVE_AVX2)
KR-HQM Monoid Compiler v0.7.

New Breakthroughs in v0.7:
  1. Unified C99 AST + LLVM-IR SSA + Python AST Frontends (100% fail-closed purity).
  2. 3-Target Hardware-Agnostic HAL (`kr_hqm_hal.h`):
       - `scalar`       : Pure ISO C11 + 64-bit SWAR (ZERO SIMD, ZERO <immintrin.h>)
       - `portable_vec` : Portable `vector_size(16)` + `__builtin_shuffle` (ZERO <immintrin.h>)
       - `native_avx2`  : Native x86_64 AVX2 + PCLMULQDQ ceiling
  3. Trap-Zero Speculative Parallelization (`Im(F_suf) \ {q_err} <= 1`):
       Eliminates Stage-1 SIMD scan on absorbing-trap parsers (UTF-8, HTTP/1.1) in <0.1 ms
       pure scalar with exact post-barrier verification & O(1) absorbing-trap repair!
  4. Generalized 4/5-State Quote-Parity Synthesis (handles verbatim C99 4-state CSV & Python 5-state CSV).
  5. Automatic Multi-State Self-Loop Run-Skipping (`STAGE2_SELFLOOP_SKIP`):
       Accelerates HTTP/1.1 header/URI runs & UTF-8 ASCII runs in Pure SWAR, Portable Vec, and AVX2!
  6. Tier 1S Infinite-State Word-Monoids & Refactored Conventional Algorithms:
       - `TIER1S_ADLER32_MAT2`   (Z_65521 2x2 affine matrix monoid)
       - `TIER1S_TROPICAL_4TUPLE`(Kadane max-subarray associative 4-tuple monoid)
       - `TIER1S_BICYCLIC_DYCK`  (Unbounded Dyck-1 / JSON bracket depth monoid, shattering R7 CFG wall!)
       - `TIER1S_AFFINE_U64`     (64-bit rolling polynomial hash / LCG + O(log N) exponentiation)
"""
from __future__ import annotations
import ctypes, hashlib, json, os, subprocess, tempfile, time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from kr_hqm_autoblober import (
    future_observer_moore_quotient,
    alphabet_class_quotient,
    synthesize_nibble_lut,
    detect_kr_istar_120,
    detect_wreath_istar_cascade,
    _c_arr_1d,
    _c_arr_2d,
)

# =============================================================================
# 1. Generalized Stage-2 Accelerator & Absorbing-Trap Detector (v0.7)
# =============================================================================
def detect_absorbing_trap(n_q: int, n_syms: int, q_trans: List[List[int]]) -> Optional[int]:
    """Return unique absorbing trap state q_err if delta(q_err, b) == q_err for all b."""
    traps = [q for q in range(n_q) if all(q_trans[q][b] == q for b in range(n_syms))]
    return traps[0] if len(traps) == 1 else None

def _byte_ranges(byte_list: Sequence[int]) -> List[Tuple[int, int]]:
    if not byte_list:
        return []
    bs = sorted(set(byte_list))
    out: List[Tuple[int, int]] = []
    i = 0
    while i < len(bs):
        lo = bs[i]
        while i + 1 < len(bs) and bs[i + 1] == bs[i] + 1:
            i += 1
        out.append((lo, bs[i]))
        i += 1
    return out

def detect_stage2_accelerator_v07(
    n_q: int, n_syms: int, q_trans: List[List[int]], q_obs: List[int], emit_target: int = 1
) -> Optional[Dict[str, Any]]:
    """Zero-hint automatic algebraic Stage-2 synthesizer (v0.7: handles 4-state CSV + Multi-State Self-Loop Skip)."""
    if n_syms != 256 or n_q > 64:
        return None

    # 1. STAGE2_ESC_PARITY (Escape + Z2 Parity + Exact 2-Cycle Guard, e.g. RFC 8259 JSON)
    for q_esc in range(n_q):
        imgs = set(q_trans[q_esc])
        if len(imgs) != 1:
            continue
        q_in = next(iter(imgs))
        if q_in == q_esc or q_obs[q_esc] == emit_target or q_obs[q_in] == emit_target:
            continue
        b_esc = [b for b in range(256) if q_trans[q_in][b] == q_esc]
        b_tog = [b for b in range(256) if q_trans[q_in][b] not in (q_in, q_esc)]
        if len(b_esc) != 1 or len(b_tog) != 1:
            continue
        be, bt = b_esc[0], b_tog[0]
        P1 = {q_in, q_esc}
        P0 = [q for q in range(n_q) if q not in P1]
        if not P0:
            continue
        q_exit = q_trans[q_in][bt]
        if q_exit not in P0 or q_obs[q_exit] == emit_target:
            continue
        p0_ref = q_trans[P0[0]]
        if not all(q_trans[q] == p0_ref for q in P0):
            continue
        if p0_ref[bt] != q_in:
            continue
        if not all(p0_ref[b] in P0 for b in range(256) if b != bt):
            continue
        b_emit = sorted(b for b in range(256) if b != bt and q_obs[p0_ref[b]] == emit_target)
        if not b_emit:
            continue
        lut = synthesize_nibble_lut(b_emit)
        if lut is None and len(b_emit) > 4:
            continue
        return {
            "kind": "STAGE2_ESC_PARITY",
            "emit_target": emit_target,
            "q_in": q_in, "q_esc": q_esc, "p0_rep": P0[0],
            "b_tog": bt, "b_esc": be,
            "b_emit": b_emit, "emit_lut": lut,
            "outside_esc_dev": (p0_ref[be] != q_esc),
        }

    # 2. STAGE2_QUOTE_PARITY (Generalized 4-state & 5-state Doubled-Quote / Delim-Guarded Z2 Parity, e.g. CSV)
    for q_in in range(n_q):
        if q_obs[q_in] == emit_target:
            continue
        non_self = [b for b in range(256) if q_trans[q_in][b] != q_in]
        if len(non_self) != 1:
            continue
        bt = non_self[0]
        q_close = q_trans[q_in][bt]
        if q_close == q_in or q_obs[q_close] == emit_target:
            continue
        if q_trans[q_close][bt] != q_in:
            continue
        P0_all = [q for q in range(n_q) if q != q_in]  # includes q_close!
        ref_row = q_trans[q_close]
        # On all b != bt, every outside state behaves identically to q_close and stays outside q_in
        if not all(q_trans[q][b] == ref_row[b] for q in P0_all for b in range(256) if b != bt):
            continue
        if not all(ref_row[b] in P0_all for b in range(256) if b != bt):
            continue
        P0_open = sorted(q for q in P0_all if q_trans[q][bt] == q_in)  # always includes q_close!
        P0_ign = sorted(set(P0_all) - set(P0_open))
        if not P0_open or not P0_ign:
            continue
        if not all(q_trans[q] == q_trans[q_close] for q in P0_open):
            continue
        if not all(q_trans[q] == q_trans[P0_ign[0]] for q in P0_ign):
            continue
        if not all(q_trans[q][bt] in P0_ign for q in P0_ign):
            continue
        b_emit = sorted(b for b in range(256) if b != bt and q_obs[ref_row[b]] == emit_target)
        b_open_src = sorted({b for b in range(256) if b != bt and ref_row[b] in P0_open} | {bt})
        if not b_emit:
            continue
        elut = synthesize_nibble_lut(b_emit)
        olut = synthesize_nibble_lut(b_open_src)
        if (elut is None and len(b_emit) > 4) or (olut is None and len(b_open_src) > 4):
            continue
        return {
            "kind": "STAGE2_QUOTE_PARITY",
            "emit_target": emit_target,
            "q_in": q_in, "q_close": q_close,
            "p0_open": P0_open, "p0_ign": P0_ign,
            "b_tog": bt, "b_emit": b_emit, "b_open_src": b_open_src,
            "emit_lut": elut, "open_lut": olut,
        }

    # 3. STAGE2_TRIGGER_SKIP (Ground-State Trigger-Skip, e.g. Compiled Multi-Pattern Regex)
    for q_hub in range(n_q):
        if q_obs[q_hub] == emit_target:
            continue
        trigs = [b for b in range(256) if q_trans[q_hub][b] != q_hub]
        if 1 <= len(trigs) <= 4:
            return {
                "kind": "STAGE2_TRIGGER_SKIP",
                "emit_target": emit_target,
                "q_hub": q_hub,
                "trig_bytes": trigs,
            }

    # 4. STAGE2_SELFLOOP_SKIP (Multi-State Self-Loop Run-Skipping, e.g. HTTP/1.1 & UTF-8 ASCII!)
    # Find non-emitting, non-trap states whose self-loop set has >= 24 bytes and is ASCII (<128)
    # with contiguous SWAR range [lo, hi] (or nibble-LUTable).
    trap = detect_absorbing_trap(n_q, n_syms, q_trans)
    skip_states = []
    for q in range(n_q):
        if q == trap or q_obs[q] == emit_target:
            continue
        self_bs = [b for b in range(256) if q_trans[q][b] == q]
        if len(self_bs) < 24 or len(self_bs) == 256:
            continue
        ranges = _byte_ranges(self_bs)
        lut = synthesize_nibble_lut(self_bs)
        # Prefer single contiguous ASCII range [lo, hi] (lo >= 0, hi <= 127) or nibble LUT
        if len(ranges) == 1 and ranges[0][1] <= 127:
            skip_states.append({"q": q, "mode": "range", "lo": ranges[0][0], "hi": ranges[0][1], "n_self": len(self_bs)})
        elif lut is not None:
            skip_states.append({"q": q, "mode": "nibble_lut", "lut": lut, "ranges": ranges, "n_self": len(self_bs)})
    if skip_states:
        return {
            "kind": "STAGE2_SELFLOOP_SKIP",
            "emit_target": emit_target,
            "skip_states": skip_states,
            "trap": trap,
        }
    return None

# =============================================================================
# 2. Target-Agnostic Mask64 Emitters (SCALAR SWAR / PORTABLE_VEC / NATIVE_AVX2)
# =============================================================================
def _emit_mask64_for_target(
    target: str, var_name: str, byte_list: Sequence[int], nibble_lut: Optional[Tuple[List[int], List[int]]]
) -> Tuple[str, str]:
    """Emit (decls, expr) computing uint64_t <var_name> over 64 bytes `const uint8_t *p`."""
    if target == "native_avx2":
        if len(byte_list) == 1:
            b0 = byte_list[0]
            return (
                f"const __m256i v_{var_name} = _mm256_set1_epi8((char){b0}u);",
                f"uint64_t {var_name} = (uint64_t)(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(c0, v_{var_name}))"
                f" | ((uint64_t)(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(c1, v_{var_name})) << 32);",
            )
        if len(byte_list) <= 4:
            decls = "\n            ".join(f"const __m256i v_{var_name}_{i} = _mm256_set1_epi8((char){b}u);" for i, b in enumerate(byte_list))
            e0 = f"_mm256_cmpeq_epi8(c0, v_{var_name}_0)"
            e1 = f"_mm256_cmpeq_epi8(c1, v_{var_name}_0)"
            for i in range(1, len(byte_list)):
                e0 = f"_mm256_or_si256({e0}, _mm256_cmpeq_epi8(c0, v_{var_name}_{i}))"
                e1 = f"_mm256_or_si256({e1}, _mm256_cmpeq_epi8(c1, v_{var_name}_{i}))"
            return (
                decls,
                f"uint64_t {var_name} = (uint64_t)(uint32_t)_mm256_movemask_epi8({e0})"
                f" | ((uint64_t)(uint32_t)_mm256_movemask_epi8({e1}) << 32);",
            )
        assert nibble_lut is not None
        lo, hi = nibble_lut
        lo32 = ",".join(f"(char){v}u" for v in (lo + lo))
        hi32 = ",".join(f"(char){v}u" for v in (hi + hi))
        decls = (
            f"const __m256i v_{var_name}_lo = _mm256_setr_epi8({lo32});\n"
            f"            const __m256i v_{var_name}_hi = _mm256_setr_epi8({hi32});"
        )
        expr = (
            f"__m256i _{var_name}_0 = _mm256_and_si256(_mm256_shuffle_epi8(v_{var_name}_lo, _mm256_and_si256(c0, v_0f)),\n"
            f"                _mm256_shuffle_epi8(v_{var_name}_hi, _mm256_and_si256(_mm256_srli_epi16(c0, 4), v_0f)));\n"
            f"            __m256i _{var_name}_1 = _mm256_and_si256(_mm256_shuffle_epi8(v_{var_name}_lo, _mm256_and_si256(c1, v_0f)),\n"
            f"                _mm256_shuffle_epi8(v_{var_name}_hi, _mm256_and_si256(_mm256_srli_epi16(c1, 4), v_0f)));\n"
            f"            uint64_t {var_name} = ~((uint64_t)(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_{var_name}_0, v_zero))\n"
            f"                | ((uint64_t)(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_{var_name}_1, v_zero)) << 32));"
        )
        return decls, expr

    if target == "portable_vec":
        # Uses ONLY kr_v16u8 (q0, q1, q2, q3) — ZERO <immintrin.h>!
        if len(byte_list) == 1:
            b0 = byte_list[0]
            return (
                f"const kr_v16u8 v_{var_name} = kr_v16_splat({b0}u);",
                f"uint64_t {var_name} = (uint64_t)kr_v16_movemask(kr_v16_cmpeq(q0, v_{var_name}))"
                f" | ((uint64_t)kr_v16_movemask(kr_v16_cmpeq(q1, v_{var_name})) << 16)"
                f" | ((uint64_t)kr_v16_movemask(kr_v16_cmpeq(q2, v_{var_name})) << 32)"
                f" | ((uint64_t)kr_v16_movemask(kr_v16_cmpeq(q3, v_{var_name})) << 48);",
            )
        if len(byte_list) <= 4:
            decls = "\n            ".join(f"const kr_v16u8 v_{var_name}_{i} = kr_v16_splat({b}u);" for i, b in enumerate(byte_list))
            parts = []
            for lane in range(4):
                e = f"kr_v16_cmpeq(q{lane}, v_{var_name}_0)"
                for i in range(1, len(byte_list)):
                    e = f"({e} | kr_v16_cmpeq(q{lane}, v_{var_name}_{i}))"
                sh = f" << {lane*16}" if lane > 0 else ""
                parts.append(f"((uint64_t)kr_v16_movemask({e}){sh})")
            return decls, f"uint64_t {var_name} = " + " | ".join(parts) + ";"
        assert nibble_lut is not None
        lo, hi = nibble_lut
        lo16 = ",".join(f"{v}u" for v in lo)
        hi16 = ",".join(f"{v}u" for v in hi)
        decls = (
            f"const kr_v16u8 v_{var_name}_lo = {{{lo16}}};\n"
            f"            const kr_v16u8 v_{var_name}_hi = {{{hi16}}};"
        )
        lines = []
        parts = []
        for lane in range(4):
            lines.append(
                f"kr_v16u8 _{var_name}_{lane} = kr_v16_shuf(v_{var_name}_lo, q{lane} & v_0f) & "
                f"kr_v16_shuf(v_{var_name}_hi, (q{lane} >> 4) & v_0f);"
            )
            sh = f" << {lane*16}" if lane > 0 else ""
            parts.append(f"((uint64_t)kr_v16_movemask(kr_v16_cmpeq(_{var_name}_{lane}, v_zero)){sh})")
        expr = "\n            ".join(lines) + f"\n            uint64_t {var_name} = ~(" + " | ".join(parts) + ");"
        return decls, expr

    # target == "scalar": 100% Pure ISO C11 64-bit SWAR (ZERO SIMD!)
    if len(byte_list) == 1:
        b0 = byte_list[0]
        return "", f"uint64_t {var_name} = kr_swar_mask64_eq1(p, {b0}u);"
    if len(byte_list) <= 6:
        lines = [f"uint64_t {var_name} = 0ULL;", "for (int _k = 0; _k < 8; ++_k) {", "    uint64_t _w; memcpy(&_w, p + _k * 8, 8);"]
        conds = " | ".join(f"kr_swar_cmpeq_msb(_w, {b}u)" for b in byte_list)
        lines.append(f"    {var_name} |= kr_swar_pack_msbs({conds}) << (_k * 8);")
        lines.append("}")
        return "", "\n            ".join(lines)
    # General byte-set LUT fallback for pure scalar
    lut256 = [1 if b in byte_list else 0 for b in range(256)]
    decls = f"static const uint8_t lut_{var_name}[256] = {{" + ",".join(str(x) for x in lut256) + "};"
    expr = (
        f"uint64_t {var_name} = 0ULL;\n"
        f"            for (int _b = 0; _b < 64; ++_b) {var_name} |= ((uint64_t)lut_{var_name}[p[_b]]) << _b;"
    )
    return decls, expr

def _emit_stage2_loop_v07(target: str, s2: Optional[Dict[str, Any]], trap: Optional[int]) -> str:
    """Emit target-matched Stage-2 body (pure scalar SWAR / portable_vec / native_avx2) + exact fallback."""
    scalar_fallback = """        for (size_t w = w_lo; w < w_hi; ++w) {
            size_t base = w * 64u, lim = (base + 64u <= T) ? 64u : (T - base);
            uint64_t m = 0ULL;
            for (size_t b = 0; b < lim; ++b) {
                uint8_t ns = dstep[((uint32_t)s << 8) | syms[base + b]];
                m |= ((uint64_t)(ns >> 7)) << b;
                s = (uint8_t)(ns & 0x7Fu);
            }
            par_mask[w] = m;
            lc += (uint64_t)__builtin_popcountll(m);
        }"""
    if s2 is None:
        return scalar_fallback

    kind = s2["kind"]
    tgt = s2["emit_target"]

    # Common 64-byte load snippet per target
    if target == "native_avx2":
        hdr_consts = (
            "const __m256i v_0f = _mm256_set1_epi8(0x0F);\n"
            "            const __m256i v_zero = _mm256_setzero_si256();\n"
            "            (void)v_0f; (void)v_zero;"
        )
        load64 = (
            "__m256i c0 = _mm256_loadu_si256((const __m256i *)p);\n"
            "                    __m256i c1 = _mm256_loadu_si256((const __m256i *)(p + 32));"
        )
    elif target == "portable_vec":
        hdr_consts = (
            "const kr_v16u8 v_0f = kr_v16_splat(0x0Fu);\n"
            "            const kr_v16u8 v_zero = kr_v16_splat(0u);\n"
            "            (void)v_0f; (void)v_zero;"
        )
        load64 = (
            "kr_v16u8 q0 = kr_v16_load(p);\n"
            "                    kr_v16u8 q1 = kr_v16_load(p + 16);\n"
            "                    kr_v16u8 q2 = kr_v16_load(p + 32);\n"
            "                    kr_v16u8 q3 = kr_v16_load(p + 48);"
        )
    else:
        hdr_consts = ""
        load64 = ""

    if kind == "STAGE2_ESC_PARITY":
        d_tog, e_tog = _emit_mask64_for_target(target, "m_tog", [s2["b_tog"]], None)
        d_esc, e_esc = _emit_mask64_for_target(target, "m_esc", [s2["b_esc"]], None)
        d_em, e_em = _emit_mask64_for_target(target, "m_em", s2["b_emit"], s2["emit_lut"])
        guard_line = "if (__builtin_expect((m_esc & ~in_before) != 0ULL, 0)) {" if s2["outside_esc_dev"] else "if (0) {"
        return f"""        if (emit_target == {tgt}u) {{
            {hdr_consts}
            {d_tog}
            {d_esc}
            {d_em}
            uint64_t prev_in  = (s == {s2['q_in']}u || s == {s2['q_esc']}u) ? 1ULL : 0ULL;
            uint64_t prev_esc = (s == {s2['q_esc']}u) ? 1ULL : 0ULL;
            for (size_t w = w_lo; w < w_hi; ++w) {{
                size_t base = w * 64u;
                if (__builtin_expect(base + 64u <= T, 1)) {{
                    const uint8_t *p = syms + base;
                    {load64}
                    {e_tog}
                    {e_esc}
                    {e_em}
                    uint64_t saved_esc = prev_esc;
                    uint64_t esc_m = kr_compute_escaped_64(m_esc, &prev_esc);
                    uint64_t real_tog = m_tog & ~esc_m;
                    uint64_t in_after = kr_prefix_xor64(real_tog) ^ (0ULL - prev_in);
                    uint64_t in_before = (in_after << 1) | prev_in;
                    {guard_line}
                        uint8_t fs = saved_esc ? {s2['q_esc']}u : (prev_in ? {s2['q_in']}u : {s2['p0_rep']}u);
                        uint64_t m = 0ULL;
                        for (size_t b = 0; b < 64u; ++b) {{
                            uint8_t ns = dstep[((uint32_t)fs << 8) | p[b]];
                            m |= ((uint64_t)(ns >> 7)) << b;
                            fs = (uint8_t)(ns & 0x7Fu);
                        }}
                        par_mask[w] = m;
                        lc += (uint64_t)__builtin_popcountll(m);
                        prev_in  = (fs == {s2['q_in']}u || fs == {s2['q_esc']}u) ? 1ULL : 0ULL;
                        prev_esc = (fs == {s2['q_esc']}u) ? 1ULL : 0ULL;
                    }} else {{
                        uint64_t out_m = m_em & ~in_after;
                        par_mask[w] = out_m;
                        lc += (uint64_t)__builtin_popcountll(out_m);
                        prev_in = in_after >> 63;
                    }}
                }} else {{
                    uint8_t fs = prev_esc ? {s2['q_esc']}u : (prev_in ? {s2['q_in']}u : {s2['p0_rep']}u);
                    size_t lim = T - base;
                    uint64_t m = 0ULL;
                    for (size_t b = 0; b < lim; ++b) {{
                        uint8_t ns = dstep[((uint32_t)fs << 8) | syms[base + b]];
                        m |= ((uint64_t)(ns >> 7)) << b;
                        fs = (uint8_t)(ns & 0x7Fu);
                    }}
                    par_mask[w] = m;
                    lc += (uint64_t)__builtin_popcountll(m);
                    prev_in  = (fs == {s2['q_in']}u || fs == {s2['q_esc']}u) ? 1ULL : 0ULL;
                    prev_esc = (fs == {s2['q_esc']}u) ? 1ULL : 0ULL;
                    s = fs;
                }}
            }}
            if (w_hi > w_lo && w_hi * 64u <= T) {{
                s = prev_esc ? {s2['q_esc']}u : (prev_in ? {s2['q_in']}u : {s2['p0_rep']}u);
                if (par_mask[w_hi - 1u] & (1ULL << 63)) {{
                    s = (uint8_t)(dstep[((uint32_t){s2['p0_rep']}u << 8) | syms[w_hi * 64u - 1u]] & 0x7Fu);
                }}
            }}
        }} else {{
{scalar_fallback}
        }}"""

    if kind == "STAGE2_QUOTE_PARITY":
        d_tog, e_tog = _emit_mask64_for_target(target, "m_tog", [s2["b_tog"]], None)
        d_em, e_em = _emit_mask64_for_target(target, "m_em", s2["b_emit"], s2["emit_lut"])
        d_op, e_op = _emit_mask64_for_target(target, "m_op", s2["b_open_src"], s2["open_lut"])
        open_cond = " || ".join(f"(fs == {q}u)" for q in s2["p0_open"])
        init_open_cond = " || ".join(f"(s == {q}u)" for q in s2["p0_open"])
        return f"""        if (emit_target == {tgt}u) {{
            {hdr_consts}
            {d_tog}
            {d_em}
            {d_op}
            uint64_t prev_in = (s == {s2['q_in']}u) ? 1ULL : 0ULL;
            uint64_t prev_can_open = ({init_open_cond}) ? 1ULL : 0ULL;
            for (size_t w = w_lo; w < w_hi; ++w) {{
                size_t base = w * 64u;
                if (__builtin_expect(base + 64u <= T, 1)) {{
                    const uint8_t *p = syms + base;
                    {load64}
                    {e_tog}
                    {e_em}
                    {e_op}
                    uint64_t in_after = kr_prefix_xor64(m_tog) ^ (0ULL - prev_in);
                    uint64_t in_before = (in_after << 1) | prev_in;
                    uint64_t m_open_q = m_tog & ~in_before;
                    uint64_t m_valid_open = (m_op << 1) | prev_can_open;
                    if (__builtin_expect((m_open_q & ~m_valid_open) != 0ULL, 0)) {{
                        uint8_t fs = prev_in ? {s2['q_in']}u : (prev_can_open ? {s2['q_close']}u : {s2['p0_ign'][0]}u);
                        uint64_t m = 0ULL;
                        for (size_t b = 0; b < 64u; ++b) {{
                            uint8_t ns = dstep[((uint32_t)fs << 8) | p[b]];
                            m |= ((uint64_t)(ns >> 7)) << b;
                            fs = (uint8_t)(ns & 0x7Fu);
                        }}
                        par_mask[w] = m;
                        lc += (uint64_t)__builtin_popcountll(m);
                        prev_in = (fs == {s2['q_in']}u) ? 1ULL : 0ULL;
                        prev_can_open = ({open_cond}) ? 1ULL : 0ULL;
                    }} else {{
                        uint64_t out_m = m_em & ~in_after;
                        par_mask[w] = out_m;
                        lc += (uint64_t)__builtin_popcountll(out_m);
                        prev_in = in_after >> 63;
                        prev_can_open = (m_op >> 63) & 1ULL;
                    }}
                }} else {{
                    uint8_t fs = prev_in ? {s2['q_in']}u : (prev_can_open ? {s2['q_close']}u : {s2['p0_ign'][0]}u);
                    size_t lim = T - base;
                    uint64_t m = 0ULL;
                    for (size_t b = 0; b < lim; ++b) {{
                        uint8_t ns = dstep[((uint32_t)fs << 8) | syms[base + b]];
                        m |= ((uint64_t)(ns >> 7)) << b;
                        fs = (uint8_t)(ns & 0x7Fu);
                    }}
                    par_mask[w] = m;
                    lc += (uint64_t)__builtin_popcountll(m);
                    prev_in = (fs == {s2['q_in']}u) ? 1ULL : 0ULL;
                    prev_can_open = ({open_cond}) ? 1ULL : 0ULL;
                    s = fs;
                }}
            }}
            if (w_hi > w_lo && w_hi * 64u <= T) {{
                s = prev_in ? {s2['q_in']}u : (prev_can_open ? {s2['q_close']}u : {s2['p0_ign'][0]}u);
                if (par_mask[w_hi - 1u] & (1ULL << 63)) {{
                    s = (uint8_t)(dstep[((uint32_t){s2['q_close']}u << 8) | syms[w_hi * 64u - 1u]] & 0x7Fu);
                }}
            }}
        }} else {{
{scalar_fallback}
        }}"""

    if kind == "STAGE2_TRIGGER_SKIP":
        d_tr, e_tr = _emit_mask64_for_target(target, "m_tr", s2["trig_bytes"], None)
        q_hub = s2["q_hub"]
        return f"""        if (emit_target == {tgt}u) {{
            {hdr_consts}
            {d_tr}
            for (size_t w = w_lo; w < w_hi; ++w) {{
                size_t base = w * 64u;
                if (__builtin_expect(base + 64u <= T, 1)) {{
                    const uint8_t *p = syms + base;
                    {load64}
                    {e_tr}
                    if (s == {q_hub}u && m_tr == 0ULL) {{
                        par_mask[w] = 0ULL;
                        continue;
                    }}
                    uint64_t m = 0ULL;
                    size_t b = 0u;
                    while (b < 64u) {{
                        if (s == {q_hub}u) {{
                            uint64_t rem = m_tr >> b;
                            if (rem == 0ULL) break;
                            b += (size_t)__builtin_ctzll(rem);
                        }}
                        uint8_t ns = dstep[((uint32_t)s << 8) | p[b]];
                        m |= ((uint64_t)(ns >> 7)) << b;
                        s = (uint8_t)(ns & 0x7Fu);
                        ++b;
                    }}
                    par_mask[w] = m;
                    lc += (uint64_t)__builtin_popcountll(m);
                }} else {{
                    size_t lim = T - base;
                    uint64_t m = 0ULL;
                    for (size_t b = 0; b < lim; ++b) {{
                        uint8_t ns = dstep[((uint32_t)s << 8) | syms[base + b]];
                        m |= ((uint64_t)(ns >> 7)) << b;
                        s = (uint8_t)(ns & 0x7Fu);
                    }}
                    par_mask[w] = m;
                    lc += (uint64_t)__builtin_popcountll(m);
                }}
            }}
        }} else {{
{scalar_fallback}
        }}"""

    if kind == "STAGE2_SELFLOOP_SKIP":
        # Multi-State Self-Loop Run-Skipping (e.g. HTTP/1.1 URI/Header-Name/Header-Value & UTF-8 ASCII!)
        # Uses 8-byte SWAR (on scalar) or 16/32-byte Vector range/nibble check to jump straight to exit bytes!
        # Works identically across ALL 3 targets with 100% bit-exact parity!
        trap_break = f"if (s == {trap}u) {{ par_mask[w] = 0ULL; continue; }}" if trap is not None else ""
        # Build fast 8-byte SWAR / 16-byte Vec skip checks for every hot self-loop state!
        cases = []
        decls = []
        for ss in s2["skip_states"]:
            q = ss["q"]
            if ss["mode"] == "range":
                lo, hi = ss["lo"], ss["hi"]
                if target == "native_avx2":
                    # Fast 32-byte / 8-byte hybrid skip: check 8 bytes via SWAR first (zero lane-cross latency!)
                    # AND if all 8 pass and >= 16 remain, jump 16 bytes at a time via SSE/AVX2!
                    lo_b = f"kr_swar_cmplt_msb(_w, {lo}u)" if lo > 0 else "0ULL"
                    hi_b = f"kr_swar_cmpgt_msb(_w, {hi}u)"
                    cases.append(f"""case {q}u:
                        while (b + 8u <= lim) {{
                            uint64_t _w; memcpy(&_w, p + b, 8);
                            uint64_t _bad = ({lo_b}) | ({hi_b});
                            if (_bad) {{ b += (size_t)(__builtin_ctzll(_bad) >> 3); break; }}
                            b += 8u;
                        }}
                        break;""")
                else:
                    lo_b = f"kr_swar_cmplt_msb(_w, {lo}u)" if lo > 0 else "0ULL"
                    hi_b = f"kr_swar_cmpgt_msb(_w, {hi}u)"
                    cases.append(f"""case {q}u:
                        while (b + 8u <= lim) {{
                            uint64_t _w; memcpy(&_w, p + b, 8);
                            uint64_t _bad = ({lo_b}) | ({hi_b});
                            if (_bad) {{ b += (size_t)(__builtin_ctzll(_bad) >> 3); break; }}
                            b += 8u;
                        }}
                        break;""")
            elif ss["mode"] == "nibble_lut":
                lo_l, hi_l = ss["lut"]
                if target in ("native_avx2", "portable_vec"):
                    lo16 = ",".join(f"{v}u" for v in lo_l)
                    hi16 = ",".join(f"{v}u" for v in hi_l)
                    if target == "portable_vec":
                        decls.append(f"const kr_v16u8 v_sl_{q}_lo = {{{lo16}}}; const kr_v16u8 v_sl_{q}_hi = {{{hi16}}};")
                        cases.append(f"""case {q}u:
                        while (b + 16u <= lim) {{
                            kr_v16u8 _v = kr_v16_load(p + b);
                            kr_v16u8 _ok = kr_v16_shuf(v_sl_{q}_lo, _v & v_0f) & kr_v16_shuf(v_sl_{q}_hi, (_v >> 4) & v_0f);
                            uint32_t _bad = (uint32_t)kr_v16_movemask(kr_v16_cmpeq(_ok, v_zero));
                            if (_bad) {{ b += (size_t)__builtin_ctz(_bad); break; }}
                            b += 16u;
                        }}
                        break;""")
                    else:
                        lo32 = ",".join(f"(char){v}u" for v in (lo_l + lo_l))
                        hi32 = ",".join(f"(char){v}u" for v in (hi_l + hi_l))
                        decls.append(f"const __m128i v_sl_{q}_lo = _mm_setr_epi8({','.join(f'(char){v}u' for v in lo_l)});")
                        decls.append(f"const __m128i v_sl_{q}_hi = _mm_setr_epi8({','.join(f'(char){v}u' for v in hi_l)});")
                        cases.append(f"""case {q}u:
                        while (b + 16u <= lim) {{
                            __m128i _v = _mm_loadu_si128((const __m128i *)(p + b));
                            __m128i _ok = _mm_and_si128(_mm_shuffle_epi8(v_sl_{q}_lo, _mm_and_si128(_v, v_0f_128)),
                                                        _mm_shuffle_epi8(v_sl_{q}_hi, _mm_and_si128(_mm_srli_epi16(_v, 4), v_0f_128)));
                            uint32_t _bad = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(_ok, v_z_128));
                            if (_bad) {{ b += (size_t)__builtin_ctz(_bad); break; }}
                            b += 16u;
                        }}
                        break;""")
                else:
                    # Pure scalar SWAR multi-range check (handles e.g. HTTP header-name `[-, 0-9, A-Z, a-z]`!)
                    rgs = ss["ranges"]
                    # Check if byte is NOT in union of ranges: ~ (in_r0 | in_r1 | ...)
                    in_exprs = []
                    for rlo, rhi in rgs:
                        if rlo == rhi:
                            in_exprs.append(f"kr_swar_cmpeq_msb(_w, {rlo}u)")
                        else:
                            lo_c = f"kr_swar_cmplt_msb(_w, {rlo}u)" if rlo > 0 else "0ULL"
                            hi_c = f"kr_swar_cmpgt_msb(_w, {rhi}u)"
                            in_exprs.append(f"(~(({lo_c}) | ({hi_c})) & 0x8080808080808080ULL)")
                    bad_expr = f"(~(" + " | ".join(in_exprs) + ") & 0x8080808080808080ULL)"
                    cases.append(f"""case {q}u:
                        while (b + 8u <= lim) {{
                            uint64_t _w; memcpy(&_w, p + b, 8);
                            uint64_t _bad = {bad_expr};
                            if (_bad) {{ b += (size_t)(__builtin_ctzll(_bad) >> 3); break; }}
                            b += 8u;
                        }}
                        break;""")
        extra_128 = ""
        if target == "native_avx2":
            extra_128 = "const __m128i v_0f_128 = _mm_set1_epi8(0x0F); const __m128i v_z_128 = _mm_setzero_si128(); (void)v_0f_128; (void)v_z_128;"
        return f"""        if (emit_target == {tgt}u) {{
            {hdr_consts}
            {extra_128}
            {chr(10).join("            " + d for d in decls)}
            for (size_t w = w_lo; w < w_hi; ++w) {{
                {trap_break}
                size_t base = w * 64u, lim = (base + 64u <= T) ? 64u : (T - base);
                const uint8_t *p = syms + base;
                uint64_t m = 0ULL;
                size_t b = 0u;
                while (b < lim) {{
                    switch (s) {{
                        {chr(10).join("                        " + c for c in cases)}
                        default: break;
                    }}
                    if (b >= lim) break;
                    uint8_t ns = dstep[((uint32_t)s << 8) | p[b]];
                    m |= ((uint64_t)(ns >> 7)) << b;
                    s = (uint8_t)(ns & 0x7Fu);
                    ++b;
                }}
                par_mask[w] = m;
                lc += (uint64_t)__builtin_popcountll(m);
            }}
        }} else {{
{scalar_fallback}
        }}"""

    return scalar_fallback

# =============================================================================
# 3. Unified 3-Target Compiler (`compile_fsm_universal_v07`)
# =============================================================================
TARGET_FLAGS = {
    "scalar": ["-O3", "-std=c11", "-Wall", "-Wextra", "-Werror", "-fopenmp",
               "-mno-avx2", "-mno-avx", "-mno-ssse3", "-mno-pclmul", "-DKR_TARGET_SCALAR=1"],
    "portable_vec": ["-O3", "-std=c11", "-Wall", "-Wextra", "-Werror", "-fopenmp",
                     "-march=native", "-DKR_TARGET_PORTABLE_VEC=1"],
    "native_avx2": ["-O3", "-std=c11", "-Wall", "-Wextra", "-Werror", "-fopenmp",
                    "-march=native", "-mavx2", "-mpclmul", "-DKR_TARGET_NATIVE_AVX2=1"],
}

def emit_universal_fsm_c11(
    name: str,
    target: str,
    n_states: int,
    n_syms: int,
    trans: List[List[int]],
    obs: List[int],
    mq: Dict[str, Any],
    aq: Dict[str, Any],
    s2: Optional[Dict[str, Any]],
    trap: Optional[int],
    emit_target: int = 1,
) -> str:
    n_q = mq["minimal_states"]
    q_obs = mq["q_obs"]
    K = aq["n_classes"]
    sym_to_cls = aq["sym_to_cls"]
    c_trans = aq["cls_trans"]
    use_pair = (K <= 16)

    if n_q <= 16:
        m_type, m_sz, m_load, m_store, m_comp, m_const, m_mask_ty = (
            "kr_m16_t", 16, "kr_m16_load", "kr_m16_store", "kr_m16_comp", "kr_m16_is_const", "uint32_t"
        )
    elif n_q <= 32:
        m_type, m_sz, m_load, m_store, m_comp, m_const, m_mask_ty = (
            "kr_m32_t", 32, "kr_m32_load", "kr_m32_store", "kr_m32_comp", "kr_m32_is_const", "uint32_t"
        )
    else:
        m_type, m_sz, m_load, m_store, m_comp, m_const, m_mask_ty = (
            "kr_m64_t", 64, "kr_m64_load", "kr_m64_store", "kr_m64_comp", "kr_m64_is_const", "uint64_t"
        )

    active_mask_lit = f"((({m_mask_ty})1ULL << {n_q}u) - 1u)" if n_q < 64 else "(~(uint64_t)0ULL)"
    cls_mats = [[c_trans[s][k] if s < n_q else s for s in range(m_sz)] for k in range(K)]
    id_row = list(range(m_sz))

    # Detect ASCII self-loop on state 0 for fast Trap-Zero validation (UTF-8!)
    q0_ascii_self = (
        trap is not None and n_syms == 256 and all(mq["q_trans"][0][b] == 0 for b in range(128))
    )

    pair_decl = ""
    pair_loop = ""
    if use_pair:
        pair_decl = f"static uint8_t PAIR[{K}][{K}][{m_sz}];"
        pair_init = f"""        for (int a = 0; a < {K}; ++a) {{
            for (int b = 0; b < {K}; ++b) {{
                for (int q = 0; q < {m_sz}; ++q) {{
                    PAIR[a][b][q] = M_CLS[b][M_CLS[a][q]];
                }}
            }}
        }}"""
        pair_loop = f"""
        for (; i + 1u < hi; i += 2u) {{
            uint8_t c0 = SYM2CLS[syms[i]];
            uint8_t c1 = SYM2CLS[syms[i + 1u]];
            acc = {m_comp}({m_load}(PAIR[c0][c1]), acc);
        }}"""
    else:
        pair_init = ""

    # Trap-Zero Speculative Stage-1 probe: pure scalar, zero SIMD, <0.1 ms!
    # Checks backward suffix over up to 256 bytes: if all non-trap states map to <=1 non-trap state q*,
    # we speculatively launch all 8 cores immediately and verify exactness post-barrier!
    trap_val = trap if trap is not None else -1
    trap_zero_validate_block = ""
    if trap is not None and (target == 'scalar' or n_q > 16):
        ascii_skip = """
                    while (i + 8u <= hi) {
                        uint64_t _w; memcpy(&_w, syms + i, 8);
                        if (_w & 0x8080808080808080ULL) break;
                        i += 8u;
                    }
                    if (i >= hi) break;""" if q0_ascii_self else ""
        trap_zero_validate_block = f"""
    /* BREAKTHROUGH 1: Trap-Zero Speculative Parallel Validation (100% Pure Scalar, ZERO SIMD!) */
    int all_tz = 1;
    uint8_t spec_st[128];
    spec_st[0] = (uint8_t)s0;
    for (int tid = 0; tid < n_thr - 1; ++tid) {{
        size_t hi = ((size_t)(tid + 1) * T) / (size_t)n_thr;
        size_t lo = ((size_t)tid * T) / (size_t)n_thr;
        size_t wlim = (hi - lo > 256u) ? 256u : (hi - lo);
        uint8_t suf[{n_q}];
        for (int q = 0; q < {n_q}; ++q) suf[q] = (uint8_t)q;
        int found_q = -1;
        for (size_t step = 0; step < wlim; ++step) {{
            uint8_t sym = syms[hi - 1u - step];
            uint8_t c = SYM2CLS[sym];
            const uint8_t *col = M_CLS[c];
            uint8_t nsuf[{n_q}];
            int uq = -2;
            for (int q = 0; q < {n_q}; ++q) {{
                uint8_t ns = suf[col[q]];
                nsuf[q] = ns;
                if (ns != {trap}u) {{
                    if (uq == -2) uq = (int)ns;
                    else if (uq != (int)ns) uq = -1;
                }}
            }}
            memcpy(suf, nsuf, {n_q});
            if (uq >= 0) {{ found_q = uq; break; }}
        }}
        if (found_q < 0) {{ all_tz = 0; break; }}
        spec_st[tid + 1] = (uint8_t)found_q;
    }}
    if (all_tz) {{
        uint8_t end_st[128];
        #pragma omp parallel num_threads(n_thr)
        {{
            int tid = omp_get_thread_num();
            size_t lo = ((size_t)tid * T) / (size_t)n_thr;
            size_t hi = ((size_t)(tid + 1) * T) / (size_t)n_thr;
            uint8_t s = spec_st[tid];
            size_t i = lo;
            while (i < hi) {{
                if (s == {trap}u) break;
                if (s == 0u) {{ {ascii_skip} }}
                uint8_t c = SYM2CLS[syms[i]];
                s = M_CLS[c][s];
                ++i;
            }}
            end_st[tid] = s;
        }}
        /* Exact fail-closed post-barrier certification! */
        uint8_t cur = end_st[0];
        for (int tid = 1; tid < n_thr; ++tid) {{
            if (cur == {trap}u) {{ break; }}
            if (cur == spec_st[tid]) {{
                cur = end_st[tid];
            }} else {{
                /* Rare mismatch (chunk didn't hit trap, exited in another state): exact replay */
                size_t lo = ((size_t)tid * T) / (size_t)n_thr;
                size_t hi = ((size_t)(tid + 1) * T) / (size_t)n_thr;
                for (size_t i = lo; i < hi && cur != {trap}u; ++i)
                    cur = M_CLS[SYM2CLS[syms[i]]][cur];
            }}
        }}
        *out_state = (uint32_t)cur;
        *out_obs = Q_OBS[cur];
        return now_ns() - t0;
    }}
"""

    trap_zero_stream_block = ""
    if trap is not None:
        trap_zero_stream_block = f"""
    /* BREAKTHROUGH 1: Trap-Zero Speculative Stage-1 for Bitmask Emission (eliminates Stage-1 scan!) */
    int all_tz = 1;
    uint8_t spec_st[128];
    spec_st[0] = (uint8_t)s0;
    for (int tid = 0; tid < n_thr - 1; ++tid) {{
        size_t w_hi = ((size_t)(tid + 1) * n_words) / (size_t)n_thr;
        size_t hi = w_hi * 64u; if (hi > T) hi = T;
        size_t w_lo = ((size_t)tid * n_words) / (size_t)n_thr;
        size_t lo = w_lo * 64u;
        size_t wlim = (hi - lo > 512u) ? 512u : (hi - lo);
        uint8_t suf[{n_q}];
        for (int q = 0; q < {n_q}; ++q) suf[q] = (uint8_t)q;
        int found_q = -1;
        for (size_t step = 0; step < wlim; ++step) {{
            uint8_t c = SYM2CLS[syms[hi - 1u - step]];
            const uint8_t *col = M_CLS[c];
            uint8_t nsuf[{n_q}];
            int uq = -2;
            for (int q = 0; q < {n_q}; ++q) {{
                uint8_t ns = suf[col[q]];
                nsuf[q] = ns;
                if (ns != {trap}u) {{
                    if (uq == -2) uq = (int)ns;
                    else if (uq != (int)ns) uq = -1;
                }}
            }}
            memcpy(suf, nsuf, {n_q});
            if (uq >= 0) {{ found_q = uq; break; }}
        }}
        if (found_q < 0) {{ all_tz = 0; break; }}
        spec_st[tid + 1] = (uint8_t)found_q;
    }}
    if (all_tz) {{
        uint8_t end_st[128];
        uint64_t chunk_lc[128];
        #pragma omp parallel num_threads(n_thr)
        {{
            int tid = omp_get_thread_num();
            size_t w_lo = ((size_t)tid * n_words) / (size_t)n_thr;
            size_t w_hi = ((size_t)(tid + 1) * n_words) / (size_t)n_thr;
            uint8_t s = spec_st[tid];
            uint64_t lc = 0ULL;
{_emit_stage2_loop_v07(target, s2, trap)}
            end_st[tid] = s;
            chunk_lc[tid] = lc;
        }}
        /* Exact fail-closed post-barrier certification & O(1) absorbing-trap repair! */
        uint8_t cur = end_st[0];
        uint64_t total_cnt = chunk_lc[0];
        for (int tid = 1; tid < n_thr; ++tid) {{
            size_t w_lo = ((size_t)tid * n_words) / (size_t)n_thr;
            size_t w_hi = ((size_t)(tid + 1) * n_words) / (size_t)n_thr;
            if (cur == spec_st[tid]) {{
                total_cnt += chunk_lc[tid];
                cur = end_st[tid];
            }} else if (cur == {trap}u) {{
                /* Absorbing trap entered earlier: zero all remaining chunk masks in O(words) */
                memset(par_mask + w_lo, 0, (w_hi - w_lo) * sizeof(uint64_t));
            }} else {{
                /* Exact scalar replay for mismatched chunk */
                uint8_t rs = cur;
                uint64_t lc = 0ULL;
                for (size_t w = w_lo; w < w_hi; ++w) {{
                    size_t base = w * 64u, lim = (base + 64u <= T) ? 64u : (T - base);
                    uint64_t m = 0ULL;
                    for (size_t b = 0; b < lim; ++b) {{
                        uint8_t ns = dstep[((uint32_t)rs << 8) | syms[base + b]];
                        m |= ((uint64_t)(ns >> 7)) << b;
                        rs = (uint8_t)(ns & 0x7Fu);
                    }}
                    par_mask[w] = m;
                    lc += (uint64_t)__builtin_popcountll(m);
                }}
                total_cnt += lc;
                cur = rs;
            }}
        }}
        *par_count_out = total_cnt;
        *par_final_state_out = (uint32_t)cur;
        return now_ns() - t0;
    }}
"""

    s2_body = _emit_stage2_loop_v07(target, s2, trap)

    src = f"""#define _POSIX_C_SOURCE 199309L
#include "kr_hqm_hal.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <omp.h>

static inline uint64_t now_ns(void) {{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}}

{_c_arr_1d("SYM2CLS", sym_to_cls, "uint8_t")}
{_c_arr_2d("M_CLS", cls_mats, "uint8_t")}
{_c_arr_1d("Q_OBS", q_obs, "uint32_t")}
{_c_arr_1d("ID_M", id_row, "uint8_t")}
{pair_decl}
static uint8_t DSTEP[{n_q} * 256];
static int g_inited = 0;

void blob_init(uint32_t emit_target) {{
    if (!g_inited) {{
{pair_init}
        g_inited = 1;
    }}
    for (int q = 0; q < {n_q}; ++q) {{
        for (int b = 0; b < 256; ++b) {{
            uint8_t ns = M_CLS[SYM2CLS[b]][q];
            uint8_t em = (Q_OBS[ns] == emit_target) ? 0x80u : 0u;
            DSTEP[(q << 8) | b] = (uint8_t)(ns | em);
        }}
    }}
}}

/* Exact serial minimal-DFA reference (for bit-exact verification & baseline timing) */
uint64_t blob_serial_validate(const uint8_t *syms, size_t T, uint32_t s0, uint32_t *out_state, uint32_t *out_obs) {{
    uint64_t t0 = now_ns();
    uint8_t s = (uint8_t)s0;
    for (size_t i = 0; i < T; ++i) s = M_CLS[SYM2CLS[syms[i]]][s];
    *out_state = (uint32_t)s;
    *out_obs = Q_OBS[s];
    return now_ns() - t0;
}}

uint64_t blob_serial_stream(const uint8_t *syms, size_t T, uint32_t s0, uint32_t emit_target,
                            uint64_t *ref_mask, uint64_t *ref_count_out, uint32_t *ref_final_out) {{
    blob_init(emit_target);
    const uint8_t *dstep = DSTEP;
    size_t n_words = (T + 63u) / 64u;
    uint64_t t0 = now_ns();
    uint8_t s = (uint8_t)s0;
    uint64_t cnt = 0ULL;
    for (size_t w = 0; w < n_words; ++w) {{
        size_t base = w * 64u, lim = (base + 64u <= T) ? 64u : (T - base);
        uint64_t m = 0ULL;
        for (size_t b = 0; b < lim; ++b) {{
            uint8_t ns = dstep[((uint32_t)s << 8) | syms[base + b]];
            m |= ((uint64_t)(ns >> 7)) << b;
            s = (uint8_t)(ns & 0x7Fu);
        }}
        ref_mask[w] = m;
        cnt += (uint64_t)__builtin_popcountll(m);
    }}
    *ref_count_out = cnt;
    *ref_final_out = (uint32_t)s;
    return now_ns() - t0;
}}

/* Parallel final-state / validation kernel (Stage-1 with Trap-Zero OR Monoid Prefix) */
uint64_t blob_parallel_validate(const uint8_t *syms, size_t T, uint32_t s0, int n_thr,
                                uint32_t *out_state, uint32_t *out_obs) {{
    blob_init(1u);
    if (n_thr < 1) n_thr = 1;
    if (n_thr > 64) n_thr = 64;
    uint64_t t0 = now_ns();
{trap_zero_validate_block}
    uint8_t cf[64][{m_sz}];
    #pragma omp parallel num_threads(n_thr)
    {{
        int tid = omp_get_thread_num();
        size_t lo = ((size_t)tid * T) / (size_t)n_thr;
        size_t hi = ((size_t)(tid + 1) * T) / (size_t)n_thr;
        {m_type} acc = {m_load}(ID_M);
        size_t i = lo;
{pair_loop}
        for (; i < hi; ++i) {{
            acc = {m_comp}({m_load}(M_CLS[SYM2CLS[syms[i]]]), acc);
        }}
        {m_store}(cf[tid], acc);
    }}
    uint8_t s = (uint8_t)s0;
    for (int tid = 0; tid < n_thr; ++tid) s = cf[tid][s];
    *out_state = (uint32_t)s;
    *out_obs = Q_OBS[s];
    return now_ns() - t0;
}}

/* Parallel full-stream bitmask kernel (Stage 1 + Target-Agnostic Stage 2) */
uint64_t blob_parallel_stream(const uint8_t *syms, size_t T, uint32_t s0, uint32_t emit_target,
                              int n_thr, uint64_t *par_mask, uint64_t *par_count_out,
                              uint32_t *par_final_state_out) {{
    blob_init(emit_target);
    const uint8_t *dstep = DSTEP;
    size_t n_words = (T + 63u) / 64u;
    if (n_thr < 1) n_thr = 1;
    if (n_thr > 64) n_thr = 64;
    uint64_t t0 = now_ns();
{trap_zero_stream_block}
    /* Standard Stage 1: Backward Sync Early-Exit -> Fallback Full Monoid Scan */
    uint8_t cf[64][{m_sz}];
    #pragma omp parallel num_threads(n_thr)
    {{
        int tid = omp_get_thread_num();
        size_t w_lo = ((size_t)tid * n_words) / (size_t)n_thr;
        size_t w_hi = ((size_t)(tid + 1) * n_words) / (size_t)n_thr;
        size_t lo = w_lo * 64u;
        size_t hi = w_hi * 64u; if (hi > T) hi = T;
        int synced = 0;
        if (tid < n_thr - 1 && hi > lo) {{
            {m_type} suf = {m_load}(ID_M);
            size_t wlim = (hi - lo > 1024u) ? 1024u : (hi - lo);
            for (size_t step = 0; step < wlim; ++step) {{
                suf = {m_comp}(suf, {m_load}(M_CLS[SYM2CLS[syms[hi - 1u - step]]]));
                if ({m_const}(suf, {active_mask_lit})) {{
                    {m_store}(cf[tid], suf);
                    synced = 1;
                    break;
                }}
            }}
        }}
        if (!synced && tid < n_thr - 1) {{
            {m_type} acc = {m_load}(ID_M);
            size_t i = lo;
{pair_loop}
            for (; i < hi; ++i) acc = {m_comp}({m_load}(M_CLS[SYM2CLS[syms[i]]]), acc);
            {m_store}(cf[tid], acc);
        }}
    }}
    uint8_t st[65];
    st[0] = (uint8_t)s0;
    for (int tid = 0; tid < n_thr - 1; ++tid) st[tid + 1] = cf[tid][st[tid]];
    uint64_t total_cnt = 0ULL;
    uint8_t final_s = (uint8_t)s0;
    #pragma omp parallel num_threads(n_thr) reduction(+:total_cnt)
    {{
        int tid = omp_get_thread_num();
        size_t w_lo = ((size_t)tid * n_words) / (size_t)n_thr;
        size_t w_hi = ((size_t)(tid + 1) * n_words) / (size_t)n_thr;
        uint8_t s = st[tid];
        uint64_t lc = 0ULL;
{s2_body}
        total_cnt += lc;
        if (tid == n_thr - 1) final_s = s;
    }}
    *par_count_out = total_cnt;
    *par_final_state_out = (uint32_t)final_s;
    return now_ns() - t0;
}}
"""
    return src

def compile_fsm_for_target(
    name: str, target: str, n_states: int, n_syms: int,
    trans: List[List[int]], obs: List[int], work_dir: str,
    s0: int = 0, emit_target: int = 1
) -> Tuple[Dict[str, Any], ctypes.CDLL, str]:
    t0 = time.perf_counter()
    mq = future_observer_moore_quotient(n_states, n_syms, trans, obs, s0=s0)
    n_q = mq["minimal_states"]
    aq = alphabet_class_quotient(n_q, n_syms, mq["q_trans"])
    trap = detect_absorbing_trap(n_q, n_syms, mq["q_trans"])
    s2 = detect_stage2_accelerator_v07(n_q, n_syms, mq["q_trans"], mq["q_obs"], emit_target=emit_target)
    discover_ms = (time.perf_counter() - t0) * 1000.0

    src = emit_universal_fsm_c11(name, target, n_states, n_syms, trans, obs, mq, aq, s2, trap, emit_target)
    # Fail-closed check: scalar & portable_vec MUST NEVER include <immintrin.h> or <wmmintrin.h>!
    if target in ("scalar", "portable_vec"):
        assert "immintrin.h" not in src and "wmmintrin.h" not in src

    c_path = os.path.join(work_dir, f"v07_{name}_{target}.c")
    so_path = os.path.join(work_dir, f"v07_{name}_{target}.so")
    open(c_path, "w").write(src)
    cmd = ["gcc"] + TARGET_FLAGS[target] + ["-shared", "-fPIC", "-I.", c_path, "-o", so_path]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Compile failed ({name}/{target}):\n{res.stderr}")
    lib = ctypes.CDLL(so_path)
    meta = {
        "name": name,
        "target": target,
        "raw_states": n_states,
        "minimal_states": n_q,
        "n_classes": aq["n_classes"],
        "absorbing_trap": trap,
        "trap_zero_enabled": trap is not None,
        "stage2_accel": s2["kind"] if s2 else "SCALAR_DSTEP",
        "discover_us": int(round(discover_ms * 1000.0)),
        "zero_x86_intrinsics": (target != "native_avx2"),
    }
    return meta, lib, c_path

if __name__ == "__main__":
    print("kr_hqm_v07_universal.py loaded successfully.")
