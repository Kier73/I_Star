"""kr_hqm_autoblober.py — Automatic Python-AST -> KR-HQM C11/AVX2/OpenMP Blobber (v0.5)

Ingests unmodified deterministic Python finite-state step functions or raw DFA
tables (up to full 256-byte ASCII/UTF-8/binary alphabets, with ZERO algebraic
hints), verifies AST purity fail-closed, runs exact Future-Observer Moore
quotienting (~_{P,A}) + Myhill-Nerode Alphabet Equivalence-Class Quotienting
(256 bytes -> K canonical classes), and automatically lowers into:
  - TIER1A_PSHUFB_16       (|Q| <= 16)         : 1-cycle SSSE3 PSHUFB monoid
  - TIER1A_AVX2_32         (17 <= |Q| <= 32)   : 6-uop AVX2 VPSHUFB monoid
  - TIER1A_AVX2_64         (33 <= |Q| <= 64)   : AVX2 4-bank VPSHUFB monoid
  - TIER1B_KR_ISTAR_120    (|Q| == 120)        : 1-byte KR(I*) = I* wr U_2 monoid
  - TIER1W_WREATH_CASCADE  (|Q| == |B| * 120)  : Blind congruence + undirected
                                                 gauge forest PSHUFB wr KR(I*)!
  - TIER4_PASSTHROUGH      (incompressible)    : Honest fail-closed refusal
"""
from __future__ import annotations
import ast
import ctypes
import hashlib
import inspect
import json
import os
import subprocess
import tempfile
import textwrap
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


FORBIDDEN_AST_NODES = (
    ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal,
    ast.Lambda, ast.Try, ast.With, ast.AsyncWith, ast.Yield, ast.YieldFrom,
    ast.Await, ast.Raise, ast.Delete, ast.ClassDef,
)
ALLOWED_BUILTINS = {"int", "bool", "min", "max", "abs", "len", "range"}


def audit_python_ast_purity(fn: Callable) -> Dict[str, Any]:
    """Fail-closed AST check ensuring fn is pure, deterministic, and float-free."""
    src = textwrap.dedent(inspect.getsource(fn))
    tree = ast.parse(src)
    violations: List[str] = []
    node_count = 0
    for node in ast.walk(tree):
        node_count += 1
        if isinstance(node, FORBIDDEN_AST_NODES):
            violations.append(f"forbidden_node:{type(node).__name__}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, float):
            violations.append("float_literal_detected")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in ALLOWED_BUILTINS:
                continue
            violations.append(f"disallowed_call:{ast.dump(node.func)[:60]}")
        elif isinstance(node, ast.Attribute):
            violations.append(f"attribute_access:{node.attr}")
    return {
        "function_name": fn.__name__,
        "ast_nodes": node_count,
        "source_sha256": hashlib.sha256(src.encode("utf-8")).hexdigest(),
        "pure": len(violations) == 0,
        "violations": violations,
    }


def future_observer_moore_quotient(
    n_states: int, n_syms: int, trans: List[List[int]], obs: List[int], s0: int = 0
) -> Dict[str, Any]:
    seen = {s0}
    queue = [s0]
    qi = 0
    while qi < len(queue):
        u = queue[qi]
        qi += 1
        row = trans[u]
        for a in range(n_syms):
            v = row[a]
            if v not in seen:
                seen.add(v)
                queue.append(v)
    reach = sorted(seen)

    obs_classes: Dict[int, int] = {}
    part: Dict[int, int] = {}
    for s in reach:
        o = obs[s]
        if o not in obs_classes:
            obs_classes[o] = len(obs_classes)
        part[s] = obs_classes[o]

    while True:
        sig_map: Dict[Tuple[int, ...], int] = {}
        new_part: Dict[int, int] = {}
        for s in reach:
            row = trans[s]
            sig = (part[s],) + tuple(part[row[a]] for a in range(n_syms))
            c = sig_map.get(sig)
            if c is None:
                c = len(sig_map)
                sig_map[sig] = c
            new_part[s] = c
        if len(sig_map) == len(set(part.values())):
            part = new_part
            break
        part = new_part

    remap: Dict[int, int] = {part[s0]: 0}
    for s in reach:
        c = part[s]
        if c not in remap:
            remap[c] = len(remap)
    s2q = {s: remap[part[s]] for s in reach}
    n_q = len(remap)
    q_trans = [[0] * n_syms for _ in range(n_q)]
    q_obs = [0] * n_q
    for s in reach:
        q = s2q[s]
        q_obs[q] = obs[s]
        row = trans[s]
        qrow = q_trans[q]
        for a in range(n_syms):
            qrow[a] = s2q[row[a]]
    return {
        "raw_states": n_states,
        "reachable_states": len(reach),
        "minimal_states": n_q,
        "q_trans": q_trans,
        "q_obs": q_obs,
        "state_to_q": s2q,
    }


def alphabet_class_quotient(
    n_q: int, n_syms: int, q_trans: List[List[int]]
) -> Dict[str, Any]:
    """Exact column-equivalence quotient collapsing raw alphabet (e.g. 256 bytes)
    into K canonical equivalence classes (CLASS[sym] in 0..K-1)."""
    col_map: Dict[Tuple[int, ...], int] = {}
    sym_to_cls: List[int] = [0] * n_syms
    reps: List[int] = []
    for a in range(n_syms):
        col = tuple(q_trans[q][a] for q in range(n_q))
        cid = col_map.get(col)
        if cid is None:
            cid = len(reps)
            col_map[col] = cid
            reps.append(a)
        sym_to_cls[a] = cid
    n_cls = len(reps)
    cls_trans = [[q_trans[q][reps[c]] for c in range(n_cls)] for q in range(n_q)]
    return {
        "raw_syms": n_syms,
        "n_classes": n_cls,
        "sym_to_cls": sym_to_cls,
        "cls_trans": cls_trans,
    }




def synthesize_nibble_lut(byte_set: Sequence[int]) -> Optional[Tuple[List[int], List[int]]]:
    """Automatic exact 2-nibble VPSHUFB classifier synthesizer for any byte set S subset 0..255."""
    bs = set(byte_set)
    sigs: Dict[frozenset, int] = {}
    lo_to_sig: Dict[int, int] = {}
    for lo in range(16):
        his = frozenset(b >> 4 for b in bs if (b & 15) == lo)
        if his:
            if his not in sigs:
                sigs[his] = len(sigs)
            lo_to_sig[lo] = sigs[his]
    if len(sigs) > 8:
        return None
    lo_lut = [0] * 16
    hi_lut = [0] * 16
    for lo, bit in lo_to_sig.items():
        lo_lut[lo] = 1 << bit
    for his, bit in sigs.items():
        for hi in his:
            hi_lut[hi] |= (1 << bit)
    for b in range(256):
        if ((lo_lut[b & 15] & hi_lut[b >> 4]) != 0) != (b in bs):
            return None
    return lo_lut, hi_lut


def detect_stage2_accelerator(
    n_q: int, n_syms: int, q_trans: List[List[int]], q_obs: List[int], emit_target: int = 1
) -> Optional[Dict[str, Any]]:
    """Zero-hint automatic algebraic Stage-2 SIMD / PCLMULQDQ synthesizer.
    Exhaustively proves exact transition equivalence over all n_q * 256 pairs!"""
    if n_syms != 256 or n_q > 64:
        return None

    # 1. STAGE2_PCLMUL_ESC_PARITY (Escape + Z2 Parity + Exact 2-Cycle Guard, e.g. RFC 8259 JSON)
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
            "kind": "STAGE2_PCLMUL_ESC_PARITY",
            "emit_target": emit_target,
            "q_in": q_in, "q_esc": q_esc, "p0_rep": P0[0],
            "b_tog": bt, "b_esc": be,
            "b_emit": b_emit, "emit_lut": lut,
            "outside_esc_dev": (p0_ref[be] != q_esc),
        }

    # 2. STAGE2_PCLMUL_QUOTE_PARITY (Doubled-Quote / Delim-Guarded Z2 Parity, e.g. RFC 4180 CSV)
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
        P0 = [q for q in range(n_q) if q not in (q_in, q_close)]
        if not P0:
            continue
        ref_row = q_trans[q_close]
        if not all(q_trans[q][b] == ref_row[b] for q in P0 for b in range(256) if b != bt):
            continue
        if not all(ref_row[b] in P0 for b in range(256) if b != bt):
            continue
        P0_open = sorted(q for q in P0 if q_trans[q][bt] == q_in)
        P0_ign = sorted(set(P0) - set(P0_open))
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
            "kind": "STAGE2_PCLMUL_QUOTE_PARITY",
            "emit_target": emit_target,
            "q_in": q_in, "q_close": q_close,
            "p0_open": P0_open, "p0_ign": P0_ign,
            "b_tog": bt, "b_emit": b_emit, "b_open_src": b_open_src,
            "emit_lut": elut, "open_lut": olut,
        }

    # 3. STAGE2_AVX2_TRIGGER_SKIP (Ground-State Trigger-Skip, e.g. Compiled Multi-Pattern Regex)
    for q_hub in range(n_q):
        if q_obs[q_hub] == emit_target:
            continue
        trigs = [b for b in range(256) if q_trans[q_hub][b] != q_hub]
        if 1 <= len(trigs) <= 4:
            return {
                "kind": "STAGE2_AVX2_TRIGGER_SKIP",
                "emit_target": emit_target,
                "q_hub": q_hub,
                "trig_bytes": trigs,
            }
    return None


def _emit_avx2_mask64(var_name: str, byte_list: Sequence[int], nibble_lut: Optional[Tuple[List[int], List[int]]]) -> Tuple[str, str]:
    """Emit AVX2 constant declarations + 64-bit mask computation from __m256i c0, c1."""
    if len(byte_list) == 1:
        b0 = byte_list[0]
        decls = f"const __m256i v_{var_name} = _mm256_set1_epi8((char){b0}u);"
        expr = (
            f"uint64_t {var_name} = (uint64_t)(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(c0, v_{var_name}))"
            f" | ((uint64_t)(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(c1, v_{var_name})) << 32);"
        )
        return decls, expr
    if len(byte_list) <= 4:
        decls = "\n        ".join(f"const __m256i v_{var_name}_{i} = _mm256_set1_epi8((char){b}u);" for i, b in enumerate(byte_list))
        e0 = f"_mm256_cmpeq_epi8(c0, v_{var_name}_0)"
        e1 = f"_mm256_cmpeq_epi8(c1, v_{var_name}_0)"
        for i in range(1, len(byte_list)):
            e0 = f"_mm256_or_si256({e0}, _mm256_cmpeq_epi8(c0, v_{var_name}_{i}))"
            e1 = f"_mm256_or_si256({e1}, _mm256_cmpeq_epi8(c1, v_{var_name}_{i}))"
        expr = (
            f"uint64_t {var_name} = (uint64_t)(uint32_t)_mm256_movemask_epi8({e0})"
            f" | ((uint64_t)(uint32_t)_mm256_movemask_epi8({e1}) << 32);"
        )
        return decls, expr
    assert nibble_lut is not None
    lo_lut, hi_lut = nibble_lut
    lo32 = ",".join(f"(char){v}u" for v in (lo_lut + lo_lut))
    hi32 = ",".join(f"(char){v}u" for v in (hi_lut + hi_lut))
    decls = (
        f"const __m256i v_{var_name}_lo = _mm256_setr_epi8({lo32});\n"
        f"        const __m256i v_{var_name}_hi = _mm256_setr_epi8({hi32});"
    )
    expr = (
        f"__m256i _{var_name}_0 = _mm256_and_si256(_mm256_shuffle_epi8(v_{var_name}_lo, _mm256_and_si256(c0, v_0f)),\n"
        f"            _mm256_shuffle_epi8(v_{var_name}_hi, _mm256_and_si256(_mm256_srli_epi16(c0, 4), v_0f)));\n"
        f"        __m256i _{var_name}_1 = _mm256_and_si256(_mm256_shuffle_epi8(v_{var_name}_lo, _mm256_and_si256(c1, v_0f)),\n"
        f"            _mm256_shuffle_epi8(v_{var_name}_hi, _mm256_and_si256(_mm256_srli_epi16(c1, 4), v_0f)));\n"
        f"        uint64_t {var_name} = ~((uint64_t)(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_{var_name}_0, v_zero))\n"
        f"            | ((uint64_t)(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_{var_name}_1, v_zero)) << 32));"
    )
    return decls, expr


def _emit_stage2_loop(s2: Optional[Dict[str, Any]]) -> str:
    """Emit the OpenMP Stage-2 body for blob_bench_stream (exact SIMD/PCLMUL fast path + scalar fallback)."""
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

    if kind == "STAGE2_PCLMUL_ESC_PARITY":
        d_tog, e_tog = _emit_avx2_mask64("m_tog", [s2["b_tog"]], None)
        d_esc, e_esc = _emit_avx2_mask64("m_esc", [s2["b_esc"]], None)
        d_em, e_em = _emit_avx2_mask64("m_em", s2["b_emit"], s2["emit_lut"])
        guard_line = (
            "if (__builtin_expect((m_esc & ~in_before) != 0ULL, 0)) {"
            if s2["outside_esc_dev"] else
            "if (0) {"
        )
        return f"""        if (emit_target == {tgt}u) {{
            const __m256i v_0f = _mm256_set1_epi8(0x0F);
            const __m256i v_zero = _mm256_setzero_si256();
            const __m128i all_ones = _mm_set1_epi8((char)0xFF);
            (void)v_0f; (void)v_zero;
            {d_tog}
            {d_esc}
            {d_em}
            uint64_t prev_in  = (s == {s2['q_in']}u || s == {s2['q_esc']}u) ? 1ULL : 0ULL;
            uint64_t prev_esc = (s == {s2['q_esc']}u) ? 1ULL : 0ULL;
            for (size_t w = w_lo; w < w_hi; ++w) {{
                size_t base = w * 64u;
                if (__builtin_expect(base + 64u <= T, 1)) {{
                    const uint8_t *p = syms + base;
                    __m256i c0 = _mm256_loadu_si256((const __m256i *)p);
                    __m256i c1 = _mm256_loadu_si256((const __m256i *)(p + 32));
                    {e_tog}
                    {e_esc}
                    {e_em}
                    uint64_t saved_esc = prev_esc;
                    uint64_t esc_m = compute_escaped_64(m_esc, &prev_esc);
                    uint64_t real_tog = m_tog & ~esc_m;
                    uint64_t in_after = (uint64_t)_mm_cvtsi128_si64(
                        _mm_clmulepi64_si128(_mm_set_epi64x(0, (long long)real_tog), all_ones, 0)
                    ) ^ (0ULL - prev_in);
                    uint64_t in_before = (in_after << 1) | prev_in;
                    {guard_line}
                        /* Exact fail-closed scalar fallback on malformed outside-string escape! */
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
                }}
            }}
        }} else {{
{scalar_fallback}
        }}"""

    if kind == "STAGE2_PCLMUL_QUOTE_PARITY":
        d_tog, e_tog = _emit_avx2_mask64("m_tog", [s2["b_tog"]], None)
        d_em, e_em = _emit_avx2_mask64("m_em", s2["b_emit"], s2["emit_lut"])
        d_op, e_op = _emit_avx2_mask64("m_op", s2["b_open_src"], s2["open_lut"])
        open_cond = " || ".join(f"(fs == {q}u)" for q in ([s2["q_close"]] + s2["p0_open"]))
        init_open_cond = " || ".join(f"(s == {q}u)" for q in ([s2["q_close"]] + s2["p0_open"]))
        return f"""        if (emit_target == {tgt}u) {{
            const __m256i v_0f = _mm256_set1_epi8(0x0F);
            const __m256i v_zero = _mm256_setzero_si256();
            const __m128i all_ones = _mm_set1_epi8((char)0xFF);
            (void)v_0f; (void)v_zero;
            {d_tog}
            {d_em}
            {d_op}
            uint64_t prev_in = (s == {s2['q_in']}u) ? 1ULL : 0ULL;
            uint64_t prev_can_open = ({init_open_cond}) ? 1ULL : 0ULL;
            for (size_t w = w_lo; w < w_hi; ++w) {{
                size_t base = w * 64u;
                if (__builtin_expect(base + 64u <= T, 1)) {{
                    const uint8_t *p = syms + base;
                    __m256i c0 = _mm256_loadu_si256((const __m256i *)p);
                    __m256i c1 = _mm256_loadu_si256((const __m256i *)(p + 32));
                    {e_tog}
                    {e_em}
                    {e_op}
                    uint64_t in_after = (uint64_t)_mm_cvtsi128_si64(
                        _mm_clmulepi64_si128(_mm_set_epi64x(0, (long long)m_tog), all_ones, 0)
                    ) ^ (0ULL - prev_in);
                    uint64_t in_before = (in_after << 1) | prev_in;
                    uint64_t m_open_q = m_tog & ~in_before;
                    uint64_t m_valid_open = (m_op << 1) | prev_can_open;
                    if (__builtin_expect((m_open_q & ~m_valid_open) != 0ULL, 0)) {{
                        /* Exact fail-closed scalar fallback on malformed mid-field quote! */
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
                }}
            }}
        }} else {{
{scalar_fallback}
        }}"""

    if kind == "STAGE2_AVX2_TRIGGER_SKIP":
        d_tr, e_tr = _emit_avx2_mask64("m_tr", s2["trig_bytes"], None)
        q_hub = s2["q_hub"]
        return f"""        if (emit_target == {tgt}u) {{
            {d_tr}
            for (size_t w = w_lo; w < w_hi; ++w) {{
                size_t base = w * 64u;
                if (__builtin_expect(base + 64u <= T, 1)) {{
                    const uint8_t *p = syms + base;
                    __m256i c0 = _mm256_loadu_si256((const __m256i *)p);
                    __m256i c1 = _mm256_loadu_si256((const __m256i *)(p + 32));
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
    return scalar_fallback


def _perm_regular_order(col: List[int]) -> int:
    n = len(col)
    vis = [False] * n
    ord_len = -1
    for s in range(n):
        if not vis[s]:
            c = 0
            cur = s
            while not vis[cur]:
                vis[cur] = True
                cur = col[cur]
                c += 1
            if ord_len == -1:
                ord_len = c
            elif ord_len != c:
                return -1
    return ord_len


def align_regular_istar_action(
    bijs: List[Tuple[Any, List[int]]],
    resets: Dict[Any, int],
    MUL: List[List[int]],
    INV: List[int],
    ORDERS: List[int],
) -> Optional[Dict[str, Any]]:
    if not bijs:
        return None
    orders_b = []
    for key, col in bijs:
        o = _perm_regular_order(col)
        if o < 1:
            return None
        orders_b.append((key, col, o))

    a1, col1, ord1 = max(orders_b, key=lambda x: x[2])
    a2_entry = None
    for key, col, o in orders_b:
        if key != a1 and any(col[col1[s]] != col1[col[s]] for s in range(120)):
            a2_entry = (key, col, o)
            break
    if a2_entry is None:
        return None
    a2, col2, ord2 = a2_entry

    cands_g1 = [g for g in range(120) if ORDERS[g] == ord1]
    cands_g2 = [g for g in range(120) if ORDERS[g] == ord2]
    if not cands_g1 or not cands_g2:
        return None

    seen_cls = set()
    reps_g1 = []
    for g in cands_g1:
        if g not in seen_cls:
            reps_g1.append(g)
            for h in range(120):
                seen_cls.add(MUL[MUL[h][g]][INV[h]])

    for g1 in reps_g1:
        for g2 in cands_g2:
            if MUL[g1][g2] == MUL[g2][g1]:
                continue
            phi = [-1] * 120
            phi[0] = 0
            q_bfs = [0]
            qi = 0
            ok = True
            while qi < len(q_bfs) and ok:
                u = q_bfs[qi]
                qi += 1
                pu = phi[u]
                for col, g in ((col1, g1), (col2, g2)):
                    v = col[u]
                    pv = MUL[g][pu]
                    if phi[v] == -1:
                        phi[v] = pv
                        q_bfs.append(v)
                    elif phi[v] != pv:
                        ok = False
                        break
            if not ok or len(q_bfs) != 120 or len(set(phi)) != 120:
                continue
            sym_kr: Dict[Any, int] = {}
            all_ok = True
            for key, col, _ in orders_b:
                ga = phi[col[0]]
                if all(phi[col[s]] == MUL[ga][phi[s]] for s in range(120)):
                    sym_kr[key] = ga
                else:
                    all_ok = False
                    break
            if not all_ok:
                continue
            for key, tgt in resets.items():
                sym_kr[key] = 0x80 | phi[tgt]
            inv_phi = [0] * 120
            for q_i, g_i in enumerate(phi):
                inv_phi[g_i] = q_i
            return {"phi": phi, "inv_phi": inv_phi, "sym_kr": sym_kr}
    return None


def detect_kr_istar_120(
    n_q: int, n_syms: int, q_trans: List[List[int]], MUL, INV, ORDERS
) -> Optional[Dict[str, Any]]:
    if n_q != 120:
        return None
    bijs = []
    resets = {}
    for a in range(n_syms):
        col = [q_trans[s][a] for s in range(120)]
        u = set(col)
        if len(u) == 1:
            resets[a] = col[0]
        elif len(u) == 120:
            bijs.append((a, col))
        else:
            return None
    return align_regular_istar_action(bijs, resets, MUL, INV, ORDERS)


def _congruence_merge_try(
    n_q: int, n_syms: int, q_trans: List[List[int]],
    parent_in: List[int], size_in: List[int],
    u0: int, v0: int, max_block: int = 120
) -> Optional[Tuple[List[int], List[int]]]:
    parent = list(parent_in)
    size = list(size_in)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    work = [(u0, v0)]
    wi = 0
    while wi < len(work):
        x, y = work[wi]
        wi += 1
        rx, ry = find(x), find(y)
        if rx == ry:
            continue
        if size[rx] < size[ry]:
            rx, ry = ry, rx
        if size[rx] + size[ry] > max_block:
            return None
        parent[ry] = rx
        size[rx] += size[ry]
        tx, ty = q_trans[x], q_trans[y]
        for a in range(n_syms):
            nx, ny = tx[a], ty[a]
            if find(nx) != find(ny):
                work.append((nx, ny))
    return parent, size


def detect_wreath_istar_cascade(
    n_q: int, n_syms: int, q_trans: List[List[int]], MUL, INV, ORDERS, max_base: int = 64
) -> Optional[Dict[str, Any]]:
    """Blind incremental congruence-closure + undirected gauge spanning-forest Wreath detector."""
    if n_q % 120 != 0:
        return None
    B = n_q // 120
    if not (2 <= B <= max_base):
        return None

    parent = list(range(n_q))
    size = [1] * n_q

    def find_cur(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    blocks_by_root: Optional[Dict[int, List[int]]] = None
    for anchor in range(n_q):
        if size[find_cur(anchor)] == 120:
            continue
        for v in range(anchor + 1, n_q):
            ra, rv = find_cur(anchor), find_cur(v)
            if ra == rv:
                continue
            if size[ra] + size[rv] > 120:
                continue
            res = _congruence_merge_try(n_q, n_syms, q_trans, parent, size, anchor, v, max_block=120)
            if res is None:
                continue
            parent, size = res
            if size[find_cur(anchor)] == 120:
                break
        if size[find_cur(anchor)] != 120:
            return None
        groups: Dict[int, List[int]] = {}
        for s in range(n_q):
            groups.setdefault(find_cur(s), []).append(s)
        if len(groups) == B and all(len(g) == 120 for g in groups.values()):
            blocks_by_root = groups
            break
    if blocks_by_root is None:
        return None

    root0 = next(r for r, g in blocks_by_root.items() if 0 in g)
    ordered_roots = [root0] + [r for r in sorted(blocks_by_root.keys()) if r != root0]
    fibers: List[List[int]] = [sorted(blocks_by_root[r]) for r in ordered_roots]
    state_to_base = [0] * n_q
    for b, fib in enumerate(fibers):
        for s in fib:
            state_to_base[s] = b

    base_trans = [[0] * n_syms for _ in range(B)]
    for b in range(B):
        for a in range(n_syms):
            tgt_bases = {state_to_base[q_trans[s][a]] for s in fibers[b]}
            if len(tgt_bases) != 1:
                return None
            base_trans[b][a] = next(iter(tgt_bases))

    loc = [0] * n_q
    for b in range(B):
        for idx, s in enumerate(fibers[b]):
            loc[s] = idx

    edge_kind = [[""] * n_syms for _ in range(B)]
    edge_map: List[List[Any]] = [[None] * n_syms for _ in range(B)]
    for b in range(B):
        for a in range(n_syms):
            imgs = [loc[q_trans[s][a]] for s in fibers[b]]
            u = set(imgs)
            if len(u) == 1:
                edge_kind[b][a] = "reset"
                edge_map[b][a] = imgs[0]
            elif len(u) == 120:
                edge_kind[b][a] = "bij"
                edge_map[b][a] = imgs
            else:
                return None

    def comp_perm(p2: List[int], p1: List[int]) -> List[int]:
        return [p2[p1[i]] for i in range(120)]

    def inv_perm(p: List[int]) -> List[int]:
        inv = [0] * 120
        for i, v in enumerate(p):
            inv[v] = i
        return inv

    undir_adj: List[List[Tuple[int, List[int]]]] = [[] for _ in range(B)]
    for u in range(B):
        for a in range(n_syms):
            if edge_kind[u][a] == "bij":
                v = base_trans[u][a]
                if u != v:
                    undir_adj[u].append((v, edge_map[u][a]))
                    undir_adj[v].append((u, inv_perm(edge_map[u][a])))

    comp_id = [-1] * B
    tree_to_b: List[Optional[List[int]]] = [None] * B
    tree_inv_b: List[Optional[List[int]]] = [None] * B
    comp_members: List[List[int]] = []

    for root in range(B):
        if comp_id[root] != -1:
            continue
        cid = len(comp_members)
        members: List[int] = [root]
        comp_id[root] = cid
        tree_to_b[root] = list(range(120))
        tree_inv_b[root] = list(range(120))
        bi = 0
        while bi < len(members):
            u = members[bi]
            bi += 1
            for v, p_uv in undir_adj[u]:
                if comp_id[v] == -1:
                    comp_id[v] = cid
                    p = comp_perm(p_uv, tree_to_b[u])
                    tree_to_b[v] = p
                    tree_inv_b[v] = inv_perm(p)
                    members.append(v)
        comp_members.append(members)

    comp_phi: List[List[int]] = []
    fiber_kr_op = [[0] * n_syms for _ in range(B)]
    for cid, members in enumerate(comp_members):
        pulled_bijs: List[Tuple[Tuple[int, int], List[int]]] = []
        for b in members:
            for a in range(n_syms):
                if edge_kind[b][a] == "bij":
                    b2 = base_trans[b][a]
                    lp = comp_perm(tree_inv_b[b2], comp_perm(edge_map[b][a], tree_to_b[b]))
                    pulled_bijs.append(((b, a), lp))
        aligned = align_regular_istar_action(pulled_bijs, {}, MUL, INV, ORDERS)
        if aligned is None:
            return None
        comp_phi.append(aligned["phi"])
        for (b, a), op in aligned["sym_kr"].items():
            fiber_kr_op[b][a] = op

    for b in range(B):
        for a in range(n_syms):
            if edge_kind[b][a] == "reset":
                b2 = base_trans[b][a]
                phi_tgt = comp_phi[comp_id[b2]]
                tgt_h = phi_tgt[tree_inv_b[b2][edge_map[b][a]]]
                fiber_kr_op[b][a] = 0x80 | tgt_h

    state_to_h = [0] * n_q
    bh_to_state = [[-1] * 120 for _ in range(B)]
    for s in range(n_q):
        b = state_to_base[s]
        h = comp_phi[comp_id[b]][tree_inv_b[b][loc[s]]]
        state_to_h[s] = h
        bh_to_state[b][h] = s

    for s in range(n_q):
        b = state_to_base[s]
        h = state_to_h[s]
        for a in range(n_syms):
            s2 = q_trans[s][a]
            b2 = base_trans[b][a]
            op = fiber_kr_op[b][a]
            h2 = (op & 0x7F) if (op & 0x80) else MUL[op][h]
            if state_to_base[s2] != b2 or state_to_h[s2] != h2:
                return None

    return {
        "n_base": B,
        "base_trans": base_trans,
        "fiber_kr_op": fiber_kr_op,
        "state_to_base": state_to_base,
        "state_to_h": state_to_h,
        "bh_to_state": bh_to_state,
        "s0_base": state_to_base[0],
        "s0_h": state_to_h[0],
    }


def _c_arr_1d(name: str, vals: Sequence[int], ctype: str = "uint8_t") -> str:
    return f"static const {ctype} {name}[{len(vals)}] = {{" + ",".join(f"{int(v)}u" for v in vals) + "};"


def _c_arr_2d(name: str, mat: Sequence[Sequence[int]], ctype: str = "uint8_t") -> str:
    rows = ["{" + ",".join(f"{int(v)}u" for v in r) + "}" for r in mat]
    return f"static const {ctype} {name}[{len(mat)}][{len(mat[0])}] = {{\n  " + ",\n  ".join(rows) + "\n};"


class CompiledBlob:
    def __init__(self, name: str, tier: str, meta: Dict[str, Any], so_path: str, c_path: str):
        self.name = name
        self.tier = tier
        self.meta = meta
        self.so_path = so_path
        self.c_path = c_path
        self.lib = ctypes.CDLL(so_path)
        u8p = ctypes.POINTER(ctypes.c_uint8)
        u32p = ctypes.POINTER(ctypes.c_uint32)
        u64p = ctypes.POINTER(ctypes.c_uint64)
        self.lib.blob_bench.argtypes = [u8p, ctypes.c_size_t, ctypes.c_uint32, u32p, u32p, u64p]
        self.lib.blob_bench.restype = ctypes.c_int
        if hasattr(self.lib, "blob_bench_stream"):
            self.lib.blob_bench_stream.argtypes = [u8p, ctypes.c_size_t, ctypes.c_uint32, u32p, u32p, u64p]
            self.lib.blob_bench_stream.restype = ctypes.c_int

    def benchmark(self, syms_bytes: bytes, init_raw_state: int = 0) -> Dict[str, Any]:
        n = len(syms_bytes)
        buf = (ctypes.c_uint8 * n).from_buffer_copy(syms_bytes)
        obs_serial_out = ctypes.c_uint32(0)
        obs_blob_out = ctypes.c_uint32(0)
        stats = (ctypes.c_uint64 * 8)()
        rc = self.lib.blob_bench(buf, n, init_raw_state, ctypes.byref(obs_serial_out), ctypes.byref(obs_blob_out), stats)
        if rc != 0:
            raise RuntimeError(f"Blob benchmark verification failed with rc={rc} for {self.name} ({self.tier})")
        ser_ns, fin_ns, full_ns, exact_all, threads, pow_ser_ns, pow_blob_ns, pow_exact = [int(stats[i]) for i in range(8)]
        return {
            "name": self.name, "tier": self.tier, "steps": n, "threads": threads,
            "serial_ns": ser_ns, "blob_final_ns": fin_ns, "blob_full_ns": full_ns,
            "speedup_final": ser_ns / max(1, fin_ns), "speedup_full": ser_ns / max(1, full_ns),
            "exact_all_steps": bool(exact_all),
            "final_obs_serial": int(obs_serial_out.value), "final_obs_blob": int(obs_blob_out.value),
            "pow_1m_serial_ns": pow_ser_ns, "pow_1m_blob_ns": pow_blob_ns, "pow_exact": bool(pow_exact),
        }

    def benchmark_stream(self, data_bytes: bytes, emit_obs_target: int = 1) -> Dict[str, Any]:
        """Real-world 64-MiB stream benchmark:
        Compares serial C DFA vs 8-core KR-HQM Validation/Final & 1-bit-per-byte
        64-bit Bitmask Event Indexing (verified bit-exact via memcmp across ALL bytes!)."""
        n = len(data_bytes)
        buf = (ctypes.c_uint8 * n).from_buffer_copy(data_bytes)
        obs_serial_out = ctypes.c_uint32(0)
        obs_blob_out = ctypes.c_uint32(0)
        stats = (ctypes.c_uint64 * 8)()
        rc = self.lib.blob_bench_stream(
            buf, n, emit_obs_target, ctypes.byref(obs_serial_out), ctypes.byref(obs_blob_out), stats
        )
        if rc != 0:
            raise RuntimeError(f"Stream benchmark verification failed with rc={rc} for {self.name} ({self.tier})")
        ser_val_ns, ser_idx_ns, fin_ns, idx_ns, exact_mask, threads, evt_cnt_ser, evt_cnt_par = [int(stats[i]) for i in range(8)]
        return {
            "name": self.name, "tier": self.tier, "bytes": n, "threads": threads,
            "serial_val_ns": ser_val_ns, "serial_idx_ns": ser_idx_ns,
            "blob_final_ns": fin_ns, "blob_bitmask_ns": idx_ns,
            "gbps_serial_val": n / max(1, ser_val_ns),
            "gbps_serial_idx": n / max(1, ser_idx_ns),
            "gbps_blob_final": n / max(1, fin_ns),
            "gbps_blob_bitmask": n / max(1, idx_ns),
            "speedup_final_vs_dfa": ser_val_ns / max(1, fin_ns),
            "speedup_bitmask_vs_dfa": ser_idx_ns / max(1, idx_ns),
            "exact_bitmask_all_bytes": bool(exact_mask),
            "events_serial": evt_cnt_ser, "events_parallel": evt_cnt_par,
            "final_obs_serial": int(obs_serial_out.value), "final_obs_blob": int(obs_blob_out.value),
        }


class KRHQMAutoBlobber:
    def __init__(self, istar_tables_path: str = "istar_tables.json", istar_dir: str = "."):
        with open(istar_tables_path) as f:
            t = json.load(f)
        self.MUL = t["mul_128"]
        self.INV = t["inv_128"]
        self.ORDERS = t["orders"]
        self.table_sha256 = t["table_sha256"]
        self.istar_dir = os.path.abspath(istar_dir)

    def extract_from_python(
        self,
        step_fn: Callable[[int, int], int],
        n_states: int,
        n_syms: int,
        obs_fn: Optional[Callable[[int], int]] = None,
    ) -> Tuple[Dict[str, Any], List[List[int]], List[int]]:
        audit = audit_python_ast_purity(step_fn)
        if not audit["pure"]:
            raise ValueError(f"Fail-closed AST purity refusal on {step_fn.__name__}: {audit['violations']}")
        trans = [[int(step_fn(s, a)) for a in range(n_syms)] for s in range(n_states)]
        obs = [int(obs_fn(s)) if obs_fn is not None else s for s in range(n_states)]
        return audit, trans, obs

    def discover_and_compile(
        self,
        name: str,
        n_states: int,
        n_syms: int,
        trans: List[List[int]],
        obs: List[int],
        s0: int = 0,
        out_dir: Optional[str] = None,
    ) -> Tuple[str, Dict[str, Any], Optional[CompiledBlob]]:
        t0 = time.time()
        mq = future_observer_moore_quotient(n_states, n_syms, trans, obs, s0=s0)
        n_q = mq["minimal_states"]
        q_trans = mq["q_trans"]
        aq = alphabet_class_quotient(n_q, n_syms, q_trans)
        K = aq["n_classes"]
        c_trans = aq["cls_trans"]

        tier = "TIER4_PASSTHROUGH_REFUSED"
        extra: Dict[str, Any] = {"aq": aq}

        if n_q <= 16:
            tier = "TIER1A_PSHUFB_16"
        elif n_q <= 32:
            tier = "TIER1A_AVX2_32"
        elif n_q <= 64:
            tier = "TIER1A_AVX2_64"
        else:
            kr120 = detect_kr_istar_120(n_q, K, c_trans, self.MUL, self.INV, self.ORDERS)
            if kr120 is not None:
                tier = "TIER1B_KR_ISTAR_120"
                extra["kr120"] = kr120
            else:
                wreath = detect_wreath_istar_cascade(n_q, K, c_trans, self.MUL, self.INV, self.ORDERS, max_base=64)
                if wreath is not None:
                    tier = f"TIER1W_WREATH_{wreath['n_base']}x120"
                    extra["wreath"] = wreath

        s2_acc = detect_stage2_accelerator(n_q, n_syms, q_trans, mq["q_obs"], emit_target=1)
        extra["stage2"] = s2_acc
        discover_ms = (time.time() - t0) * 1000.0
        meta = {
            "stage2_accel": s2_acc["kind"] if s2_acc else "SCALAR_DSTEP",
            "name": name,
            "tier": tier,
            "raw_states": n_states,
            "reachable_states": mq["reachable_states"],
            "minimal_states": n_q,
            "raw_syms": n_syms,
            "n_classes": K,
            "compression_ratio": n_states / n_q,
            "alphabet_compression": n_syms / K,
            "discover_ms": discover_ms,
        }
        if tier == "TIER4_PASSTHROUGH_REFUSED":
            return tier, meta, None

        work_dir = out_dir or tempfile.mkdtemp(prefix=f"krhqm_{name}_")
        os.makedirs(work_dir, exist_ok=True)
        c_src = self._emit_c11(name, tier, n_states, n_syms, trans, obs, mq, extra)
        c_path = os.path.join(work_dir, f"blob_{name}.c")
        so_path = os.path.join(work_dir, f"blob_{name}.so")
        with open(c_path, "w") as f:
            f.write(c_src)

        cmd = [
            "gcc", "-O3", "-std=c11", "-Wall", "-Wextra", "-Werror",
            "-fopenmp", "-march=native", "-mavx2", "-mpclmul", "-shared", "-fPIC",
            f"-I{self.istar_dir}",
            os.path.join(self.istar_dir, "istar_alu.c"),
            c_path, "-o", so_path,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"C11 compile failed for {name}:\n{res.stderr}")
        meta["c_path"] = c_path
        meta["so_path"] = so_path
        return tier, meta, CompiledBlob(name, tier, meta, so_path, c_path)

    def _emit_c11(self, name, tier, n_states, n_syms, trans, obs, mq, extra) -> str:
        n_q = mq["minimal_states"]
        q_obs = mq["q_obs"]
        aq = extra["aq"]
        K = aq["n_classes"]
        sym_to_cls = aq["sym_to_cls"]
        c_trans = aq["cls_trans"]
        use_pair = (K <= 16)
        raw_ctype = "uint16_t" if n_states > 255 else "uint8_t"
        obs_ctype = "uint32_t"
        s2_body = _emit_stage2_loop(extra.get("stage2"))

        header = f"""#define _POSIX_C_SOURCE 199309L
#include "istar_alu.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <immintrin.h>
#include <wmmintrin.h>
#include <omp.h>

static inline uint64_t compute_escaped_64(uint64_t bs, uint64_t *prev_esc_io) {{
    uint64_t prev = *prev_esc_io;
    uint64_t active_bs = bs & ~prev;
    if (__builtin_expect(active_bs == 0ULL, 1)) {{
        *prev_esc_io = 0ULL;
        return prev;
    }}
    uint64_t starts = active_bs & ~(active_bs << 1);
    uint64_t even_starts = starts & 0x5555555555555555ULL;
    uint64_t odd_starts  = starts & 0xAAAAAAAAAAAAAAAAULL;
    uint64_t even_carries = active_bs + even_starts;
    uint64_t odd_carries  = active_bs + odd_starts;
    uint64_t even_zone = even_carries ^ active_bs;
    uint64_t odd_zone  = odd_carries  ^ active_bs;
    uint64_t escaped = prev | (even_zone & 0xAAAAAAAAAAAAAAAAULL) | (odd_zone & 0x5555555555555555ULL);
    *prev_esc_io = (uint64_t)(odd_carries < active_bs);
    return escaped;
}}

static uint64_t now_ns(void) {{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}}

static inline uint8_t kr1_comp_b(uint8_t b, uint8_t a) {{
    if (b & 0x80u) return b;
    return (uint8_t)((a & 0x80u) | ISTAR_MUL[b & 0x7Fu][a & 0x7Fu]);
}}
static inline uint8_t kr1_apply_b(uint8_t op, uint8_t h) {{
    if (op & 0x80u) return (uint8_t)(op & 0x7Fu);
    return ISTAR_MUL[op & 0x7Fu][h & 0x7Fu];
}}

{_c_arr_1d("SYM_CLS", sym_to_cls, "uint8_t")}
{_c_arr_2d("RAW_TRANS", trans, raw_ctype)}
{_c_arr_1d("RAW_OBS", obs, obs_ctype)}
"""
        if tier == "TIER1A_PSHUFB_16":
            p_mat = [[(c_trans[s][c] if s < n_q else s) for s in range(16)] for c in range(K)]
            fast = [c_trans[s][c] if s < n_q else s for s in range(16) for c in range(K)]
            qobs_pad = [q_obs[s] if s < n_q else 0 for s in range(16)]
            pair_decl = f"__m128i pv[{K * K}];\n    for (int a=0;a<{K};++a) for (int b=0;b<{K};++b) pv[a*{K}+b]=_mm_shuffle_epi8(sv[b],sv[a]);" if use_pair else ""
            scan_inner = f"""
        for (; j + 8u <= hi; j += 8u) {{
            __m128i p0 = pv[SYM_CLS[syms[j+0]]*{K}u + SYM_CLS[syms[j+1]]];
            __m128i p1 = pv[SYM_CLS[syms[j+2]]*{K}u + SYM_CLS[syms[j+3]]];
            __m128i p2 = pv[SYM_CLS[syms[j+4]]*{K}u + SYM_CLS[syms[j+5]]];
            __m128i p3 = pv[SYM_CLS[syms[j+6]]*{K}u + SYM_CLS[syms[j+7]]];
            lm = _mm_shuffle_epi8(_mm_shuffle_epi8(_mm_shuffle_epi8(p3, p2), _mm_shuffle_epi8(p1, p0)), lm);
        }}""" if use_pair else f"""
        for (; j + 8u <= hi; j += 8u) {{
            __m128i m01 = _mm_shuffle_epi8(sv[SYM_CLS[syms[j+1]]], sv[SYM_CLS[syms[j+0]]]);
            __m128i m23 = _mm_shuffle_epi8(sv[SYM_CLS[syms[j+3]]], sv[SYM_CLS[syms[j+2]]]);
            __m128i m45 = _mm_shuffle_epi8(sv[SYM_CLS[syms[j+5]]], sv[SYM_CLS[syms[j+4]]]);
            __m128i m67 = _mm_shuffle_epi8(sv[SYM_CLS[syms[j+7]]], sv[SYM_CLS[syms[j+6]]]);
            lm = _mm_shuffle_epi8(_mm_shuffle_epi8(_mm_shuffle_epi8(m67, m45), _mm_shuffle_epi8(m23, m01)), lm);
        }}"""
            body = f"""
{_c_arr_2d("SYM_TBL", p_mat, "uint8_t")}
{_c_arr_1d("FAST_STEP", fast, "uint8_t")}
{_c_arr_1d("Q_OBS", qobs_pad, obs_ctype)}

static __m128i pshufb_pow(__m128i base, uint64_t exp) {{
    __m128i acc = _mm_setr_epi8(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
    __m128i cur = base;
    while (exp > 0ULL) {{
        if (exp & 1ULL) acc = _mm_shuffle_epi8(cur, acc);
        cur = _mm_shuffle_epi8(cur, cur);
        exp >>= 1;
    }}
    return acc;
}}

int blob_bench(const uint8_t *syms, size_t T, uint32_t init_raw,
               uint32_t *obs_ser_out, uint32_t *obs_blob_out, uint64_t *stats) {{
    const int P = omp_get_max_threads();
    uint32_t *ref = (uint32_t *)malloc(T * sizeof(uint32_t));
    uint32_t *par = (uint32_t *)malloc(T * sizeof(uint32_t));
    if (!ref || !par) return 1;

    uint64_t t0 = now_ns();
    uint32_t rs = init_raw;
    for (size_t i = 0; i < T; ++i) {{ rs = RAW_TRANS[rs][syms[i]]; ref[i] = RAW_OBS[rs]; }}
    uint64_t t1 = now_ns();

    const __m128i ID = _mm_setr_epi8(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
    __m128i sv[{K}];
    for (int a = 0; a < {K}; ++a) sv[a] = _mm_loadu_si128((const __m128i *)SYM_TBL[a]);
    {pair_decl}

    __m128i ch[64]; uint8_t st[64];
    uint64_t t2 = now_ns();
    #pragma omp parallel
    {{
        int tid = omp_get_thread_num(), nt = omp_get_num_threads();
        size_t lo = (T * (size_t)tid) / (size_t)nt, hi = (T * (size_t)(tid + 1)) / (size_t)nt;
        __m128i lm = ID;
        size_t j = lo;
        {scan_inner}
        for (; j < hi; ++j) lm = _mm_shuffle_epi8(sv[SYM_CLS[syms[j]]], lm);
        ch[tid] = lm;
    }}
    uint8_t cur = 0u;
    for (int t = 0; t < P; ++t) {{
        st[t] = cur;
        uint8_t tb[16]; _mm_storeu_si128((__m128i *)tb, ch[t]);
        cur = tb[cur & 15u];
    }}
    uint64_t t3 = now_ns();

    #pragma omp parallel
    {{
        int tid = omp_get_thread_num(), nt = omp_get_num_threads();
        size_t lo = (T * (size_t)tid) / (size_t)nt, hi = (T * (size_t)(tid + 1)) / (size_t)nt;
        uint8_t s = st[tid];
        for (size_t j = lo; j < hi; ++j) {{ s = FAST_STEP[s * {K}u + SYM_CLS[syms[j]]]; par[j] = Q_OBS[s]; }}
    }}
    uint64_t t4 = now_ns();
    int exact = (memcmp(ref, par, T * sizeof(uint32_t)) == 0);

    uint64_t tp0 = now_ns();
    uint32_t rp = init_raw;
    for (uint64_t r = 0; r < 1000000ULL; ++r)
        for (size_t k = 0; k < 64u; ++k) rp = RAW_TRANS[rp][syms[k]];
    uint64_t tp1 = now_ns();
    __m128i mb = ID;
    for (size_t k = 0; k < 64u; ++k) mb = _mm_shuffle_epi8(sv[SYM_CLS[syms[k]]], mb);
    uint8_t tb_p[16]; _mm_storeu_si128((__m128i *)tb_p, pshufb_pow(mb, 1000000ULL));
    uint64_t tp2 = now_ns();
    int pow_ok = (Q_OBS[tb_p[0]] == RAW_OBS[rp]);

    *obs_ser_out = RAW_OBS[rs]; *obs_blob_out = Q_OBS[cur];
    stats[0] = t1 - t0; stats[1] = t3 - t2; stats[2] = t4 - t2;
    stats[3] = (uint64_t)exact; stats[4] = (uint64_t)P;
    stats[5] = tp1 - tp0; stats[6] = tp2 - tp1; stats[7] = (uint64_t)pow_ok;
    free(ref); free(par);
    return (exact && pow_ok && (*obs_ser_out == *obs_blob_out)) ? 0 : 2;
}}

static inline int is_const16(__m128i v) {{
    uint32_t amask = ({n_q}u == 16u) ? 0xFFFFu : ((1u << {n_q}u) - 1u);
    __m128i b0 = _mm_shuffle_epi8(v, _mm_setzero_si128());
    uint32_t eq = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(v, b0));
    return (eq & amask) == amask;
}}

int blob_bench_stream(const uint8_t *syms, size_t T, uint32_t emit_target,
                      uint32_t *obs_ser_out, uint32_t *obs_blob_out, uint64_t *stats) {{
    const int P = omp_get_max_threads();
    const size_t n_words = (T + 63u) / 64u;
    uint64_t *ref_mask = (uint64_t *)calloc(n_words, sizeof(uint64_t));
    uint64_t *par_mask = (uint64_t *)calloc(n_words, sizeof(uint64_t));
    if (!ref_mask || !par_mask) return 1;

    /* Branchless L1-hot direct transition table: bit 7 = emit flag, bits 0..6 = next state! */
    uint8_t dstep[16 * 256] = {{0}};
    for (uint32_t s = 0; s < 16u; ++s) {{
        for (uint32_t b = 0; b < {n_syms}u; ++b) {{
            uint8_t ns = FAST_STEP[s * {K}u + SYM_CLS[b]];
            uint8_t em = (Q_OBS[ns] == emit_target) ? 0x80u : 0x00u;
            dstep[(s << 8) | b] = (uint8_t)(ns | em);
        }}
    }}

    /* Fair serial minimal DFA validation (single-lookup dstep) */
    uint64_t tv0 = now_ns();
    uint8_t sv_s = 0u;
    for (size_t i = 0; i < T; ++i) sv_s = (uint8_t)(dstep[((uint32_t)sv_s << 8) | syms[i]] & 0x7Fu);
    uint64_t tv1 = now_ns();

    /* Fair serial minimal DFA branchless bitmask + POPCNT */
    uint64_t ts0 = now_ns();
    uint8_t ss = 0u;
    uint64_t cnt_ser = 0ULL;
    for (size_t w = 0; w < n_words; ++w) {{
        size_t base = w * 64u, lim = (base + 64u <= T) ? 64u : (T - base);
        uint64_t m = 0ULL;
        for (size_t b = 0; b < lim; ++b) {{
            uint8_t ns = dstep[((uint32_t)ss << 8) | syms[base + b]];
            m |= ((uint64_t)(ns >> 7)) << b;
            ss = (uint8_t)(ns & 0x7Fu);
        }}
        ref_mask[w] = m;
        cnt_ser += (uint64_t)__builtin_popcountll(m);
    }}
    uint64_t ts1 = now_ns();

    const __m128i ID = _mm_setr_epi8(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
    __m128i sv[{K}];
    for (int a = 0; a < {K}; ++a) sv[a] = _mm_loadu_si128((const __m128i *)SYM_TBL[a]);
    {pair_decl}

    __m128i ch[64]; uint8_t st[64];
    uint64_t t2 = now_ns();
    #pragma omp parallel
    {{
        int tid = omp_get_thread_num(), nt = omp_get_num_threads();
        size_t w_lo = (n_words * (size_t)tid) / (size_t)nt;
        size_t w_hi = (n_words * (size_t)(tid + 1)) / (size_t)nt;
        size_t lo = w_lo * 64u;
        size_t hi = (w_hi * 64u <= T) ? (w_hi * 64u) : T;

        /* Backward Synchronizing-Word Early-Exit Probe (exact monoid right-zero collapse!) */
        size_t probe_floor = (hi > lo + 1024u) ? (hi - 1024u) : lo;
        __m128i suf = ID;
        int synced = 0;
        for (size_t r = hi; r > probe_floor; --r) {{
            suf = _mm_shuffle_epi8(suf, sv[SYM_CLS[syms[r - 1u]]]);
            if ((((hi - r) & 7u) == 0u) && is_const16(suf)) {{ synced = 1; break; }}
        }}
        if (synced || probe_floor == lo) {{
            ch[tid] = suf;
        }} else {{
            __m128i lm = ID;
            size_t j = lo;
            size_t hi_orig = hi;
            hi = probe_floor;
            {scan_inner}
            for (; j < probe_floor; ++j) lm = _mm_shuffle_epi8(sv[SYM_CLS[syms[j]]], lm);
            ch[tid] = _mm_shuffle_epi8(suf, lm);
            (void)hi_orig;
        }}
    }}
    uint8_t cur = 0u;
    for (int t = 0; t < P; ++t) {{
        st[t] = cur;
        uint8_t tb[16]; _mm_storeu_si128((__m128i *)tb, ch[t]);
        cur = tb[cur & 15u];
    }}
    uint64_t t3 = now_ns();

    uint64_t cnt_par = 0ULL;
    #pragma omp parallel reduction(+:cnt_par)
    {{
        int tid = omp_get_thread_num(), nt = omp_get_num_threads();
        size_t w_lo = (n_words * (size_t)tid) / (size_t)nt;
        size_t w_hi = (n_words * (size_t)(tid + 1)) / (size_t)nt;
        uint8_t s = st[tid];
        uint64_t lc = 0ULL;
{s2_body}
        cnt_par += lc;
    }}
    uint64_t t4 = now_ns();
    int exact = (cur == ss) && (cnt_ser == cnt_par) && (memcmp(ref_mask, par_mask, n_words * sizeof(uint64_t)) == 0);

    *obs_ser_out = Q_OBS[ss]; *obs_blob_out = Q_OBS[cur];
    stats[0] = tv1 - tv0; stats[1] = ts1 - ts0; stats[2] = t3 - t2; stats[3] = t4 - t2;
    stats[4] = (uint64_t)exact; stats[5] = (uint64_t)P; stats[6] = cnt_ser; stats[7] = cnt_par;
    free(ref_mask); free(par_mask);
    return (exact && sv_s == ss) ? 0 : 2;
}}
"""
        elif tier == "TIER1A_AVX2_32":
            p_mat = [[(c_trans[s][c] if s < n_q else s) for s in range(32)] for c in range(K)]
            fast = [c_trans[s][c] if s < n_q else s for s in range(32) for c in range(K)]
            qobs_pad = [q_obs[s] if s < n_q else 0 for s in range(32)]
            pair_decl = f"__m256i pv[{K * K}];\n    for (int a=0;a<{K};++a) for (int b=0;b<{K};++b) pv[a*{K}+b]=fsm32_comp(sv[b],sv[a]);" if use_pair else ""
            scan_inner = f"""
        for (; j + 8u <= hi; j += 8u) {{
            __m256i p0 = pv[SYM_CLS[syms[j+0]]*{K}u + SYM_CLS[syms[j+1]]];
            __m256i p1 = pv[SYM_CLS[syms[j+2]]*{K}u + SYM_CLS[syms[j+3]]];
            __m256i p2 = pv[SYM_CLS[syms[j+4]]*{K}u + SYM_CLS[syms[j+5]]];
            __m256i p3 = pv[SYM_CLS[syms[j+6]]*{K}u + SYM_CLS[syms[j+7]]];
            lm = fsm32_comp(fsm32_comp(fsm32_comp(p3, p2), fsm32_comp(p1, p0)), lm);
        }}""" if use_pair else f"""
        for (; j + 4u <= hi; j += 4u) {{
            __m256i m01 = fsm32_comp(sv[SYM_CLS[syms[j+1]]], sv[SYM_CLS[syms[j+0]]]);
            __m256i m23 = fsm32_comp(sv[SYM_CLS[syms[j+3]]], sv[SYM_CLS[syms[j+2]]]);
            lm = fsm32_comp(fsm32_comp(m23, m01), lm);
        }}"""
            body = f"""
{_c_arr_2d("SYM_TBL", p_mat, "uint8_t")}
{_c_arr_1d("FAST_STEP", fast, "uint8_t")}
{_c_arr_1d("Q_OBS", qobs_pad, obs_ctype)}

static inline __m256i fsm32_comp(__m256i b, __m256i a) {{
    __m256i b_lo = _mm256_permute2x128_si256(b, b, 0x00);
    __m256i b_hi = _mm256_permute2x128_si256(b, b, 0x11);
    return _mm256_blendv_epi8(_mm256_shuffle_epi8(b_lo, a),
                              _mm256_shuffle_epi8(b_hi, a),
                              _mm256_slli_epi16(a, 3));
}}
static __m256i fsm32_pow(__m256i base, uint64_t exp, __m256i id32) {{
    __m256i acc = id32, cur = base;
    while (exp > 0ULL) {{
        if (exp & 1ULL) acc = fsm32_comp(cur, acc);
        cur = fsm32_comp(cur, cur);
        exp >>= 1;
    }}
    return acc;
}}

int blob_bench(const uint8_t *syms, size_t T, uint32_t init_raw,
               uint32_t *obs_ser_out, uint32_t *obs_blob_out, uint64_t *stats) {{
    const int P = omp_get_max_threads();
    uint32_t *ref = (uint32_t *)malloc(T * sizeof(uint32_t));
    uint32_t *par = (uint32_t *)malloc(T * sizeof(uint32_t));
    if (!ref || !par) return 1;

    uint64_t t0 = now_ns();
    uint32_t rs = init_raw;
    for (size_t i = 0; i < T; ++i) {{ rs = RAW_TRANS[rs][syms[i]]; ref[i] = RAW_OBS[rs]; }}
    uint64_t t1 = now_ns();

    uint8_t idb[32]; for (int i = 0; i < 32; ++i) idb[i] = (uint8_t)i;
    __m256i ID = _mm256_loadu_si256((const __m256i *)idb);
    __m256i sv[{K}];
    for (int a = 0; a < {K}; ++a) sv[a] = _mm256_loadu_si256((const __m256i *)SYM_TBL[a]);
    {pair_decl}

    __m256i ch[64]; uint8_t st[64];
    uint64_t t2 = now_ns();
    #pragma omp parallel
    {{
        int tid = omp_get_thread_num(), nt = omp_get_num_threads();
        size_t lo = (T * (size_t)tid) / (size_t)nt, hi = (T * (size_t)(tid + 1)) / (size_t)nt;
        __m256i lm = ID;
        size_t j = lo;
        {scan_inner}
        for (; j < hi; ++j) lm = fsm32_comp(sv[SYM_CLS[syms[j]]], lm);
        ch[tid] = lm;
    }}
    uint8_t cur = 0u;
    for (int t = 0; t < P; ++t) {{
        st[t] = cur;
        uint8_t tb[32]; _mm256_storeu_si256((__m256i *)tb, ch[t]);
        cur = tb[cur & 31u];
    }}
    uint64_t t3 = now_ns();

    #pragma omp parallel
    {{
        int tid = omp_get_thread_num(), nt = omp_get_num_threads();
        size_t lo = (T * (size_t)tid) / (size_t)nt, hi = (T * (size_t)(tid + 1)) / (size_t)nt;
        uint8_t s = st[tid];
        for (size_t j = lo; j < hi; ++j) {{ s = FAST_STEP[s * {K}u + SYM_CLS[syms[j]]]; par[j] = Q_OBS[s]; }}
    }}
    uint64_t t4 = now_ns();
    int exact = (memcmp(ref, par, T * sizeof(uint32_t)) == 0);

    uint64_t tp0 = now_ns();
    uint32_t rp = init_raw;
    for (uint64_t r = 0; r < 1000000ULL; ++r)
        for (size_t k = 0; k < 64u; ++k) rp = RAW_TRANS[rp][syms[k]];
    uint64_t tp1 = now_ns();
    __m256i mb = ID;
    for (size_t k = 0; k < 64u; ++k) mb = fsm32_comp(sv[SYM_CLS[syms[k]]], mb);
    uint8_t tb_p[32]; _mm256_storeu_si256((__m256i *)tb_p, fsm32_pow(mb, 1000000ULL, ID));
    uint64_t tp2 = now_ns();
    int pow_ok = (Q_OBS[tb_p[0]] == RAW_OBS[rp]);

    *obs_ser_out = RAW_OBS[rs]; *obs_blob_out = Q_OBS[cur];
    stats[0] = t1 - t0; stats[1] = t3 - t2; stats[2] = t4 - t2;
    stats[3] = (uint64_t)exact; stats[4] = (uint64_t)P;
    stats[5] = tp1 - tp0; stats[6] = tp2 - tp1; stats[7] = (uint64_t)pow_ok;
    free(ref); free(par);
    return (exact && pow_ok && (*obs_ser_out == *obs_blob_out)) ? 0 : 2;
}}

static inline int is_const32(__m256i v) {{
    uint32_t amask = ({n_q}u == 32u) ? 0xFFFFFFFFu : ((1u << {n_q}u) - 1u);
    uint8_t c0 = (uint8_t)_mm256_extract_epi8(v, 0);
    uint32_t eq = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, _mm256_set1_epi8((char)c0)));
    return (eq & amask) == amask;
}}

int blob_bench_stream(const uint8_t *syms, size_t T, uint32_t emit_target,
                      uint32_t *obs_ser_out, uint32_t *obs_blob_out, uint64_t *stats) {{
    const int P = omp_get_max_threads();
    const size_t n_words = (T + 63u) / 64u;
    uint64_t *ref_mask = (uint64_t *)calloc(n_words, sizeof(uint64_t));
    uint64_t *par_mask = (uint64_t *)calloc(n_words, sizeof(uint64_t));
    if (!ref_mask || !par_mask) return 1;

    uint8_t dstep[32 * 256] = {{0}};
    for (uint32_t s = 0; s < 32u; ++s) {{
        for (uint32_t b = 0; b < {n_syms}u; ++b) {{
            uint8_t ns = FAST_STEP[s * {K}u + SYM_CLS[b]];
            uint8_t em = (Q_OBS[ns] == emit_target) ? 0x80u : 0x00u;
            dstep[(s << 8) | b] = (uint8_t)(ns | em);
        }}
    }}

    uint64_t tv0 = now_ns();
    uint8_t sv_s = 0u;
    for (size_t i = 0; i < T; ++i) sv_s = (uint8_t)(dstep[((uint32_t)sv_s << 8) | syms[i]] & 0x7Fu);
    uint64_t tv1 = now_ns();

    uint64_t ts0 = now_ns();
    uint8_t ss = 0u; uint64_t cnt_ser = 0ULL;
    for (size_t w = 0; w < n_words; ++w) {{
        size_t base = w * 64u, lim = (base + 64u <= T) ? 64u : (T - base);
        uint64_t m = 0ULL;
        for (size_t b = 0; b < lim; ++b) {{
            uint8_t ns = dstep[((uint32_t)ss << 8) | syms[base + b]];
            m |= ((uint64_t)(ns >> 7)) << b;
            ss = (uint8_t)(ns & 0x7Fu);
        }}
        ref_mask[w] = m;
        cnt_ser += (uint64_t)__builtin_popcountll(m);
    }}
    uint64_t ts1 = now_ns();

    uint8_t idb[32]; for (int i = 0; i < 32; ++i) idb[i] = (uint8_t)i;
    __m256i ID = _mm256_loadu_si256((const __m256i *)idb);
    __m256i sv[{K}];
    for (int a = 0; a < {K}; ++a) sv[a] = _mm256_loadu_si256((const __m256i *)SYM_TBL[a]);
    {pair_decl}

    __m256i ch[64]; uint8_t st[64];
    uint64_t t2 = now_ns();
    #pragma omp parallel
    {{
        int tid = omp_get_thread_num(), nt = omp_get_num_threads();
        size_t w_lo = (n_words * (size_t)tid) / (size_t)nt, w_hi = (n_words * (size_t)(tid + 1)) / (size_t)nt;
        size_t lo = w_lo * 64u, hi = (w_hi * 64u <= T) ? (w_hi * 64u) : T;

        size_t probe_floor = (hi > lo + 1024u) ? (hi - 1024u) : lo;
        __m256i suf = ID;
        int synced = 0;
        for (size_t r = hi; r > probe_floor; --r) {{
            suf = fsm32_comp(suf, sv[SYM_CLS[syms[r - 1u]]]);
            if ((((hi - r) & 7u) == 0u) && is_const32(suf)) {{ synced = 1; break; }}
        }}
        if (synced || probe_floor == lo) {{
            ch[tid] = suf;
        }} else {{
            __m256i lm = ID;
            size_t j = lo;
            hi = probe_floor;
            {scan_inner}
            for (; j < probe_floor; ++j) lm = fsm32_comp(sv[SYM_CLS[syms[j]]], lm);
            ch[tid] = fsm32_comp(suf, lm);
        }}
    }}
    uint8_t cur = 0u;
    for (int t = 0; t < P; ++t) {{
        st[t] = cur;
        uint8_t tb[32]; _mm256_storeu_si256((__m256i *)tb, ch[t]);
        cur = tb[cur & 31u];
    }}
    uint64_t t3 = now_ns();

    uint64_t cnt_par = 0ULL;
    #pragma omp parallel reduction(+:cnt_par)
    {{
        int tid = omp_get_thread_num(), nt = omp_get_num_threads();
        size_t w_lo = (n_words * (size_t)tid) / (size_t)nt, w_hi = (n_words * (size_t)(tid + 1)) / (size_t)nt;
        uint8_t s = st[tid]; uint64_t lc = 0ULL;
{s2_body}
        cnt_par += lc;
    }}
    uint64_t t4 = now_ns();
    int exact = (cur == ss) && (cnt_ser == cnt_par) && (memcmp(ref_mask, par_mask, n_words * sizeof(uint64_t)) == 0);

    *obs_ser_out = Q_OBS[ss]; *obs_blob_out = Q_OBS[cur];
    stats[0] = tv1 - tv0; stats[1] = ts1 - ts0; stats[2] = t3 - t2; stats[3] = t4 - t2;
    stats[4] = (uint64_t)exact; stats[5] = (uint64_t)P; stats[6] = cnt_ser; stats[7] = cnt_par;
    free(ref_mask); free(par_mask);
    return (exact && sv_s == ss) ? 0 : 2;
}}
"""
        elif tier == "TIER1A_AVX2_64":
            p_mat = [[(c_trans[s][c] if s < n_q else s) for s in range(64)] for c in range(K)]
            fast = [c_trans[s][c] if s < n_q else s for s in range(64) for c in range(K)]
            qobs_pad = [q_obs[s] if s < n_q else 0 for s in range(64)]
            pair_decl = f"fsm64_t pv[{K * K}];\n    for (int a=0;a<{K};++a) for (int b=0;b<{K};++b) pv[a*{K}+b]=fsm64_comp(sv[b],sv[a]);" if use_pair else ""
            scan_inner = f"""
        for (; j + 4u <= hi; j += 4u) {{
            fsm64_t p0 = pv[SYM_CLS[syms[j+0]]*{K}u + SYM_CLS[syms[j+1]]];
            fsm64_t p1 = pv[SYM_CLS[syms[j+2]]*{K}u + SYM_CLS[syms[j+3]]];
            lm = fsm64_comp(fsm64_comp(p1, p0), lm);
        }}""" if use_pair else f"""
        for (; j + 2u <= hi; j += 2u) {{
            lm = fsm64_comp(fsm64_comp(sv[SYM_CLS[syms[j+1]]], sv[SYM_CLS[syms[j+0]]]), lm);
        }}"""
            body = f"""
{_c_arr_2d("SYM_TBL", p_mat, "uint8_t")}
{_c_arr_1d("FAST_STEP", fast, "uint8_t")}
{_c_arr_1d("Q_OBS", qobs_pad, obs_ctype)}

typedef struct {{ __m256i lo, hi; }} fsm64_t;
static inline __m256i fsm64_half(__m256i b0, __m256i b1, __m256i b2, __m256i b3, __m256i a) {{
    __m256i s4 = _mm256_slli_epi16(a, 3), s5 = _mm256_slli_epi16(a, 2);
    __m256i v01 = _mm256_blendv_epi8(_mm256_shuffle_epi8(b0, a), _mm256_shuffle_epi8(b1, a), s4);
    __m256i v23 = _mm256_blendv_epi8(_mm256_shuffle_epi8(b2, a), _mm256_shuffle_epi8(b3, a), s4);
    return _mm256_blendv_epi8(v01, v23, s5);
}}
static inline fsm64_t fsm64_comp(fsm64_t b, fsm64_t a) {{
    __m256i b0 = _mm256_permute2x128_si256(b.lo, b.lo, 0x00);
    __m256i b1 = _mm256_permute2x128_si256(b.lo, b.lo, 0x11);
    __m256i b2 = _mm256_permute2x128_si256(b.hi, b.hi, 0x00);
    __m256i b3 = _mm256_permute2x128_si256(b.hi, b.hi, 0x11);
    fsm64_t out = {{ fsm64_half(b0,b1,b2,b3,a.lo), fsm64_half(b0,b1,b2,b3,a.hi) }};
    return out;
}}
static fsm64_t fsm64_pow(fsm64_t base, uint64_t exp, fsm64_t id64) {{
    fsm64_t acc = id64, cur = base;
    while (exp > 0ULL) {{
        if (exp & 1ULL) acc = fsm64_comp(cur, acc);
        cur = fsm64_comp(cur, cur);
        exp >>= 1;
    }}
    return acc;
}}

int blob_bench(const uint8_t *syms, size_t T, uint32_t init_raw,
               uint32_t *obs_ser_out, uint32_t *obs_blob_out, uint64_t *stats) {{
    const int P = omp_get_max_threads();
    uint32_t *ref = (uint32_t *)malloc(T * sizeof(uint32_t));
    uint32_t *par = (uint32_t *)malloc(T * sizeof(uint32_t));
    if (!ref || !par) return 1;

    uint64_t t0 = now_ns();
    uint32_t rs = init_raw;
    for (size_t i = 0; i < T; ++i) {{ rs = RAW_TRANS[rs][syms[i]]; ref[i] = RAW_OBS[rs]; }}
    uint64_t t1 = now_ns();

    uint8_t idb[64]; for (int i = 0; i < 64; ++i) idb[i] = (uint8_t)i;
    fsm64_t ID = {{ _mm256_loadu_si256((const __m256i *)idb), _mm256_loadu_si256((const __m256i *)(idb+32)) }};
    fsm64_t sv[{K}];
    for (int a = 0; a < {K}; ++a) {{
        sv[a].lo = _mm256_loadu_si256((const __m256i *)SYM_TBL[a]);
        sv[a].hi = _mm256_loadu_si256((const __m256i *)(SYM_TBL[a] + 32));
    }}
    {pair_decl}

    fsm64_t ch[64]; uint8_t st[64];
    uint64_t t2 = now_ns();
    #pragma omp parallel
    {{
        int tid = omp_get_thread_num(), nt = omp_get_num_threads();
        size_t lo = (T * (size_t)tid) / (size_t)nt, hi = (T * (size_t)(tid + 1)) / (size_t)nt;
        fsm64_t lm = ID;
        size_t j = lo;
        {scan_inner}
        for (; j < hi; ++j) lm = fsm64_comp(sv[SYM_CLS[syms[j]]], lm);
        ch[tid] = lm;
    }}
    uint8_t cur = 0u;
    for (int t = 0; t < P; ++t) {{
        st[t] = cur;
        uint8_t tb[64];
        _mm256_storeu_si256((__m256i *)tb, ch[t].lo);
        _mm256_storeu_si256((__m256i *)(tb + 32), ch[t].hi);
        cur = tb[cur & 63u];
    }}
    uint64_t t3 = now_ns();

    #pragma omp parallel
    {{
        int tid = omp_get_thread_num(), nt = omp_get_num_threads();
        size_t lo = (T * (size_t)tid) / (size_t)nt, hi = (T * (size_t)(tid + 1)) / (size_t)nt;
        uint8_t s = st[tid];
        for (size_t j = lo; j < hi; ++j) {{ s = FAST_STEP[s * {K}u + SYM_CLS[syms[j]]]; par[j] = Q_OBS[s]; }}
    }}
    uint64_t t4 = now_ns();
    int exact = (memcmp(ref, par, T * sizeof(uint32_t)) == 0);

    uint64_t tp0 = now_ns();
    uint32_t rp = init_raw;
    for (uint64_t r = 0; r < 1000000ULL; ++r)
        for (size_t k = 0; k < 64u; ++k) rp = RAW_TRANS[rp][syms[k]];
    uint64_t tp1 = now_ns();
    fsm64_t mb = ID;
    for (size_t k = 0; k < 64u; ++k) mb = fsm64_comp(sv[SYM_CLS[syms[k]]], mb);
    fsm64_t mp = fsm64_pow(mb, 1000000ULL, ID);
    uint8_t tb_p[64]; _mm256_storeu_si256((__m256i *)tb_p, mp.lo);
    uint64_t tp2 = now_ns();
    int pow_ok = (Q_OBS[tb_p[0]] == RAW_OBS[rp]);

    *obs_ser_out = RAW_OBS[rs]; *obs_blob_out = Q_OBS[cur];
    stats[0] = t1 - t0; stats[1] = t3 - t2; stats[2] = t4 - t2;
    stats[3] = (uint64_t)exact; stats[4] = (uint64_t)P;
    stats[5] = tp1 - tp0; stats[6] = tp2 - tp1; stats[7] = (uint64_t)pow_ok;
    free(ref); free(par);
    return (exact && pow_ok && (*obs_ser_out == *obs_blob_out)) ? 0 : 2;
}}

static inline int is_const64(fsm64_t v) {{
    uint8_t c0 = (uint8_t)_mm256_extract_epi8(v.lo, 0);
    __m256i bc = _mm256_set1_epi8((char)c0);
    uint32_t eq_lo = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v.lo, bc));
    if (eq_lo != 0xFFFFFFFFu) return 0;
    uint32_t hi_n = {n_q}u - 32u;
    uint32_t hmask = (hi_n == 32u) ? 0xFFFFFFFFu : ((1u << hi_n) - 1u);
    uint32_t eq_hi = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v.hi, bc));
    return (eq_hi & hmask) == hmask;
}}

int blob_bench_stream(const uint8_t *syms, size_t T, uint32_t emit_target,
                      uint32_t *obs_ser_out, uint32_t *obs_blob_out, uint64_t *stats) {{
    const int P = omp_get_max_threads();
    const size_t n_words = (T + 63u) / 64u;
    uint64_t *ref_mask = (uint64_t *)calloc(n_words, sizeof(uint64_t));
    uint64_t *par_mask = (uint64_t *)calloc(n_words, sizeof(uint64_t));
    if (!ref_mask || !par_mask) return 1;

    uint8_t dstep[64 * 256] = {{0}};
    for (uint32_t s = 0; s < 64u; ++s) {{
        for (uint32_t b = 0; b < {n_syms}u; ++b) {{
            uint8_t ns = FAST_STEP[s * {K}u + SYM_CLS[b]];
            uint8_t em = (Q_OBS[ns] == emit_target) ? 0x80u : 0x00u;
            dstep[(s << 8) | b] = (uint8_t)(ns | em);
        }}
    }}

    uint64_t tv0 = now_ns();
    uint8_t sv_s = 0u;
    for (size_t i = 0; i < T; ++i) sv_s = (uint8_t)(dstep[((uint32_t)sv_s << 8) | syms[i]] & 0x7Fu);
    uint64_t tv1 = now_ns();

    uint64_t ts0 = now_ns();
    uint8_t ss = 0u; uint64_t cnt_ser = 0ULL;
    for (size_t w = 0; w < n_words; ++w) {{
        size_t base = w * 64u, lim = (base + 64u <= T) ? 64u : (T - base);
        uint64_t m = 0ULL;
        for (size_t b = 0; b < lim; ++b) {{
            uint8_t ns = dstep[((uint32_t)ss << 8) | syms[base + b]];
            m |= ((uint64_t)(ns >> 7)) << b;
            ss = (uint8_t)(ns & 0x7Fu);
        }}
        ref_mask[w] = m;
        cnt_ser += (uint64_t)__builtin_popcountll(m);
    }}
    uint64_t ts1 = now_ns();

    uint8_t idb[64]; for (int i = 0; i < 64; ++i) idb[i] = (uint8_t)i;
    fsm64_t ID = {{ _mm256_loadu_si256((const __m256i *)idb), _mm256_loadu_si256((const __m256i *)(idb+32)) }};
    fsm64_t sv[{K}];
    for (int a = 0; a < {K}; ++a) {{
        sv[a].lo = _mm256_loadu_si256((const __m256i *)SYM_TBL[a]);
        sv[a].hi = _mm256_loadu_si256((const __m256i *)(SYM_TBL[a] + 32));
    }}
    {pair_decl}

    fsm64_t ch[64]; uint8_t st[64];
    uint64_t t2 = now_ns();
    #pragma omp parallel
    {{
        int tid = omp_get_thread_num(), nt = omp_get_num_threads();
        size_t w_lo = (n_words * (size_t)tid) / (size_t)nt, w_hi = (n_words * (size_t)(tid + 1)) / (size_t)nt;
        size_t lo = w_lo * 64u, hi = (w_hi * 64u <= T) ? (w_hi * 64u) : T;

        /* Backward Synchronizing-Word Early-Exit Probe (exact monoid right-zero collapse!) */
        size_t probe_floor = (hi > lo + 1024u) ? (hi - 1024u) : lo;
        fsm64_t suf = ID;
        int synced = 0;
        for (size_t r = hi; r > probe_floor; --r) {{
            suf = fsm64_comp(suf, sv[SYM_CLS[syms[r - 1u]]]);
            if ((((hi - r) & 3u) == 0u) && is_const64(suf)) {{ synced = 1; break; }}
        }}
        if (synced || probe_floor == lo) {{
            ch[tid] = suf;
        }} else {{
            fsm64_t lm = ID;
            size_t j = lo;
            hi = probe_floor;
            {scan_inner}
            for (; j < probe_floor; ++j) lm = fsm64_comp(sv[SYM_CLS[syms[j]]], lm);
            ch[tid] = fsm64_comp(suf, lm);
        }}
    }}
    uint8_t cur = 0u;
    for (int t = 0; t < P; ++t) {{
        st[t] = cur;
        uint8_t tb[64];
        _mm256_storeu_si256((__m256i *)tb, ch[t].lo);
        _mm256_storeu_si256((__m256i *)(tb + 32), ch[t].hi);
        cur = tb[cur & 63u];
    }}
    uint64_t t3 = now_ns();

    uint64_t cnt_par = 0ULL;
    #pragma omp parallel reduction(+:cnt_par)
    {{
        int tid = omp_get_thread_num(), nt = omp_get_num_threads();
        size_t w_lo = (n_words * (size_t)tid) / (size_t)nt, w_hi = (n_words * (size_t)(tid + 1)) / (size_t)nt;
        uint8_t s = st[tid]; uint64_t lc = 0ULL;
{s2_body}
        cnt_par += lc;
    }}
    uint64_t t4 = now_ns();
    int exact = (cur == ss) && (cnt_ser == cnt_par) && (memcmp(ref_mask, par_mask, n_words * sizeof(uint64_t)) == 0);

    *obs_ser_out = Q_OBS[ss]; *obs_blob_out = Q_OBS[cur];
    stats[0] = tv1 - tv0; stats[1] = ts1 - ts0; stats[2] = t3 - t2; stats[3] = t4 - t2;
    stats[4] = (uint64_t)exact; stats[5] = (uint64_t)P; stats[6] = cnt_ser; stats[7] = cnt_par;
    free(ref_mask); free(par_mask);
    return (exact && sv_s == ss) ? 0 : 2;
}}
"""
        elif tier == "TIER1B_KR_ISTAR_120":
            kr = extra["kr120"]
            sym_kr = [kr["sym_kr"][c] for c in range(K)]
            kr_obs = [q_obs[kr["inv_phi"][g]] for g in range(120)] + [0] * 8
            body = f"""
{_c_arr_1d("SYM_KR", sym_kr, "uint8_t")}
{_c_arr_1d("KR_OBS", kr_obs, obs_ctype)}

static uint8_t kr1_pow(uint8_t base, uint64_t exp) {{
    uint8_t acc = 0u, cur = base;
    while (exp > 0ULL) {{
        if (exp & 1ULL) acc = kr1_comp_b(cur, acc);
        cur = kr1_comp_b(cur, cur);
        exp >>= 1;
    }}
    return acc;
}}

int blob_bench(const uint8_t *syms, size_t T, uint32_t init_raw,
               uint32_t *obs_ser_out, uint32_t *obs_blob_out, uint64_t *stats) {{
    const int P = omp_get_max_threads();
    uint32_t *ref = (uint32_t *)malloc(T * sizeof(uint32_t));
    uint32_t *par = (uint32_t *)malloc(T * sizeof(uint32_t));
    if (!ref || !par) return 1;

    uint64_t t0 = now_ns();
    uint32_t rs = init_raw;
    for (size_t i = 0; i < T; ++i) {{ rs = RAW_TRANS[rs][syms[i]]; ref[i] = RAW_OBS[rs]; }}
    uint64_t t1 = now_ns();

    uint8_t ch[64], st[64];
    uint64_t t2 = now_ns();
    #pragma omp parallel
    {{
        int tid = omp_get_thread_num(), nt = omp_get_num_threads();
        size_t lo = (T * (size_t)tid) / (size_t)nt, hi = (T * (size_t)(tid + 1)) / (size_t)nt;
        uint8_t lm = 0u;
        size_t j = lo;
        for (; j + 4u <= hi; j += 4u) {{
            uint8_t k01 = kr1_comp_b(SYM_KR[SYM_CLS[syms[j+1]]], SYM_KR[SYM_CLS[syms[j+0]]]);
            uint8_t k23 = kr1_comp_b(SYM_KR[SYM_CLS[syms[j+3]]], SYM_KR[SYM_CLS[syms[j+2]]]);
            lm = kr1_comp_b(kr1_comp_b(k23, k01), lm);
        }}
        for (; j < hi; ++j) lm = kr1_comp_b(SYM_KR[SYM_CLS[syms[j]]], lm);
        ch[tid] = lm;
    }}
    uint8_t cur = 0u;
    for (int t = 0; t < P; ++t) {{ st[t] = cur; cur = kr1_apply_b(ch[t], cur); }}
    uint64_t t3 = now_ns();

    #pragma omp parallel
    {{
        int tid = omp_get_thread_num(), nt = omp_get_num_threads();
        size_t lo = (T * (size_t)tid) / (size_t)nt, hi = (T * (size_t)(tid + 1)) / (size_t)nt;
        uint8_t h = st[tid];
        for (size_t j = lo; j < hi; ++j) {{ h = kr1_apply_b(SYM_KR[SYM_CLS[syms[j]]], h); par[j] = KR_OBS[h]; }}
    }}
    uint64_t t4 = now_ns();
    int exact = (memcmp(ref, par, T * sizeof(uint32_t)) == 0);

    uint64_t tp0 = now_ns();
    uint32_t rp = init_raw;
    for (uint64_t r = 0; r < 1000000ULL; ++r)
        for (size_t k = 0; k < 64u; ++k) rp = RAW_TRANS[rp][syms[k]];
    uint64_t tp1 = now_ns();
    uint8_t mb = 0u;
    for (size_t k = 0; k < 64u; ++k) mb = kr1_comp_b(SYM_KR[SYM_CLS[syms[k]]], mb);
    uint8_t hp = kr1_apply_b(kr1_pow(mb, 1000000ULL), 0u);
    uint64_t tp2 = now_ns();
    int pow_ok = (KR_OBS[hp] == RAW_OBS[rp]);

    *obs_ser_out = RAW_OBS[rs]; *obs_blob_out = KR_OBS[cur];
    stats[0] = t1 - t0; stats[1] = t3 - t2; stats[2] = t4 - t2;
    stats[3] = (uint64_t)exact; stats[4] = (uint64_t)P;
    stats[5] = tp1 - tp0; stats[6] = tp2 - tp1; stats[7] = (uint64_t)pow_ok;
    free(ref); free(par);
    return (exact && pow_ok && (*obs_ser_out == *obs_blob_out)) ? 0 : 2;
}}
"""
        else:
            w = extra["wreath"]
            B = w["n_base"]
            assert B <= 16, "C11 emitter supports B<=16 (PSHUFB base)"
            b_mat = [[(w["base_trans"][b][c] if b < B else b) for b in range(16)] for c in range(K)]
            fast_b = [w["base_trans"][b][c] if b < B else b for b in range(16) for c in range(K)]
            fast_f = [w["fiber_kr_op"][b][c] if b < B else 0 for b in range(16) for c in range(K)]
            bh_obs = [[(q_obs[w["bh_to_state"][b][h]] if (b < B and h < 120) else 0) for h in range(128)] for b in range(16)]
            body = f"""
{_c_arr_2d("BASE_TBL", b_mat, "uint8_t")}
{_c_arr_1d("FAST_BASE", fast_b, "uint8_t")}
{_c_arr_1d("FAST_FIB", fast_f, "uint8_t")}
{_c_arr_2d("BH_OBS", bh_obs, obs_ctype)}

typedef struct {{ __m128i f, g; }} wreath_t;
static inline wreath_t wreath_comp(wreath_t b, wreath_t a) {{
    wreath_t out;
    out.f = _mm_shuffle_epi8(b.f, a.f);
    uint8_t bg[16], ag[16], rg[16];
    _mm_storeu_si128((__m128i *)bg, _mm_shuffle_epi8(b.g, a.f));
    _mm_storeu_si128((__m128i *)ag, a.g);
    for (int q = 0; q < 16; ++q) rg[q] = kr1_comp_b(bg[q], ag[q]);
    out.g = _mm_loadu_si128((const __m128i *)rg);
    return out;
}}
static wreath_t wreath_pow(wreath_t base, uint64_t exp, __m128i id16) {{
    wreath_t acc = {{ id16, _mm_setzero_si128() }}, cur = base;
    while (exp > 0ULL) {{
        if (exp & 1ULL) acc = wreath_comp(cur, acc);
        cur = wreath_comp(cur, cur);
        exp >>= 1;
    }}
    return acc;
}}

int blob_bench(const uint8_t *syms, size_t T, uint32_t init_raw,
               uint32_t *obs_ser_out, uint32_t *obs_blob_out, uint64_t *stats) {{
    const int P = omp_get_max_threads();
    uint32_t *ref = (uint32_t *)malloc(T * sizeof(uint32_t));
    uint32_t *par = (uint32_t *)malloc(T * sizeof(uint32_t));
    if (!ref || !par) return 1;

    uint64_t t0 = now_ns();
    uint32_t rs = init_raw;
    for (size_t i = 0; i < T; ++i) {{ rs = RAW_TRANS[rs][syms[i]]; ref[i] = RAW_OBS[rs]; }}
    uint64_t t1 = now_ns();

    const __m128i ID = _mm_setr_epi8(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
    __m128i sv[{K}], pv[{K * K}];
    for (int a = 0; a < {K}; ++a) sv[a] = _mm_loadu_si128((const __m128i *)BASE_TBL[a]);
    for (int a = 0; a < {K}; ++a)
        for (int b = 0; b < {K}; ++b)
            pv[a * {K} + b] = _mm_shuffle_epi8(sv[b], sv[a]);

    __m128i ch_b[64]; uint8_t st_b[64], ch_h[64], st_h[64];
    uint64_t t2 = now_ns();
    #pragma omp parallel
    {{
        int tid = omp_get_thread_num(), nt = omp_get_num_threads();
        size_t lo = (T * (size_t)tid) / (size_t)nt, hi = (T * (size_t)(tid + 1)) / (size_t)nt;
        __m128i lm = ID;
        size_t j = lo;
        for (; j + 8u <= hi; j += 8u) {{
            __m128i p0 = pv[SYM_CLS[syms[j+0]]*{K}u + SYM_CLS[syms[j+1]]];
            __m128i p1 = pv[SYM_CLS[syms[j+2]]*{K}u + SYM_CLS[syms[j+3]]];
            __m128i p2 = pv[SYM_CLS[syms[j+4]]*{K}u + SYM_CLS[syms[j+5]]];
            __m128i p3 = pv[SYM_CLS[syms[j+6]]*{K}u + SYM_CLS[syms[j+7]]];
            lm = _mm_shuffle_epi8(_mm_shuffle_epi8(_mm_shuffle_epi8(p3, p2), _mm_shuffle_epi8(p1, p0)), lm);
        }}
        for (; j < hi; ++j) lm = _mm_shuffle_epi8(sv[SYM_CLS[syms[j]]], lm);
        ch_b[tid] = lm;
    }}
    uint8_t cb = {w["s0_base"]}u;
    for (int t = 0; t < P; ++t) {{
        st_b[t] = cb;
        uint8_t tb[16]; _mm_storeu_si128((__m128i *)tb, ch_b[t]);
        cb = tb[cb & 15u];
    }}

    #pragma omp parallel
    {{
        int tid = omp_get_thread_num(), nt = omp_get_num_threads();
        size_t lo = (T * (size_t)tid) / (size_t)nt, hi = (T * (size_t)(tid + 1)) / (size_t)nt;
        uint8_t q = st_b[tid], mh = 0u;
        size_t j = lo;
        for (; j + 4u <= hi; j += 4u) {{
            uint32_t i0 = q * {K}u + SYM_CLS[syms[j+0]]; uint8_t f0 = FAST_FIB[i0]; q = FAST_BASE[i0];
            uint32_t i1 = q * {K}u + SYM_CLS[syms[j+1]]; uint8_t f1 = FAST_FIB[i1]; q = FAST_BASE[i1];
            uint32_t i2 = q * {K}u + SYM_CLS[syms[j+2]]; uint8_t f2 = FAST_FIB[i2]; q = FAST_BASE[i2];
            uint32_t i3 = q * {K}u + SYM_CLS[syms[j+3]]; uint8_t f3 = FAST_FIB[i3]; q = FAST_BASE[i3];
            mh = kr1_comp_b(kr1_comp_b(kr1_comp_b(f3, f2), kr1_comp_b(f1, f0)), mh);
        }}
        for (; j < hi; ++j) {{
            uint32_t idx = q * {K}u + SYM_CLS[syms[j]];
            mh = kr1_comp_b(FAST_FIB[idx], mh);
            q = FAST_BASE[idx];
        }}
        ch_h[tid] = mh;
    }}
    uint8_t ch = {w["s0_h"]}u;
    for (int t = 0; t < P; ++t) {{ st_h[t] = ch; ch = kr1_apply_b(ch_h[t], ch); }}
    uint64_t t3 = now_ns();

    #pragma omp parallel
    {{
        int tid = omp_get_thread_num(), nt = omp_get_num_threads();
        size_t lo = (T * (size_t)tid) / (size_t)nt, hi = (T * (size_t)(tid + 1)) / (size_t)nt;
        uint8_t q = st_b[tid], h = st_h[tid];
        for (size_t j = lo; j < hi; ++j) {{
            uint32_t idx = q * {K}u + SYM_CLS[syms[j]];
            h = kr1_apply_b(FAST_FIB[idx], h);
            q = FAST_BASE[idx];
            par[j] = BH_OBS[q][h];
        }}
    }}
    uint64_t t4 = now_ns();
    int exact = (memcmp(ref, par, T * sizeof(uint32_t)) == 0);

    uint64_t tp0 = now_ns();
    uint32_t rp = init_raw;
    for (uint64_t r = 0; r < 1000000ULL; ++r)
        for (size_t k = 0; k < 64u; ++k) rp = RAW_TRANS[rp][syms[k]];
    uint64_t tp1 = now_ns();
    wreath_t w_sym[{K}];
    for (int a = 0; a < {K}; ++a) {{
        uint8_t gb[16]; for (int b = 0; b < 16; ++b) gb[b] = FAST_FIB[b * {K} + a];
        w_sym[a].f = sv[a];
        w_sym[a].g = _mm_loadu_si128((const __m128i *)gb);
    }}
    wreath_t mb = {{ ID, _mm_setzero_si128() }};
    for (size_t k = 0; k < 64u; ++k) mb = wreath_comp(w_sym[SYM_CLS[syms[k]]], mb);
    wreath_t mp = wreath_pow(mb, 1000000ULL, ID);
    uint8_t ft[16], gt[16];
    _mm_storeu_si128((__m128i *)ft, mp.f);
    _mm_storeu_si128((__m128i *)gt, mp.g);
    uint8_t pb = ft[{w["s0_base"]}u];
    uint8_t ph = kr1_apply_b(gt[{w["s0_base"]}u], {w["s0_h"]}u);
    uint64_t tp2 = now_ns();
    int pow_ok = (BH_OBS[pb][ph] == RAW_OBS[rp]);

    *obs_ser_out = RAW_OBS[rs]; *obs_blob_out = BH_OBS[cb][ch];
    stats[0] = t1 - t0; stats[1] = t3 - t2; stats[2] = t4 - t2;
    stats[3] = (uint64_t)exact; stats[4] = (uint64_t)P;
    stats[5] = tp1 - tp0; stats[6] = tp2 - tp1; stats[7] = (uint64_t)pow_ok;
    free(ref); free(par);
    return (exact && pow_ok && (*obs_ser_out == *obs_blob_out)) ? 0 : 2;
}}
"""
        return header + body
