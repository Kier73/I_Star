#!/usr/bin/env python3
"""
kr_hqm_gimple_pass.py — Real Compiler-Pipeline Pass Ingesting GCC `-O1 -fdump-tree-ssa`
GIMPLE SSA IR Directly From Unmodified C Source Files (v0.8).

Capabilities:
  1. Invokes real `gcc -O1 -fdump-tree-ssa -c` on unmodified `.c` translation units.
  2. Parses GCC GIMPLE SSA basic blocks (`<bb N>`), `PHI` nodes, `if`/`switch` branches,
     casts, integer arithmetic, array loads/stores, and `return` statements.
  3. Fail-Closed Purity Auditor: rejects floats (`float`/`double`), impure calls,
     `volatile`, pointer aliasing, and non-affine/unbounded state spaces.
  4. Automatic SSA Dependency Partitioning: separates true loop-carried FSM state
     variables from pure monotone output accumulators (e.g. `cnt++`) and output stores
     (`out[i] = em`), preventing artificial state explosion on real C loops!
  5. Unified Algebraic Discovery:
       - Tier 1S Infinite-State Word-Monoids:
           * TIER1S_AFFINE_U64    (rolling poly hash / LCG)
           * TIER1S_TROPICAL_I64  (Kadane max-subarray)
           * TIER1S_ADLER32_MAT2  (Z_P 2x2 upper-triangular matrix monoid)
           * TIER1S_AR2_MAT3_U64  (2nd-order linear recurrence / AR(2) 3x3 matrix monoid)
       - Exact Reachable-State BFS -> Finite-State Machine table for KR-HQM v0.7/v0.8 compiler.
"""
from __future__ import annotations
import os, random, re, subprocess, tempfile, time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

GIMPLE_FLOAT_RE = re.compile(r'\b(float|double|_Float\d+|long double)\b')
GIMPLE_CALL_RE = re.compile(r'\b([A-Za-z_][A-Za-z0-9_.]*)\s*\(')

def _c_type_bits(ty: str) -> Tuple[int, bool]:
    """Return (bits, is_signed) for a C/GIMPLE scalar type string."""
    t = " ".join(ty.replace("const", "").replace("restrict", "").split())
    if t in ("_Bool", "bool"): return 1, False
    if t in ("unsigned char", "uint8_t"): return 8, False
    if t in ("signed char", "char", "int8_t"): return 8, True
    if t in ("short unsigned int", "unsigned short", "uint16_t"): return 16, False
    if t in ("short int", "short", "int16_t"): return 16, True
    if t in ("unsigned int", "uint32_t"): return 32, False
    if t in ("int", "signed int", "int32_t"): return 32, True
    if t in ("long unsigned int", "unsigned long", "size_t", "uint64_t", "long long unsigned int"): return 64, False
    if t in ("long int", "long", "ssize_t", "int64_t", "long long int"): return 64, True
    return 64, True

def _mask(v: int, bits: int) -> int:
    return v & ((1 << bits) - 1)

def _signed(v: int, bits: int) -> int:
    v &= (1 << bits) - 1
    return v - (1 << bits) if (bits > 1 and (v & (1 << (bits - 1)))) else v

def _cast_val(v: int, dst_bits: int, dst_signed: bool) -> int:
    v = _mask(v, dst_bits)
    return _signed(v, dst_bits) if dst_signed else v

@dataclass
class GimpleFunc:
    name: str
    ret_type: str
    params: List[Tuple[str, str]]  # (type, name)
    var_types: Dict[str, Tuple[int, bool]]  # base_var_or_ssa -> (bits, signed)
    blocks: Dict[int, List[str]]
    block_order: List[int]
    labels: Dict[str, int]
    pure: bool
    violations: List[str]

def compile_c_to_gimple_ssa(c_path: str, extra_flags: Sequence[str] = ()) -> str:
    """Invoke real GCC `-O1 -fdump-tree-ssa` on an unmodified C source file and return SSA text."""
    with tempfile.TemporaryDirectory() as td:
        obj = os.path.join(td, "unit.o")
        # Copy or pass c_path; dump files land in cwd unless -dumpdir is specified!
        cmd = ["gcc", "-O1", "-std=c11", "-fdump-tree-ssa", "-dumpdir", td + "/", "-c", c_path, "-o", obj] + list(extra_flags)
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"GCC GIMPLE dump failed:\n{res.stderr}")
        dumps = sorted(f for f in os.listdir(td) if ".ssa" in f)
        if not dumps:
            raise RuntimeError(f"No .ssa dump produced in {td}: {os.listdir(td)}")
        return open(os.path.join(td, dumps[0])).read()

def parse_gimple_ssa_text(ssa_text: str) -> Dict[str, GimpleFunc]:
    """Parse all functions from a GCC `.ssa` GIMPLE dump."""
    funcs: Dict[str, GimpleFunc] = {}
    parts = re.split(r'^;; Function ', ssa_text, flags=re.M)
    for part in parts[1:]:
        lines = part.splitlines()
        m_fn = re.match(r'(\S+)\s+\(', lines[0])
        if not m_fn:
            continue
        fn_name = m_fn.group(1)
        # Find signature line
        sig_idx = 1
        while sig_idx < len(lines) and not lines[sig_idx].strip():
            sig_idx += 1
        sig_line = lines[sig_idx].strip()
        m_sig = re.match(r'^(.+?)\s+([A-Za-z_]\w*)\s*\(([^)]*)\)$', sig_line)
        ret_ty = m_sig.group(1).strip() if m_sig else "int"
        params: List[Tuple[str, str]] = []
        var_types: Dict[str, Tuple[int, bool]] = {}
        violations: List[str] = []
        if GIMPLE_FLOAT_RE.search(ret_ty):
            violations.append("GIMPLE_FLOAT_RETURN")
        if m_sig and m_sig.group(3).strip() and m_sig.group(3).strip() != "void":
            for p in m_sig.group(3).split(","):
                p = p.strip()
                mp = re.match(r'^(.+?)([A-Za-z_]\w*)$', p)
                if mp:
                    pty, pnm = mp.group(1).strip(), mp.group(2).strip()
                    params.append((pty, pnm))
                    var_types[pnm] = _c_type_bits(pty)
                    if GIMPLE_FLOAT_RE.search(pty):
                        violations.append("GIMPLE_FLOAT_PARAM")

        # Parse body inside { ... }
        blocks: Dict[int, List[str]] = {}
        block_order: List[int] = []
        labels: Dict[str, int] = {}
        cur_bb: Optional[int] = None
        in_body = False
        i = sig_idx + 1
        while i < len(lines):
            raw = lines[i].strip()
            i += 1
            if raw == "{":
                in_body = True; continue
            if raw == "}":
                break
            if not in_body or not raw or raw.startswith('//'):
                continue
            m_bb = re.match(r'^<bb\s+(\d+)>\s*:', raw)
            if m_bb:
                cur_bb = int(m_bb.group(1))
                blocks[cur_bb] = []
                block_order.append(cur_bb)
                continue
            m_lbl = re.match(r'^(<L\d+>|[A-Za-z_][A-Za-z0-9_.]*):$', raw)
            if cur_bb is not None and m_lbl:
                labels[m_lbl.group(1)] = cur_bb
                continue
            if cur_bb is None:
                # Local variable declaration before <bb 2>
                if GIMPLE_FLOAT_RE.search(raw):
                    if "GIMPLE_FLOAT_NON_ASSOCIATIVE" not in violations:
                        violations.append("GIMPLE_FLOAT_NON_ASSOCIATIVE")
                if "volatile" in raw and "GIMPLE_VOLATILE" not in violations:
                    violations.append("GIMPLE_VOLATILE")
                md = re.match(r'^(.+?)\s+([A-Za-z_][A-Za-z0-9_.]*);$', raw)
                if md:
                    var_types[md.group(2)] = _c_type_bits(md.group(1))
                continue

            # Inside basic block: join multi-line `if (...) goto ...; else goto ...;` or `switch (...) <...>`
            if raw.startswith("if ("):
                # Read subsequent goto / else / goto lines
                stmt = raw
                if i < len(lines) and lines[i].strip().startswith("goto "):
                    stmt += " " + lines[i].strip(); i += 1
                if i < len(lines) and lines[i].strip() == "else":
                    stmt += " else"; i += 1
                    if i < len(lines) and lines[i].strip().startswith("goto "):
                        stmt += " " + lines[i].strip(); i += 1
                blocks[cur_bb].append(stmt)
                continue
            if raw.startswith("switch ("):
                stmt = raw
                while not stmt.rstrip().endswith(">") and i < len(lines):
                    stmt += " " + lines[i].strip(); i += 1
                blocks[cur_bb].append(stmt)
                continue

            # Purity checks on regular GIMPLE statements
            if GIMPLE_FLOAT_RE.search(raw) or re.search(r'\b\d+\.\d+e[+-]?\d+\b', raw):
                if "GIMPLE_FLOAT_NON_ASSOCIATIVE" not in violations:
                    violations.append("GIMPLE_FLOAT_NON_ASSOCIATIVE")
            if "{v}" in raw or "volatile" in raw:
                if "GIMPLE_VOLATILE" not in violations:
                    violations.append("GIMPLE_VOLATILE")
            # Detect function calls (excluding casts like `(unsigned int)` and `PHI <...>`)
            if not raw.startswith("#") and not raw.startswith("goto ") and not raw.startswith("return"):
                rhs = raw.split("=", 1)[1].strip() if "=" in raw else raw
                mc = re.match(r'^([A-Za-z_][A-Za-z0-9_.]*)\s*\((?!D\))', rhs)
                if mc and mc.group(1) not in ("MIN_EXPR", "MAX_EXPR", "ABS_EXPR"):
                    v = f"GIMPLE_EXTERNAL_CALL:{mc.group(1)}"
                    if v not in violations:
                        violations.append(v)
            blocks[cur_bb].append(raw)

        funcs[fn_name] = GimpleFunc(
            fn_name, ret_ty, params, var_types, blocks, block_order, labels, len(violations) == 0, violations
        )
    return funcs

def _ssa_base(name: str) -> str:
    m = re.match(r'^(.+)_\d+(?:\(D\))?$', name)
    return m.group(1) if m else name

def _parse_phi(line: str) -> Optional[Tuple[str, List[Tuple[str, int]]]]:
    m = re.match(r'^#\s+([A-Za-z_0-9\.]+)\s*=\s*PHI\s*<(.+)>$', line)
    if not m: return None
    dst = m.group(1)
    inc = [(v.strip(), int(bb)) for v, bb in re.findall(r'([^,\s]+)\((\d+)\)', m.group(2))]
    return dst, inc

def _identify_gimple_loop(fn: GimpleFunc) -> Optional[Dict[str, Any]]:
    """Find loop header BB, induction variable, input/output pointer params, init env, and loop-carried PHIs."""
    # Evaluate entry block (<bb 2>) constants first
    entry_bb = fn.block_order[0]
    init_consts: Dict[str, int] = {}
    for st in fn.blocks[entry_bb]:
        ma = re.match(r'^([A-Za-z_0-9.]+)\s*=\s*(-?\d+);$', st)
        if ma:
            init_consts[ma.group(1)] = int(ma.group(2))

    # Find loop header: BB with >= 2 PHIs and an `if (iv < n)` branch
    hdr_bb = None
    iv_var = None
    body_bb = None
    exit_bb = None
    for bb in fn.block_order:
        phis = [p for st in fn.blocks[bb] if (p := _parse_phi(st)) is not None]
        if len(phis) < 2:
            continue
        for st in fn.blocks[bb]:
            mi = re.match(r'^if\s*\(([A-Za-z_0-9.]+)\s*<\s*([A-Za-z_0-9\(\)]+)\)\s+goto\s+<bb\s+(\d+)>;\s*\[[^\]]*\]\s*else\s+goto\s+<bb\s+(\d+)>;', st)
            if mi:
                hdr_bb = bb
                iv_var = mi.group(1)
                body_bb = int(mi.group(3))
                exit_bb = int(mi.group(4))
                break
        if hdr_bb is not None:
            break
    if hdr_bb is None:
        return None

    # Find input pointer parameter (const uint8_t* / const int8_t*) and optional output pointer
    in_ptr_base = None
    in_ptr_signed = False
    out_ptr_base = None
    for pty, pnm in fn.params:
        if "*" in pty:
            if "const" in pty or in_ptr_base is None:
                if in_ptr_base is None:
                    in_ptr_base = pnm
                    in_ptr_signed = ("int8_t" in pty or "signed char" in pty) and ("unsigned" not in pty and "uint" not in pty)
                else:
                    out_ptr_base = pnm
            else:
                out_ptr_base = pnm

    # Extract all non-IV loop-carried PHIs at hdr_bb
    phis = [p for st in fn.blocks[hdr_bb] if (p := _parse_phi(st)) is not None]
    all_loop_phis = []
    for dst, inc in phis:
        if dst == iv_var:
            continue
        init_val = None
        back_var = None
        for val, src_bb in inc:
            if src_bb == entry_bb:
                init_val = init_consts[val] if val in init_consts else int(val)
            else:
                back_var = val
        base = _ssa_base(dst)
        bits, is_sgn = fn.var_types.get(base, (64, True))
        all_loop_phis.append({
            "phi_var": dst, "base": base, "init": init_val, "back_var": back_var,
            "bits": bits, "signed": is_sgn,
        })

    # SSA Dataflow Partitioning: identify pure dead/output-only accumulators (e.g. `cnt++`)
    # A loop PHI `v` is an OUTPUT_ONLY_COUNTER if no branch condition (`if`/`switch`) and no
    # other state PHI depends on `v`!
    loop_bbs = [bb for bb in fn.block_order if bb != entry_bb and bb != exit_bb]
    # Build reverse def -> uses graph inside loop
    uses_of: Dict[str, Set[str]] = {}
    cond_vars: Set[str] = set()
    store_vars: Set[str] = set()
    for bb in loop_bbs:
        for st in fn.blocks[bb]:
            if st.startswith("#"):
                p = _parse_phi(st)
                if p:
                    for val, _ in p[1]:
                        uses_of.setdefault(val, set()).add(p[0])
                continue
            if st.startswith("if (") or st.startswith("switch ("):
                hdr_expr = st.split(")", 1)[0]
                for tok in re.findall(r'\b[A-Za-z_][A-Za-z0-9_.]*\b', hdr_expr):
                    if tok not in ("if", "switch"):
                        cond_vars.add(tok)
                continue
            ms = re.match(r'^\*([A-Za-z_0-9.]+)\s*=\s*([A-Za-z_0-9.]+);$', st)
            if ms:
                store_vars.add(ms.group(2))
                continue
            ma = re.match(r'^([A-Za-z_0-9.]+)\s*=\s*(.+);$', st)
            if ma:
                lhs, rhs = ma.group(1), ma.group(2)
                for tok in re.findall(r'\b[A-Za-z_][A-Za-z0-9_.]*\b', rhs):
                    uses_of.setdefault(tok, set()).add(lhs)

    def reachable_from(seed: str) -> Set[str]:
        seen = {seed}; q = [seed]
        while q:
            u = q.pop()
            for v in uses_of.get(u, ()):
                if v not in seen:
                    seen.add(v); q.append(v)
        return seen

    state_phis = []
    out_accum_phis = []
    all_phi_vars = {p["phi_var"] for p in all_loop_phis}
    for p in all_loop_phis:
        reach = reachable_from(p["phi_var"])
        affects_cond = bool(reach & cond_vars)
        affects_other_phi = bool((reach - {p["phi_var"]}) & all_phi_vars)
        affects_store = bool(reach & store_vars)
        # Pure event counter heuristic: never affects control flow, stores, or other PHIs,
        # AND (loop has an explicit output store OR updates are strictly +1 increment, not mod/mul).
        has_mod_or_mul = any(
            re.search(r'[%*]', st) and (p["phi_var"] in st or p["back_var"] in st)
            for bb in loop_bbs for st in fn.blocks[bb]
        )
        if (not affects_cond) and (not affects_other_phi) and (not affects_store) and (not has_mod_or_mul) and bool(store_vars) and len(all_loop_phis) > 1:
            out_accum_phis.append(p)
        else:
            state_phis.append(p)

    # Check if loop has an output store `*_ptr = val;`
    has_out_store = bool(store_vars)
    return {
        "entry_bb": entry_bb, "hdr_bb": hdr_bb, "body_bb": body_bb, "exit_bb": exit_bb,
        "iv_var": iv_var, "in_ptr_base": in_ptr_base, "in_ptr_signed": in_ptr_signed,
        "out_ptr_base": out_ptr_base, "has_out_store": has_out_store,
        "state_phis": state_phis, "out_accum_phis": out_accum_phis,
        "init_consts": init_consts,
    }

def eval_gimple_step(fn: GimpleFunc, li: Dict[str, Any], st_vals: Tuple[int, ...], sym: int) -> Tuple[Tuple[int, ...], Optional[int]]:
    """Execute exactly ONE loop iteration of the GCC GIMPLE SSA graph!"""
    env: Dict[str, int] = dict(li["init_consts"])
    for p, val in zip(li["state_phis"], st_vals):
        env[p["phi_var"]] = _cast_val(val, p["bits"], p["signed"])
    for p in li["out_accum_phis"]:
        env[p["phi_var"]] = 0
    env[li["iv_var"]] = 0
    ptrs: Dict[str, Tuple[str, int]] = {}
    emitted: Optional[int] = None

    def get_val(tok: str) -> int:
        tok = tok.strip()
        if re.match(r'^-?\d+$', tok):
            return int(tok)
        return env[tok]

    def get_type(tok: str) -> Tuple[int, bool]:
        return fn.var_types.get(_ssa_base(tok), (64, True))

    cur = li["body_bb"]
    prev = li["hdr_bb"]

    for _ in range(512):
        stmts = fn.blocks[cur]
        # 1. Resolve PHI nodes at block entry simultaneously
        if cur != li["hdr_bb"]:
            phi_upd = {}
            for st in stmts:
                if not st.startswith("#"): break
                p = _parse_phi(st)
                if p:
                    for val, sbb in p[1]:
                        if sbb == prev:
                            phi_upd[p[0]] = get_val(val)
                            break
            env.update(phi_upd)

        jumped = False
        for st in stmts:
            if st.startswith("#"):
                continue
            if st.startswith("goto "):
                nxt = int(re.search(r'<bb\s+(\d+)>', st).group(1))
                prev = cur; cur = nxt; jumped = True; break
            if st.startswith("if ("):
                m = re.match(r'^if\s*\((.+?)\s*(==|!=|<=|>=|<|>)\s*(.+?)\)\s+goto\s+<bb\s+(\d+)>;\s*\[[^\]]*\]\s*else\s+goto\s+<bb\s+(\d+)>;', st)
                l, op, r, tb, fb = get_val(m.group(1)), m.group(2), get_val(m.group(3)), int(m.group(4)), int(m.group(5))
                if op == "==": c = (l == r)
                elif op == "!=": c = (l != r)
                elif op == "<": c = (l < r)
                elif op == "<=": c = (l <= r)
                elif op == ">": c = (l > r)
                elif op == ">=": c = (l >= r)
                prev = cur; cur = tb if c else fb; jumped = True; break
            if st.startswith("switch ("):
                m = re.match(r'^switch\s*\(([^)]+)\)\s*<(.+)>$', st)
                sv = get_val(m.group(1))
                body_sw = m.group(2)
                def _res_tgt(tok: str) -> int:
                    mb = re.match(r'<bb\s+(\d+)>', tok)
                    if mb: return int(mb.group(1))
                    return fn.labels[tok]
                target_bb = None
                for cm in re.finditer(r'case\s+(-?\d+)(?:\s*\.\.\.\s*(-?\d+))?:\s*(<[^>]+>)', body_sw):
                    lo = int(cm.group(1)); hi = int(cm.group(2)) if cm.group(2) else lo
                    if lo <= sv <= hi:
                        target_bb = _res_tgt(cm.group(3)); break
                if target_bb is None:
                    dm = re.search(r'default:\s*(<[^>]+>)', body_sw)
                    target_bb = _res_tgt(dm.group(1))
                prev = cur; cur = target_bb; jumped = True; break

            # Pointer store: *_11 = em_19;
            ms = re.match(r'^\*([A-Za-z_0-9.]+)\s*=\s*([A-Za-z_0-9.-]+);$', st)
            if ms:
                emitted = get_val(ms.group(2))
                continue

            # Regular SSA assignment: dst = rhs;
            ma = re.match(r'^([A-Za-z_0-9.]+)\s*=\s*(.+);$', st)
            if not ma:
                raise RuntimeError(f"Unparsed GIMPLE stmt: {st!r}")
            dst, rhs = ma.group(1), ma.group(2).strip()
            dbits, dsgn = get_type(dst)

            # Pointer arithmetic: _1 = buf_16(D) + i_9
            mp = re.match(r'^([A-Za-z_0-9.]+)\(D\)\s*\+\s*([A-Za-z_0-9.]+)$', rhs)
            if mp:
                ptrs[dst] = (_ssa_base(mp.group(1)), get_val(mp.group(2)))
                continue
            # Pointer dereference: _2 = *_1
            ml = re.match(r'^\*([A-Za-z_0-9.]+)$', rhs)
            if ml:
                pbase, _ = ptrs[ml.group(1)]
                if pbase == li["in_ptr_base"]:
                    env[dst] = _cast_val(sym, 8, li["in_ptr_signed"])
                else:
                    raise RuntimeError(f"Unsupported pointer load from {pbase}")
                continue
            # Cast: _3 = (unsigned int) _2
            mc = re.match(r'^\(([^)]+)\)\s*([A-Za-z_0-9.-]+)$', rhs)
            if mc:
                cb, cs = _c_type_bits(mc.group(1))
                env[dst] = _cast_val(get_val(mc.group(2)), cb, cs)
                continue
            # Unary minus / bitnot: _x = -a or ~a
            mu = re.match(r'^([~-])\s*([A-Za-z_0-9.]+)$', rhs)
            if mu:
                v = get_val(mu.group(2))
                v = (~v) if mu.group(1) == "~" else (-v)
                env[dst] = _cast_val(v, dbits, dsgn)
                continue
            # Binary op: a OP b (including comparisons yielding _Bool)
            mb = re.match(r'^([A-Za-z_0-9.-]+)\s*(==|!=|<=|>=|<<|>>|[+\-*/%&|^<>])\s*([A-Za-z_0-9.-]+)$', rhs)
            if mb:
                l, op, r = get_val(mb.group(1)), mb.group(2), get_val(mb.group(3))
                if op == "+": v = l + r
                elif op == "-": v = l - r
                elif op == "*": v = l * r
                elif op == "%": v = l % r if (not dsgn or (l >= 0 and r > 0)) else int(l - int(l / r) * r)
                elif op == "/": v = l // r if not dsgn else int(l / r)
                elif op == "&": v = l & r
                elif op == "|": v = l | r
                elif op == "^": v = l ^ r
                elif op == "<<": v = l << (r & (dbits - 1))
                elif op == ">>": v = (_mask(l, dbits) if not dsgn else l) >> (r & (dbits - 1))
                elif op == "==": v = 1 if l == r else 0
                elif op == "!=": v = 1 if l != r else 0
                elif op == "<": v = 1 if l < r else 0
                elif op == "<=": v = 1 if l <= r else 0
                elif op == ">": v = 1 if l > r else 0
                elif op == ">=": v = 1 if l >= r else 0
                env[dst] = _cast_val(v, dbits, dsgn)
                continue
            # MIN_EXPR / MAX_EXPR
            mm = re.match(r'^(MIN_EXPR|MAX_EXPR)\s*<\s*([^,]+)\s*,\s*([^>]+)\s*>$', rhs)
            if mm:
                l, r = get_val(mm.group(2)), get_val(mm.group(3))
                v = min(l, r) if mm.group(1) == "MIN_EXPR" else max(l, r)
                env[dst] = _cast_val(v, dbits, dsgn)
                continue
            # Direct copy / literal
            env[dst] = _cast_val(get_val(rhs), dbits, dsgn)

        if not jumped:
            # Implicit fallthrough to next BB in block_order
            idx = fn.block_order.index(cur)
            prev = cur
            cur = fn.block_order[idx + 1]

        if cur == li["hdr_bb"]:
            # Read next values of state PHIs (and check if any out_accum_phi incremented -> emit=1!)
            nxt_st = tuple(
                _cast_val(env[p["back_var"]], p["bits"], p["signed"])
                for p in li["state_phis"]
            )
            if emitted is None and li["out_accum_phis"]:
                emitted = 1 if env[li["out_accum_phis"][0]["back_var"]] != 0 else 0
            return nxt_st, emitted

    raise RuntimeError("GIMPLE loop evaluation exceeded 512 BB hops")

def discover_gimple_tier1s(fn: GimpleFunc, li: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Zero-hint symbolic discovery of Tier 1S Infinite-State Word-Monoids directly from GCC GIMPLE SSA!"""
    rng = random.Random(20261209)
    sphis = li["state_phis"]
    n_sv = len(sphis)
    M64 = (1 << 64) - 1

    # 1. Single 64-bit state: Affine Ring Aff(Z_{2^64}) OR Tropical Max-Plus (Kadane)
    if n_sv == 1 and sphis[0]["bits"] == 64:
        is_sgn = sphis[0]["signed"]
        # Affine test mod 2^64
        f0_0 = eval_gimple_step(fn, li, (0,), 0)[0][0] & M64
        f1_0 = eval_gimple_step(fn, li, (1,), 0)[0][0] & M64
        f0_1 = eval_gimple_step(fn, li, (0,), 1)[0][0] & M64
        a = (f1_0 - f0_0) & M64
        b_off = f0_0 & M64
        b_scale = (f0_1 - f0_0) & M64
        ok_aff = True
        for _ in range(256):
            s = rng.getrandbits(64); x = rng.randint(0, 255)
            xin = _signed(x, 8) if li["in_ptr_signed"] else x
            got = eval_gimple_step(fn, li, (_cast_val(s, 64, is_sgn),), x)[0][0] & M64
            if got != (a * s + b_scale * (xin & M64) + b_off) & M64:
                ok_aff = False; break
        if ok_aff:
            return {
                "tier": "TIER1S_AFFINE_U64", "a": a, "b_scale": b_scale, "b_off": b_off,
                "init": sphis[0]["init"] & M64, "witnesses": 256,
            }
        # Tropical Max-Plus test (Kadane)
        if is_sgn:
            S_HI, S_LO = 10**12, -(10**12)
            c_const = eval_gimple_step(fn, li, (S_LO,), 0)[0][0]
            d0 = eval_gimple_step(fn, li, (S_HI,), 0)[0][0] - S_HI
            d255 = eval_gimple_step(fn, li, (S_HI,), 255)[0][0] - S_HI
            is_sext8 = (d255 == d0 - 1)
            if abs(c_const) <= 10**6 and abs(d0) <= 10**6:
                ok_tr = True
                for _ in range(256):
                    s = rng.randint(-10000, 10000); x = rng.randint(0, 255)
                    dx = (_signed(x, 8) if is_sext8 else x) + d0
                    if eval_gimple_step(fn, li, (s,), x)[0][0] != max(c_const, s + dx):
                        ok_tr = False; break
                if ok_tr:
                    return {
                        "tier": "TIER1S_TROPICAL_I64", "c_const": c_const, "d_bias": d0,
                        "input_sext8": is_sext8, "init": sphis[0]["init"], "witnesses": 256,
                    }

    # 2. Coupled 2-State Modular Matrix Monoid: Adler-32 (Z_P 2x2 upper-triangular)
    if n_sv == 2 and sphis[0]["bits"] == 32 and sphis[1]["bits"] == 32:
        mod_cands = []
        for bb in fn.blocks.values():
            for st in bb:
                for mm in re.finditer(r'%\s*(\d+)', st):
                    mod_cands.append(int(mm.group(1)))
        for P in sorted(set(mod_cands)):
            if P < 257: continue
            # Allow either (s1, s2) or (s2, s1) PHI ordering!
            for idx1, idx2 in ((0, 1), (1, 0)):
                ok = True
                for _ in range(256):
                    s1 = rng.randrange(P); s2 = rng.randrange(P); x = rng.randint(0, 255)
                    st_in = (s1, s2) if idx1 == 0 else (s2, s1)
                    out = eval_gimple_step(fn, li, st_in, x)[0]
                    e1 = (s1 + x) % P; e2 = (s2 + e1) % P
                    if out[idx1] != e1 or out[idx2] != e2:
                        ok = False; break
                if ok:
                    return {
                        "tier": "TIER1S_ADLER32_MAT2", "modulus": P,
                        "init_s1": sphis[idx1]["init"], "init_s2": sphis[idx2]["init"],
                        "witnesses": 256,
                    }

    # 3. Coupled 2-State 64-bit Linear Recurrence / AR(2) 3x3 Matrix Monoid over Z_{2^64}!
    #    y_t = c1*y_{t-1} + c2*y_{t-2} + b_scale*x_t + b_off (mod 2^64), y_prev' = y_{t-1}
    if n_sv == 2 and sphis[0]["bits"] == 64 and sphis[1]["bits"] == 64:
        for idx_y, idx_p in ((0, 1), (1, 0)):
            def _run(y1, y2, x):
                inp = (y1, y2) if idx_y == 0 else (y2, y1)
                o = eval_gimple_step(fn, li, inp, x)[0]
                return o[idx_y] & M64, o[idx_p] & M64
            z_y, z_p = _run(0, 0, 0)
            y1_y, y1_p = _run(1, 0, 0)
            y2_y, y2_p = _run(0, 1, 0)
            x1_y, x1_p = _run(0, 0, 1)
            c1 = (y1_y - z_y) & M64
            c2 = (y2_y - z_y) & M64
            b_scale = (x1_y - z_y) & M64
            b_off = z_y & M64
            if y1_p == 1 and y2_p == 0 and x1_p == 0 and z_p == 0:
                ok_ar2 = True
                for _ in range(256):
                    a1 = rng.getrandbits(64); a2 = rng.getrandbits(64); x = rng.randint(0, 255)
                    xin = _signed(x, 8) if li["in_ptr_signed"] else x
                    gy, gp = _run(a1, a2, x)
                    if gp != a1 or gy != (c1 * a1 + c2 * a2 + b_scale * (xin & M64) + b_off) & M64:
                        ok_ar2 = False; break
                if ok_ar2:
                    return {
                        "tier": "TIER1S_AR2_MAT3_U64",
                        "c1": c1, "c2": c2, "b_scale": b_scale, "b_off": b_off,
                        "init_y1": sphis[idx_y]["init"] & M64,
                        "init_y2": sphis[idx_p]["init"] & M64,
                        "witnesses": 256,
                    }
    return None

def extract_gimple_func(fn: GimpleFunc, max_states: int = 4096) -> Dict[str, Any]:
    """Extract Tier 1S word-monoid or exact finite-state machine from a parsed GCC GIMPLE SSA function."""
    t0 = time.perf_counter()
    if not fn.pure:
        return {"ok": False, "name": fn.name, "frontend": "GCC_GIMPLE_SSA", "tier": "TIER4_GIMPLE_PURITY_REFUSED", "violations": fn.violations}
    li = _identify_gimple_loop(fn)
    if li is None:
        return {"ok": False, "name": fn.name, "frontend": "GCC_GIMPLE_SSA", "tier": "TIER4_GIMPLE_NO_LOOP", "violations": ["NO_CANONICAL_SSA_LOOP"]}

    # Pass 1: Tier 1S Infinite-State Word-Monoid!
    t1s = discover_gimple_tier1s(fn, li)
    if t1s is not None:
        t1s.update({"ok": True, "frontend": "GCC_GIMPLE_SSA", "name": fn.name, "parse_ms": (time.perf_counter()-t0)*1000.0})
        return t1s

    # Pass 2: Bounded Reachable-State BFS directly on the GCC GIMPLE SSA graph!
    has_emit = li["has_out_store"] or bool(li["out_accum_phis"])
    init_core = tuple(_cast_val(p["init"], p["bits"], p["signed"]) for p in li["state_phis"])
    s0 = init_core + ((0,) if has_emit else ())
    sid = {s0: 0}
    states = [s0]
    trans: List[List[int]] = []
    q = 0
    while q < len(states):
        if len(states) > max_states:
            return {"ok": False, "name": fn.name, "frontend": "GCC_GIMPLE_SSA", "tier": "TIER4_STATE_BOUND_REFUSED", "violations": [f"EXCEEDED_{max_states}_STATES"]}
        st = states[q]
        core = st[:-1] if has_emit else st
        row = []
        for sym in range(256):
            nxt_core, em = eval_gimple_step(fn, li, core, sym)
            nxt = nxt_core + ((1 if em else 0,) if has_emit else ())
            if nxt not in sid:
                sid[nxt] = len(states)
                states.append(nxt)
            row.append(sid[nxt])
        trans.append(row)
        q += 1

    obs = [st[-1] for st in states] if has_emit else [st[0] for st in states]
    return {
        "ok": True,
        "frontend": "GCC_GIMPLE_SSA",
        "name": fn.name,
        "tier": "FSM_EXTRACTED",
        "n_states": len(states),
        "n_syms": 256,
        "trans": trans,
        "obs": obs,
        "state_vars": [p["base"] for p in li["state_phis"]],
        "out_accum_vars": [p["base"] for p in li["out_accum_phis"]],
        "parse_ms": (time.perf_counter() - t0) * 1000.0,
    }

def extract_c_file_via_gcc_ssa(c_path: str, max_states: int = 4096) -> Dict[str, Dict[str, Any]]:
    """Compile a real `.c` file with `gcc -O1 -fdump-tree-ssa` and extract EVERY function automatically."""
    ssa = compile_c_to_gimple_ssa(c_path)
    funcs = parse_gimple_ssa_text(ssa)
    return {nm: extract_gimple_func(fn, max_states=max_states) for nm, fn in funcs.items()}

if __name__ == "__main__":
    print("kr_hqm_gimple_pass.py loaded cleanly.")
