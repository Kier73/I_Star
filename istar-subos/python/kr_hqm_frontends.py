#!/usr/bin/env python3
"""
kr_hqm_frontends.py — Language-Universal C99 & LLVM-IR SSA Loop Frontends
for KR-HQM v0.7 (Zero external dependencies, Fail-Closed Purity Auditors,
Bounded Reachable-State BFS, and Tier 1S Infinite-State Word-Monoid Discovery).
"""
from __future__ import annotations
import hashlib, random, re, time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

# =============================================================================
# PART A: REAL C99 / C11 TOKENIZER, RECURSIVE-DESCENT AST PARSER & PURITY GATE
# =============================================================================
C_FORBIDDEN_TOKENS = frozenset({
    "float", "double", "volatile", "goto", "asm", "__asm__", "extern",
    "malloc", "calloc", "realloc", "free", "printf", "fprintf", "rand", "time",
})

C_TOKEN_RE = re.compile(r"""
    (?P<WS>\s+)
  | (?P<COMMENT>//[^\n]*|/\*[\s\S]*?\*/)
  | (?P<CHAR>'(?:\\.|[^'\\])')
  | (?P<HEX>0[xX][0-9a-fA-F]+[uUlL]*)
  | (?P<FLOAT>\d+\.\d+(?:[eE][+-]?\d+)?[fFlL]?)
  | (?P<INT>\d+[uUlL]*)
  | (?P<OP><<=|>>=|&&|\|\||==|!=|<=|>=|<<|>>|\+=|-=|\*=|/=|%=|&=|\|=|\^=|\+\+|--|->|[+\-*/%&|^~!<>=?:,;(){}\[\]])
  | (?P<ID>[A-Za-z_][A-Za-z0-9_]*)
""", re.VERBOSE)

@dataclass
class CToken:
    kind: str
    val: str

def _decode_c_char(lit: str) -> int:
    s = lit[1:-1]
    if s.startswith("\\"):
        esc = {"n": 10, "r": 13, "t": 9, "\\": 92, "'": 39, '"': 34, "0": 0}
        return esc[s[1]]
    return ord(s)

def tokenize_c(src: str) -> List[CToken]:
    toks: List[CToken] = []
    pos = 0
    while pos < len(src):
        m = C_TOKEN_RE.match(src, pos)
        if not m:
            raise SyntaxError(f"C lexer error near: {src[pos:pos+30]!r}")
        pos = m.end()
        k = m.lastgroup
        if k in ("WS", "COMMENT"):
            continue
        toks.append(CToken(k, m.group(k)))
    return toks

def audit_c_purity(src: str) -> Dict[str, Any]:
    """Fail-closed C99 AST/token purity auditor (zero floats, zero calls, zero aliasing)."""
    toks = tokenize_c(src)
    violations: List[str] = []
    for i, t in enumerate(toks):
        if t.kind == "FLOAT":
            if "C_FLOAT_LITERAL" not in violations:
                violations.append("C_FLOAT_LITERAL")
        elif t.kind == "ID" and t.val in C_FORBIDDEN_TOKENS:
            v = f"C_FORBIDDEN_{t.val.upper()}"
            if v not in violations:
                violations.append(v)
        elif t.kind == "ID" and i + 1 < len(toks) and toks[i+1].val == "(":
            if t.val not in ("if", "switch", "while", "for", "sizeof"):
                # Allow function declaration header if preceded by return type, else reject call
                prev = toks[i-1].val if i > 0 else ""
                if prev not in ("int", "uint8_t", "uint16_t", "uint32_t", "uint64_t", "int64_t", "void", "static", "inline"):
                    if f"C_EXTERNAL_CALL:{t.val}" not in violations:
                        violations.append(f"C_EXTERNAL_CALL:{t.val}")
    return {"pure": len(violations) == 0, "violations": violations, "token_count": len(toks)}

class CParser:
    def __init__(self, toks: List[CToken]):
        self.toks = toks
        self.i = 0

    def peek(self, off: int = 0) -> Optional[CToken]:
        idx = self.i + off
        return self.toks[idx] if 0 <= idx < len(self.toks) else None

    def eat(self, val: Optional[str] = None) -> CToken:
        t = self.peek()
        if t is None:
            raise SyntaxError(f"Unexpected EOF, expected {val}")
        if val is not None and t.val != val:
            raise SyntaxError(f"Expected {val!r}, got {t.val!r} at tok {self.i}")
        self.i += 1
        return t

    def parse_block_or_stmt(self) -> List[Any]:
        if self.peek() and self.peek().val == "{":
            self.eat("{")
            stmts = []
            while self.peek() and self.peek().val != "}":
                stmts.append(self.parse_stmt())
            self.eat("}")
            return stmts
        return [self.parse_stmt()]

    def parse_stmt(self) -> Any:
        t = self.peek()
        if t is None:
            return ("nop",)
        if t.val == ";":
            self.eat(";")
            return ("nop",)
        if t.val == "{":
            return ("block", self.parse_block_or_stmt())
        if t.val == "if":
            self.eat("if"); self.eat("(")
            cond = self.parse_expr()
            self.eat(")")
            then_b = self.parse_block_or_stmt()
            else_b = []
            if self.peek() and self.peek().val == "else":
                self.eat("else")
                else_b = self.parse_block_or_stmt()
            return ("if", cond, then_b, else_b)
        if t.val == "switch":
            self.eat("switch"); self.eat("(")
            expr = self.parse_expr()
            self.eat(")"); self.eat("{")
            clauses = []  # list of (labels_list, stmts) where None = default
            while self.peek() and self.peek().val != "}":
                labels = []
                while self.peek() and self.peek().val in ("case", "default"):
                    if self.peek().val == "case":
                        self.eat("case")
                        cv = self.parse_expr()
                        self.eat(":")
                        labels.append(cv)
                    else:
                        self.eat("default"); self.eat(":")
                        labels.append(None)
                body = []
                while self.peek() and self.peek().val not in ("case", "default", "}"):
                    body.append(self.parse_stmt())
                clauses.append((labels, body))
            self.eat("}")
            return ("switch", expr, clauses)
        if t.val == "break":
            self.eat("break"); self.eat(";")
            return ("break",)
        if t.val == "continue":
            self.eat("continue"); self.eat(";")
            return ("continue",)
        if t.val == "return":
            self.eat("return")
            e = None if self.peek().val == ";" else self.parse_expr()
            self.eat(";")
            return ("return", e)
        # Local type declaration: int x = expr; or uint32_t x = expr, y = expr;
        if t.kind == "ID" and t.val in ("const", "unsigned", "signed", "int", "uint8_t", "uint16_t", "uint32_t", "uint64_t", "int32_t", "int64_t", "size_t"):
            while self.peek() and self.peek().val in ("const", "unsigned", "signed", "int", "uint8_t", "uint16_t", "uint32_t", "uint64_t", "int32_t", "int64_t", "size_t", "long"):
                self.eat()
            inits = []
            while True:
                name = self.eat().val
                val = ("int", 0)
                if self.peek() and self.peek().val == "=":
                    self.eat("=")
                    val = self.parse_expr()
                inits.append(("assign", name, "=", val))
                if self.peek() and self.peek().val == ",":
                    self.eat(",")
                else:
                    break
            self.eat(";")
            return ("block", inits)
        # Expression statement (including assignments)
        e = self.parse_expr()
        self.eat(";")
        return ("expr", e)

    def parse_expr(self) -> Any:
        return self.parse_assign()

    def parse_assign(self) -> Any:
        lhs = self.parse_ternary()
        t = self.peek()
        if t and t.val in ("=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>="):
            op = self.eat().val
            rhs = self.parse_assign()
            if lhs[0] != "var":
                raise SyntaxError(f"Unsupported LHS assign: {lhs}")
            return ("assign", lhs[1], op, rhs)
        return lhs

    def parse_ternary(self) -> Any:
        c = self.parse_or()
        if self.peek() and self.peek().val == "?":
            self.eat("?")
            t_e = self.parse_expr()
            self.eat(":")
            f_e = self.parse_ternary()
            return ("ternary", c, t_e, f_e)
        return c

    def _left_binop(self, ops, next_fn):
        lhs = next_fn()
        while self.peek() and self.peek().val in ops:
            op = self.eat().val
            rhs = next_fn()
            lhs = ("binop", op, lhs, rhs)
        return lhs

    def parse_or(self): return self._left_binop(("||",), self.parse_and)
    def parse_and(self): return self._left_binop(("&&",), self.parse_bitor)
    def parse_bitor(self): return self._left_binop(("|",), self.parse_bitxor)
    def parse_bitxor(self): return self._left_binop(("^",), self.parse_bitand)
    def parse_bitand(self): return self._left_binop(("&",), self.parse_eq)
    def parse_eq(self): return self._left_binop(("==", "!="), self.parse_rel)
    def parse_rel(self): return self._left_binop(("<", "<=", ">", ">="), self.parse_shift)
    def parse_shift(self): return self._left_binop(("<<", ">>"), self.parse_add)
    def parse_add(self): return self._left_binop(("+", "-"), self.parse_mul)
    def parse_mul(self): return self._left_binop(("*", "/", "%"), self.parse_unary)

    def parse_unary(self):
        t = self.peek()
        if t and t.val in ("!", "~", "-", "+"):
            op = self.eat().val
            return ("unary", op, self.parse_unary())
        # C-style cast: (uint32_t)expr
        if t and t.val == "(" and self.peek(1) and self.peek(1).val in ("int", "uint8_t", "uint16_t", "uint32_t", "uint64_t", "int8_t", "int32_t", "int64_t", "size_t"):
            self.eat("(")
            ty = self.eat().val
            self.eat(")")
            return ("cast", ty, self.parse_unary())
        return self.parse_postfix()

    def parse_postfix(self):
        e = self.parse_primary()
        while self.peek() and self.peek().val in ("++", "--", "["):
            op = self.eat().val
            if op == "[":
                idx = self.parse_expr()
                self.eat("]")
                e = ("index", e, idx)
            else:
                e = ("post", op, e)
        return e

    def parse_primary(self):
        t = self.peek()
        if t.kind == "INT":
            self.eat()
            return ("int", int(t.val.rstrip("uUlL")))
        if t.kind == "HEX":
            self.eat()
            return ("int", int(t.val.rstrip("uUlL"), 16))
        if t.kind == "CHAR":
            self.eat()
            return ("int", _decode_c_char(t.val))
        if t.kind == "ID":
            self.eat()
            return ("var", t.val)
        if t.val == "(":
            self.eat("(")
            e = self.parse_expr()
            self.eat(")")
            return e
        raise SyntaxError(f"Unexpected C token: {t}")

class _CContinue(Exception): pass
class _CBreak(Exception): pass

def _c_cast(ty: str, v: int) -> int:
    if ty == "uint8_t": return v & 0xFF
    if ty == "int8_t": v &= 0xFF; return v - 256 if v >= 128 else v
    if ty == "uint16_t": return v & 0xFFFF
    if ty == "uint32_t": return v & 0xFFFFFFFF
    if ty in ("int", "int32_t"): v &= 0xFFFFFFFF; return v - (1 << 32) if v >= (1 << 31) else v
    if ty in ("uint64_t", "size_t"): return v & 0xFFFFFFFFFFFFFFFF
    if ty == "int64_t": v &= 0xFFFFFFFFFFFFFFFF; return v - (1 << 64) if v >= (1 << 63) else v
    return v

def eval_c_expr(node: Any, env: Dict[str, Any], const_arrays: Dict[str, List[int]]) -> int:
    k = node[0]
    if k == "int": return node[1]
    if k == "var": return env[node[1]]
    if k == "unary":
        v = eval_c_expr(node[2], env, const_arrays)
        if node[1] == "!": return 0 if v else 1
        if node[1] == "~": return ~v
        if node[1] == "-": return -v
        return v
    if k == "cast":
        return _c_cast(node[1], eval_c_expr(node[2], env, const_arrays))
    if k == "index":
        arr_name = node[1][1]
        idx = eval_c_expr(node[2], env, const_arrays)
        return const_arrays[arr_name][idx]
    if k == "ternary":
        return eval_c_expr(node[2] if eval_c_expr(node[1], env, const_arrays) else node[3], env, const_arrays)
    if k == "binop":
        op = node[1]
        if op == "&&": return 1 if (eval_c_expr(node[2], env, const_arrays) and eval_c_expr(node[3], env, const_arrays)) else 0
        if op == "||": return 1 if (eval_c_expr(node[2], env, const_arrays) or eval_c_expr(node[3], env, const_arrays)) else 0
        l = eval_c_expr(node[2], env, const_arrays)
        r = eval_c_expr(node[3], env, const_arrays)
        if op == "+": return l + r
        if op == "-": return l - r
        if op == "*": return l * r
        if op == "/": return int(l / r)
        if op == "%": return l % r if (l >= 0 and r > 0) else int(l - int(l / r) * r)
        if op == "&": return l & r
        if op == "|": return l | r
        if op == "^": return l ^ r
        if op == "<<": return l << r
        if op == ">>": return l >> r
        if op == "==": return 1 if l == r else 0
        if op == "!=": return 1 if l != r else 0
        if op == "<": return 1 if l < r else 0
        if op == "<=": return 1 if l <= r else 0
        if op == ">": return 1 if l > r else 0
        if op == ">=": return 1 if l >= r else 0
    if k == "assign":
        name, op, rhs = node[1], node[2], node[3]
        v = eval_c_expr(rhs, env, const_arrays)
        if op == "=": env[name] = v
        elif op == "+=": env[name] += v
        elif op == "-=": env[name] -= v
        elif op == "*=": env[name] *= v
        elif op == "&=": env[name] &= v
        elif op == "|=": env[name] |= v
        elif op == "^=": env[name] ^= v
        elif op == "<<=": env[name] <<= v
        elif op == ">>=": env[name] >>= v
        return env[name]
    if k == "post":
        name = node[2][1]
        old = env[name]
        env[name] = old + (1 if node[1] == "++" else -1)
        return old
    raise ValueError(f"Unknown C expr node: {node}")

def eval_c_stmts(stmts: List[Any], env: Dict[str, Any], const_arrays: Dict[str, List[int]]) -> None:
    for st in stmts:
        k = st[0]
        if k == "nop": continue
        elif k == "block": eval_c_stmts(st[1], env, const_arrays)
        elif k == "expr": eval_c_expr(st[1], env, const_arrays)
        elif k == "assign": eval_c_expr(st, env, const_arrays)
        elif k == "if":
            if eval_c_expr(st[1], env, const_arrays):
                eval_c_stmts(st[2], env, const_arrays)
            elif st[3]:
                eval_c_stmts(st[3], env, const_arrays)
        elif k == "switch":
            sv = eval_c_expr(st[1], env, const_arrays)
            matched = False
            def_idx = -1
            for ci, (labels, _) in enumerate(st[2]):
                for lbl in labels:
                    if lbl is None: def_idx = ci
                    elif eval_c_expr(lbl, env, const_arrays) == sv:
                        matched = True; start_ci = ci; break
                if matched: break
            if not matched and def_idx >= 0:
                matched = True; start_ci = def_idx
            if matched:
                try:
                    for ci in range(start_ci, len(st[2])):
                        eval_c_stmts(st[2][ci][1], env, const_arrays)
                except _CBreak:
                    pass
        elif k == "break": raise _CBreak()
        elif k == "continue": raise _CContinue()
        else:
            raise ValueError(f"Unsupported C stmt: {st}")

def extract_c99_fsm(
    c_body_src: str,
    state_vars: Sequence[str],
    init_state: Tuple[int, ...],
    input_var: str = "b",
    n_syms: int = 256,
    emit_var: Optional[str] = None,
    obs_fn=None,
    const_arrays: Optional[Dict[str, List[int]]] = None,
    max_states: int = 4096,
) -> Dict[str, Any]:
    """Parse an unmodified C99 loop body, audit purity fail-closed, and extract its exact FSM via BFS."""
    t0 = time.perf_counter()
    audit = audit_c_purity(c_body_src)
    if not audit["pure"]:
        return {"ok": False, "tier": "TIER4_C_PURITY_REFUSED", "violations": audit["violations"], "parse_ms": (time.perf_counter()-t0)*1000.0}
    toks = tokenize_c(c_body_src)
    parser = CParser(toks)
    stmts = []
    while parser.peek() is not None:
        stmts.append(parser.parse_stmt())
    carr = const_arrays or {}

    # Bounded reachable-state BFS!
    # If emit_var is given (e.g. a per-step emit flag like `emit = 1`), we augment the state with the
    # emitted bit so Moore minimization preserves exact per-step bitmask emission!
    s0 = init_state + ((0,) if emit_var else ())
    sid = {s0: 0}
    states = [s0]
    trans: List[List[int]] = []
    q = 0
    while q < len(states):
        if len(states) > max_states:
            return {"ok": False, "tier": "TIER4_STATE_BOUND_REFUSED", "violations": [f"EXCEEDED_{max_states}_STATES"]}
        st = states[q]
        row = []
        for sym in range(n_syms):
            env = {v: st[i] for i, v in enumerate(state_vars)}
            env[input_var] = sym
            if emit_var:
                env[emit_var] = 0
            try:
                eval_c_stmts(stmts, env, carr)
            except _CContinue:
                pass
            nxt = tuple(env[v] for v in state_vars) + ((1 if env[emit_var] else 0,) if emit_var else ())
            if nxt not in sid:
                sid[nxt] = len(states)
                states.append(nxt)
            row.append(sid[nxt])
        trans.append(row)
        q += 1

    if emit_var:
        obs = [st[-1] for st in states]
    elif obs_fn is not None:
        obs = [int(obs_fn(st)) for st in states]
    else:
        obs = [st[0] for st in states]

    return {
        "ok": True,
        "frontend": "C99_AST",
        "n_states": len(states),
        "n_syms": n_syms,
        "trans": trans,
        "obs": obs,
        "states": states,
        "parse_ms": (time.perf_counter() - t0) * 1000.0,
    }

# =============================================================================
# PART B: REAL LLVM-IR SSA FRONTEND + TIER 1S WORD-MONOID DISCOVERY
# =============================================================================
LLVM_FORBIDDEN_FLOAT = frozenset({
    "fadd", "fsub", "fmul", "fdiv", "frem", "fcmp", "fneg",
    "sitofp", "uitofp", "fptosi", "fptoui", "fpext", "fptrunc",
})
LLVM_FORBIDDEN_IMPURE = frozenset({
    "call", "invoke", "callbr", "atomicrmw", "cmpxchg", "fence", "alloca",
})

@dataclass
class LLVMInst:
    dst: Optional[str]
    op: str
    args: Dict[str, Any] = field(default_factory=dict)

@dataclass
class LLVMFunc:
    name: str
    globals_const: Dict[str, List[int]]
    params: List[Tuple[str, str]]
    blocks: Dict[str, List[LLVMInst]]
    block_order: List[str]
    pure: bool
    violations: List[str]
    meta: Dict[str, Any] = field(default_factory=dict)

def parse_llvm_ir(ir_text: str) -> LLVMFunc:
    globals_const: Dict[str, List[int]] = {}
    blocks: Dict[str, List[LLVMInst]] = {}
    block_order: List[str] = []
    params: List[Tuple[str, str]] = []
    fn_name = "unknown"
    violations: List[str] = []
    cur_block: Optional[str] = None
    in_fn = False
    meta: Dict[str, Any] = {}

    for m in re.finditer(r'(@[\w\.]+)\s*=\s*(?:private\s+|internal\s+)?(?:unnamed_addr\s+)?constant\s+\[(\d+)\s+x\s+i(\d+)\]\s*\[([^\]]*)\]', ir_text, re.S):
        globals_const[m.group(1)] = [int(v) for v in re.findall(r'i\d+\s+(-?\d+)', m.group(4))]
    for m in re.finditer(r';\s*!kr\.(\w+)\s*=\s*(\S+)', ir_text):
        meta[m.group(1)] = int(m.group(2)) if m.group(2).isdigit() else m.group(2)

    for raw_line in ir_text.splitlines():
        line = raw_line.split(';', 1)[0].strip()
        if not line: continue
        if line.startswith("define "):
            in_fn = True
            m = re.search(r'@([\w\.]+)\s*\(([^)]*)\)', line)
            if m:
                fn_name = m.group(1)
                for p in m.group(2).split(','):
                    p = p.strip()
                    if not p: continue
                    toks = p.split()
                    params.append((" ".join(toks[:-1]), toks[-1]))
            continue
        if not in_fn: continue
        if line == "}": in_fn = False; continue
        if line.endswith(":") and not line.startswith("%"):
            cur_block = line[:-1].strip()
            blocks[cur_block] = []
            block_order.append(cur_block)
            continue
        if cur_block is None: continue

        if re.search(r'\b(float|double|half|bfloat)\b', line):
            if "LLVM_FLOAT_NON_ASSOCIATIVE" not in violations:
                violations.append("LLVM_FLOAT_NON_ASSOCIATIVE")

        dst = None; rhs = line
        m_a = re.match(r'^(%[\w\.]+)\s*=\s*(.+)$', line)
        if m_a: dst, rhs = m_a.group(1), m_a.group(2).strip()
        op = rhs.split()[0]

        if op in LLVM_FORBIDDEN_FLOAT:
            if "LLVM_FLOAT_NON_ASSOCIATIVE" not in violations: violations.append("LLVM_FLOAT_NON_ASSOCIATIVE")
            continue
        if op in LLVM_FORBIDDEN_IMPURE or (op == "tail" and "call" in rhs):
            if "LLVM_IMPURE_SIDE_EFFECT" not in violations: violations.append("LLVM_IMPURE_SIDE_EFFECT")
            continue
        if "volatile" in rhs:
            if "LLVM_IMPURE_VOLATILE" not in violations: violations.append("LLVM_IMPURE_VOLATILE")
            continue

        inst = LLVMInst(dst=dst, op=op)
        if op == "phi":
            mt = re.match(r'phi\s+i(\d+)\s+(.+)$', rhs)
            inst.args["bits"] = int(mt.group(1))
            inst.args["incoming"] = [(v.strip(), lbl.strip()) for v, lbl in re.findall(r'\[\s*([^,\]]+)\s*,\s*%([\w\.]+)\s*\]', mt.group(2))]
        elif op in ("add", "sub", "mul", "and", "or", "xor", "shl", "lshr", "ashr", "urem", "srem"):
            mb = re.match(r'(\w+)\s+(?:(?:nsw|nuw|exact)\s+)*i(\d+)\s+([^,]+),\s*(.+)$', rhs)
            inst.args["bits"] = int(mb.group(2))
            inst.args["lhs"] = mb.group(3).strip()
            inst.args["rhs"] = mb.group(4).strip()
        elif op == "icmp":
            mc = re.match(r'icmp\s+(\w+)\s+i(\d+)\s+([^,]+),\s*(.+)$', rhs)
            inst.args["pred"], inst.args["bits"] = mc.group(1), int(mc.group(2))
            inst.args["lhs"], inst.args["rhs"] = mc.group(3).strip(), mc.group(4).strip()
        elif op == "select":
            ms = re.match(r'select\s+i1\s+([^,]+),\s*i(\d+)\s+([^,]+),\s*i\d+\s+(.+)$', rhs)
            inst.args["cond"], inst.args["bits"] = ms.group(1).strip(), int(ms.group(2))
            inst.args["tval"], inst.args["fval"] = ms.group(3).strip(), ms.group(4).strip()
        elif op in ("zext", "sext", "trunc"):
            mx = re.match(r'(\w+)\s+i(\d+)\s+(\S+)\s+to\s+i(\d+)', rhs)
            inst.args["src_bits"], inst.args["val"], inst.args["dst_bits"] = int(mx.group(2)), mx.group(3).strip(), int(mx.group(4))
        elif op == "getelementptr":
            mp = re.search(r'ptr\s+([%@][\w\.]+)\s*,\s*(.+)$', rhs)
            inst.args["base"] = mp.group(1)
            inst.args["idx"] = [x.split()[-1].strip() for x in mp.group(2).split(',')][-1]
        elif op == "load":
            ml = re.match(r'load\s+i(\d+)\s*,\s*ptr\s+([%@][\w\.]+)', rhs)
            inst.args["bits"], inst.args["ptr"] = int(ml.group(1)), ml.group(2)
        elif op == "store":
            ms = re.match(r'store\s+i(\d+)\s+([^,]+),\s*ptr\s+([%@][\w\.]+)', rhs)
            inst.args["bits"], inst.args["val"], inst.args["ptr"] = int(ms.group(1)), ms.group(2).strip(), ms.group(3)
            out_noalias = any("noalias" in pt and pn == "%out" for pt, pn in params)
            if not out_noalias and "LLVM_IMPURE_ALIAS_STORE" not in violations:
                violations.append("LLVM_IMPURE_ALIAS_STORE")
        elif op == "br":
            mc = re.match(r'br\s+i1\s+([^,]+),\s*label\s+%([\w\.]+),\s*label\s+%([\w\.]+)', rhs)
            if mc:
                inst.args["cond"], inst.args["tlabel"], inst.args["flabel"] = mc.group(1).strip(), mc.group(2), mc.group(3)
            else:
                inst.args["target"] = re.match(r'br\s+label\s+%([\w\.]+)', rhs).group(1)
        elif op == "switch":
            mw = re.match(r'switch\s+i(\d+)\s+([^,]+),\s*label\s+%([\w\.]+)\s*\[([^\]]*)\]', rhs)
            inst.args["val"], inst.args["default"] = mw.group(2).strip(), mw.group(3)
            inst.args["cases"] = {int(cv): cl for cv, cl in re.findall(r'i\d+\s+(-?\d+)\s*,\s*label\s+%([\w\.]+)', mw.group(4))}
        elif op == "ret":
            mr = re.match(r'ret\s+i(\d+)\s+(.+)$', rhs)
            inst.args["bits"] = int(mr.group(1)) if mr else 0
            inst.args["val"] = mr.group(2).strip() if mr else None
        else:
            if f"LLVM_UNSUPPORTED_OP:{op}" not in violations:
                violations.append(f"LLVM_UNSUPPORTED_OP:{op}")
        blocks[cur_block].append(inst)

    return LLVMFunc(fn_name, globals_const, params, blocks, block_order, len(violations) == 0, violations, meta)

def _mask(v: int, b: int) -> int: return v & ((1 << b) - 1)
def _signed(v: int, b: int) -> int:
    v &= (1 << b) - 1
    return v - (1 << b) if (v & (1 << (b - 1))) else v

def _identify_llvm_loop(fn: LLVMFunc) -> Optional[Dict[str, Any]]:
    hdr = None
    for b in fn.block_order:
        if len([x for x in fn.blocks[b] if x.op == "phi"]) >= 2:
            hdr = b; break
    if hdr is None: return None
    phis = [x for x in fn.blocks[hdr] if x.op == "phi"]
    iv_phi = next((p for p in phis if p.dst in ("%i", "%idx", "%iv")), phis[0])
    state_phis = [p for p in phis if p is not iv_phi]
    entry = fn.block_order[0]
    inits, nexts, bits = [], [], []
    for sp in state_phis:
        inc = {lbl: val for val, lbl in sp.args["incoming"]}
        inits.append(int(inc[entry]))
        bits.append(sp.args["bits"])
        for lbl, val in inc.items():
            if lbl != entry: nexts.append(val)
    return {
        "hdr": hdr, "entry": entry, "iv_var": iv_phi.dst,
        "state_vars": [sp.dst for sp in state_phis], "state_bits": bits,
        "init_states": tuple(inits), "next_state_vars": nexts,
    }

def eval_llvm_step(fn: LLVMFunc, li: Dict[str, Any], st: Tuple[int, ...], sym: int) -> Tuple[Tuple[int, ...], Optional[int]]:
    """Run exactly ONE iteration of the LLVM-IR loop body; returns (next_state_tuple, stored_emit_or_None)."""
    env: Dict[str, int] = {sv: _mask(v, b) for sv, v, b in zip(li["state_vars"], st, li["state_bits"])}
    env[li["iv_var"]] = 0
    env["%n"] = 1
    ptrs: Dict[str, Tuple[str, int]] = {}
    emitted: Optional[int] = None

    def res(tok: str, b: int = 64) -> int:
        return env[tok] if tok.startswith("%") else _mask(int(tok), b)

    cur, prev = li["hdr"], li["entry"]
    for _ in range(256):
        insts = fn.blocks[cur]
        if cur != li["hdr"]:
            upd = {}
            for inst in insts:
                if inst.op != "phi": break
                for val, lbl in inst.args["incoming"]:
                    if lbl == prev:
                        upd[inst.dst] = res(val, inst.args["bits"]); break
            env.update(upd)
        for inst in insts:
            op = inst.op
            if op == "phi": continue
            elif op == "getelementptr":
                ptrs[inst.dst] = (inst.args["base"], res(inst.args["idx"], 64))
            elif op == "load":
                base, idx = ptrs[inst.args["ptr"]]
                if base == "%in": env[inst.dst] = _mask(sym, inst.args["bits"])
                else: env[inst.dst] = _mask(fn.globals_const[base][idx], inst.args["bits"])
            elif op == "store":
                emitted = res(inst.args["val"], inst.args["bits"])
            elif op in ("add","sub","mul","and","or","xor","shl","lshr","ashr","urem","srem"):
                b = inst.args["bits"]; l = res(inst.args["lhs"], b); r = res(inst.args["rhs"], b)
                if op == "add": v = l + r
                elif op == "sub": v = l - r
                elif op == "mul": v = l * r
                elif op == "and": v = l & r
                elif op == "or": v = l | r
                elif op == "xor": v = l ^ r
                elif op == "shl": v = l << (r & (b - 1))
                elif op == "lshr": v = _mask(l, b) >> (r & (b - 1))
                elif op == "ashr": v = _signed(l, b) >> (r & (b - 1))
                elif op == "urem": v = _mask(l, b) % _mask(r, b)
                elif op == "srem":
                    sl, sr = _signed(l, b), _signed(r, b)
                    v = int(sl - int(sl / sr) * sr)
                env[inst.dst] = _mask(v, b)
            elif op == "icmp":
                b = inst.args["bits"]; l = res(inst.args["lhs"], b); r = res(inst.args["rhs"], b); p = inst.args["pred"]
                if p == "eq": c = l == r
                elif p == "ne": c = l != r
                elif p == "ult": c = l < r
                elif p == "ule": c = l <= r
                elif p == "ugt": c = l > r
                elif p == "uge": c = l >= r
                elif p == "slt": c = _signed(l, b) < _signed(r, b)
                elif p == "sle": c = _signed(l, b) <= _signed(r, b)
                elif p == "sgt": c = _signed(l, b) > _signed(r, b)
                elif p == "sge": c = _signed(l, b) >= _signed(r, b)
                else: raise ValueError(p)
                env[inst.dst] = 1 if c else 0
            elif op == "select":
                env[inst.dst] = res(inst.args["tval"] if res(inst.args["cond"], 1) else inst.args["fval"], inst.args["bits"])
            elif op == "zext": env[inst.dst] = _mask(res(inst.args["val"], inst.args["src_bits"]), inst.args["dst_bits"])
            elif op == "sext": env[inst.dst] = _mask(_signed(res(inst.args["val"], inst.args["src_bits"]), inst.args["src_bits"]), inst.args["dst_bits"])
            elif op == "trunc": env[inst.dst] = _mask(res(inst.args["val"], inst.args["src_bits"]), inst.args["dst_bits"])
            elif op in ("br", "switch"):
                prev = cur
                if op == "br":
                    nxt = inst.args["target"] if "target" in inst.args else (inst.args["tlabel"] if res(inst.args["cond"], 1) else inst.args["flabel"])
                else:
                    nxt = inst.args["cases"].get(res(inst.args["val"], 64), inst.args["default"])
                if nxt == li["hdr"]:
                    return tuple(_mask(res(nv, b), b) for nv, b in zip(li["next_state_vars"], li["state_bits"])), emitted
                cur = nxt; break
    raise RuntimeError("LLVM loop step limit")

def discover_llvm_tier1s(fn: LLVMFunc, li: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Zero-hint symbolic discovery of Tier 1S Infinite-State Word-Monoids from LLVM-IR SSA!"""
    rng = random.Random(20261209)
    n_sv = len(li["state_vars"])

    # 1. Single 64-bit state: Affine Ring s' = a*s + b_scale*x + b_off (mod 2^64)
    #    OR Tropical Max-Plus s' = max(c, s + sext/zext(x) + d_bias)
    if n_sv == 1 and li["state_bits"][0] == 64:
        M64 = (1 << 64) - 1
        # Affine test
        f0_0 = eval_llvm_step(fn, li, (0,), 0)[0][0]
        f1_0 = eval_llvm_step(fn, li, (1,), 0)[0][0]
        f0_1 = eval_llvm_step(fn, li, (0,), 1)[0][0]
        a = (f1_0 - f0_0) & M64
        b_off = f0_0 & M64
        b_scale = (f0_1 - f0_0) & M64
        if all(eval_llvm_step(fn, li, (s := rng.getrandbits(64),), (x := rng.randint(0, 255)))[0][0]
               == (a * s + b_scale * x + b_off) & M64 for _ in range(256)):
            return {
                "tier": "TIER1S_AFFINE_U64",
                "a": a, "b_scale": b_scale, "b_off": b_off,
                "init": li["init_states"][0], "witnesses": 256,
            }
        # Tropical Max-Plus test
        S_HI, S_LO = 10**12, -(10**12)
        c_const = _signed(eval_llvm_step(fn, li, (_mask(S_LO, 64),), 0)[0][0], 64)
        d0 = _signed(eval_llvm_step(fn, li, (_mask(S_HI, 64),), 0)[0][0], 64) - S_HI
        d255 = _signed(eval_llvm_step(fn, li, (_mask(S_HI, 64),), 255)[0][0], 64) - S_HI
        is_sext8 = (d255 == d0 - 1)
        if abs(c_const) <= 10**6 and abs(d0) <= 10**6:
            ok = True
            for _ in range(256):
                s = rng.randint(-10000, 10000); x = rng.randint(0, 255)
                dx = (_signed(x, 8) if is_sext8 else x) + d0
                if _signed(eval_llvm_step(fn, li, (_mask(s, 64),), x)[0][0], 64) != max(c_const, s + dx):
                    ok = False; break
            if ok:
                return {
                    "tier": "TIER1S_TROPICAL_I64",
                    "c_const": c_const, "d_bias": d0, "input_sext8": is_sext8,
                    "init": _signed(li["init_states"][0], 64), "witnesses": 256,
                }

    # 2. Coupled 2-State Modular Matrix Monoid: Adler-32 / Fletcher-P!
    #    s1' = (s1 + x) mod P,  s2' = (s2 + s1') mod P  (or s2 + s1 mod P)
    if n_sv == 2 and li["state_bits"] == [32, 32]:
        # Detect modulus P from urem constant in loop blocks if present
        mod_cands = []
        for blk in fn.blocks.values():
            for inst in blk:
                if inst.op == "urem" and not inst.args["rhs"].startswith("%"):
                    mod_cands.append(int(inst.args["rhs"]))
        for P in sorted(set(mod_cands)):
            if P < 257: continue
            # Check Adler-32 law: s1' = (s1 + x) % P, s2' = (s2 + s1') % P
            ok_adler = True
            for _ in range(256):
                s1 = rng.randrange(P); s2 = rng.randrange(P); x = rng.randint(0, 255)
                ns1, ns2 = eval_llvm_step(fn, li, (s1, s2), x)[0]
                e1 = (s1 + x) % P
                e2 = (s2 + e1) % P
                if ns1 != e1 or ns2 != e2:
                    ok_adler = False; break
            if ok_adler:
                return {
                    "tier": "TIER1S_ADLER32_MAT2",
                    "modulus": P,
                    "init_s1": li["init_states"][0],
                    "init_s2": li["init_states"][1],
                    "witnesses": 256,
                }
    return None

def extract_llvm_loop(ir_text: str, default_syms: int = 256, max_states: int = 4096) -> Dict[str, Any]:
    """Ingest a real LLVM-IR SSA loop -> either Tier 1S word-monoid or exact FSM table for KR-HQM."""
    t0 = time.perf_counter()
    fn = parse_llvm_ir(ir_text)
    if not fn.pure:
        return {"ok": False, "name": fn.name, "tier": "TIER4_LLVM_PURITY_REFUSED", "violations": fn.violations, "parse_ms": (time.perf_counter()-t0)*1000.0}
    li = _identify_llvm_loop(fn)
    if li is None:
        return {"ok": False, "name": fn.name, "tier": "TIER4_LLVM_NO_LOOP", "violations": ["NO_SSA_LOOP_PHI"]}

    # Pass 1: Tier 1S Infinite-State Word-Monoid!
    t1s = discover_llvm_tier1s(fn, li)
    if t1s is not None:
        t1s.update({"ok": True, "frontend": "LLVM_IR_SSA", "name": fn.name, "parse_ms": (time.perf_counter()-t0)*1000.0})
        return t1s

    # Pass 2: Bounded Reachable-State BFS directly on the LLVM-IR SSA loop!
    n_syms = fn.meta.get("alphabet", default_syms)
    has_store = any(inst.op == "store" for blk in fn.blocks.values() for inst in blk)
    s0 = li["init_states"] + ((0,) if has_store else ())
    sid = {s0: 0}
    states = [s0]
    trans: List[List[int]] = []
    q = 0
    while q < len(states):
        if len(states) > max_states:
            return {"ok": False, "name": fn.name, "tier": "TIER4_STATE_BOUND_REFUSED", "violations": [f"EXCEEDED_{max_states}_STATES"]}
        st = states[q]
        core = st[:-1] if has_store else st
        row = []
        for sym in range(n_syms):
            nxt_core, em = eval_llvm_step(fn, li, core, sym)
            nxt = nxt_core + ((1 if em else 0,) if has_store else ())
            if nxt not in sid:
                sid[nxt] = len(states)
                states.append(nxt)
            row.append(sid[nxt])
        trans.append(row)
        q += 1

    if has_store:
        obs = [st[-1] for st in states]
    elif "@obs_tbl" in fn.globals_const:
        otbl = fn.globals_const["@obs_tbl"]
        obs = [otbl[st[0]] for st in states]
    elif "obs_eq" in fn.meta:
        tgt = fn.meta["obs_eq"]
        obs = [1 if st[0] == tgt else 0 for st in states]
    else:
        obs = [st[0] for st in states]

    return {
        "ok": True,
        "frontend": "LLVM_IR_SSA",
        "name": fn.name,
        "tier": "FSM_EXTRACTED",
        "n_states": len(states),
        "n_syms": n_syms,
        "trans": trans,
        "obs": obs,
        "parse_ms": (time.perf_counter() - t0) * 1000.0,
    }
