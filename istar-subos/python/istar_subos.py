#!/usr/bin/env python3
"""
IStarSubOS v0.1.0 — Non-Abelian I* Sub-OS Logic Prototype & Legacy RV32I Absorber.

Demonstrates:
  1. IStarALU: 7-bit exact Cayley engine (0..119 = I*, 120..127 = fail-closed traps),
     central Z_2 bit pass-through, and zero-copy reversible transaction rollback.
  2. BarringtonCompiler: Recursive compiler lowering arbitrary shallow Boolean ASTs
     (MMU page permissions, capability delegation gates, depth <= 5) into exact
     straight-line invertible I* group programs using Class-6 [89, 91] = 88.
  3. RV32SubsetAbsorber + IStarHolonomyEnvelope: Executes an UNMODIFIED standard
     RV32I little-endian machine-code binary (buffer checksum + syscall sequence)
     in standard 32-bit binary lanes while enforcing:
       - Barrington-compiled I* MMU page-access gating on every LW/SW
       - Non-Abelian syscall-order holonomy H = g_k * ... * g_1 in I*
       - Spinor ring monodromy (-1 central flip on user <-> kernel boundary)
       - Exact zero-copy rollback on fault / confused-deputy / policy violation.

Emits strict zero-float JSON receipt (contains_float == False) + SHA-256 digest.
"""
from __future__ import annotations
import json
import struct
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import istar_spec as spec
from receipt_utils import sign_receipt, to_ppm, contains_float

# Canonical uint16 (I*)^8 seal discriminator matching istar_lane8.h (ISTAR8_SEAL_SCHEMA_ID = 1)
SEAL_LANE_SCHEMA = "istar8_2i_u64"
SEAL_SCHEMA_ID = 1  # uint16: 1=istar8_2i_u64, 2=sl2_z32_lane8, 3=arx_involution_u32x8, 4=vl_holonomy_envelope_v1


# ---------------------------------------------------------------------------
# 1. Core 7-bit I* ALU with Fail-Closed Trap Propagation & Reversible Log
# ---------------------------------------------------------------------------

class IStarALU:
    def __init__(self, tables: Optional[dict] = None):
        self.tables = tables if tables is not None else spec.build_canonical_tables()
        self.mul_tbl: List[List[int]] = self.tables["mul_128"]
        self.inv_tbl: List[int] = self.tables["inv_128"]
        self.barr = self.tables["barrington"]
        self.table_sha256: str = self.tables["table_sha256"]

    def mul(self, a: int, b: int) -> int:
        if not (0 <= a < 128 and 0 <= b < 128):
            return spec.TRAP_INVALID_STATE
        return self.mul_tbl[a][b]

    def inv(self, a: int) -> int:
        if not (0 <= a < 128):
            return spec.TRAP_INVALID_STATE
        return self.inv_tbl[a]

    def conj(self, u: int, x: int) -> int:
        # u * x * u^{-1}
        return self.mul(self.mul(u, x), self.inv(u))

    def comm(self, a: int, b: int) -> int:
        # [a, b] = a * b * a^{-1} * b^{-1}
        return self.mul(self.mul(a, b), self.mul(self.inv(a), self.inv(b)))

    def is_trap(self, x: int) -> bool:
        return x >= spec.TRAP_MIN or x < 0

    def bit_encode_central(self, bit: int) -> int:
        return 1 if (bit & 1) else 0

    def bit_decode_central(self, state: int) -> int:
        if state == 0:
            return 0
        if state == 1:
            return 1
        return spec.TRAP_INVALID_STATE


# ---------------------------------------------------------------------------
# 2. Recursive Barrington Compiler (Boolean AST -> Straight-Line I* Program)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BoolNode:
    op: str  # "CONST", "VAR", "NOT", "AND", "OR", "XOR"
    val: Optional[int] = None   # const 0/1 or var index
    left: Optional["BoolNode"] = None
    right: Optional["BoolNode"] = None

    def depth(self) -> int:
        if self.op in ("CONST", "VAR"):
            return 0
        if self.op == "NOT":
            return self.left.depth()  # Free in Barrington (just swaps g_0 <-> g_1!)
        return 1 + max(self.left.depth(), self.right.depth())


# Instruction tuple: (var_idx, g_if_0, g_if_1). var_idx == -1 means constant multiply g_if_0.
BarrInstr = Tuple[int, int, int]


class BarringtonCompiler:
    """
    Compiles Boolean ASTs (depth <= max_depth) into exact straight-line invertible
    I* programs outputting:
      0 (IDENTITY)  when predicate == False
      g_out         when predicate == True   (default g_out = Class-6 g_true = 88)
    """
    def __init__(
        self,
        alu: IStarALU,
        max_depth: Optional[int] = None,
        max_instructions: Optional[int] = None,
    ):
        self.alu = alu
        self.max_depth = max_depth
        self.max_instructions = max_instructions
        self.g_true = alu.barr["g_true"]  # 88
        self.a = alu.barr["a"]            # 89
        self.b = alu.barr["b"]            # 91
        self.u_a = alu.barr["u_a"]        # 7
        self.u_b = alu.barr["u_b"]        # 3
        self._memo: Dict[BoolNode, List[BarrInstr]] = {}
        # Precompute conjugators from g_true to any element in Class 6 (and their inverses)
        self.class6 = set(alu.barr["class_elements"])
        self._conj_from_g: Dict[int, int] = {}
        for x in self.class6:
            self._conj_from_g[x] = next(
                h for h in range(120) if alu.conj(h, self.g_true) == x
            )

    def _rebalance(self, node: BoolNode) -> BoolNode:
        """Algebraically simplify and rebalance associative AND/OR/XOR chains to O(log L) depth."""
        if node.op in ("CONST", "VAR"):
            return node
        if node.op == "NOT":
            inner = self._rebalance(node.left)
            if inner.op == "NOT":
                return inner.left
            if inner.op == "CONST":
                return BoolNode("CONST", 0 if inner.val else 1)
            return BoolNode("NOT", left=inner)
        if node.op in ("AND", "OR", "XOR"):
            op = node.op
            flat: List[BoolNode] = []

            def _collect(cur: BoolNode) -> None:
                if cur.op == op:
                    _collect(cur.left)
                    _collect(cur.right)
                else:
                    flat.append(self._rebalance(cur))

            _collect(node)
            # Constant folding & identity collapse
            if op == "AND":
                if any(c.op == "CONST" and not c.val for c in flat):
                    return BoolNode("CONST", 0)
                flat = [c for c in flat if not (c.op == "CONST" and c.val)]
                if not flat:
                    return BoolNode("CONST", 1)
            elif op == "OR":
                if any(c.op == "CONST" and c.val for c in flat):
                    return BoolNode("CONST", 1)
                flat = [c for c in flat if not (c.op == "CONST" and not c.val)]
                if not flat:
                    return BoolNode("CONST", 0)
            elif op == "XOR":
                parity = 0
                kept: List[BoolNode] = []
                for c in flat:
                    if c.op == "CONST":
                        parity ^= 1 if c.val else 0
                    else:
                        kept.append(c)
                if not kept:
                    return BoolNode("CONST", parity)
                flat = kept
                if parity:
                    flat[0] = self._rebalance(BoolNode("NOT", left=flat[0]))

            def _build_balanced(items: List[BoolNode]) -> BoolNode:
                if len(items) == 1:
                    return items[0]
                mid = len(items) // 2
                return BoolNode(op, left=_build_balanced(items[:mid]), right=_build_balanced(items[mid:]))

            return _build_balanced(flat)
        raise ValueError(f"Unknown BoolNode op: {node.op!r}")

    def _conjugate_prog(self, prog: List[BarrInstr], u: int) -> List[BarrInstr]:
        # Replacing each step g -> u * g * u^{-1} conjugates the whole product!
        return [(v, self.alu.conj(u, g0), self.alu.conj(u, g1)) for v, g0, g1 in prog]

    def _invert_prog(self, prog: List[BarrInstr]) -> List[BarrInstr]:
        # (g_1 g_2 ... g_k)^{-1} = g_k^{-1} ... g_1^{-1}
        return [(v, self.alu.inv(g0), self.alu.inv(g1)) for v, g0, g1 in reversed(prog)]

    def _coalesce(self, prog: List[BarrInstr]) -> List[BarrInstr]:
        """Peephole algebraic fusion: drop identity steps & merge adjacent constants / same-var steps."""
        out: List[BarrInstr] = []
        for v, g0, g1 in prog:
            if g0 == 0 and g1 == 0:
                continue
            if g0 == g1:
                v = -1  # constant step
            if out and out[-1][0] == v:
                pv, pg0, pg1 = out[-1]
                ng0 = self.alu.mul(pg0, g0)
                ng1 = self.alu.mul(pg1, g1)
                if ng0 == 0 and ng1 == 0:
                    out.pop()
                else:
                    out[-1] = (-1 if ng0 == ng1 else v, ng0, ng1)
            else:
                out.append((v, g0, g1))
        return out

    def _check_budget(self, prog: List[BarrInstr]) -> List[BarrInstr]:
        if self.max_instructions is not None and len(prog) > self.max_instructions:
            raise ValueError(
                f"Barrington in-motion instruction budget exceeded: {len(prog)} > {self.max_instructions}"
            )
        return prog

    def _compile_norm(self, node: BoolNode) -> List[BarrInstr]:
        """Compile node to output 0 if False, self.g_true (88) if True."""
        if node in self._memo:
            return self._memo[node]
        if node.op == "CONST":
            res = [(-1, self.g_true, self.g_true)] if node.val else []
        elif node.op == "VAR":
            res = [(int(node.val), 0, self.g_true)]
        elif node.op == "NOT":
            # If P outputs 0 (False) or g (True), then P^{-1} * g outputs g (False) or 0 (True)!
            inv_p = self._invert_prog(self._compile_norm(node.left))
            res = self._coalesce(inv_p + [(-1, self.g_true, self.g_true)])
        elif node.op == "AND":
            # A outputs {0, a}, B outputs {0, b}; [A, B] = A B A^{-1} B^{-1} outputs {0, g_true}!
            pL = self._compile_norm(node.left)
            pR = self._compile_norm(node.right)
            A = self._conjugate_prog(pL, self.u_a)
            B = self._conjugate_prog(pR, self.u_b)
            Ai = self._invert_prog(A)
            Bi = self._invert_prog(B)
            res = self._coalesce(A + B + Ai + Bi)
        elif node.op == "OR":
            # De Morgan: A | B = !(!A & !B)
            res = self._compile_norm(
                BoolNode("NOT", left=BoolNode("AND",
                    left=BoolNode("NOT", left=node.left),
                    right=BoolNode("NOT", left=node.right)))
            )
        elif node.op == "XOR":
            # A ^ B = (A & !B) | (!A & B)
            res = self._compile_norm(
                BoolNode("OR",
                    left=BoolNode("AND", left=node.left, right=BoolNode("NOT", left=node.right)),
                    right=BoolNode("AND", left=BoolNode("NOT", left=node.left), right=node.right))
            )
        else:
            raise ValueError(f"Unknown BoolNode op: {node.op!r}")
        self._check_budget(res)
        self._memo[node] = res
        return res

    def compile_central_xor(self, node: BoolNode) -> List[BarrInstr]:
        """Compile an arbitrary-depth affine XOR/NOT/VAR/CONST tree into an O(k) linear-length
        exact 2I central-involution program outputting 0 (+1) for False and 1 (-1) for True!
        """
        parity = 0
        var_counts: Dict[int, int] = {}

        def _walk(cur: BoolNode) -> None:
            nonlocal parity
            if cur.op == "CONST":
                if cur.val:
                    parity ^= 1
            elif cur.op == "VAR":
                vi = int(cur.val)
                var_counts[vi] = var_counts.get(vi, 0) ^ 1
            elif cur.op == "NOT":
                parity ^= 1
                _walk(cur.left)
            elif cur.op == "XOR":
                _walk(cur.left)
                _walk(cur.right)
            else:
                raise ValueError(f"compile_central_xor requires affine XOR/NOT/VAR/CONST AST, got {cur.op!r}")

        _walk(node)
        prog: List[BarrInstr] = []
        if parity:
            prog.append((-1, 1, 1))
        for vi in sorted(v for v, c in var_counts.items() if c == 1):
            prog.append((vi, 0, 1))
        return self._check_budget(prog)

    def compile(self, node: BoolNode) -> List[BarrInstr]:
        balanced = self._rebalance(node)
        d = balanced.depth()
        if self.max_depth is not None and d > self.max_depth:
            raise ValueError(
                f"Barrington depth guard triggered: balanced AST depth {d} > max_depth {self.max_depth}. "
                "Pass max_depth=None to attempt in motion without a static depth wall."
            )
        return self._compile_norm(balanced)

    def eval_prog(self, prog: List[BarrInstr], env_bits: List[int]) -> int:
        acc = 0
        for v, g0, g1 in prog:
            step = g0 if v < 0 else (g1 if (env_bits[v] & 1) else g0)
            acc = self.alu.mul(acc, step)
        return acc

    def eval_ast(self, node: BoolNode, env_bits: List[int]) -> int:
        if node.op == "CONST": return int(bool(node.val))
        if node.op == "VAR": return int(env_bits[node.val] & 1)
        if node.op == "NOT": return 1 - self.eval_ast(node.left, env_bits)
        if node.op == "AND": return self.eval_ast(node.left, env_bits) & self.eval_ast(node.right, env_bits)
        if node.op == "OR":  return self.eval_ast(node.left, env_bits) | self.eval_ast(node.right, env_bits)
        if node.op == "XOR": return self.eval_ast(node.left, env_bits) ^ self.eval_ast(node.right, env_bits)
        raise ValueError(node.op)

    def verify_exhaustive(self, node: BoolNode, prog: List[BarrInstr], n_vars: int) -> int:
        checked = 0
        for mask in range(1 << n_vars):
            bits = [(mask >> i) & 1 for i in range(n_vars)]
            expected = self.eval_ast(node, bits)
            out_state = self.eval_prog(prog, bits)
            if expected:
                assert out_state == self.g_true, f"Mismatch at {bits}: got {out_state}, want {self.g_true}"
            else:
                assert out_state == 0, f"Mismatch at {bits}: got {out_state}, want 0"
            checked += 1
        return checked


# ---------------------------------------------------------------------------
# 3. Unmodified RV32I Binary Assembler & Absorber Inside I* Holonomy Envelope
# ---------------------------------------------------------------------------

def rv32_addi(rd: int, rs1: int, imm12: int) -> int:
    return ((imm12 & 0xFFF) << 20) | (rs1 << 15) | (0 << 12) | (rd << 7) | 0x13

def rv32_add(rd: int, rs1: int, rs2: int) -> int:
    return (0 << 25) | (rs2 << 20) | (rs1 << 15) | (0 << 12) | (rd << 7) | 0x33

def rv32_xor(rd: int, rs1: int, rs2: int) -> int:
    return (0 << 25) | (rs2 << 20) | (rs1 << 15) | (4 << 12) | (rd << 7) | 0x33

def rv32_lw(rd: int, rs1: int, imm12: int) -> int:
    return ((imm12 & 0xFFF) << 20) | (rs1 << 15) | (2 << 12) | (rd << 7) | 0x03

def rv32_sw(rs2: int, rs1: int, imm12: int) -> int:
    imm = imm12 & 0xFFF
    return (((imm >> 5) & 0x7F) << 25) | (rs2 << 20) | (rs1 << 15) | (2 << 12) | ((imm & 0x1F) << 7) | 0x23

def rv32_bne(rs1: int, rs2: int, offset_bytes: int) -> int:
    imm = offset_bytes & 0x1FFF
    b12 = (imm >> 12) & 1
    b11 = (imm >> 11) & 1
    b10_5 = (imm >> 5) & 0x3F
    b4_1 = (imm >> 1) & 0xF
    return (b12 << 31) | (b10_5 << 25) | (rs2 << 20) | (rs1 << 15) | (1 << 12) | (b4_1 << 8) | (b11 << 7) | 0x63

def rv32_ecall() -> int:
    return 0x00000073

def assemble_rv32_bytes(words: List[int]) -> bytes:
    return b"".join(struct.pack("<I", w) for w in words)

def build_unmodified_rv32_workload(swap_syscalls: bool = False, write_ro_page: bool = False) -> bytes:
    """
    Standard unmodified RV32I machine code (zero knowledge of I*!):
      - Reads 4 uint32 words from input buffer at addr 0x100 (page 1, RO)
      - Computes XOR-rotated checksum in x10 (a0)
      - Stores result to output buffer at addr 0x200 (page 2, RW) -- or 0x110 (RO!) if write_ro_page
      - Executes syscall sequence via ECALL (a7 = syscall id):
          Normal:  1 (AUTH_CHECK) -> 2 (PRIV_COMMIT) -> 3 (EXIT)
          Attack:  2 (PRIV_COMMIT) -> 1 (AUTH_CHECK) -> 3 (EXIT)  [same bitmask, wrong order!]
    """
    dst_addr = 0x110 if write_ro_page else 0x200
    sc_first = 2 if swap_syscalls else 1
    sc_second = 1 if swap_syscalls else 2

    prog = [
        rv32_addi(1, 0, 0x100),   # x1 = src ptr (0x100)
        rv32_addi(2, 0, 4),       # x2 = loop count = 4
        rv32_addi(10, 0, 0),      # x10 (a0) = checksum = 0
        # loop (PC = 12):
        rv32_lw(3, 1, 0),         # x3 = mem[x1]
        rv32_xor(10, 10, 3),      # x10 ^= x3
        rv32_add(10, 10, 3),      # x10 += x3
        rv32_addi(1, 1, 4),       # x1 += 4
        rv32_addi(2, 2, -1),      # x2 -= 1
        rv32_bne(2, 0, -20),      # if x2 != 0 goto loop (PC 12 = 32 - 20)
        # store result:
        rv32_addi(4, 0, dst_addr),# x4 = dst_addr
        rv32_sw(10, 4, 0),        # mem[x4] = x10
        # syscall 1:
        rv32_addi(17, 0, sc_first),
        rv32_ecall(),
        # syscall 2:
        rv32_addi(17, 0, sc_second),
        rv32_ecall(),
        # exit:
        rv32_addi(17, 0, 3),
        rv32_ecall(),
    ]
    return assemble_rv32_bytes(prog)


class IStarHolonomyEnvelope:
    """
    Sub-OS execution envelope wrapping unmodified RV32I binaries:
      - MMU access predicate compiled to exact I* Barrington straight-line code
      - Non-Abelian syscall holonomy register H in I* (initially 0 = IDENTITY)
      - Reversible I* undo log + transactional memory staging (zero-leak rollback)
      - Spinor ring monodromy check (-1 central element on kernel transition)
    """
    # Non-commuting syscall generators in I* (verified: [G_AUTH, G_COMMIT] != 0!)
    G_AUTH_CHECK  = 89   # Class-6 element a
    G_PRIV_COMMIT = 91   # Class-6 element b (so [a, b] = 88 != 0!)
    G_EXIT        = 20   # Distinct order-6 element

    def __init__(self, alu: IStarALU, compiler: BarringtonCompiler):
        self.alu = alu
        self.compiler = compiler

        # 5-variable MMU policy AST (depth = 3):
        #   v0: page_present
        #   v1: page_writable
        #   v2: is_write_access
        #   v3: is_kernel_ring
        #   v4: page_quarantined
        # Policy: present AND (page_writable OR !is_write_access OR is_kernel_ring) AND !page_quarantined
        v0, v1, v2, v3, v4 = [BoolNode("VAR", i) for i in range(5)]
        write_ok = BoolNode("OR", left=BoolNode("OR", left=v1, right=BoolNode("NOT", left=v2)), right=v3)
        self.mmu_ast = BoolNode("AND",
            left=BoolNode("AND", left=v0, right=write_ok),
            right=BoolNode("NOT", left=v4),
        )
        self.mmu_prog = compiler.compile(self.mmu_ast)
        self.mmu_truth_checked = compiler.verify_exhaustive(self.mmu_ast, self.mmu_prog, 5)

        # Page table: page_num -> (present, writable, quarantined)
        self.page_table = {
            0: (1, 0, 0),  # code (RO)
            1: (1, 0, 0),  # input buffer 0x100 (RO)
            2: (1, 1, 0),  # output buffer 0x200 (RW)
            3: (1, 1, 1),  # quarantined page 0x300
        }

        # Verify non-commutation of AUTH_CHECK and PRIV_COMMIT
        self.comm_residue = alu.comm(self.G_AUTH_CHECK, self.G_PRIV_COMMIT)
        assert self.comm_residue != 0, "Syscall generators must not commute!"

        # Expected legitimate end-of-sequence holonomy:
        # H = G_EXIT * G_PRIV_COMMIT * G_AUTH_CHECK (left-multiplying each syscall)
        self.expected_holonomy = alu.mul(
            self.G_EXIT, alu.mul(self.G_PRIV_COMMIT, self.G_AUTH_CHECK)
        )

    def _check_mmu(self, addr: int, is_write: int, is_kernel: int) -> int:
        page = addr >> 8
        present, writable, quarantined = self.page_table.get(page, (0, 0, 0))
        out = self.compiler.eval_prog(self.mmu_prog, [present, writable, is_write, is_kernel, quarantined])
        return 0 if out == self.compiler.g_true else spec.TRAP_POLICY_DENIED

    def run_binary(
        self,
        code_bytes: bytes,
        initial_mem: Dict[int, int],
        spoof_kernel_ring: bool = False,
        inject_trap_state: Optional[int] = None,
    ) -> dict:
        # Committed memory stays untouched until transaction commits!
        committed_mem = dict(initial_mem)
        staged_mem = dict(initial_mem)
        regs = [0] * 32
        pc = 0

        # I* Sub-OS control registers
        H = 0 if inject_trap_state is None else inject_trap_state
        ring_spinor = 0  # 0 = user (+1), 1 = kernel (-1)
        undo_log: List[int] = []  # sequence of applied I* left-multipliers for exact rollback
        trap_code = 0
        steps = 0
        syscalls_seen: List[int] = []

        def apply_holonomy(g: int) -> bool:
            nonlocal H, trap_code
            if self.alu.is_trap(H):
                trap_code = H
                return False
            nxt = self.alu.mul(g, H)
            if self.alu.is_trap(nxt):
                H = nxt
                trap_code = nxt
                return False
            H = nxt
            undo_log.append(g)
            return True

        def rollback():
            nonlocal H, staged_mem
            # Exact zero-copy algebraic unwinding of H via g^{-1} in reverse order!
            if not self.alu.is_trap(H):
                for g in reversed(undo_log):
                    H = self.alu.mul(self.alu.inv(g), H)
            staged_mem = dict(committed_mem)

        while pc < len(code_bytes) and steps < 500:
            if self.alu.is_trap(H):
                trap_code = H
                rollback()
                break
            word = struct.unpack_from("<I", code_bytes, pc)[0]
            opcode = word & 0x7F
            rd = (word >> 7) & 0x1F
            funct3 = (word >> 12) & 0x7
            rs1 = (word >> 15) & 0x1F
            rs2 = (word >> 20) & 0x1F
            steps += 1

            if opcode == 0x13:  # ADDI
                imm = word >> 20
                if imm & 0x800: imm -= 0x1000
                regs[rd] = (regs[rs1] + imm) & 0xFFFFFFFF
                pc += 4
            elif opcode == 0x33:  # ADD / XOR
                if funct3 == 0:
                    regs[rd] = (regs[rs1] + regs[rs2]) & 0xFFFFFFFF
                elif funct3 == 4:
                    regs[rd] = (regs[rs1] ^ regs[rs2]) & 0xFFFFFFFF
                pc += 4
            elif opcode == 0x03:  # LW
                imm = word >> 20
                if imm & 0x800: imm -= 0x1000
                addr = (regs[rs1] + imm) & 0xFFFFFFFF
                mmu_rc = self._check_mmu(addr, is_write=0, is_kernel=ring_spinor)
                if mmu_rc != 0:
                    trap_code = mmu_rc
                    rollback()
                    break
                regs[rd] = staged_mem.get(addr, 0) & 0xFFFFFFFF
                pc += 4
            elif opcode == 0x23:  # SW
                imm = (((word >> 25) & 0x7F) << 5) | ((word >> 7) & 0x1F)
                if imm & 0x800: imm -= 0x1000
                addr = (regs[rs1] + imm) & 0xFFFFFFFF
                mmu_rc = self._check_mmu(addr, is_write=1, is_kernel=ring_spinor)
                if mmu_rc != 0:
                    trap_code = mmu_rc
                    rollback()
                    break
                staged_mem[addr] = regs[rs2] & 0xFFFFFFFF
                pc += 4
            elif opcode == 0x63:  # BNE
                b12 = (word >> 31) & 1
                b10_5 = (word >> 25) & 0x3F
                b4_1 = (word >> 8) & 0xF
                b11 = (word >> 7) & 1
                imm = (b12 << 12) | (b11 << 11) | (b10_5 << 5) | (b4_1 << 1)
                if imm & 0x1000: imm -= 0x2000
                pc += imm if regs[rs1] != regs[rs2] else 4
            elif opcode == 0x73:  # ECALL
                sc = regs[17]
                syscalls_seen.append(sc)
                # Spinor ring entry flip: user (0) -> kernel (1) via central -1
                if not spoof_kernel_ring:
                    ring_spinor = self.alu.mul(1, ring_spinor)  # flip 0 -> 1
                if ring_spinor != 1:
                    trap_code = spec.TRAP_RING_VIOLATION
                    rollback()
                    break
                if sc == 1:
                    apply_holonomy(self.G_AUTH_CHECK)
                elif sc == 2:
                    apply_holonomy(self.G_PRIV_COMMIT)
                elif sc == 3:
                    apply_holonomy(self.G_EXIT)
                    # Final non-Abelian holonomy gate!
                    if H != self.expected_holonomy:
                        trap_code = spec.TRAP_HOLONOMY_MISMATCH
                        rollback()
                        break
                    # Commit transaction atomically
                    committed_mem = dict(staged_mem)
                    ring_spinor = self.alu.mul(1, ring_spinor)  # exit kernel: 1 -> 0
                    pc += 4
                    break
                else:
                    trap_code = spec.TRAP_POLICY_DENIED
                    rollback()
                    break
                ring_spinor = self.alu.mul(1, ring_spinor)  # return to user: 1 -> 0
                pc += 4
            else:
                trap_code = spec.TRAP_INVALID_STATE
                rollback()
                break
            regs[0] = 0

        return {
            "committed": trap_code == 0,
            "trap_code": trap_code,
            "trap_name": spec.TRAP_NAMES.get(trap_code, "OK"),
            "final_holonomy": H,
            "expected_holonomy": self.expected_holonomy,
            "result_a0": regs[10],
            "committed_out_word": committed_mem.get(0x200, 0),
            "syscalls_seen": syscalls_seen,
            "steps": steps,
            "undo_log_len": len(undo_log),
        }


def main():
    t0 = time.time()
    print("=== I* SUB-OS LOGIC PROTOTYPE & LEGACY RV32I ABSORPTION SUITE ===")
    alu = IStarALU()
    comp = BarringtonCompiler(alu, max_depth=5)
    env = IStarHolonomyEnvelope(alu, comp)

    print(f"Canonical I* Table SHA-256: {alu.table_sha256}")
    print(f"Barrington-compiled 5-var MMU policy: depth={env.mmu_ast.depth()}, "
          f"I* word length={len(env.mmu_prog)} ops, exhaustive truth-table verified={env.mmu_truth_checked}/32")

    # Also test depth guard refusal (honest boundary check!)
    depth6_refused = False
    try:
        n = BoolNode("VAR", 0)
        for i in range(6):
            n = BoolNode("AND", left=n, right=BoolNode("VAR", i + 1))
        comp.compile(n)
    except ValueError:
        depth6_refused = True
    print(f"Depth-guard refusal on depth-6 bulk circuit: {depth6_refused}")

    # Input buffer at 0x100: [0x11223344, 0x55667788, 0x99AABBCC, 0xDDEEFF01]
    buf = [0x11223344, 0x55667788, 0x99AABBCC, 0xDDEEFF01]
    init_mem = {0x100 + 4 * i: v for i, v in enumerate(buf)}
    # Reference checksum computed natively in Python
    ref_chk = 0
    for v in buf:
        ref_chk = ((ref_chk ^ v) + v) & 0xFFFFFFFF

    # 1. Legitimate unmodified RV32I binary
    r_ok = env.run_binary(build_unmodified_rv32_workload(False, False), init_mem)
    assert r_ok["committed"] and r_ok["committed_out_word"] == ref_chk and r_ok["final_holonomy"] == env.expected_holonomy

    # 2. Confused-deputy / Out-of-order syscall attack (same bitmask {1,2,3}, swapped order!)
    r_swap = env.run_binary(build_unmodified_rv32_workload(True, False), init_mem)
    assert (not r_swap["committed"]) and r_swap["trap_code"] == spec.TRAP_HOLONOMY_MISMATCH
    assert r_swap["committed_out_word"] == 0 and r_swap["final_holonomy"] == 0  # Rolled back to IDENTITY!

    # 3. MMU Write-to-ReadOnly Page attack (caught by Barrington-compiled I* MMU gate!)
    r_mmu = env.run_binary(build_unmodified_rv32_workload(False, True), init_mem)
    assert (not r_mmu["committed"]) and r_mmu["trap_code"] == spec.TRAP_POLICY_DENIED
    assert r_mmu["committed_out_word"] == 0

    # 4. User-to-Kernel Spinor Ring Spoof attack
    r_ring = env.run_binary(build_unmodified_rv32_workload(False, False), init_mem, spoof_kernel_ring=True)
    assert (not r_ring["committed"]) and r_ring["trap_code"] == spec.TRAP_RING_VIOLATION
    assert r_ring["committed_out_word"] == 0

    # 5. Out-of-band Trap Injection (state = 127 = TRAP_TAMPER)
    r_trap = env.run_binary(build_unmodified_rv32_workload(False, False), init_mem, inject_trap_state=spec.TRAP_TAMPER)
    assert (not r_trap["committed"]) and r_trap["trap_code"] == spec.TRAP_TAMPER

    # 6. Reversible Zero-Copy Rollback Stress Test (10,000 random I* transitions + exact inverse unwind)
    state = 42  # arbitrary initial I* register
    init_state = state
    ops_seq = []
    lcg = 20261209
    for _ in range(10_000):
        lcg = (lcg * 1664525 + 1013904223) & 0xFFFFFFFF
        g = lcg % 120
        state = alu.mul(g, state)
        ops_seq.append(g)
    for g in reversed(ops_seq):
        state = alu.mul(alu.inv(g), state)
    rollback_exact = (state == init_state)
    assert rollback_exact

    print(f"  [1] Legitimate RV32I binary      : committed={r_ok['committed']}, checksum=0x{r_ok['committed_out_word']:08x} (exact={r_ok['committed_out_word']==ref_chk}), H={r_ok['final_holonomy']}")
    print(f"  [2] Out-of-order syscall attack  : committed={r_swap['committed']}, trap={r_swap['trap_name']} ({r_swap['trap_code']}), rolled_back_H={r_swap['final_holonomy']}, leaked_mem=0x{r_swap['committed_out_word']:x}")
    print(f"  [3] Barrington MMU RO-write fault: committed={r_mmu['committed']}, trap={r_mmu['trap_name']} ({r_mmu['trap_code']}), leaked_mem=0x{r_mmu['committed_out_word']:x}")
    print(f"  [4] Spinor ring-spoof attack     : committed={r_ring['committed']}, trap={r_ring['trap_name']} ({r_ring['trap_code']}), leaked_mem=0x{r_ring['committed_out_word']:x}")
    print(f"  [5] Out-of-band trap injection   : committed={r_trap['committed']}, trap={r_trap['trap_name']} ({r_trap['trap_code']})")
    print(f"  [6] 10,000-op reversible unwind  : exact_restoration={rollback_exact}")

    receipt = sign_receipt({
        "schema": "istar.subos_prototype_verification.v1",
        "elapsed_ms": int(round((time.time() - t0) * 1000)),
        "table_sha256": alu.table_sha256,
        "barrington_mmu_policy": {
            "num_vars": 5,
            "ast_depth": env.mmu_ast.depth(),
            "compiled_istar_word_len": len(env.mmu_prog),
            "exhaustive_truth_cases_passed": env.mmu_truth_checked,
            "depth_guard_depth6_refused": depth6_refused,
        },
        "rv32_absorption_scenarios": {
            "legitimate_binary": r_ok,
            "confused_deputy_syscall_swap": r_swap,
            "mmu_ro_write_violation": r_mmu,
            "spinor_ring_spoof": r_ring,
            "oob_trap_injection": r_trap,
        },
        "reversible_10k_rollback_exact": rollback_exact,
        "all_gates_passed": True,
    })
    assert not contains_float(receipt)
    with open("istar_subos_receipt.json", "w") as f:
        json.dump(receipt, f, indent=2, sort_keys=True)
    print("SUB-OS PROTOTYPE RECEIPT SHA-256:", receipt["receipt_sha256"])


if __name__ == "__main__":
    main()
