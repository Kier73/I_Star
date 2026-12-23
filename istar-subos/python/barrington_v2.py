#!/usr/bin/env python3
"""barrington_v2.py — Optimizing I* Barrington Compiler v0.2 (Gate 2.2)."""
from __future__ import annotations
import json, os, sys, time
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "spec"))

from istar_subos import IStarALU, BoolNode, BarrInstr
from receipt_utils import sign_receipt, contains_float


class OptimizingBarringtonV2:
    def __init__(self, alu: IStarALU, max_depth: Optional[int] = None):
        self.alu = alu
        self.max_depth = max_depth
        self.g_true = alu.barr["g_true"]
        self.u_a = alu.barr["u_a"]
        self.u_b = alu.barr["u_b"]
        self._memo: Dict[BoolNode, List[BarrInstr]] = {}

    def _conjugate(self, prog: List[BarrInstr], u: int) -> List[BarrInstr]:
        return [(v, self.alu.conj(u, g0), self.alu.conj(u, g1)) for v, g0, g1 in prog]

    def _invert(self, prog: List[BarrInstr]) -> List[BarrInstr]:
        return [(v, self.alu.inv(g0), self.alu.inv(g1)) for v, g0, g1 in reversed(prog)]

    def _coalesce(self, prog: List[BarrInstr]) -> List[BarrInstr]:
        cur = list(prog)
        while True:
            out: List[BarrInstr] = []
            changed = False
            for v, g0, g1 in cur:
                if g0 == 0 and g1 == 0:
                    changed = True; continue
                if g0 == g1 and v != -1:
                    v = -1; changed = True
                if out and out[-1][0] == v:
                    pv, pg0, pg1 = out[-1]
                    ng0, ng1 = self.alu.mul(pg0, g0), self.alu.mul(pg1, g1)
                    changed = True
                    if ng0 == 0 and ng1 == 0: out.pop()
                    else: out[-1] = (-1 if ng0 == ng1 else v, ng0, ng1)
                elif out and out[-1][0] == -1 and v >= 0 and out[-1][1] == 1:
                    out[-1] = (v, self.alu.mul(1, g0), self.alu.mul(1, g1))
                    changed = True
                else:
                    out.append((v, g0, g1))
            if not changed:
                return out
            cur = out

    def _compile_norm(self, node: BoolNode) -> List[BarrInstr]:
        if node in self._memo:
            return self._memo[node]
        if node.op == "CONST":
            res = [(-1, self.g_true, self.g_true)] if node.val else []
        elif node.op == "VAR":
            res = [(int(node.val), 0, self.g_true)]
        elif node.op == "NOT":
            res = self._coalesce(self._invert(self._compile_norm(node.left)) + [(-1, self.g_true, self.g_true)])
        elif node.op == "AND":
            A = self._conjugate(self._compile_norm(node.left), self.u_a)
            B = self._conjugate(self._compile_norm(node.right), self.u_b)
            res = self._coalesce(A + B + self._invert(A) + self._invert(B))
        elif node.op == "OR":
            res = self._compile_norm(BoolNode("NOT", left=BoolNode("AND",
                left=BoolNode("NOT", left=node.left), right=BoolNode("NOT", left=node.right))))
        elif node.op == "XOR":
            res = self._compile_norm(BoolNode("OR",
                left=BoolNode("AND", left=node.left, right=BoolNode("NOT", left=node.right)),
                right=BoolNode("AND", left=BoolNode("NOT", left=node.left), right=node.right)))
        else:
            raise ValueError(node.op)
        self._memo[node] = res
        return res

    def compile_hybrid(self, root: BoolNode, n_base_vars: int) -> dict:
        absorbed: List[Tuple[int, BoolNode]] = []
        next_wire = n_base_vars
        def rewrite(node: BoolNode, rem_depth: int) -> BoolNode:
            nonlocal next_wire
            if node.op in ("CONST", "VAR"): return node
            if node.op == "NOT": return BoolNode("NOT", left=rewrite(node.left, rem_depth))
            if rem_depth <= 0:
                wid = next_wire; next_wire += 1
                absorbed.append((wid, node))
                return BoolNode("VAR", wid)
            return BoolNode(node.op, left=rewrite(node.left, rem_depth - 1), right=rewrite(node.right, rem_depth - 1))
        if self.max_depth is None or root.depth() <= self.max_depth:
            shrunk = root
        else:
            shrunk = rewrite(root, self.max_depth)
        prog = self._compile_norm(shrunk)
        return {
            "orig_depth": root.depth(), "istar_depth": shrunk.depth(),
            "n_base_vars": n_base_vars, "n_absorbed_wires": len(absorbed),
            "absorbed_subtrees": absorbed, "istar_prog": prog, "word_len": len(prog),
        }

    def eval_ast(self, node: BoolNode, env: List[int]) -> int:
        if node.op == "CONST": return int(bool(node.val))
        if node.op == "VAR":   return int(env[node.val] & 1)
        if node.op == "NOT":   return 1 - self.eval_ast(node.left, env)
        if node.op == "AND":   return self.eval_ast(node.left, env) & self.eval_ast(node.right, env)
        if node.op == "OR":    return self.eval_ast(node.left, env) | self.eval_ast(node.right, env)
        if node.op == "XOR":   return self.eval_ast(node.left, env) ^ self.eval_ast(node.right, env)
        raise ValueError(node.op)

    def eval_hybrid(self, plan: dict, base_bits: List[int]) -> int:
        ext_bits = list(base_bits)
        for wid, sub in plan["absorbed_subtrees"]:
            assert wid == len(ext_bits)
            ext_bits.append(self.eval_ast(sub, base_bits))
        acc = 0
        for v, g0, g1 in plan["istar_prog"]:
            acc = self.alu.mul(acc, g0 if v < 0 else (g1 if (ext_bits[v] & 1) else g0))
        return acc


def main():
    t0 = time.time()
    alu = IStarALU()
    v = [BoolNode("VAR", i) for i in range(10)]
    policies = [
        ("mmu_5var", BoolNode("AND", left=BoolNode("AND", left=v[0],
            right=BoolNode("OR", left=BoolNode("OR", left=v[1], right=BoolNode("NOT", left=v[2])), right=v[3])),
            right=BoolNode("NOT", left=v[4])), 5, 4),
        ("posix_cap_8var", BoolNode("AND", left=BoolNode("AND",
            left=BoolNode("OR", left=v[0], right=BoolNode("AND", left=v[1], right=BoolNode("NOT", left=v[2]))),
            right=BoolNode("AND", left=BoolNode("OR", left=v[3], right=v[4]), right=BoolNode("NOT", left=v[5]))),
            right=BoolNode("OR", left=BoolNode("NOT", left=v[6]), right=v[7])), 8, 4),
        ("ipc_multiring_10var_hybrid", BoolNode("AND",
            left=BoolNode("AND", left=BoolNode("OR", left=BoolNode("XOR", left=v[0], right=v[1]),
                right=BoolNode("AND", left=v[2], right=v[3])), right=BoolNode("OR", left=v[4], right=BoolNode("NOT", left=v[5]))),
            right=BoolNode("AND", left=BoolNode("OR", left=v[6], right=BoolNode("AND", left=v[7], right=BoolNode("NOT", left=v[8]))),
                right=BoolNode("NOT", left=v[9]))), 10, 3),
    ]
    results = []
    for name, ast, nv, md in policies:
        comp = OptimizingBarringtonV2(alu, max_depth=md)
        plan = comp.compile_hybrid(ast, nv)
        for mask in range(1 << nv):
            bits = [(mask >> i) & 1 for i in range(nv)]
            assert comp.eval_hybrid(plan, bits) == (comp.g_true if comp.eval_ast(ast, bits) else 0)
        results.append({
            "policy": name, "n_vars": nv, "orig_depth": plan["orig_depth"],
            "istar_depth": plan["istar_depth"], "n_absorbed_z2_wires": plan["n_absorbed_wires"],
            "istar_word_len": plan["word_len"], "exhaustive_truth_cases_passed": 1 << nv,
        })
    rec = sign_receipt({
        "schema": "istar.gate22_barrington_v2.v1",
        "elapsed_ms": int(round((time.time() - t0) * 1000)),
        "canonical_table_sha256": alu.table_sha256,
        "policies": results,
        "all_exhaustive_passed": True,
    })
    assert not contains_float(rec)
    out_p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "receipts", "gate22_barrington_v2_receipt.json")
    with open(out_p, "w") as f:
        json.dump(rec, f, indent=2, sort_keys=True)
    print("GATE22_OK sha256=" + rec["receipt_sha256"])

if __name__ == "__main__":
    main()
