"""su2_groups: Exact finite ADE subgroups Gamma subset SU(2) as unit quaternions.
Provides exact Hamilton multiplication, group closure verification, fundamental
domain projection, and left-invariant frame / Wigner harmonics on S^3 / Gamma.
"""
from __future__ import annotations
import math
from itertools import permutations, product
from typing import Tuple
import numpy as np

def qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product for quaternion arrays (..., 4) with convention (w, x, y, z)."""
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([
        aw*bw - ax*bx - ay*by - az*bz,
        aw*bx + ax*bw + ay*bz - az*by,
        aw*by - ax*bz + ay*bw + az*bx,
        aw*bz + ax*by - ay*bx + az*bw,
    ], axis=-1)

def qconj(q: np.ndarray) -> np.ndarray:
    out = q.copy()
    out[..., 1:] = -out[..., 1:]
    return out

def _even_perms4():
    base = (0, 1, 2, 3)
    res = []
    for p in permutations(base):
        inv = sum(1 for i in range(4) for j in range(i+1, 4) if p[i] > p[j])
        if inv % 2 == 0:
            res.append(p)
    return res

def _dedup_quats(arr: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    pts = []
    for q in arr:
        q = q / np.linalg.norm(q)
        if not any(np.linalg.norm(q - p) < tol for p in pts):
            pts.append(q)
    return np.array(pts, dtype=np.float64)

def generate_ade_group(family: str, index: int) -> np.ndarray:
    fam = family.upper()
    if fam == "A":
        p = index
        angles = 2.0 * math.pi * np.arange(p) / p
        G = np.zeros((p, 4), dtype=np.float64)
        G[:, 0] = np.cos(angles)
        G[:, 1] = np.sin(angles)
        return G
    if fam == "D":
        n = index
        angles = math.pi * np.arange(2 * n) / n
        G1 = np.zeros((2 * n, 4), dtype=np.float64)
        G1[:, 0] = np.cos(angles)
        G1[:, 1] = np.sin(angles)
        j_q = np.array([0.0, 0.0, 1.0, 0.0])
        G2 = qmul(j_q[None, :], G1)
        return np.vstack([G1, G2])
    if fam == "E":
        pts = []
        # 8 axis vertices
        for i in range(4):
            for s in (-1.0, 1.0):
                v = [0.0, 0.0, 0.0, 0.0]
                v[i] = s
                pts.append(v)
        # 16 half-integer vertices
        for signs in product((-0.5, 0.5), repeat=4):
            pts.append(list(signs))
        if index == 6:  # T*, |G| = 24
            return _dedup_quats(np.array(pts, dtype=np.float64))
        if index == 7:  # O*, |G| = 48
            s2 = 1.0 / math.sqrt(2.0)
            for i in range(4):
                for j in range(i + 1, 4):
                    for si in (-s2, s2):
                        for sj in (-s2, s2):
                            v = [0.0, 0.0, 0.0, 0.0]
                            v[i] = si
                            v[j] = sj
                            pts.append(v)
            return _dedup_quats(np.array(pts, dtype=np.float64))
        if index == 8:  # I*, |G| = 120 (600-cell)
            phi = 0.5 * (1.0 + math.sqrt(5.0))
            base_vals = (0.5 * phi, 0.5, 0.5 / phi, 0.0)
            evens = _even_perms4()
            for p in evens:
                for s0, s1, s2 in product((-1.0, 1.0), repeat=3):
                    raw = [s0 * base_vals[0], s1 * base_vals[1], s2 * base_vals[2], 0.0]
                    v = [raw[p[0]], raw[p[1]], raw[p[2]], raw[p[3]]]
                    pts.append(v)
            return _dedup_quats(np.array(pts, dtype=np.float64))
    raise ValueError(f"Unsupported ADE group ({family}, {index})")

def verify_group_closure(G: np.ndarray, tol: float = 1e-8) -> dict:
    n = len(G)
    # Check unit norm
    max_norm_err = float(np.max(np.abs(np.linalg.norm(G, axis=1) - 1.0)))
    # Check closure under multiplication
    prods = qmul(G[:, None, :], G[None, :, :]).reshape(-1, 4)
    # Nearest neighbor distance in G via dot product (since unit vectors)
    dots = prods @ G.T
    best_idx = np.argmax(dots, axis=1)
    max_closure_err = float(np.max(np.linalg.norm(prods - G[best_idx], axis=1)))
    # Check identity present
    id_err = float(np.min(np.linalg.norm(G - np.array([1.0, 0.0, 0.0, 0.0]), axis=1)))
    assert max_norm_err < tol and max_closure_err < tol and id_err < tol, (
        f"Group closure failed: norm={max_norm_err}, closure={max_closure_err}, id={id_err}"
    )
    return {
        "order": n,
        "max_norm_err": max_norm_err,
        "max_closure_err": max_closure_err,
        "closed": True,
    }

def left_invariant_frame(q: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Orthonormal left-invariant basis (E1, E2, E3) at q in S^3: E_a(q) = q * e_a."""
    e1 = np.array([0.0, 1.0, 0.0, 0.0])
    e2 = np.array([0.0, 0.0, 1.0, 0.0])
    e3 = np.array([0.0, 0.0, 0.0, 1.0])
    return qmul(q, e1), qmul(q, e2), qmul(q, e3)
