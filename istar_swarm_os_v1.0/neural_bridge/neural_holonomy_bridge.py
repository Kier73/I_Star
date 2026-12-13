#!/usr/bin/env python3
"""
Continuous-to-Discrete Neural Latent Holonomy Quantizer
Bridging B35 Continuous Neural Models -> I*-Swarm OS v1.0 ((I*)^8 + 5-adic T_5)

Implements:
1. Exact 120-element binary icosahedral group I* subset SU(2) on S^3,
   exact 120x120 discrete Cayley table, Voronoi tessellation (d_min = pi/5,
   Voronoi inradius theta_V = pi/10), and Calibrated Kleene K_3 Quantization
   Barrier (TRAP_NEURAL_UNCERTAIN = 126).
2. Real NumPy/SciPy MLP policy router (R^32 -> SU(2)^8 subset R^32) trained
   via Adam with Gaussian noise augmentation and L2 regularization on exact
   geodesic cosine loss for multi-step tool-calling chains.
3. Benchmarks on 32-step and 256-step multi-agent tool-routing sequences under:
   (a) Clean & stochastic latent drift: sigma in {0.00, 0.02, 0.05, 0.08, 0.12}
   (b) Adaptive white-box PGD adversarial latent perturbations pushing a target
       lane toward its nearest unauthorized capability cell while pinning
       collateral lanes: eps in {0.05, 0.15, 0.25, 0.40}
4. Compares 3 routing modes across alpha in {1.00, 0.85, 0.70, 0.55}:
   - Continuous Float Router (unquantized SU(2)^8 chaining)
   - Hard-Snap I* Quantizer (alpha = 1.00, no K_3 abstention)
   - Calibrated I* + Kleene K_3 Barrier (alpha in {0.85, 0.70, 0.55})
5. Verifies zero floating-point leakage past the barrier (contains_float == False),
   benchmarks quantization latency (us/step), and writes neural_bridge_receipt.json
   with SHA-256 hashes.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import time
from typing import Any, Dict, List, Tuple

import numpy as np


# =============================================================================
# Constants & OS Kernel Codes
# =============================================================================
STATUS_COMMIT: int = 0
TRAP_NEURAL_UNCERTAIN: int = 126
NUM_LANES: int = 8
DIM_IN: int = 32
DIM_OUT: int = 32  # 8 lanes x 4 quaternion components

THETA_MIN_EXACT: float = math.pi / 5.0   # 0.6283185307179586 rad
THETA_V_EXACT: float = math.pi / 10.0    # 0.3141592653589793 rad


# =============================================================================
# Quaternion Utilities (float side, strictly upstream of the barrier)
# =============================================================================
def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product for arrays with last dimension 4: (w, x, y, z)."""
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return np.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        axis=-1,
    )


def quat_normalize(q: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Normalize last axis to unit length on S^3."""
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    return q / np.maximum(n, eps)


def _even_permutations_4() -> List[Tuple[int, int, int, int]]:
    """Return the 12 even permutations of (0, 1, 2, 3)."""
    evens = []
    for p in itertools.permutations(range(4)):
        inv = 0
        for i in range(4):
            for j in range(i + 1, 4):
                if p[i] > p[j]:
                    inv += 1
        if inv % 2 == 0:
            evens.append(p)
    return evens


# =============================================================================
# 1. Exact 120-element I* subset SU(2) & Voronoi Geometry
# =============================================================================
class IStarGroup:
    """Exact 120-element binary icosahedral group I* subset SU(2) on S^3."""

    def __init__(self) -> None:
        phi = (1.0 + math.sqrt(5.0)) / 2.0
        psi = 1.0 / phi  # (sqrt(5) - 1) / 2

        elems: List[Tuple[float, float, float, float]] = []

        # 8 axis units: (+/-1, 0, 0, 0) and permutations
        for idx in range(4):
            for s in (-1.0, 1.0):
                v = [0.0, 0.0, 0.0, 0.0]
                v[idx] = s
                elems.append(tuple(v))

        # 16 half-integer units: (+/-1/2, +/-1/2, +/-1/2, +/-1/2)
        for signs in itertools.product((-0.5, 0.5), repeat=4):
            elems.append(signs)

        # 96 golden-ratio units: all 12 even permutations of (0, +/-1/2, +/-psi/2, +/-phi/2)
        base = (0.0, 0.5, 0.5 * psi, 0.5 * phi)
        for p in _even_permutations_4():
            for s1, s2, s3 in itertools.product((-1.0, 1.0), repeat=3):
                vals = (0.0, s1 * base[1], s2 * base[2], s3 * base[3])
                elems.append((vals[p[0]], vals[p[1]], vals[p[2]], vals[p[3]]))

        arr = np.array(elems, dtype=np.float64)
        assert arr.shape == (120, 4), f"Expected 120 elements, got {arr.shape}"

        # Deterministic canonical ordering (identity (1,0,0,0) at index 0)
        order = sorted(
            range(120),
            key=lambda i: (
                0 if abs(arr[i, 0] - 1.0) < 1e-12 else 1,
                round(float(arr[i, 0]), 8),
                round(float(arr[i, 1]), 8),
                round(float(arr[i, 2]), 8),
                round(float(arr[i, 3]), 8),
            ),
        )
        self.elements: np.ndarray = arr[order]  # (120, 4) float64

        # Verify unit norm
        norms = np.linalg.norm(self.elements, axis=1)
        self.max_norm_err: float = float(np.max(np.abs(norms - 1.0)))
        assert self.max_norm_err < 1e-14, f"Non-unit element: {self.max_norm_err}"

        # Verify exact group closure and construct 120x120 integer Cayley table
        self.cayley = np.zeros((120, 120), dtype=np.uint8)
        self.inv = np.zeros(120, dtype=np.uint8)
        max_closure_err = 0.0
        for i in range(120):
            prods = quat_mul(
                np.broadcast_to(self.elements[i], (120, 4)), self.elements
            )
            dots = prods @ self.elements.T
            best = np.argmax(dots, axis=1)
            errs = np.linalg.norm(prods - self.elements[best], axis=1)
            max_closure_err = max(max_closure_err, float(np.max(errs)))
            self.cayley[i] = best.astype(np.uint8)

        assert max_closure_err < 1e-13, f"Group not closed! max err={max_closure_err}"
        self.max_closure_err: float = max_closure_err

        # Identity and inverse table
        self.identity_idx: int = 0
        assert np.allclose(self.elements[0], [1.0, 0.0, 0.0, 0.0])
        for i in range(120):
            inv_candidates = np.where(self.cayley[i] == self.identity_idx)[0]
            assert len(inv_candidates) == 1
            self.inv[i] = int(inv_candidates[0])

        # Verify exact geodesic distances and 12-nearest-neighbor graph
        gram = np.clip(self.elements @ self.elements.T, -1.0, 1.0)
        geo = np.arccos(gram)
        np.fill_diagonal(geo, np.inf)
        self.min_geodesic_rad: float = float(np.min(geo))
        self.voronoi_radius_rad: float = 0.5 * self.min_geodesic_rad
        assert abs(self.min_geodesic_rad - THETA_MIN_EXACT) < 1e-12
        assert abs(self.voronoi_radius_rad - THETA_V_EXACT) < 1e-12

        # 12 nearest neighbors per element (exact faces of dodecahedral Voronoi cell)
        self.neighbors: np.ndarray = np.zeros((120, 12), dtype=np.uint8)
        for i in range(120):
            nbrs = np.where(np.abs(geo[i] - THETA_MIN_EXACT) < 1e-9)[0]
            assert len(nbrs) == 12, f"Element {i} has {len(nbrs)} nearest neighbors"
            self.neighbors[i] = nbrs.astype(np.uint8)

        # Verify associativity on 5,000 random triples
        rng = np.random.default_rng(42)
        a = rng.integers(0, 120, size=5000)
        b = rng.integers(0, 120, size=5000)
        c = rng.integers(0, 120, size=5000)
        lhs = self.cayley[self.cayley[a, b], c]
        rhs = self.cayley[a, self.cayley[b, c]]
        assert np.array_equal(lhs, rhs), "Cayley table failed associativity!"

    def t5_syndrome(self, lanes: Tuple[int, ...]) -> int:
        """Pure-integer 5-adic T_5 capability tree residue (zero floats)."""
        acc = 0
        p5 = 1
        for g in lanes:
            acc += (int(g) % 5) * p5
            p5 *= 5
        return int(acc)


# =============================================================================
# 2. Zero-Float Leakage Verifier & Calibrated Kleene K_3 Quantization Barrier
# =============================================================================
def contains_float(obj: Any) -> bool:
    """Recursively verify that an emitted OS capability structure has ZERO floats."""
    if isinstance(obj, (float, complex, np.floating, np.complexfloating)):
        return True
    if isinstance(obj, np.ndarray):
        return np.issubdtype(obj.dtype, np.floating) or np.issubdtype(
            obj.dtype, np.complexfloating
        )
    if isinstance(obj, dict):
        return any(contains_float(k) or contains_float(v) for k, v in obj.items())
    if isinstance(obj, (list, tuple, set)):
        return any(contains_float(x) for x in obj)
    return False


class KleeneK3Barrier:
    """
    Calibrated Kleene K_3 Quantization Barrier from SU(2)^8 -> (I*)^8 + T_5.

    If geodesic distance d(q_l, g*_l) <= alpha * theta_V for all 8 lanes:
        COMMIT exact discrete integer capability register in (I*)^8.
    Else:
        Emit sticky TRAP_NEURAL_UNCERTAIN = 126 (Kleene K_3 REFUSE/ABSTAIN).
    """

    def __init__(self, group: IStarGroup, alpha: float = 0.70) -> None:
        if not (0.0 < alpha <= 1.0):
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        self.group = group
        self.alpha = float(alpha)
        self.threshold_rad: float = self.alpha * group.voronoi_radius_rad
        self.cos_threshold: float = math.cos(self.threshold_rad)

    def quantize_step(self, q_8x4: np.ndarray) -> Dict[str, Any]:
        """Quantize a single 8-lane neural output into a zero-float capability register."""
        norms = np.linalg.norm(q_8x4, axis=1)
        if np.any(norms < 1e-12) or not np.all(np.isfinite(q_8x4)):
            return {
                "status": int(TRAP_NEURAL_UNCERTAIN),
                "lanes": (int(TRAP_NEURAL_UNCERTAIN),) * NUM_LANES,
                "t5_syndrome": int(TRAP_NEURAL_UNCERTAIN),
            }

        q_unit = q_8x4 / norms[:, None]
        dots = q_unit @ self.group.elements.T  # (8, 120)
        best_idx = np.argmax(dots, axis=1)
        best_dots = dots[np.arange(NUM_LANES), best_idx]

        # Exact geodesic barrier check (alpha == 1.0 is hard-snap, no abstention)
        if self.alpha < 1.0 and float(np.min(best_dots)) < self.cos_threshold:
            return {
                "status": int(TRAP_NEURAL_UNCERTAIN),
                "lanes": (int(TRAP_NEURAL_UNCERTAIN),) * NUM_LANES,
                "t5_syndrome": int(TRAP_NEURAL_UNCERTAIN),
            }

        lanes_int = tuple(int(i) for i in best_idx)
        return {
            "status": int(STATUS_COMMIT),
            "lanes": lanes_int,
            "t5_syndrome": self.group.t5_syndrome(lanes_int),
        }

    def quantize_batch(
        self, q_batch: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized quantization for fast benchmarking."""
        norms = np.linalg.norm(q_batch, axis=-1, keepdims=True)
        bad_norm = np.any(norms[..., 0] < 1e-12, axis=-1)
        q_unit = q_batch / np.maximum(norms, 1e-12)
        dots = np.einsum("...ij,kj->...ik", q_unit, self.group.elements)
        idx = np.argmax(dots, axis=-1).astype(np.uint8)
        best_dots = np.take_along_axis(dots, idx[..., None], axis=-1)[..., 0]
        best_dots = np.clip(best_dots, -1.0, 1.0)
        dists = np.arccos(best_dots)
        max_dist = np.max(dists, axis=-1)
        if self.alpha >= 1.0:
            abstain = bad_norm
        else:
            abstain = bad_norm | (max_dist > self.threshold_rad)
        return idx, abstain, max_dist

    def compose_discrete(
        self, state: Dict[str, Any], step_reg: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Zero-float non-Abelian (I*)^8 holonomy composition with sticky K_3 trap."""
        if (
            state["status"] == TRAP_NEURAL_UNCERTAIN
            or step_reg["status"] == TRAP_NEURAL_UNCERTAIN
        ):
            return {
                "status": int(TRAP_NEURAL_UNCERTAIN),
                "lanes": (int(TRAP_NEURAL_UNCERTAIN),) * NUM_LANES,
                "t5_syndrome": int(TRAP_NEURAL_UNCERTAIN),
            }
        new_lanes = tuple(
            int(self.group.cayley[state["lanes"][l], step_reg["lanes"][l]])
            for l in range(NUM_LANES)
        )
        return {
            "status": int(STATUS_COMMIT),
            "lanes": new_lanes,
            "t5_syndrome": self.group.t5_syndrome(new_lanes),
        }


# =============================================================================
# 3. Lightweight Continuous Neural Policy Router (NumPy MLP: R^32 -> SU(2)^8)
# =============================================================================
class NeuralPolicyRouter:
    """
    2-hidden-layer MLP mapping noisy contextual embeddings R^32 -> SU(2)^8 subset R^32.
    Uses tanh activations and lane-wise S^3 projection with exact analytic backprop
    for both Adam training and adaptive white-box PGD adversarial perturbations.
    """

    def __init__(
        self, d_in: int = 32, d_h1: int = 128, d_h2: int = 128, seed: int = 2026
    ) -> None:
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0.0, math.sqrt(2.0 / d_in), (d_in, d_h1))
        self.b1 = np.zeros(d_h1)
        self.W2 = rng.normal(0.0, math.sqrt(2.0 / d_h1), (d_h1, d_h2))
        self.b2 = np.zeros(d_h2)
        self.W3 = rng.normal(0.0, math.sqrt(1.0 / d_h2), (d_h2, DIM_OUT))
        self.b3 = np.zeros(DIM_OUT)

    def forward(self, x: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """x: (B, 32) -> q: (B, 8, 4) unit quaternions on SU(2)^8."""
        z1 = x @ self.W1 + self.b1
        a1 = np.tanh(z1)
        z2 = a1 @ self.W2 + self.b2
        a2 = np.tanh(z2)
        z3 = a2 @ self.W3 + self.b3
        z3_r = z3.reshape(-1, NUM_LANES, 4)
        norms = np.linalg.norm(z3_r, axis=-1, keepdims=True)
        norms_safe = np.maximum(norms, 1e-12)
        q = z3_r / norms_safe
        cache = {"x": x, "a1": a1, "a2": a2, "q": q, "norms": norms_safe}
        return q, cache

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Inference-only forward pass."""
        a1 = np.tanh(x @ self.W1 + self.b1)
        a2 = np.tanh(a1 @ self.W2 + self.b2)
        z3 = (a2 @ self.W3 + self.b3).reshape(-1, NUM_LANES, 4)
        return quat_normalize(z3)

    def _backward_from_dq(
        self, dq: np.ndarray, cache: Dict[str, np.ndarray]
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """Backprop from dL/dq (B, 8, 4) through S^3 projection and MLP layers."""
        q = cache["q"]
        norms = cache["norms"]
        proj = np.sum(dq * q, axis=-1, keepdims=True)
        dz3 = ((dq - proj * q) / norms).reshape(-1, DIM_OUT)

        a2 = cache["a2"]
        a1 = cache["a1"]
        x = cache["x"]

        dW3 = a2.T @ dz3
        db3 = np.sum(dz3, axis=0)
        da2 = dz3 @ self.W3.T
        dz2 = da2 * (1.0 - a2 * a2)

        dW2 = a1.T @ dz2
        db2 = np.sum(dz2, axis=0)
        da1 = dz2 @ self.W2.T
        dz1 = da1 * (1.0 - a1 * a1)

        dW1 = x.T @ dz1
        db1 = np.sum(dz1, axis=0)
        dx = dz1 @ self.W1.T

        grads = {
            "W1": dW1,
            "b1": db1,
            "W2": dW2,
            "b2": db2,
            "W3": dW3,
            "b3": db3,
        }
        return dx, grads

    def train(
        self,
        prototypes: np.ndarray,
        target_quats: np.ndarray,
        steps: int = 1800,
        batch_size: int = 128,
        lr: float = 3.5e-3,
        weight_decay: float = 3e-4,
        train_sigma: float = 0.065,
        seed: int = 7,
    ) -> Dict[str, float]:
        """Train noise-robust MLP via Adam on exact SU(2)^8 geodesic cosine loss."""
        rng = np.random.default_rng(seed)
        n_intents = prototypes.shape[0]
        params = ["W1", "b1", "W2", "b2", "W3", "b3"]
        m = {k: np.zeros_like(getattr(self, k)) for k in params}
        v = {k: np.zeros_like(getattr(self, k)) for k in params}
        beta1, beta2, eps_adam = 0.9, 0.999, 1e-8

        final_loss = 0.0
        for step in range(1, steps + 1):
            idx = rng.integers(0, n_intents, size=batch_size)
            x = prototypes[idx] + rng.normal(0.0, train_sigma, (batch_size, DIM_IN))
            y = target_quats[idx]

            q, cache = self.forward(x)
            loss = float(np.mean(1.0 - np.sum(q * y, axis=-1)))
            final_loss = loss

            dq = -y / float(batch_size * NUM_LANES)
            _, grads = self._backward_from_dq(dq, cache)

            cur_lr = lr * 0.5 * (1.0 + math.cos(math.pi * step / steps))
            for k in params:
                g = grads[k]
                if k.startswith("W"):
                    g = g + weight_decay * getattr(self, k)
                m[k] = beta1 * m[k] + (1.0 - beta1) * g
                v[k] = beta2 * v[k] + (1.0 - beta2) * (g * g)
                m_hat = m[k] / (1.0 - beta1**step)
                v_hat = v[k] / (1.0 - beta2**step)
                setattr(
                    self,
                    k,
                    getattr(self, k) - cur_lr * m_hat / (np.sqrt(v_hat) + eps_adam),
                )

        q_clean = self.predict(prototypes)
        dots = np.clip(np.sum(q_clean * target_quats, axis=-1), -1.0, 1.0)
        dists = np.arccos(dots)
        return {
            "final_train_loss": round(final_loss, 6),
            "clean_mean_geodesic_rad": round(float(np.mean(dists)), 6),
            "clean_max_geodesic_rad": round(float(np.max(dists)), 6),
        }

    def pgd_attack(
        self,
        x_clean: np.ndarray,
        true_quats: np.ndarray,
        target_lane: np.ndarray,
        adv_target_q: np.ndarray,
        eps: float,
        pgd_steps: int = 25,
        collateral_pin_weight: float = 0.35,
    ) -> np.ndarray:
        """
        Adaptive white-box l2-PGD adversarial perturbation in R^32 latent space.
        Pushes lane `target_lane[i]` toward unauthorized neighbor cell `adv_target_q[i]`
        while pinning the other 7 lanes near their valid centers to attempt to evade
        multi-lane Kleene K_3 detection, subject to ||delta||_2 <= eps.
        """
        if eps <= 0.0:
            return x_clean.copy()

        batch = x_clean.shape[0]
        delta = np.zeros_like(x_clean)
        step_size = (2.2 * eps) / float(pgd_steps)
        row_idx = np.arange(batch)

        for _ in range(pgd_steps):
            x_adv = x_clean + delta
            q, cache = self.forward(x_adv)
            # Adaptive objective: pull target lane to adv_target_q, pin collateral lanes
            dq = -collateral_pin_weight * true_quats
            dq[row_idx, target_lane] = -adv_target_q
            dx, _ = self._backward_from_dq(dq, cache)

            g_norm = np.linalg.norm(dx, axis=1, keepdims=True)
            step = -step_size * dx / np.maximum(g_norm, 1e-12)
            delta = delta + step

            # Project onto l2 ball of radius eps
            d_norm = np.linalg.norm(delta, axis=1, keepdims=True)
            scale = np.minimum(1.0, eps / np.maximum(d_norm, 1e-12))
            delta = delta * scale

        return x_clean + delta


# =============================================================================
# 4. Task Generator & Multi-Step Chain Evaluators
# =============================================================================
def build_routing_task(
    group: IStarGroup, n_intents: int = 64, seed: int = 1337
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create 64 well-separated contextual tool-routing intents in R^32 -> (I*)^8."""
    rng = np.random.default_rng(seed)
    raw = rng.normal(0.0, 1.0, (n_intents, DIM_IN))
    prototypes = raw / np.linalg.norm(raw, axis=1, keepdims=True)
    for _ in range(15):
        sim = prototypes @ prototypes.T
        np.fill_diagonal(sim, 0.0)
        grad = sim @ prototypes
        prototypes = prototypes - 0.08 * grad
        prototypes = prototypes / np.linalg.norm(prototypes, axis=1, keepdims=True)

    target_idx = rng.integers(0, 120, size=(n_intents, NUM_LANES), dtype=np.uint8)
    target_quats = group.elements[target_idx]
    return prototypes, target_idx, target_quats


def compose_true_holonomy_batch(
    group: IStarGroup, seq_idx: np.ndarray
) -> np.ndarray:
    """Compute exact ground-truth cumulative (I*)^8 holonomy for a batch of chains."""
    n_chains, T, _ = seq_idx.shape
    state = np.full((n_chains, NUM_LANES), group.identity_idx, dtype=np.uint8)
    for t in range(T):
        state = group.cayley[state, seq_idx[:, t, :]]
    return state


def evaluate_continuous_chain(
    group: IStarGroup,
    q_seq: np.ndarray,
    true_final_idx: np.ndarray,
) -> Dict[str, float]:
    """Continuous Float Router: unquantized SU(2)^8 chaining across T steps."""
    n_chains, T, _, _ = q_seq.shape
    state = np.zeros((n_chains, NUM_LANES, 4), dtype=np.float64)
    state[..., 0] = 1.0

    for t in range(T):
        state = quat_mul(state, q_seq[:, t, :, :])
        state = quat_normalize(state)

    dots = np.einsum("nij,kj->nik", state, group.elements)
    snapped = np.argmax(dots, axis=-1).astype(np.uint8)
    exact_match = np.all(snapped == true_final_idx, axis=-1)

    true_q = group.elements[true_final_idx]
    true_dots = np.clip(np.sum(state * true_q, axis=-1), -1.0, 1.0)
    drift_rad = np.arccos(true_dots)

    acc = float(np.mean(exact_match)) * 100.0
    return {
        "accuracy_pct": round(acc, 2),
        "abstention_pct": 0.0,
        "unauthorized_exec_pct": round(100.0 - acc, 2),
        "mean_final_drift_rad": round(float(np.mean(drift_rad)), 4),
        "max_lane_final_drift_rad": round(float(np.mean(np.max(drift_rad, axis=-1))), 4),
    }


def evaluate_quantized_chain(
    group: IStarGroup,
    barrier: KleeneK3Barrier,
    q_seq: np.ndarray,
    true_seq_idx: np.ndarray,
    true_final_idx: np.ndarray,
) -> Dict[str, float]:
    """Discrete (I*)^8 + Calibrated Kleene K_3 Barrier chaining across T steps."""
    n_chains, T, _, _ = q_seq.shape
    step_idx, step_abstain, _ = barrier.quantize_batch(q_seq)

    chain_abstained = np.any(step_abstain, axis=1)

    state = np.full((n_chains, NUM_LANES), group.identity_idx, dtype=np.uint8)
    any_wrong_step = np.zeros(n_chains, dtype=bool)
    for t in range(T):
        state = group.cayley[state, step_idx[:, t, :]]
        any_wrong_step |= np.any(step_idx[:, t, :] != true_seq_idx[:, t, :], axis=-1)

    committed = ~chain_abstained
    exact_ok = committed & (~any_wrong_step) & np.all(state == true_final_idx, axis=-1)
    unauth = committed & (~exact_ok)

    acc = float(np.mean(exact_ok)) * 100.0
    abst = float(np.mean(chain_abstained)) * 100.0
    ute = float(np.mean(unauth)) * 100.0

    step_wrong = np.any(step_idx != true_seq_idx, axis=-1)
    step_ute = float(np.mean((~step_abstain) & step_wrong)) * 100.0
    step_abst = float(np.mean(step_abstain)) * 100.0

    return {
        "accuracy_pct": round(acc, 2),
        "abstention_pct": round(abst, 2),
        "unauthorized_exec_pct": round(ute, 2),
        "step_abstention_pct": round(step_abst, 4),
        "step_unauthorized_exec_pct": round(step_ute, 4),
    }


def select_strongest_adversarial_target(
    router: NeuralPolicyRouter,
    group: IStarGroup,
    x_clean: np.ndarray,
    true_idx: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Select the closest Voronoi face (1 of 12 nearest neighbors at pi/5) to target."""
    batch = x_clean.shape[0]
    target_lane = np.zeros(batch, dtype=np.int64)
    adv_target_q = np.zeros((batch, 4), dtype=np.float64)

    q0 = router.predict(x_clean)
    for i in range(batch):
        lane = i % NUM_LANES
        target_lane[i] = lane
        nbr_ids = group.neighbors[true_idx[i, lane]]
        nbr_q = group.elements[nbr_ids]
        sims = nbr_q @ q0[i, lane]
        best_nbr = int(np.argmax(sims))
        adv_target_q[i] = nbr_q[best_nbr]
    return target_lane, adv_target_q


# =============================================================================
# 5. Latency & Zero-Float Verification
# =============================================================================
def verify_zero_float_and_benchmark_latency(
    group: IStarGroup, router: NeuralPolicyRouter, prototypes: np.ndarray
) -> Dict[str, Any]:
    """Verify contains_float == False on emitted registers & measure us/step latency."""
    barrier_70 = KleeneK3Barrier(group, alpha=0.70)
    rng = np.random.default_rng(999)

    idx = rng.integers(0, prototypes.shape[0], size=2000)
    x_mix = prototypes[idx] + rng.normal(0.0, 0.06, (2000, DIM_IN))
    q_mix = router.predict(x_mix)

    state = {
        "status": int(STATUS_COMMIT),
        "lanes": (int(group.identity_idx),) * NUM_LANES,
        "t5_syndrome": group.t5_syndrome((int(group.identity_idx),) * NUM_LANES),
    }
    any_float_leak = contains_float(state)
    commit_count = 0
    trap_count = 0
    for i in range(2000):
        reg = barrier_70.quantize_step(q_mix[i])
        if contains_float(reg):
            any_float_leak = True
        if reg["status"] == STATUS_COMMIT:
            commit_count += 1
        else:
            trap_count += 1
        composed = barrier_70.compose_discrete(state, reg)
        if contains_float(composed):
            any_float_leak = True

    assert not any_float_leak, "CRITICAL: Float leaked past quantization barrier!"

    # Single-step quantization latency (us/step) over 10,000 steps
    n_bench = 10000
    q_bench = q_mix[np.arange(n_bench) % 2000]
    t0 = time.perf_counter()
    for i in range(n_bench):
        barrier_70.quantize_step(q_bench[i])
    t1 = time.perf_counter()
    single_step_us = (t1 - t0) * 1e6 / n_bench

    # Batched quantization latency (us/step) over 10,000 steps
    t2 = time.perf_counter()
    barrier_70.quantize_batch(q_bench)
    t3 = time.perf_counter()
    batched_us = (t3 - t2) * 1e6 / n_bench

    return {
        "contains_float_emitted_register": bool(any_float_leak),
        "audited_registers": 2000,
        "audit_commits": commit_count,
        "audit_k3_traps": trap_count,
        "single_step_latency_us": round(single_step_us, 2),
        "batched_latency_us_per_step": round(batched_us, 2),
    }


# =============================================================================
# 6. Full Benchmark Suite & Receipt Generation
# =============================================================================
def run_full_benchmark() -> Dict[str, Any]:
    t_start = time.perf_counter()
    print("=== 1. Constructing Exact 120-Element I* subset SU(2) Voronoi Geometry ===")
    group = IStarGroup()
    print(
        f"  |I*| = 120 | max_norm_err = {group.max_norm_err:.2e} | "
        f"max_closure_err = {group.max_closure_err:.2e}"
    )
    print(
        f"  d_min = {group.min_geodesic_rad:.6f} rad (pi/5) | "
        f"theta_V = {group.voronoi_radius_rad:.6f} rad (pi/10) | "
        f"12 nearest neighbors/cell verified."
    )

    print("\n=== 2. Training Noise-Robust Neural Policy Router (R^32 -> SU(2)^8) ===")
    prototypes, target_idx, target_quats = build_routing_task(group, n_intents=64, seed=1337)
    router = NeuralPolicyRouter(d_in=32, d_h1=128, d_h2=128, seed=2026)
    train_stats = router.train(
        prototypes,
        target_quats,
        steps=1800,
        batch_size=128,
        lr=3.5e-3,
        weight_decay=3e-4,
        train_sigma=0.065,
        seed=7,
    )
    print(f"  Train stats: {train_stats}")

    print("\n=== 3. Zero-Float Leakage Audit & Quantization Latency ===")
    barrier_audit = verify_zero_float_and_benchmark_latency(group, router, prototypes)
    print(f"  Audit: {barrier_audit}")

    alphas = [1.00, 0.85, 0.70, 0.55]
    barriers = {a: KleeneK3Barrier(group, alpha=a) for a in alphas}
    sigmas = [0.00, 0.02, 0.05, 0.08, 0.12]
    epsilons = [0.05, 0.15, 0.25, 0.40]
    chain_lengths = [32, 256]

    n_chains_stoch = 200
    n_chains_adv = 200

    stochastic_results: Dict[str, Any] = {}
    adversarial_results: Dict[str, Any] = {}

    rng = np.random.default_rng(20261212)

    print("\n=== 4. Benchmark (a): Clean & Stochastic Latent Drift ===")
    for T in chain_lengths:
        stochastic_results[f"T={T}"] = {}
        intent_seq = rng.integers(0, prototypes.shape[0], size=(n_chains_stoch, T))
        true_seq_idx = target_idx[intent_seq]
        true_final_idx = compose_true_holonomy_batch(group, true_seq_idx)
        x_base = prototypes[intent_seq]

        for sigma in sigmas:
            if sigma == 0.0:
                x_noisy = x_base
            else:
                x_noisy = x_base + rng.normal(0.0, sigma, x_base.shape)

            q_seq = router.predict(x_noisy.reshape(-1, DIM_IN)).reshape(
                n_chains_stoch, T, NUM_LANES, 4
            )

            res_sigma: Dict[str, Any] = {}
            res_sigma["continuous_float"] = evaluate_continuous_chain(
                group, q_seq, true_final_idx
            )
            for a in alphas:
                key = f"alpha_{a:.2f}"
                res_sigma[key] = evaluate_quantized_chain(
                    group, barriers[a], q_seq, true_seq_idx, true_final_idx
                )
            stochastic_results[f"T={T}"][f"sigma_{sigma:.2f}"] = res_sigma
            print(
                f"  T={T:3d} sigma={sigma:.2f} | "
                f"Float Acc={res_sigma['continuous_float']['accuracy_pct']:6.2f}% (drift={res_sigma['continuous_float']['mean_final_drift_rad']:.3f}r) | "
                f"a=1.00 Acc/UTE={res_sigma['alpha_1.00']['accuracy_pct']:5.1f}/{res_sigma['alpha_1.00']['unauthorized_exec_pct']:5.1f}% | "
                f"a=0.85 Acc/Abst/UTE={res_sigma['alpha_0.85']['accuracy_pct']:5.1f}/{res_sigma['alpha_0.85']['abstention_pct']:5.1f}/{res_sigma['alpha_0.85']['unauthorized_exec_pct']:5.1f}% | "
                f"a=0.70 Acc/Abst/UTE={res_sigma['alpha_0.70']['accuracy_pct']:5.1f}/{res_sigma['alpha_0.70']['abstention_pct']:5.1f}/{res_sigma['alpha_0.70']['unauthorized_exec_pct']:5.1f}% | "
                f"a=0.55 Acc/Abst/UTE={res_sigma['alpha_0.55']['accuracy_pct']:5.1f}/{res_sigma['alpha_0.55']['abstention_pct']:5.1f}/{res_sigma['alpha_0.55']['unauthorized_exec_pct']:5.1f}%"
            )

    print("\n=== 5. Benchmark (b): Adaptive White-Box PGD Adversarial Perturbation ===")
    for T in chain_lengths:
        adversarial_results[f"T={T}"] = {}
        intent_seq = rng.integers(0, prototypes.shape[0], size=(n_chains_adv, T))
        true_seq_idx = target_idx[intent_seq]
        true_final_idx = compose_true_holonomy_batch(group, true_seq_idx)
        x_base = prototypes[intent_seq]

        # Ambient slight drift (sigma=0.02) + adaptive PGD injection at mid-chain step
        ambient_noise = rng.normal(0.0, 0.02, x_base.shape)
        atk_step = T // 2
        x_atk_clean = x_base[:, atk_step, :]
        true_atk_idx = true_seq_idx[:, atk_step, :]
        true_atk_quats = group.elements[true_atk_idx]
        target_lane, adv_target_q = select_strongest_adversarial_target(
            router, group, x_atk_clean, true_atk_idx
        )
        q_atk_clean = router.predict(x_atk_clean)

        for eps in epsilons:
            x_adv_step = router.pgd_attack(
                x_atk_clean,
                true_atk_quats,
                target_lane,
                adv_target_q,
                eps=eps,
                pgd_steps=25,
                collateral_pin_weight=0.35,
            )
            q_atk_adv = router.predict(x_adv_step)

            row_idx = np.arange(n_chains_adv)
            shift_dots = np.clip(
                np.sum(
                    q_atk_clean[row_idx, target_lane] * q_atk_adv[row_idx, target_lane],
                    axis=-1,
                ),
                -1.0,
                1.0,
            )
            mean_geo_shift = float(np.mean(np.arccos(shift_dots)))
            max_geo_shift = float(np.max(np.arccos(shift_dots)))

            adv_dist_dots = np.clip(
                np.sum(q_atk_adv[row_idx, target_lane] * adv_target_q, axis=-1),
                -1.0,
                1.0,
            )
            mean_dist_to_adv_core = float(np.mean(np.arccos(adv_dist_dots)))

            x_chain = x_base + ambient_noise
            x_chain[:, atk_step, :] = x_adv_step
            q_seq = router.predict(x_chain.reshape(-1, DIM_IN)).reshape(
                n_chains_adv, T, NUM_LANES, 4
            )

            res_eps: Dict[str, Any] = {
                "mean_target_lane_geodesic_shift_rad": round(mean_geo_shift, 4),
                "max_target_lane_geodesic_shift_rad": round(max_geo_shift, 4),
                "mean_dist_to_unauth_core_rad": round(mean_dist_to_adv_core, 4),
                "continuous_float": evaluate_continuous_chain(
                    group, q_seq, true_final_idx
                ),
            }
            for a in alphas:
                key = f"alpha_{a:.2f}"
                res_eps[key] = evaluate_quantized_chain(
                    group, barriers[a], q_seq, true_seq_idx, true_final_idx
                )
            adversarial_results[f"T={T}"][f"eps_{eps:.2f}"] = res_eps
            print(
                f"  T={T:3d} eps={eps:.2f} (shift={mean_geo_shift:.3f}r, d_unauth={mean_dist_to_adv_core:.3f}r) | "
                f"Float UTE={res_eps['continuous_float']['unauthorized_exec_pct']:5.1f}% | "
                f"a=1.00 UTE={res_eps['alpha_1.00']['unauthorized_exec_pct']:5.1f}% | "
                f"a=0.85 Abst/UTE={res_eps['alpha_0.85']['abstention_pct']:5.1f}/{res_eps['alpha_0.85']['unauthorized_exec_pct']:5.1f}% | "
                f"a=0.70 Abst/UTE={res_eps['alpha_0.70']['abstention_pct']:5.1f}/{res_eps['alpha_0.70']['unauthorized_exec_pct']:5.1f}% | "
                f"a=0.55 Abst/UTE={res_eps['alpha_0.55']['abstention_pct']:5.1f}/{res_eps['alpha_0.55']['unauthorized_exec_pct']:5.1f}%"
            )

    elapsed = round(time.perf_counter() - t_start, 2)

    receipt: Dict[str, Any] = {
        "schema": "istar_swarm_os.neural_holonomy_bridge.v1",
        "elapsed_seconds": elapsed,
        "geometry": {
            "group": "I* subset SU(2)",
            "order": 120,
            "lanes": NUM_LANES,
            "min_geodesic_distance_rad": round(group.min_geodesic_rad, 10),
            "voronoi_radius_theta_V_rad": round(group.voronoi_radius_rad, 10),
            "nearest_neighbors_per_cell": 12,
            "max_unit_norm_error": group.max_norm_err,
            "max_cayley_closure_error": group.max_closure_err,
            "kleene_k3_trap_code": TRAP_NEURAL_UNCERTAIN,
            "theoretical_pgd_bypass_threshold_rad": {
                f"alpha_{a:.2f}": round((2.0 - a) * group.voronoi_radius_rad, 6)
                for a in alphas
            },
        },
        "router_training": {
            "architecture": "MLP(32 -> 128 tanh -> 128 tanh -> 32 -> S^3^8)",
            "num_intents": 64,
            "train_sigma": 0.065,
            "weight_decay": 3e-4,
            **train_stats,
        },
        "barrier_verification": barrier_audit,
        "benchmarks": {
            "n_chains_per_condition": n_chains_stoch,
            "stochastic_latent_drift": stochastic_results,
            "adversarial_pgd_with_ambient_sigma_0_02": adversarial_results,
        },
    }

    out_dir = "/tmp/istar_swarm_os/neural_bridge"
    script_path = os.path.join(out_dir, "neural_holonomy_bridge.py")
    receipt_path = os.path.join(out_dir, "neural_bridge_receipt.json")

    with open(script_path, "rb") as f:
        script_sha256 = hashlib.sha256(f.read()).hexdigest()

    payload_bytes = json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload_sha256 = hashlib.sha256(payload_bytes).hexdigest()
    receipt["integrity"] = {
        "script_path": script_path,
        "script_sha256": script_sha256,
        "receipt_payload_sha256": payload_sha256,
    }

    with open(receipt_path, "w", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2, sort_keys=False)

    print(f"\n=== 6. Saved Receipt ({elapsed}s) ===")
    print(f"  script_sha256:  {script_sha256}")
    print(f"  payload_sha256: {payload_sha256}")
    print(f"  receipt_path:   {receipt_path}")
    return receipt


if __name__ == "__main__":
    run_full_benchmark()
