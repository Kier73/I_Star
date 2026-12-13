"""s3_invariants: Zero-dependency exact spectral & topological invariant utility
for spherical 3-manifolds S^3 / Gamma (Gamma finite subgroup of SU(2)).

Parameterized uniformly by Klein invariant degrees (d1, d2):
- ("A", 1) : S^3             -> (2, 1),   |G| = 1
- ("A", p) : L(p, 1) = Z_p   -> (2, p),   |G| = p
- ("D", n) : D_n* (D_{n+2})  -> (4, 2n),  |G| = 4n   (n >= 2)
- ("E", 6) : T* (E_6)        -> (6, 8),   |G| = 24
- ("E", 7) : O* (E_7)        -> (8, 12),  |G| = 48
- ("E", 8) : I* (E_8, Poinc) -> (12, 20), |G| = 120
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Dict, List, Mapping, Tuple, Union

SpinLike = Union[int, Fraction, Tuple[int, int]]

HBAR_SI = 1.0545718176461565e-34  # J * s
C_SI = 299792458.0                # m / s
EV_SI = 1.602176634e-19           # J


def _to_two_s(spin: SpinLike) -> int:
    f = Fraction(*spin) if isinstance(spin, tuple) else Fraction(spin)
    two_s = f * 2
    if two_s.denominator != 1 or two_s < 0:
        raise ValueError(f"Spin must be a non-negative half-integer, got {spin!r}")
    return int(two_s)


@dataclass(frozen=True)
class S3SpaceForm:
    """Exact algebraic invariant kernel for S^3 / Gamma."""

    family: str
    index: int
    d1: int
    d2: int

    @classmethod
    def from_ade(cls, family: str, index: int) -> "S3SpaceForm":
        fam = family.upper()
        if fam == "A":
            if index < 1:
                raise ValueError("Cyclic order p must be >= 1.")
            return cls("A", index, 2, index)
        if fam == "D":
            if index < 2:
                raise ValueError("Binary dihedral index n (order 4n) must be >= 2.")
            return cls("D", index, 4, 2 * index)
        if fam == "E":
            degrees = {6: (6, 8), 7: (8, 12), 8: (12, 20)}
            if index not in degrees:
                raise ValueError("Exceptional index must be 6 (T*), 7 (O*), or 8 (I*).")
            return cls("E", index, *degrees[index])
        raise ValueError(f"Unknown ADE family {family!r}; expected 'A', 'D', or 'E'.")

    @classmethod
    def poincare(cls) -> "S3SpaceForm":
        return cls.from_ade("E", 8)

    @classmethod
    def sphere(cls) -> "S3SpaceForm":
        return cls.from_ade("A", 1)

    @classmethod
    def lens(cls, p: int) -> "S3SpaceForm":
        return cls.from_ade("A", p)

    @property
    def order(self) -> int:
        return (self.d1 * self.d2) // 2

    @property
    def coxeter(self) -> int:
        return self.d1 + self.d2 - 2

    @property
    def ade_rank(self) -> int:
        if self.family == "A":
            return self.index - 1
        return (self.index + 2) if self.family == "D" else self.index

    @property
    def ale_euler_char(self) -> int:
        return self.ade_rank + 1

    @property
    def contains_minus_one(self) -> bool:
        return (self.family in ("D", "E")) or (self.index % 2 == 0)

    def molien_coeffs(self, n_max: int) -> List[int]:
        """Exact O(n_max) coefficients c_n of P(t) = (1 + t^h) / ((1 - t^d1)(1 - t^d2))."""
        c = [0] * (n_max + 1)
        c[0] = 1
        if self.coxeter <= n_max:
            c[self.coxeter] += 1
        for d in (self.d1, self.d2):
            for n in range(d, n_max + 1):
                c[n] += c[n - d]
        return c

    def killing_counts(self) -> Tuple[int, int]:
        c = self.molien_coeffs(2)
        return c[1], c[2]

    def gorenstein_laurent(self) -> Tuple[Fraction, Fraction, Fraction]:
        """Exact (a_{-2}, a_0, a_2) of even function f(u) = e^{-u} P(e^{-u}) = a_{-2}/u^2 + a_0 + a_2*u^2 + ..."""
        d1, d2 = Fraction(self.d1), Fraction(self.d2)
        h = d1 + d2 - 2
        P = d1 * d2
        b2 = (d1**2 + d2**2) / 24
        b4 = (d1**4 + d2**4) / 1920 + (d1**2 * d2**2) / 576
        c2 = h**2 / 8 - b2
        c4 = h**4 / 384 - b4 - b2 * c2
        return Fraction(2) / P, Fraction(2) * c2 / P, Fraction(2) * c4 / P

    def casimir_energy(self, spin: SpinLike) -> Fraction:
        """Exact Casimir energy E_Cas(s) in units of (hbar * c / R) for any spin s >= 0."""
        two_s = _to_two_s(spin)
        a_m2, a_0, a_2 = self.gorenstein_laurent()
        if two_s == 0:
            return a_2
        s = Fraction(two_s, 2)
        u1_bulk = -Fraction(1, 2) * (s**4) * a_m2 - 4 * (s**2) * a_0 - 4 * a_2
        c = self.molien_coeffs(two_s - 1)
        u1_sub = sum(c[n] * (n + 1 - two_s) * (n + 1 - s) for n in range(two_s))
        sign = Fraction(1) if (two_s % 2 == 1) else Fraction(-1)
        return sign * Fraction(1, 2) * (u1_bulk + u1_sub)

    def eta_invariant(self, spin: SpinLike) -> Fraction:
        """Exact chiral spectral asymmetry eta_s(0) for any spin s >= 0."""
        two_s = _to_two_s(spin)
        if two_s == 0:
            return Fraction(0)
        s = Fraction(two_s, 2)
        a_m2, a_0, _ = self.gorenstein_laurent()
        u0_bulk = -Fraction(4, 3) * (s**3) * a_m2 - 4 * s * a_0
        c = self.molien_coeffs(two_s - 1)
        return u0_bulk + sum(c[n] * (two_s - 1 - n) for n in range(two_s))

    def chiral_casimir_diff(self, spin: SpinLike) -> Fraction:
        """Exact eta_s(-1) = (2R / hbar c)(E_Cas^+ - E_Cas^-)."""
        two_s = _to_two_s(spin)
        if two_s == 0:
            return Fraction(0)
        s = Fraction(two_s, 2)
        c = self.molien_coeffs(two_s - 1)
        return -sum(c[n] * (n + 1 - two_s) * (n + 1 - s) for n in range(two_s))

    def multiplet_casimir(self, field_content: Mapping[SpinLike, Union[int, Fraction]]) -> Fraction:
        return sum((Fraction(cnt) * self.casimir_energy(sp_k) for sp_k, cnt in field_content.items()), Fraction(0))

    def named_theory_casimir(self, theory: str) -> Fraction:
        presets = {
            "N4_SYM":   {0: 6,  (1, 2): 4,  1: 1},
            "N3_SUGRA": {(1, 2): 1, 1: 3, (3, 2): 3, 2: 1},
            "N4_SUGRA": {0: 2,  (1, 2): 4,  1: 6, (3, 2): 4, 2: 1},
            "N5_SUGRA": {0: 10, (1, 2): 11, 1: 10, (3, 2): 5, 2: 1},
            "N6_SUGRA": {0: 30, (1, 2): 26, 1: 16, (3, 2): 6, 2: 1},
            "N8_SUGRA": {0: 70, (1, 2): 56, 1: 28, (3, 2): 8, 2: 1},
            "SM":       {0: 4,  (1, 2): 45, 1: 12},
        }
        key = theory.upper()
        if key not in presets:
            raise ValueError(f"Unknown theory {theory!r}; choose from {sorted(presets)}")
        return self.multiplet_casimir(presets[key])

    def vasiliev_laurent_poles(self, sector: str = "bosonic") -> Dict[int, Fraction]:
        """Exact Laurent poles {-5, -3, -1, 0} of Type A Vasiliev F(e^{-alpha})."""
        G, E0 = Fraction(self.order), self.casimir_energy(0)
        if self.contains_minus_one:
            c3_b, c1_b = Fraction(self.ale_euler_char, 6), E0 - Fraction(7, 120) / G
            c3_s, c1_s = Fraction(1) / G, -Fraction(1, 8) / G
        else:
            p = Fraction(self.index)
            c3_b, c1_b = (p * p - 3) / (6 * p), E0 + Fraction(1, 240) / G
            c3_s, c1_s = Fraction(0), Fraction(0)
        bos = {-5: Fraction(6) / G, -3: c3_b, -1: c1_b, 0: Fraction(0)}
        susy = {-5: Fraction(0), -3: c3_s, -1: c1_s, 0: Fraction(0)}
        if sector == "bosonic": return bos
        if sector == "susy": return susy
        if sector == "fermionic": return {k: susy[k] - bos[k] for k in bos}
        raise ValueError("sector must be 'bosonic', 'fermionic', or 'susy'.")

    def spectrum(self, spin: SpinLike, m_max: int) -> List[Tuple[Fraction, int, int]]:
        """Exact (omega*R/c, mult_left, mult_right) for 0 <= m <= m_max."""
        two_s = _to_two_s(spin)
        s = Fraction(two_s, 2)
        c = self.molien_coeffs(m_max + two_s)
        return [
            (Fraction(m + 1) + s, c[m] * (m + 1 + two_s), c[m + two_s] * (m + 1) if two_s else 0)
            for m in range(m_max + 1)
            if (c[m] * (m + 1 + two_s)) or (two_s and c[m + two_s] * (m + 1))
        ]

    def chiral_gap_ratio(self, spin: SpinLike) -> Fraction:
        two_s = _to_two_s(spin)
        if two_s == 0:
            return Fraction(1)
        spec = self.spectrum(spin, self.d1 + self.d2 + two_s + 4)
        return next(w for w, _, mr in spec if mr > 0) / next(w for w, ml, _ in spec if ml > 0)

    def cavity_si(self, radius_m: float) -> Dict[str, float]:
        """Physical SI observables for curvature radius R = radius_m."""
        vol = 2.0 * (math.pi ** 2) * (radius_m ** 3) / self.order
        e_scale = HBAR_SI * C_SI / radius_m
        f_scale = C_SI / (2.0 * math.pi * radius_m)
        gap_em = float(self.chiral_gap_ratio(1))
        e_cas = float(self.casimir_energy(1)) * e_scale
        return {
            "radius_m": radius_m,
            "volume_m3": vol,
            "scalar_curvature_m2": 6.0 / (radius_m ** 2),
            "em_ground_freq_hz": 2.0 * f_scale,
            "em_opp_helicity_freq_hz": 2.0 * gap_em * f_scale,
            "em_chiral_gap_ratio": gap_em,
            "em_casimir_energy_j": e_cas,
            "em_casimir_energy_ev": e_cas / EV_SI,
            "em_casimir_pressure_pa": e_cas / (3.0 * vol),
        }

    def to_dict(self) -> Dict[str, object]:
        c12, c1 = self.killing_counts()
        return {
            "family": self.family,
            "index": self.index,
            "klein_degrees": [self.d1, self.d2],
            "order": self.order,
            "coxeter": self.coxeter,
            "ade_rank": self.ade_rank,
            "ale_euler_char": self.ale_euler_char,
            "contains_minus_one": self.contains_minus_one,
            "killing_counts": {"spinors": c12, "vectors": c1},
            "chiral_gap_em": str(self.chiral_gap_ratio(1)),
            "chiral_gap_dirac": str(self.chiral_gap_ratio((1, 2))),
            "eta_dirac_0": str(self.eta_invariant((1, 2))),
            "eta_curl_0": str(self.eta_invariant(1)),
            "casimir": {k: str(self.casimir_energy(sp_k)) for k, sp_k in
                        [("s0", 0), ("s1/2", (1, 2)), ("s1", 1), ("s3/2", (3, 2)), ("s2", 2)]},
            "theories": {t: str(self.named_theory_casimir(t)) for t in ("N4_SYM", "N5_SUGRA", "N6_SUGRA", "N8_SUGRA", "SM")},
            "vasiliev_poles": {sec: {k: str(v) for k, v in self.vasiliev_laurent_poles(sec).items()}
                               for sec in ("bosonic", "fermionic", "susy")},
        }


def invariants(family: str, index: int, radius_m: float | None = None) -> Dict[str, object]:
    """One-call functional entry point for external SDKs / RPC / JSON pipelines."""
    mfld = S3SpaceForm.from_ade(family, index)
    out = mfld.to_dict()
    if radius_m is not None:
        out["cavity_si"] = mfld.cavity_si(radius_m)
    return out
