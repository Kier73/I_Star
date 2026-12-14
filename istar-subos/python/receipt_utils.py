"""receipt_utils: Strict zero-float (*_ppm / exact int / rational) canonical
SHA-256 receipt serializer compliant with V.I.P (vip_gpm.schemas) & VL-E audits.
"""
from __future__ import annotations
import hashlib
import json
import math
from fractions import Fraction
from typing import Any

PPM_SCALE = 1_000_000
ISTAR8_SEAL_TAG = "istar8_2i_u64"
ISTAR8_TABLE_SHA256 = "90e3d2062e8bed34f9b32c707e441c18a86d996e246a71238041dc9095a8183f"


def istar8_has_trap(holonomy8_u64: int) -> bool:
    w = int(holonomy8_u64) & 0xFFFFFFFFFFFFFFFF
    return (((w & 0x7F7F7F7F7F7F7F7F) + 0x0808080808080808) & 0x8080808080808080) != 0


def make_istar8_seal_descriptor(holonomy8_u64: int) -> dict:
    """Canonical zero-float descriptor for 8B packed (I*)^8 (istar8_2i_u64).

    Explicitly distinct from VLD Genomic-Algebra's 128B sl2_z32_lane8 seal.
    Encodes the 64-bit word as 16-char lowercase hex to stay JSON/JS safe (<2^53).
    """
    if isinstance(holonomy8_u64, bool) or not isinstance(holonomy8_u64, int):
        raise TypeError("holonomy8_u64 must be an int")
    w = holonomy8_u64 & 0xFFFFFFFFFFFFFFFF
    return {
        "seal_tag": ISTAR8_SEAL_TAG,
        "wire_bytes": 8,
        "lanes": 8,
        "group": "2I_subset_SU2",
        "identity_u64_hex": "0000000000000000",
        "trap_range": [120, 127],
        "holonomy8_hex": f"{w:016x}",
        "has_trap": istar8_has_trap(w),
        "table_sha256": ISTAR8_TABLE_SHA256,
        "contains_float": False,
    }

def contains_float(obj: Any) -> bool:
    if isinstance(obj, float):
        return True
    try:
        import numpy as np
        if isinstance(obj, np.floating):
            return True
    except ImportError:
        pass
    if isinstance(obj, dict):
        return any(contains_float(k) or contains_float(v) for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        return any(contains_float(v) for v in obj)
    return False

def to_ppm(val: float) -> int:
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"Non-finite value for to_ppm: {val!r}")
    return int(round(f * PPM_SCALE))

def frac_to_pair(f: Fraction) -> dict:
    return {"num": int(f.numerator), "den": int(f.denominator)}

def canonical_json(obj: Any) -> str:
    if contains_float(obj):
        raise AssertionError("Zero-float violation: float detected in signed receipt!")
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)

def sign_receipt(payload: dict) -> dict:
    body = {k: v for k, v in payload.items() if k != "receipt_sha256"}
    assert not contains_float(body), "Receipt body contains float!"
    digest = hashlib.sha256(canonical_json(body).encode("ascii")).hexdigest()
    out = dict(body)
    out["receipt_sha256"] = digest
    assert not contains_float(out)
    return out
