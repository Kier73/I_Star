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
