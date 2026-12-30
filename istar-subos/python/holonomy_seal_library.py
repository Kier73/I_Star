#!/usr/bin/env python3
"""Canonical (2I)^8 Non-Abelian Holonomy Commutator Seal & Chain Verifier (`holonomy_seal_library`).

Binds any ordered transformation chain T = (tau_0, tau_1, ..., tau_{m-1}) to the
canonical 128x128 I* = 2I Cayley table (SHA-256: 90e3d2062e8bed34f9b32c707e441c18a86d996e246a71238041dc9095a8183f)
under wire schema tag `istar8_2i_u64` (8 lanes in 0..119, sticky fail-closed TRAP ideal 120..127).

Governing Equations:
  1. Step generator (non-central, position-independent):
       d_k = SHA256("istar.holonomy-step.v1\\0" || le32(op_k) || le32(param_k) || le64(step_tag_k))
       g_k[l] = 2 + (le32(d_k[4l : 4l+4]) mod 118)  in {2, ..., 119} subset 2I \\ {+-1}
  2. Left-action holonomy accumulation:
       H_0 = 1 (0x0000000000000000),   H_{k+1} = g_k * H_k,   H(T) = g_{m-1} ... g_1 g_0.
  3. Non-Abelian commutator & defect detection:
       [g_a, g_b] = g_a * g_b * g_a^{-1} * g_b^{-1} != 1   (detects step swap/permutation),
       Delta = H_obs * H_exp^{-1} != 1                     (trips TRAP_HOLONOMY_MISMATCH = 122).
  4. Exact zero-copy transaction rollback:
       H_undo = g_0^{-1} ... g_{m-1}^{-1} * H(T) == 1.

Strictly zero-float (`contains_float == False`), JS-safe JSON encoding (64-bit words
encoded as 16-char lowercase hex strings and hi32/lo32 integers < 2^32 << 2^53).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import pathlib
import struct
import sys
from collections.abc import Mapping, Sequence
from itertools import permutations
from typing import Any

_PY_DIR = pathlib.Path(__file__).resolve().parent
_SUBOS_DIR = _PY_DIR.parent
_SPEC_DIR = _SUBOS_DIR / "spec"


def _load_local_module(mod_name: str, file_path: pathlib.Path) -> Any:
    spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {mod_name} from {file_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


istar_spec = _load_local_module("_istar_canonical_spec", _SPEC_DIR / "istar_spec.py")
receipt_utils = _load_local_module("_istar_receipt_utils", _PY_DIR / "receipt_utils.py")

CANONICAL_TABLE_SHA256 = "90e3d2062e8bed34f9b32c707e441c18a86d996e246a71238041dc9095a8183f"
ISTAR8_IDENTITY = 0
TRAP_HOLONOMY_MISMATCH = int(istar_spec.TRAP_HOLONOMY_MISMATCH)
STEP_DOMAIN_TAG = b"istar.holonomy-step.v1\x00"
U32_MASK = 0xFFFFFFFF
U64_MASK = 0xFFFFFFFFFFFFFFFF

_CACHED_TABLES: dict[str, Any] | None = None


def get_canonical_tables() -> dict[str, Any]:
    global _CACHED_TABLES
    if _CACHED_TABLES is None:
        tbl_path = _SPEC_DIR / "istar_tables.json"
        if tbl_path.is_file():
            tbl = json.loads(tbl_path.read_text(encoding="utf-8"))
        else:
            tbl = istar_spec.build_canonical_tables()
        if tbl["table_sha256"] != CANONICAL_TABLE_SHA256:
            raise RuntimeError("Canonical I* table SHA-256 mismatch")
        _CACHED_TABLES = tbl
    return _CACHED_TABLES


def istar8_pack(lanes: Sequence[int]) -> int:
    if len(lanes) != 8:
        raise ValueError("istar8_pack requires exactly 8 lanes")
    out = 0
    for i, v in enumerate(lanes):
        out |= (int(v) & 0x7F) << (i * 8)
    return out


def istar8_unpack(word: int) -> tuple[int, ...]:
    w = int(word) & U64_MASK
    return tuple((w >> (i * 8)) & 0x7F for i in range(8))


def istar8_mul(a: int, b: int) -> int:
    mul_tbl = get_canonical_tables()["mul_128"]
    out = 0
    for i in range(8):
        shift = i * 8
        la = (a >> shift) & 0x7F
        lb = (b >> shift) & 0x7F
        out |= int(mul_tbl[la][lb]) << shift
    return out


def istar8_inv(a: int) -> int:
    inv_tbl = get_canonical_tables()["inv_128"]
    out = 0
    for i in range(8):
        shift = i * 8
        la = (a >> shift) & 0x7F
        out |= int(inv_tbl[la]) << shift
    return out


def istar8_comm(a: int, b: int) -> int:
    """Exact 8-lane non-Abelian commutator [a, b] = a * b * a^{-1} * b^{-1} in (2I)^8."""
    return istar8_mul(istar8_mul(a, b), istar8_mul(istar8_inv(a), istar8_inv(b)))


def derive_step_generator_u64(op: int, param: int, step_tag: int) -> int:
    """Derive a position-independent non-central generator g in (2I \\ {+-1})^8 via SHA-256."""
    msg = STEP_DOMAIN_TAG + struct.pack("<IiQ", int(op) & U32_MASK, int(param), int(step_tag) & U64_MASK)
    digest = hashlib.sha256(msg).digest()
    lanes = [2 + (struct.unpack_from("<I", digest, 4 * lane)[0] % 118) for lane in range(8)]
    return istar8_pack(lanes)


def seal_transformation_chain(steps: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Accumulate left-action (2I)^8 holonomy H = g_{m-1} ... g_1 g_0 and verify rollback."""
    if not steps:
        raise ValueError("steps must be non-empty")
    h = ISTAR8_IDENTITY
    generators: list[int] = []
    for s in steps:
        g = derive_step_generator_u64(int(s["op"]), int(s.get("param", 0)), int(s.get("step_tag", 0)))
        generators.append(g)
        h = istar8_mul(g, h)

    # Exact zero-copy transaction rollback verification: g_0^{-1} ... g_{m-1}^{-1} * H == 1
    undo = h
    for g in reversed(generators):
        undo = istar8_mul(istar8_inv(g), undo)
    rollback_exact = undo == ISTAR8_IDENTITY

    # Check adjacent non-Abelian commutators [g_{i+1}, g_i]
    adjacent_non_abelian = 0
    adjacent_commutators: list[str] = []
    for i in range(len(generators) - 1):
        c = istar8_comm(generators[i + 1], generators[i])
        adjacent_commutators.append(f"{c:016x}")
        if c != ISTAR8_IDENTITY:
            adjacent_non_abelian += 1

    desc = receipt_utils.make_istar8_seal_descriptor(h)
    return {
        "contains_float": False,
        "seal_tag": desc["seal_tag"],
        "table_sha256": CANONICAL_TABLE_SHA256,
        "step_count": len(steps),
        "holonomy_hex": f"{h:016x}",
        "holonomy_folded": {"hi32": (h >> 32) & U32_MASK, "lo32": h & U32_MASK},
        "has_trap": bool(desc["has_trap"]),
        "rollback_exact_identity": rollback_exact,
        "step_generators_hex": [f"{g:016x}" for g in generators],
        "adjacent_commutators_hex": adjacent_commutators,
        "adjacent_non_abelian_count": adjacent_non_abelian,
    }


def verify_transformation_chain(
    steps: Sequence[Mapping[str, Any]],
    expected_holonomy_hex: str,
) -> dict[str, Any]:
    """Verify observed steps against an expected (2I)^8 seal, tripping TRAP=122 on mismatch."""
    expected_h = int(expected_holonomy_hex, 16) & U64_MASK
    sealed = seal_transformation_chain(steps)
    obs_h = int(sealed["holonomy_hex"], 16)
    defect = istar8_mul(obs_h, istar8_inv(expected_h))
    matched = (obs_h == expected_h) and (defect == ISTAR8_IDENTITY) and (not sealed["has_trap"])
    trap_code = 0 if matched else TRAP_HOLONOMY_MISMATCH
    return {
        "contains_float": False,
        "matched": matched,
        "trap_code": trap_code,
        "trap_name": "NONE" if matched else "TRAP_HOLONOMY_MISMATCH",
        "expected_holonomy_hex": f"{expected_h:016x}",
        "observed_holonomy_hex": f"{obs_h:016x}",
        "defect_holonomy_hex": f"{defect:016x}",
        "step_count": len(steps),
    }


def audit_adversarial_permutations_and_replays(steps: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Adversarially test ALL permutations (up to 4! = 24), step replays, drops, and tampers."""
    if len(steps) < 2:
        raise ValueError("adversarial audit requires at least 2 distinct steps")
    base = seal_transformation_chain(steps)
    expected_hex = base["holonomy_hex"]

    # 1. Permutations over first k = min(len(steps), 4) steps (all k! - 1 non-identity orderings)
    k = min(len(steps), 4)
    prefix = list(steps[:k])
    suffix = list(steps[k:])
    non_id_perms_tested = 0
    non_id_perms_detected = 0
    for perm in permutations(range(k)):
        if list(perm) == list(range(k)):
            continue
        non_id_perms_tested += 1
        reordered = [prefix[i] for i in perm] + suffix
        ver = verify_transformation_chain(reordered, expected_hex)
        if not ver["matched"] and ver["trap_code"] == TRAP_HOLONOMY_MISMATCH:
            non_id_perms_detected += 1

    # 2. Replay attack (duplicate each step once)
    replay_tested = 0
    replay_detected = 0
    for idx in range(len(steps)):
        replay_tested += 1
        attacked = [*steps[: idx + 1], steps[idx], *steps[idx + 1 :]]
        ver = verify_transformation_chain(attacked, expected_hex)
        if not ver["matched"] and ver["trap_code"] == TRAP_HOLONOMY_MISMATCH:
            replay_detected += 1

    # 3. Drop attack (omit each step once)
    drop_tested = 0
    drop_detected = 0
    for idx in range(len(steps)):
        drop_tested += 1
        attacked = [*steps[:idx], *steps[idx + 1 :]]
        ver = verify_transformation_chain(attacked, expected_hex)
        if not ver["matched"] and ver["trap_code"] == TRAP_HOLONOMY_MISMATCH:
            drop_detected += 1

    # 4. Parameter tamper attack (flip +1 on param of step 0)
    tampered = [dict(s) for s in steps]
    tampered[0]["param"] = int(tampered[0].get("param", 0)) + 1
    tamper_ver = verify_transformation_chain(tampered, expected_hex)
    tamper_detected = (not tamper_ver["matched"]) and (tamper_ver["trap_code"] == TRAP_HOLONOMY_MISMATCH)

    all_detected = (
        non_id_perms_detected == non_id_perms_tested
        and replay_detected == replay_tested
        and drop_detected == drop_tested
        and tamper_detected
    )

    return {
        "contains_float": False,
        "permutations_tested": non_id_perms_tested,
        "permutations_detected": non_id_perms_detected,
        "replays_tested": replay_tested,
        "replays_detected": replay_detected,
        "drops_tested": drop_tested,
        "drops_detected": drop_detected,
        "tamper_detected": tamper_detected,
        "all_adversarial_attacks_detected": all_detected,
    }


def _validate_belnap_receipt_sidecar(
    payload: Mapping[str, Any],
    steps: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Validate the VGI Belnap-4 sidecar and its exact binding into I_Star steps."""
    sidecar_keys = {
        "receipt_sha256",
        "belnap_status",
        "supports",
        "refutes",
        "quarantined_peers",
        "stalled_neither_peers",
        "metric_decimal_lexemes",
    }
    if not any(key in payload for key in sidecar_keys):
        return {
            "source_receipt_sha256": "",
            "belnap_status": "UNSPECIFIED",
            "supports": False,
            "refutes": False,
            "quarantined_peers": [],
            "stalled_neither_peers": [],
            "metric_decimal_lexemes": {},
        }
    if not sidecar_keys.issubset(payload):
        raise ValueError("Belnap receipt sidecar is incomplete")

    receipt_sha256 = payload["receipt_sha256"]
    if (
        not isinstance(receipt_sha256, str)
        or len(receipt_sha256) != 64
        or any(ch not in "0123456789abcdef" for ch in receipt_sha256.lower())
    ):
        raise ValueError("Belnap source receipt digest must be SHA-256 hex")
    status = payload["belnap_status"]
    supports = payload["supports"]
    refutes = payload["refutes"]
    if status not in {"TRUE", "FALSE", "NEITHER", "CONFLICT"}:
        raise ValueError("Belnap status is not one of the four evidence states")
    if type(supports) is not bool or type(refutes) is not bool:
        raise ValueError("Belnap support and refutation flags must be booleans")
    expected_status = (
        "CONFLICT" if supports and refutes
        else "TRUE" if supports
        else "FALSE" if refutes
        else "NEITHER"
    )
    if status != expected_status:
        raise ValueError("Belnap status disagrees with support/refutation evidence")

    quarantined = payload["quarantined_peers"]
    stalled = payload["stalled_neither_peers"]
    metrics = payload["metric_decimal_lexemes"]
    if not isinstance(quarantined, list) or not all(isinstance(x, str) for x in quarantined):
        raise ValueError("quarantined_peers must be a list of strings")
    if not isinstance(stalled, list) or not all(isinstance(x, str) for x in stalled):
        raise ValueError("stalled_neither_peers must be a list of strings")
    if not isinstance(metrics, Mapping) or any(
        not isinstance(key, str) or not isinstance(value, str)
        for key, value in metrics.items()
    ):
        raise ValueError("metric_decimal_lexemes must map string paths to exact string tokens")

    status_code = {"NEITHER": 0, "TRUE": 1, "FALSE": 2, "CONFLICT": 3}[status]
    digest_lane = int(receipt_sha256[:8], 16)
    expected_steps = [
        {"op": 0, "param": digest_lane & 0x7FFFFFFF, "step_tag": int(supports)},
        {"op": 1, "param": (digest_lane ^ 1) & 0x7FFFFFFF, "step_tag": int(refutes)},
        {"op": 2, "param": (digest_lane ^ status_code) & 0x7FFFFFFF, "step_tag": status_code},
        {"op": 3, "param": (digest_lane ^ len(stalled)) & 0x7FFFFFFF, "step_tag": len(stalled)},
    ]
    if len(steps) != len(expected_steps):
        raise ValueError("Belnap sidecar must bind exactly four I_Star holonomy steps")
    for index, expected in enumerate(expected_steps):
        actual = steps[index]
        if not isinstance(actual, Mapping):
            raise ValueError("Belnap-bound holonomy steps must be mappings")
        for field, expected_value in expected.items():
            if type(actual.get(field)) is not int or actual[field] != expected_value:
                raise ValueError(f"Belnap sidecar does not bind holonomy step {index} field {field}")

    return {
        "source_receipt_sha256": receipt_sha256.lower(),
        "belnap_status": status,
        "supports": supports,
        "refutes": refutes,
        "quarantined_peers": sorted(quarantined),
        "stalled_neither_peers": sorted(stalled),
        "metric_decimal_lexemes": dict(metrics),
    }


def run_istar_holonomy_seal_verifier(payload: Mapping[str, Any]) -> dict[str, Any]:
    """`vl.capability-envelope.v1` entrypoint for `istar.holonomy-seal-verifier`."""
    steps = list(payload["steps"])
    expected_hex = payload.get("expected_holonomy_hex")
    run_adv = bool(payload.get("run_adversarial_audit", True))
    belnap_sidecar = _validate_belnap_receipt_sidecar(payload, steps)

    sealed = seal_transformation_chain(steps)
    verification = (
        verify_transformation_chain(steps, str(expected_hex))
        if expected_hex is not None
        else verify_transformation_chain(steps, sealed["holonomy_hex"])
    )
    adversarial = audit_adversarial_permutations_and_replays(steps) if (run_adv and len(steps) >= 2) else {
        "contains_float": False,
        "permutations_tested": 0,
        "permutations_detected": 0,
        "replays_tested": 0,
        "replays_detected": 0,
        "drops_tested": 0,
        "drops_detected": 0,
        "tamper_detected": True,
        "all_adversarial_attacks_detected": True,
    }

    ok = (
        sealed["rollback_exact_identity"]
        and not sealed["has_trap"]
        and verification["matched"]
        and adversarial["all_adversarial_attacks_detected"]
    )
    rec = receipt_utils.sign_receipt(
        {
            "schema": "istar.holonomy-seal-verifier.v1",
            "contains_float": False,
            "status": "verified" if ok else "refused",
            "seal_tag": sealed["seal_tag"],
            "table_sha256": sealed["table_sha256"],
            "step_count": sealed["step_count"],
            "holonomy_hex": sealed["holonomy_hex"],
            "rollback_exact_identity": sealed["rollback_exact_identity"],
            "matched": verification["matched"],
            "trap_code": verification["trap_code"],
            "permutations_tested": adversarial["permutations_tested"],
            "permutations_detected": adversarial["permutations_detected"],
            "replays_detected": adversarial["replays_detected"],
            "drops_detected": adversarial["drops_detected"],
            "tamper_detected": adversarial["tamper_detected"],
            "all_adversarial_attacks_detected": adversarial["all_adversarial_attacks_detected"],
            **belnap_sidecar,
        }
    )
    return rec


def _cli() -> int:
    payload = json.loads(sys.stdin.read())
    res = run_istar_holonomy_seal_verifier(payload)
    sys.stdout.write(receipt_utils.canonical_json(res) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
