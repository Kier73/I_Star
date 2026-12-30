#!/usr/bin/env python3
"""Conformance & adversarial commutator tests for I_star (2I)^8 holonomy seal library."""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
PY_DIR = ROOT / "istar-subos" / "python"
if str(PY_DIR) not in sys.path:
    sys.path.insert(0, str(PY_DIR))

import holonomy_seal_library as hsl
import receipt_utils


class TestIStarHolonomySealLibrary(unittest.TestCase):
    def test_canonical_table_sha256_and_8lane_group_axioms(self):
        tbl = hsl.get_canonical_tables()
        self.assertEqual(tbl["table_sha256"], hsl.CANONICAL_TABLE_SHA256)

        g1 = hsl.derive_step_generator_u64(1, 0, 1001)
        g2 = hsl.derive_step_generator_u64(2, 7, 1002)
        g3 = hsl.derive_step_generator_u64(4, 19, 1003)

        # Associativity on 8 lanes
        self.assertEqual(
            hsl.istar8_mul(hsl.istar8_mul(g1, g2), g3),
            hsl.istar8_mul(g1, hsl.istar8_mul(g2, g3)),
        )
        # Exact inverse
        self.assertEqual(hsl.istar8_mul(g1, hsl.istar8_inv(g1)), hsl.ISTAR8_IDENTITY)
        self.assertEqual(hsl.istar8_mul(hsl.istar8_inv(g1), g1), hsl.ISTAR8_IDENTITY)
        # Non-Abelian commutator [g1, g2] != 1
        comm = hsl.istar8_comm(g1, g2)
        self.assertNotEqual(comm, hsl.ISTAR8_IDENTITY)
        self.assertNotEqual(hsl.istar8_mul(g1, g2), hsl.istar8_mul(g2, g1))

    def test_4step_chain_23_of_23_permutations_replays_drops_tampers_detected(self):
        steps = [
            {"op": 1, "param": 0, "step_tag": 1001},
            {"op": 2, "param": 7, "step_tag": 1002},
            {"op": 4, "param": 19, "step_tag": 1003},
            {"op": 7, "param": 42, "step_tag": 1004},
        ]
        res = hsl.run_istar_holonomy_seal_verifier({"steps": steps, "run_adversarial_audit": True})
        self.assertEqual(res["status"], "verified")
        self.assertIs(res["contains_float"], False)
        self.assertFalse(receipt_utils.contains_float(res))
        self.assertEqual(res["seal_tag"], "istar8_2i_u64")
        self.assertTrue(res["rollback_exact_identity"])
        self.assertTrue(res["matched"])
        self.assertEqual(res["trap_code"], 0)
        self.assertEqual(res["permutations_tested"], 23)
        self.assertEqual(res["permutations_detected"], 23)
        self.assertEqual(res["replays_detected"], 4)
        self.assertEqual(res["drops_detected"], 4)
        self.assertTrue(res["tamper_detected"])
        self.assertTrue(res["all_adversarial_attacks_detected"])

    def test_vgi_belnap_receipt_sidecar_is_bound_and_signed(self):
        receipt_sha256 = "a" * 64
        digest_lane = int(receipt_sha256[:8], 16)
        status = "CONFLICT"
        status_code = 3
        supports = True
        refutes = True
        stalled = ["peer-z"]
        steps = [
            {"op": 0, "param": digest_lane & 0x7FFFFFFF, "step_tag": int(supports)},
            {"op": 1, "param": (digest_lane ^ 1) & 0x7FFFFFFF, "step_tag": int(refutes)},
            {"op": 2, "param": (digest_lane ^ status_code) & 0x7FFFFFFF, "step_tag": status_code},
            {"op": 3, "param": (digest_lane ^ len(stalled)) & 0x7FFFFFFF, "step_tag": len(stalled)},
        ]
        payload = {
            "steps": steps,
            "run_adversarial_audit": True,
            "receipt_sha256": receipt_sha256,
            "belnap_status": status,
            "supports": supports,
            "refutes": refutes,
            "quarantined_peers": ["peer-x"],
            "stalled_neither_peers": stalled,
            "metric_decimal_lexemes": {
                "$.observation_ratio": "0.625",
                "$.total_elapsed_ms": "12.750",
            },
        }
        result = hsl.run_istar_holonomy_seal_verifier(payload)
        self.assertEqual(result["status"], "verified")
        self.assertEqual(result["source_receipt_sha256"], receipt_sha256)
        self.assertEqual(result["belnap_status"], status)
        self.assertTrue(result["supports"])
        self.assertTrue(result["refutes"])
        self.assertEqual(result["stalled_neither_peers"], stalled)
        self.assertEqual(result["metric_decimal_lexemes"]["$.total_elapsed_ms"], "12.750")
        self.assertEqual(len(result["receipt_sha256"]), 64)
        self.assertFalse(receipt_utils.contains_float(result))

    def test_vgi_belnap_sidecar_rejects_digest_or_state_tampering(self):
        receipt_sha256 = "a" * 64
        digest_lane = int(receipt_sha256[:8], 16)
        steps = [
            {"op": 0, "param": digest_lane & 0x7FFFFFFF, "step_tag": 1},
            {"op": 1, "param": (digest_lane ^ 1) & 0x7FFFFFFF, "step_tag": 1},
            {"op": 2, "param": (digest_lane ^ 3) & 0x7FFFFFFF, "step_tag": 3},
            {"op": 3, "param": digest_lane & 0x7FFFFFFF, "step_tag": 0},
        ]
        payload = {
            "steps": steps,
            "receipt_sha256": receipt_sha256,
            "belnap_status": "CONFLICT",
            "supports": True,
            "refutes": True,
            "quarantined_peers": ["peer-x"],
            "stalled_neither_peers": [],
            "metric_decimal_lexemes": {"$.ratio": "0.5"},
        }
        bad_digest = dict(payload, receipt_sha256="c" * 64)
        with self.assertRaisesRegex(ValueError, "does not bind"):
            hsl.run_istar_holonomy_seal_verifier(bad_digest)
        bad_state = dict(payload, belnap_status="TRUE")
        with self.assertRaisesRegex(ValueError, "disagrees"):
            hsl.run_istar_holonomy_seal_verifier(bad_state)

    def test_wrong_expected_holonomy_trips_trap_122_fail_closed(self):
        steps = [
            {"op": 1, "param": 0, "step_tag": 1001},
            {"op": 2, "param": 7, "step_tag": 1002},
        ]
        swapped = list(reversed(steps))
        expected_hex = hsl.seal_transformation_chain(steps)["holonomy_hex"]
        ver = hsl.verify_transformation_chain(swapped, expected_hex)
        self.assertFalse(ver["matched"])
        self.assertEqual(ver["trap_code"], hsl.TRAP_HOLONOMY_MISMATCH)
        self.assertEqual(ver["trap_name"], "TRAP_HOLONOMY_MISMATCH")
        self.assertNotEqual(ver["defect_holonomy_hex"], "0" * 16)

    def test_capability_manifest_valid_15_keys(self):
        cap_path = ROOT / "capabilities" / "istar.holonomy-seal-verifier.capability.json"
        self.assertTrue(cap_path.is_file())
        env = json.loads(cap_path.read_text(encoding="utf-8"))
        self.assertEqual(len(env.keys()), 15)
        self.assertEqual(env["schema"], "vl.capability-envelope.v1")
        self.assertFalse(receipt_utils.contains_float(env))
        for art in env["executable_artifacts"]:
            fp = ROOT / art["path"]
            self.assertTrue(fp.is_file())
            self.assertEqual(hashlib.sha256(fp.read_bytes()).hexdigest(), art["sha256"])


if __name__ == "__main__":
    unittest.main()
