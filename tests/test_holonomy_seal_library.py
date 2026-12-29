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
