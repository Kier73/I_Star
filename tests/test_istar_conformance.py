#!/usr/bin/env python3
"""Zero-dependency conformance & cryptographic audit tests for I_Star."""
import hashlib
import json
import pathlib
import re
import subprocess
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
SUBOS = ROOT / "istar-subos"


def has_raw_float_token(raw_text: str) -> bool:
    in_str = esc = False
    i, n = 0, len(raw_text)
    while i < n:
        ch = raw_text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            i += 1
            continue
        if ch == "-" or ("0" <= ch <= "9"):
            j = i
            while j < n and raw_text[j] in "0123456789eE.+-":
                j += 1
            tok = raw_text[i:j]
            if "." in tok or "e" in tok or "E" in tok:
                return True
            i = j
            continue
        i += 1
    return False


class TestIStarConformance(unittest.TestCase):
    def test_standalone_zero_import_auditor(self):
        auditor = SUBOS / "audit_istar.py"
        self.assertTrue(auditor.exists())
        res = subprocess.run(
            [sys.executable, str(auditor)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, msg=f"audit_istar.py failed: {res.stdout} {res.stderr}")
        self.assertIn("ALL AUDITS PASSED", res.stdout)

    def test_canonical_istar_spec_regeneration(self):
        sys.path.insert(0, str(SUBOS / "spec"))
        import istar_spec  # noqa: E402
        tbl = istar_spec.build_canonical_tables() if hasattr(istar_spec, "build_canonical_tables") else None
        ref = json.loads((SUBOS / "spec" / "istar_tables.json").read_text(encoding="utf-8"))
        self.assertEqual(
            ref["table_sha256"],
            "90e3d2062e8bed34f9b32c707e441c18a86d996e246a71238041dc9095a8183f",
        )
        if tbl is not None:
            self.assertEqual(tbl["table_sha256"], ref["table_sha256"])

    def test_master_receipts_archive_sha256_integrity(self):
        masters = [
            "istar_v09_master_receipt.json",
            "istar_mesh_v1.0_master_receipt.json",
            "istar_swarm_os_v1.0_master_receipt.json",
        ]
        for mf_name in masters:
            mf = ROOT / mf_name
            data = json.loads(mf.read_text(encoding="utf-8"))
            arch = ROOT / data["archive"]
            self.assertTrue(arch.exists(), msg=f"Missing archive {arch.name}")
            self.assertEqual(arch.stat().st_size, data["archive_bytes"])
            actual_sha = hashlib.sha256(arch.read_bytes()).hexdigest()
            self.assertEqual(actual_sha, data["archive_sha256"], msg=f"Archive SHA mismatch: {arch.name}")
            # Verify surfaced source files (excluding skipped ELF .o artifacts)
            for rel, meta in data.get("files", {}).items():
                if rel.endswith(".o"):
                    continue
                fp = ROOT / rel
                self.assertTrue(fp.exists(), msg=f"Missing surfaced file {rel}")
                self.assertEqual(fp.stat().st_size, meta["bytes"], msg=f"Size mismatch {rel}")
                self.assertEqual(
                    hashlib.sha256(fp.read_bytes()).hexdigest(),
                    meta["sha256"],
                    msg=f"SHA mismatch {rel}",
                )

    def test_lean4_istar_canonical_zero_sorry_zero_axiom(self):
        lf = ROOT / "istar_v0.9.0" / "track4_hw_kernel_formal" / "IStarCanonical.lean"
        self.assertTrue(lf.exists())
        txt = lf.read_text(encoding="utf-8")
        code = re.sub(r"/-.*?-/", "", txt, flags=re.DOTALL)
        code = re.sub(r"--[^\n]*", "", code)
        self.assertNotRegex(code, r"\bsorry\b")
        self.assertNotRegex(code, r"\baxiom\b")
        self.assertNotRegex(code, r"\bFloat\b")

    def test_manifest_sha256_and_zero_float(self):
        mf = ROOT / "MANIFEST.json"
        if not mf.exists():
            self.skipTest("MANIFEST.json not generated yet")
        raw = mf.read_text(encoding="utf-8")
        self.assertFalse(has_raw_float_token(raw))
        data = json.loads(raw)
        self.assertIs(data["contains_float"], False)
        for entry in data["files"]:
            fp = ROOT / entry["path"]
            self.assertTrue(fp.exists(), msg=f"Missing {entry['path']}")
            self.assertEqual(fp.stat().st_size, entry["bytes"])
            self.assertEqual(hashlib.sha256(fp.read_bytes()).hexdigest(), entry["sha256"])

    def test_istar8_wire_schema_tag_disambiguation(self):
        sys.path.insert(0, str(SUBOS / "spec"))
        sys.path.insert(0, str(SUBOS / "python"))
        import istar_spec  # noqa: E402
        import receipt_utils  # noqa: E402

        self.assertEqual(istar_spec.ISTAR8_WIRE_SCHEMA_TAG, "istar8_2i_u64")
        self.assertEqual(istar_spec.ISTAR8_WIRE_BYTES, 8)
        self.assertEqual(receipt_utils.ISTAR8_SEAL_TAG, "istar8_2i_u64")

        clean_desc = receipt_utils.make_istar8_seal_descriptor(0)
        self.assertEqual(clean_desc["seal_tag"], "istar8_2i_u64")
        self.assertFalse(clean_desc["has_trap"])
        self.assertFalse(receipt_utils.contains_float(clean_desc))

        trap_desc = receipt_utils.make_istar8_seal_descriptor(122 << 16)
        self.assertEqual(trap_desc["seal_tag"], "istar8_2i_u64")
        self.assertTrue(trap_desc["has_trap"])

        for rel in (
            "istar-subos/c11/istar_lane8.h",
            "istar_mesh_v1.0/wire/istar_mesh_wire.c",
            "istar_swarm_os_v1.0/runtime/istar_swarm_runtime.c",
        ):
            src = (ROOT / rel).read_text(encoding="utf-8")
            self.assertIn('#define ISTAR8_WIRE_SCHEMA_TAG "istar8_2i_u64"', src, msg=rel)

        for mf_name in (
            "istar_v09_master_receipt.json",
            "istar_mesh_v1.0_master_receipt.json",
            "istar_swarm_os_v1.0_master_receipt.json",
        ):
            data = json.loads((ROOT / mf_name).read_text(encoding="utf-8"))
            self.assertEqual(data.get("holonomy_schema_tag"), "istar8_2i_u64", msg=mf_name)


if __name__ == "__main__":
    unittest.main()
