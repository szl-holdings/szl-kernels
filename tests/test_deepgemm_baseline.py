"""Negative-tested contract suite for the DeepGEMM measured baseline."""
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from deepgemm_baseline.benchmark import (  # noqa: E402
    HONEST_SCOPE,
    STATUS,
    BaselineError,
    build_receipt,
    lcg_matrix,
    matmul_naive,
    matmul_tiled,
    max_abs_error,
    measure,
    strict_load_receipt,
    verify_receipt,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RECEIPT_PATH = os.path.join(ROOT, "deepgemm_baseline", "receipts", "cpu-eager-20261201.json")
SCHEMA_PATH = os.path.join(ROOT, "frontier", "kernel_witness_schema.json")


class MatrixTests(unittest.TestCase):
    def test_seeding_is_deterministic(self):
        self.assertEqual(lcg_matrix(4, 7), lcg_matrix(4, 7))

    def test_seeds_differ(self):
        self.assertNotEqual(lcg_matrix(4, 7), lcg_matrix(4, 8))

    def test_bad_n_refused(self):
        for bad in (0, -1, True, "x"):
            with self.assertRaises(BaselineError):
                lcg_matrix(bad, 1)

    def test_bad_seed_refused(self):
        for bad in (-1, True, "x"):
            with self.assertRaises(BaselineError):
                lcg_matrix(4, bad)

    def test_naive_matches_tiled_within_gate(self):
        a = lcg_matrix(16, 1)
        b = lcg_matrix(16, 2)
        delta = max_abs_error(matmul_naive(a, b), matmul_tiled(a, b, 8))
        self.assertLessEqual(delta, 1e-9)

    def test_shape_mismatch_refused(self):
        with self.assertRaises(BaselineError):
            max_abs_error([[1.0]], [[1.0], [2.0]])

    def test_bad_tile_refused(self):
        a = lcg_matrix(4, 1)
        for bad in (0, -2, True, "x"):
            with self.assertRaises(BaselineError):
                matmul_tiled(a, a, bad)


class MeasureTests(unittest.TestCase):
    def test_measure_reports_parity_from_delta(self):
        result = measure(8, 5401, 4)
        self.assertLessEqual(result["max_abs_error"], result["tolerance"])
        self.assertTrue(result["correctness_parity_pass"])

    def test_timing_reported_never_gates(self):
        result = measure(8, 5401, 4)
        self.assertIsInstance(result["wall_ms_reference"], float)
        self.assertIsInstance(result["wall_ms_tiled"], float)


class ReceiptTests(unittest.TestCase):
    def test_build_and_verify_roundtrip(self):
        record = build_receipt("a" * 40, "b" * 64, measure(8, 5401, 4))
        verify_receipt(record)
        loaded = strict_load_receipt(json.dumps(record))
        self.assertEqual(loaded, record)

    def test_empty_revision_refused(self):
        with self.assertRaises(BaselineError):
            build_receipt("", "b" * 64, measure(8, 5401, 4))

    def test_tampered_field_fails_closed(self):
        record = build_receipt("a" * 40, "b" * 64, measure(8, 5401, 4))
        record["max_abs_error"] = 0.5
        with self.assertRaises(BaselineError):
            verify_receipt(record)

    def test_replaced_hash_fails_closed(self):
        record = build_receipt("a" * 40, "b" * 64, measure(8, 5401, 4))
        record["receipt_sha256"] = "0" * 64
        with self.assertRaises(BaselineError):
            verify_receipt(record)

    def test_missing_required_field_fails_closed(self):
        record = build_receipt("a" * 40, "b" * 64, measure(8, 5401, 4))
        del record["hardware_fingerprint"]
        with self.assertRaises(BaselineError):
            verify_receipt(record)

    def test_bad_compile_mode_fails_closed(self):
        record = build_receipt("a" * 40, "b" * 64, measure(8, 5401, 4))
        record["compile_mode"] = "mystery-mode"
        record["receipt_sha256"] = __import__("deepgemm_baseline.benchmark", fromlist=["x"]).canonical_sha256(
            {k: v for k, v in record.items() if k != "receipt_sha256"}
        )
        with self.assertRaises(BaselineError):
            verify_receipt(record)

    def test_manufactured_pass_above_tolerance_refused(self):
        record = build_receipt("a" * 40, "b" * 64, measure(8, 5401, 4))
        record["tolerance"] = 1e-30
        record["max_abs_error"] = 1e-12
        record["correctness_parity_pass"] = True
        with self.assertRaises(BaselineError):
            verify_receipt(record)

    def test_duplicate_json_key_refused(self):
        record = build_receipt("a" * 40, "b" * 64, measure(8, 5401, 4))
        text = json.dumps(record)
        text = text.replace('"operator"', '"operator": "gemm", "operator"', 1)
        with self.assertRaises(BaselineError):
            strict_load_receipt(text)


class LandedReceiptTests(unittest.TestCase):
    def test_landed_receipt_verifies_anywhere(self):
        with open(RECEIPT_PATH, "r", encoding="utf-8") as f:
            record = strict_load_receipt(f.read())
        self.assertEqual(record["status"], STATUS)
        self.assertEqual(record["operator"], "gemm")
        self.assertEqual(record["compile_mode"], "eager")
        self.assertEqual(record["honest_scope"], HONEST_SCOPE)

    def test_landed_receipt_conforms_to_the_kernel_witness_schema(self):
        with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
            schema = json.load(f)
        with open(RECEIPT_PATH, "r", encoding="utf-8") as f:
            record = strict_load_receipt(f.read())
        for field in schema["required_fields"]:
            self.assertIn(field, record, field)
        self.assertEqual(schema["promotion"], "HOLD")

    def test_landed_verdict_derives_from_measured_delta(self):
        with open(RECEIPT_PATH, "r", encoding="utf-8") as f:
            record = strict_load_receipt(f.read())
        expected = record["max_abs_error"] <= record["tolerance"]
        self.assertEqual(record["correctness_parity_pass"], expected)

    def test_landed_receipt_makes_no_acceleration_claim(self):
        with open(RECEIPT_PATH, "r", encoding="utf-8") as f:
            record = strict_load_receipt(f.read())
        self.assertIn("does not execute DeepGEMM CUDA kernels", record["honest_scope"])
        self.assertIn("GPU validation is a separate gated lane", record["honest_scope"])


if __name__ == "__main__":
    unittest.main()