import csv
import json
import math
import struct
import tempfile
import unittest
from pathlib import Path

import bench
from tools.build_suite import cases_for
from tools.run_isinf import profile_value


class SuiteTests(unittest.TestCase):
    def test_prod_import_compatibility(self):
        from bench import prod

        self.assertIs(prod, math.prod)
        self.assertEqual(prod([2, 3, 4]), 24)
        self.assertEqual(prod([]), 1)

    def test_every_api_has_ten_distinct_configurations(self):
        catalog, all_cases = bench.read_cases()
        self.assertEqual(len(all_cases), len(catalog["inventory"]) * 10)
        for item in catalog["inventory"]:
            cases = cases_for(item)
            self.assertEqual(cases, [c for c in all_cases if c["instruction"] == item["instruction"]])
            signatures = {json.dumps([c["inputs"], c["output"], c["params"]], sort_keys=True) for c in cases}
            self.assertEqual(len(signatures), 10, item["instruction"])

    def test_all_inputs_have_expected_byte_lengths(self):
        _, cases = bench.read_cases()
        widths = dict(float16=2, float32=4, int16=2, int32=4, int64=8, bool=1)
        for case in cases:
            for spec in case["inputs"]:
                payload = bench.input_bytes(spec, case["seed"], case["params"].get("index_limit"))
                self.assertEqual(len(payload), math.prod(spec["shape"]) * widths[spec["dtype"]])

    def test_special_values_and_determinism(self):
        spec = dict(shape=[8], dtype="float32", pattern="special_values")
        data = bench.input_bytes(spec, 17)
        values = struct.unpack("<8f", data)
        self.assertTrue(math.isinf(values[3]))
        self.assertTrue(math.isnan(values[6]))
        self.assertEqual(data, bench.input_bytes(spec, 17))

    def test_metrics_known_values(self):
        m = bench.metrics([1, -3, 2])
        self.assertEqual(m["mae"], 2)
        self.assertAlmostEqual(m["mse"], 14 / 3)
        self.assertEqual(m["bias"], 0)
        self.assertIsNone(bench.metrics([])["mse"])


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.run = Path(self.temp.name) / "run"
        bench.prepare(self.run, ["IsInf"])

    def rows(self, name):
        with (self.run / name).open(newline="") as f:
            return list(csv.DictReader(f))

    def fill(self):
        # Synthetic values exist only in temporary unit-test directories.
        pred = self.rows("predictions.csv")
        measured = self.rows("measurements.csv")
        for r in pred:
            r.update(status="ok", value=12, scope="AIV_VEC", target="test-only", evidence="synthetic-test")
        for r in measured:
            r.update(status="ok", value=[8, 9, 10, 11, 100][int(r["repetition"])],
                     scope="AIV_VEC", target="test-only", evidence="synthetic-test")
        bench.write_csv(self.run / "predictions.csv", pred, bench.FIELDS)
        bench.write_csv(self.run / "measurements.csv", measured, bench.FIELDS)

    def test_pending_not_zero(self):
        g = bench.report(self.run)[0]
        self.assertEqual((g["valid"], g["missing"]), (0, 10))
        self.assertIsNone(g["mae"])

    def test_five_repeats_use_median_then_errors(self):
        self.fill()
        g = bench.report(self.run)[0]
        self.assertEqual((g["mae"], g["mse"], g["valid"]), (2, 4, 10))

    def test_failure_not_hidden_by_other_passes(self):
        self.fill()
        rows = self.rows("measurements.csv")
        rows[0].update(status="failed", value="")
        bench.write_csv(self.run / "measurements.csv", rows, bench.FIELDS)
        g = bench.report(self.run)[0]
        self.assertEqual((g["valid"], g["missing"], g["status"]), (9, 1, "incomplete"))

    def test_duplicate_repetition_rejected(self):
        self.fill()
        rows = self.rows("measurements.csv")
        rows.append(rows[0])
        bench.write_csv(self.run / "measurements.csv", rows, bench.FIELDS)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            bench.report(self.run)

    def test_invalid_measurements_rejected(self):
        self.fill()
        rows = self.rows("measurements.csv")
        for value in ("nan", "inf", "-1", "0"):
            with self.subTest(value=value):
                rows[0]["value"] = value
                bench.write_csv(self.run / "measurements.csv", rows, bench.FIELDS)
                with self.assertRaises(ValueError):
                    bench.report(self.run)

    def test_mismatched_metadata_rejected(self):
        self.fill()
        original = self.rows("measurements.csv")
        for field, value in [("unit", "us"), ("scope", "kernel_total"), ("target", "other"),
                             ("source_commit", "wrong")]:
            with self.subTest(field=field):
                rows = [dict(r) for r in original]
                rows[0][field] = value
                bench.write_csv(self.run / "measurements.csv", rows, bench.FIELDS)
                with self.assertRaises(ValueError):
                    bench.report(self.run)

    def test_cases_cannot_change_after_prepare(self):
        cases = json.loads((self.run / "cases.json").read_text())
        cases[0]["params"]["count"] += 1
        (self.run / "cases.json").write_text(json.dumps(cases))
        with self.assertRaisesRegex(ValueError, "changed"):
            bench.report(self.run)

    def test_unknown_case_rejected(self):
        rows = self.rows("predictions.csv")
        rows[0]["case_id"] = "unknown"
        bench.write_csv(self.run / "predictions.csv", rows, bench.FIELDS)
        with self.assertRaisesRegex(ValueError, "unknown case"):
            bench.report(self.run)

    def test_existing_run_is_not_overwritten(self):
        with self.assertRaises(FileExistsError):
            bench.prepare(self.run, ["IsInf"])


class ProfilerTests(unittest.TestCase):
    def test_percent_and_fraction_ratio(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            path = folder / "op_summary_test.csv"
            for ratio in ("50%", "0.5"):
                bench.write_csv(path, [dict(zip(["OP Type", "Block Num", "aiv_total_cycles", "aiv_vec_ratio"],
                                               ["isinf_perf_kernel", 1, 100, ratio]))],
                                ["OP Type", "Block Num", "aiv_total_cycles", "aiv_vec_ratio"])
                self.assertEqual(profile_value(folder)[0], 50)
            path.write_text("OP Type,Block Num,aiv_total_cycles,aiv_vec_ratio\nwrong,1,100,0.5\n")
            with self.assertRaisesRegex(ValueError, "got 0"):
                profile_value(folder)


if __name__ == "__main__":
    unittest.main()
