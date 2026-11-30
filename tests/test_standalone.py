import copy
import contextlib
import csv
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import bench
import model
from environment import preflight
from profiler import profile_value
from tools.compare_devices import compare
from tools.run_device import main as run_device, case_command, materialize_case, observe_device, call


class PlatformTests(unittest.TestCase):
    def test_no_cross_generation_soc_aliases(self):
        model.validate_soc(model.load_profile("910b"), "Ascend910B3")
        model.validate_soc(model.load_profile("950"), "Ascend950PR_9579")
        for target in ("Ascend910", "Ascend910_9362", "Ascend950PR_9579"):
            with self.assertRaises(ValueError):
                model.validate_soc(model.load_profile("910b"), target)
        with self.assertRaises(ValueError):
            model.validate_soc(model.load_profile("950"), "Ascend910B3")

    def test_preflight_ignores_version_files_and_does_not_require_npu_smi(self):
        for version in (None, "9.1.0", "invalid-version-file"):
            with self.subTest(version=version), tempfile.TemporaryDirectory() as tmp:
                home = Path(tmp).resolve()
                if version:
                    (home / "version.info").write_text("Version=" + version)
                paths = {"msprof": str(home / "bin/msprof"), "cmake": "/usr/bin/cmake"}
                with patch.dict(os.environ, {"ASCEND_HOME_PATH": str(home)}), \
                     patch("environment.platform.system", return_value="Linux"), \
                     patch("environment.platform.platform", return_value="Linux-test"), \
                     patch("environment.shutil.which", side_effect=paths.get) as which, \
                     patch("subprocess.run", side_effect=AssertionError("preflight must not spawn a device probe")) as run:
                    result = preflight("910b", 0)
                self.assertEqual([c.args[0] for c in which.call_args_list], ["msprof", "cmake"])
                run.assert_not_called()
                self.assertEqual(result["target"], "profile:910b")
                self.assertEqual(result["device_identity_status"], "not_observed")
                self.assertIsNone(result["cann_version"])
                self.assertFalse(result["cann_version_checked"])
                self.assertNotIn("cann_version_evidence", result)
                self.assertNotIn("device_info", result)

    def test_mac_preflight_never_touches_device(self):
        with patch("environment.platform.system", return_value="Darwin"):
            with self.assertRaisesRegex(RuntimeError, "Linux"):
                preflight("950", 0)

    def test_build_preflight_requires_no_profiler_or_device_process(self):
        with patch.dict(os.environ, {"ASCEND_HOME_PATH": "/test/cann"}), \
             patch("environment.platform.system", return_value="Linux"), \
             patch("environment.platform.platform", return_value="Linux-test"), \
             patch("environment.shutil.which", side_effect=lambda name: "/bin/cmake" if name == "cmake" else None) as which, \
             patch("subprocess.run") as run:
            result = preflight("950", 0, build_only=True)
        which.assert_called_once_with("cmake")
        run.assert_not_called()
        self.assertEqual(result["tools"], {"cmake": str(Path("/bin/cmake").resolve())})

    def test_native_identity_is_recorded_without_rewriting_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            bench.prepare(root, ["Add"], profile="950")
            before = (root / "predictions.csv").read_bytes()
            observe_device("ATT_DEVICE,0,Ascend950PR_9579\n", "950", 0, root)
            observe_device("ATT_DEVICE,0,Ascend950PR_9579\n", "950", 0, root)
            self.assertEqual((root / "predictions.csv").read_bytes(), before)
            self.assertEqual(json.loads((root / "manifest.json").read_text())["observed_soc"], "Ascend950PR_9579")
            with self.assertRaisesRegex(ValueError, "changed"):
                observe_device("ATT_DEVICE,0,Ascend950DT_9579\n", "950", 0, root)

    def test_native_identity_must_match_profile_and_device(self):
        with tempfile.TemporaryDirectory() as tmp:
            for output in ("", "ATT_DEVICE,1,Ascend950PR_9579\n", "ATT_DEVICE,0,Ascend910B3\n"):
                with self.subTest(output=output), self.assertRaises(ValueError):
                    observe_device(output, "950", 0, Path(tmp))

    def test_native_timeout_records_last_stage(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "execution.log"
            error = subprocess.TimeoutExpired(["bench"], 600, output=b"ATT_STAGE=aclInit\nATT_STAGE=aclrtSetDevice\n")
            with patch("tools.run_device.subprocess.run", side_effect=error), \
                 self.assertRaisesRegex(RuntimeError, "last native stage=aclrtSetDevice"):
                call(["bench"], log)
            self.assertIn("ATT_STAGE=aclrtSetDevice", log.read_text())


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.cases = bench.read_cases()

    def case(self, name, count, dtype):
        case = copy.deepcopy(next(c for c in self.cases if c["instruction"] == name
                                  and c["inputs"][0]["dtype"] == dtype))
        case["params"]["count"] = count
        for tensor in case["inputs"] + [case["output"]]:
            tensor["shape"] = [count]
        return case


    def test_frozen_formula_reference_values(self):
        for name, count, dtype, expected in [
            ("Add", 1, "float32", 25), ("Abs", 8192, "float16", 86),
            ("Exp", 128, "float16", 46), ("Sqrt", 65, "float32", 42),
            ("Neg", 64, "float32", 26), ("IsInf", 129, "float16", 58),
            ("IsInf", 1024, "float32", 160)]:
            with self.subTest(name=name):
                result = model.predict(self.case(name, count, dtype), "950")
                self.assertEqual(result["value"], expected)
                self.assertEqual(result["unit"], "cycles")

    def test_910b_uses_v1_formula_and_explains_absent_IsInf_model(self):
        result = model.predict(self.case("Add", 64, "float32"), "910b")
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["unit"], "cycles")
        self.assertAlmostEqual(result["value"], 0.0206 * 64 + 23.2225, places=4)
        self.assertEqual(model.predict(self.case("IsInf",64,"float32"),"910b")["reason"],
                         "no_IsInf_evaluator_registered_in_original_v1")

    def test_bundle_tampering_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(bench.ROOT / "models", root / "models")
            (root / "models/950.json").write_text("{}")
            with patch.object(model, "ROOT", root):
                with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                    model.verify_bundle()

    def test_unsupported_shapes_rejected(self):
        case = dict(self.case("Add", 64, "float32"))
        case["params"] = dict(case["params"], call_count=2)
        with self.assertRaises(ValueError):
            model.predict(case, "950")


class WorkflowTests(unittest.TestCase):
    def test_identical_inputs_across_devices_and_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("910b", "950"):
                bench.prepare(root / name, ["Add"], profile=name)
                manifest = json.loads((root / name / "manifest.json").read_text())
                self.assertIsNone(manifest["cann_version"])
                self.assertEqual(manifest["expected_cann_version"], "9.2.0")
                self.assertFalse(manifest["cann_version_checked"])
                self.assertTrue((root / name / "models" / (name + ".json")).is_file())
            rows = compare(root / "910b", root / "950", root / "comparison.csv")
            self.assertEqual(rows[0]["910b_expected"], 10)
            self.assertEqual(rows[0]["950_expected"], 10)
            self.assertIsNone(rows[0]["910b_mae"])
            self.assertIsNone(rows[0]["950_mae"])

    def test_compare_rejects_different_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench.prepare(root / "a", ["Add"], profile="910b")
            bench.prepare(root / "b", ["Abs"], profile="950")
            with self.assertRaisesRegex(ValueError, "identical input"):
                compare(root / "a", root / "b", root / "comparison.csv")

    def test_comparison_does_not_check_cann_versions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, version in (("910b", "9.1.0"), ("950", "9.2.0")):
                bench.prepare(root / name, ["Add"], profile=name)
                path = root / name / "manifest.json"
                manifest = json.loads(path.read_text())
                manifest["cann_version"] = version
                path.write_text(json.dumps(manifest))
            rows = compare(root / "910b", root / "950", root / "comparison.csv")
            self.assertEqual(len(rows), 1)

    def test_prediction_freeze_enforced(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "run"
            bench.prepare(run, ["Add"], profile="950")
            meta = json.loads((run / "manifest.json").read_text())
            meta["predictions_sha256_before_measurement"] = hashlib.sha256((run / "predictions.csv").read_bytes()).hexdigest()
            (run / "manifest.json").write_text(json.dumps(meta))
            with (run / "predictions.csv").open("a") as f:
                f.write("\n")
            with self.assertRaisesRegex(ValueError, "predictions changed"):
                bench.report(run)

    def test_device_and_binary_input_are_forwarded(self):
        _, cases = bench.read_cases()
        case = next(c for c in cases if c["instruction"] == "IsInf")
        with tempfile.TemporaryDirectory() as tmp:
            folder = materialize_case(case, Path(tmp))
            command, expected, kernel = case_command(case, Path("/bin/bench"), 3, folder, folder / "outputs")
            self.assertEqual(command, ["/bin/bench", str(folder), str(folder / "outputs"), "3"])
            self.assertTrue((folder / "input_0.bin").is_file())
            self.assertEqual(kernel, "att_api_kernel")

    def test_clean_copy_runs_without_upstream_or_cann(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "standalone"
            shutil.copytree(bench.ROOT, root, ignore=shutil.ignore_patterns(
                ".git", "inputs", "results", "__pycache__", "build*", "profiling"))
            # build_suite.py is excluded by build* above; copy explicitly for this independence test.
            shutil.copy2(bench.ROOT / "tools/build_suite.py", root / "tools/build_suite.py")
            env = dict(os.environ)
            for key in ("ASCEND_HOME_PATH", "PYTHONPATH"):
                env.pop(key, None)
            commands = [[sys.executable, "tools/build_suite.py"],
                        [sys.executable, "tools/run_device.py", "run", "--profile", "910b",
                         "--instructions", "Add", "--prepare-only"]]
            for cmd in commands:
                proc = subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True, timeout=30)
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertEqual(len(json.loads((root / "run/cases.json").read_text())), 10)

    def test_910b_collects_with_standalone_comparable_predictions(self):
        # Mock hardware only within a temporary unit test; never archive fake profiling as real evidence.
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "run"
            env = dict(target="Ascend910B3", device=2, profile="910b", cann_version=None, cann_version_checked=False,
                       tools={"msprof": "/test/msprof"})
            def fake_call(command, log, timeout=600):
                log.write_text("unit-test only")
                args = __import__("shlex").split(command[-1].split("=", 1)[1])
                source, destination = Path(args[1]), Path(args[2])
                shutil.copy2(source / "golden_0.bin", destination / "output_0.bin")
                return "ATT_DEVICE,2,Ascend910B3\nRESULT,Add,EXECUTED\n"
            with patch("tools.run_device.preflight", return_value=env), \
                 patch("tools.run_device.compile_bench", return_value=Path("/test/bench")), \
                 patch("tools.run_device.call", side_effect=fake_call), \
                 patch("tools.run_device.profile_value", return_value=(100, run.resolve() / "unit-test-evidence")), \
                 contextlib.redirect_stdout(io.StringIO()):
                code = run_device([str(run), "--profile", "910b", "--device", "2", "--instructions", "Add"])
            self.assertEqual(code, 0)
            summary = json.loads((run / "report.json").read_text())["summary"][0]
            self.assertEqual(summary["measured_valid"], 10)
            self.assertEqual(summary["valid"], 10)
            self.assertGreater(summary["mae"], 0)


if __name__ == "__main__":
    unittest.main()
