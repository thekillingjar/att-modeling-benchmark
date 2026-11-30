#!/usr/bin/env python3
"""Standalone CANN 9.2.0 benchmark runner for 910B and 950."""
import argparse
import hashlib
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import ROOT, FIELDS, input_bytes, prepare, report, write_csv
from environment import preflight
from model import load_profile, predict
from profiler import profile_value


def call(cmd, log, timeout=600):
    try:
        p = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        output = exc.stdout or ""
        if isinstance(output, bytes):
            output = output.decode(errors="replace")
        log.write_text(output + "\nTIMEOUT\n")
        raise RuntimeError(f"timeout; see {log}") from exc
    log.write_text(p.stdout)
    if p.returncode:
        raise RuntimeError(f"exit {p.returncode}; see {log}")
    return p.stdout


def compile_bench(kind, run, profile):
    build = run / "build" / kind
    call(["cmake", "-S", str(ROOT / "native" / kind), "-B", str(build),
          "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_ASC_RUN_MODE=npu",
          f'-DCMAKE_ASC_ARCHITECTURES={profile["architecture"]}'], run / f"configure_{kind}.log")
    call(["cmake", "--build", str(build), "-j", "8"], run / f"build_{kind}.log")
    return build / ("isinf_perf_bench" if kind == "isinf" else "att_basic_bench")


def materialize_case(case, run):
    folder = run / "inputs" / case["case_id"]
    folder.mkdir(parents=True)
    files = []
    for index, spec in enumerate(case["inputs"]):
        payload = input_bytes(spec, case["seed"] + index, case["params"].get("index_limit"))
        path = folder / f"input_{index}.bin"
        path.write_bytes(payload)
        files.append(dict(path=str(path.relative_to(run)), bytes=len(payload),
                          sha256=hashlib.sha256(payload).hexdigest()))
    (folder / "manifest.json").write_text(json.dumps(files, indent=2) + "\n")
    return folder


def case_command(case, executable, device, input_folder):
    dtype = case["inputs"][0]["dtype"]
    count = case["params"]["count"]
    if case["instruction"] == "IsInf":
        combo = "bool_float" if dtype == "float32" else "bool_half"
        command = [str(executable), combo, str(count), "1", str(device), str(input_folder)]
        expected = f"VERIFY,PASS,{combo},{count}"
        kernel = "isinf_perf_kernel"
    else:
        command = [str(executable), case["instruction"], dtype, str(count), str(device), str(input_folder)]
        expected = f'VERIFY,PASS,{case["instruction"]},{dtype},{count}'
        kernel = "att_basic_kernel"
    return command, expected, kernel


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path, help="new results directory")
    p.add_argument("--profile", required=True, choices=["910b", "950"])
    p.add_argument("--device", type=int, default=0, help="logical ACL device index")
    p.add_argument("--instructions", nargs="+", help="default: all 75; missing adapters are explicitly recorded")
    p.add_argument("--prepare-only", action="store_true", help="prepare cases offline without CANN or hardware")
    args = p.parse_args(argv)
    if args.device < 0:
        raise ValueError("device must be nonnegative")
    config = load_profile(args.profile)
    environment = None if args.prepare_only else preflight(args.profile, args.device)
    prepare(args.run, args.instructions, args.profile)
    run = args.run.resolve()
    if args.prepare_only:
        report(run)
        print(f"Prepared {args.profile} / CANN 9.2.0: {run}; no hardware measurements")
        return 0
    cases = json.loads((run / "cases.json").read_text())
    meta = json.loads((run / "manifest.json").read_text())
    meta.update(environment)
    meta.update(measurement="single-block cold kernel AIV_VEC cycles; total_cycles * vec_ratio",
                input_mode="materialized case binary files; verified against host golden",
                model_validation="frozen baseline, not calibrated on CANN 9.2.0 measurements")
    meta["runner_files"] = {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest()
                            for f in [ROOT / "model.py", ROOT / "profiler.py", Path(__file__).resolve(),
                                      *sorted((ROOT / "native").rglob("*.asc"))]}
    (run / "device.txt").write_text(meta.pop("device_info"))
    predictions, measurements, details = [], [], []
    for case in cases:
        predicted = predict(case, args.profile)
        base = dict(case_id=case["case_id"], unit="cycles", scope="AIV_VEC", target=meta["target"],
                    source_commit=meta["source_commit"])
        predictions.append(dict(base, status=predicted["status"],
                                value=predicted["value"] if predicted["value"] is not None else "",
                                evidence="prediction_details.json", repetition=""))
        details.append(dict(case_id=case["case_id"], **predicted))
        status = "pending" if case["instruction"] in config["native_apis"] else "unsupported"
        measurements.extend(dict(base, status=status, value="", evidence="support.csv" if status == "unsupported" else "",
                                 repetition=i) for i in range(5))
    (run / "prediction_details.json").write_text(json.dumps(details, indent=2) + "\n")
    write_csv(run / "predictions.csv", predictions, FIELDS)
    write_csv(run / "measurements.csv", measurements, FIELDS)
    meta["predictions_sha256_before_measurement"] = hashlib.sha256((run / "predictions.csv").read_bytes()).hexdigest()
    meta["prediction_details_sha256"] = hashlib.sha256((run / "prediction_details.json").read_bytes()).hexdigest()
    (run / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    executables, build_errors = {}, {}
    kinds = {"isinf" if c["instruction"] == "IsInf" else "basic"
             for c in cases if c["instruction"] in config["native_apis"]}
    for kind in sorted(kinds):
        try:
            executables[kind] = compile_bench(kind, run, config)
        except RuntimeError as exc:
            build_errors[kind] = str(exc)
    (run / "build_errors.json").write_text(json.dumps(build_errors, indent=2) + "\n")
    for index, case in enumerate(cases):
        if case["instruction"] not in config["native_apis"]:
            continue
        kind = "isinf" if case["instruction"] == "IsInf" else "basic"
        if kind in build_errors:
            for row in measurements[index * 5:index * 5 + 5]:
                row.update(status="failed", evidence="build_errors.json")
            continue
        input_folder = materialize_case(case, run)
        command, expected, kernel = case_command(case, executables[kind], args.device, input_folder)
        for rep in range(5):
            folder = run / "profiling" / case["case_id"] / str(rep)
            folder.mkdir(parents=True)
            row = measurements[index * 5 + rep]
            row["evidence"] = str(folder.relative_to(run))
            invocation = [meta["tools"]["msprof"], "--parse=on", "--aic-metrics=PipeUtilization",
                          "--ai-core=on", f"--output={folder}", "--application=" + shlex.join(command)]
            (folder / "command.json").write_text(json.dumps(invocation, indent=2) + "\n")
            try:
                output = call(invocation, folder / "execution.log")
                if re.search(r"^" + re.escape(expected) + r"\s*$", output, re.M) is None:
                    raise ValueError("missing exact VERIFY,PASS record")
                if "VERIFY,FAILED" in output:
                    raise ValueError("correctness check failed")
                value, evidence = profile_value(folder, kernel)
                row.update(value=value, status="ok", evidence=str(evidence.relative_to(run)))
            except (ValueError, KeyError, RuntimeError, OSError) as exc:
                row.update(status="failed", value="")
                (folder / "error.txt").write_text(str(exc) + "\n")
            write_csv(run / "measurements.csv", measurements, FIELDS)
        print(f'{index + 1}/{len(cases)} {case["case_id"]}', flush=True)
    write_csv(run / "measurements.csv", measurements, FIELDS)
    summary = report(run)
    print(f'{sum(g["valid"] for g in summary)}/{len(cases)} comparable points; {run / "report.md"}')
    return 0 if all(g["status"] == "complete" for g in summary) else 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
