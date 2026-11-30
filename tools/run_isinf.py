#!/usr/bin/env python3
"""Run the existing dav-3510 IsInf benchmark; freeze ATT baseline before profiling."""
import argparse
import csv
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import ROOT, FIELDS, prepare, read_cases, report, write_csv


def profile_value(folder):
    values = []
    for path in folder.rglob("op_summary*.csv"):
        with path.open(newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if "isinf_perf_kernel" not in row.get("OP Type", "").lower():
                    continue
                blocks = float(row["Block Num"])
                total = float(row["aiv_total_cycles"])
                ratio_text = row["aiv_vec_ratio"].strip()
                ratio = float(ratio_text.rstrip("%")) / (100 if ratio_text.endswith("%") else 1)
                if blocks != 1 or not math.isfinite(total) or total <= 0 or not 0 < ratio <= 1:
                    raise ValueError(f"invalid profiler counters: {path}")
                values.append((total / blocks * ratio, path))
    if len(values) != 1:
        raise ValueError(f"expected one IsInf kernel row, got {len(values)} in {folder}")
    return values[0]


def call(cmd, log, timeout=600):
    p = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
    log.write_text(p.stdout)
    if p.returncode:
        raise RuntimeError(f"exit {p.returncode}; see {log}")
    return p.stdout


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path, help="new directory; existing results are never overwritten")
    p.add_argument("--source", type=Path, required=True, help="Graph-autofusion checkout matching catalog")
    p.add_argument("--target", required=True, help="full device/SoC identifier")
    p.add_argument("--arch", default="dav-3510", choices=["dav-3510"])
    args = p.parse_args()
    for exe in ("msprof", "npu-smi", "cmake"):
        if not shutil.which(exe):
            raise RuntimeError(f"missing {exe}; run on the target Ascend/CANN host")
    if not os.environ.get("ASCEND_HOME_PATH"):
        raise RuntimeError("source CANN set_env.sh first")
    catalog, _ = read_cases()
    for name, digest in catalog["source_files"].items():
        if hashlib.sha256((args.source / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"ATT baseline changed: {name}; revalidate predictor before benchmarking")
    # Explicitly scoped to the frozen baseline, no fitting to evaluation measurements.
    # IsInfPerf: head 20 + calibrated latency 28 + 7*rt(fp32) / 5*rt(fp16).
    # This is a Python transcription, not a call to the live ATT C++ library.
    prepare(args.run, ["IsInf"])
    run = args.run.resolve()
    cases = json.loads((run / "cases.json").read_text())
    meta = json.loads((run / "manifest.json").read_text())
    meta.update(target=args.target, architecture=args.arch,
                predictor="frozen IsInfPerf baseline transcription; contiguous bool output, call_count=1",
                measurement="aiv_total_cycles / Block Num * aiv_vec_ratio; cold single-call kernel",
                executable_input="native fixed pattern (includes +/-Inf), not materialize binary files",
                ascend_home=os.environ["ASCEND_HOME_PATH"])
    (run / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    call(["npu-smi", "info"], run / "device.txt", 30)
    build = run / "build"
    call(["cmake", "-S", str(ROOT / "native/isinf"), "-B", str(build),
          "-DCMAKE_ASC_RUN_MODE=npu", f"-DCMAKE_ASC_ARCHITECTURES={args.arch}"], run / "configure.log")
    call(["cmake", "--build", str(build), "-j", "8"], run / "build.log")
    exe = build / "isinf_perf_bench"
    predictions, measurements = [], []
    for c in cases:
        fp32 = c["inputs"][0]["dtype"] == "float32"
        rt = (c["params"]["count"] + (63 if fp32 else 127)) // (64 if fp32 else 128)
        base = dict(case_id=c["case_id"], unit="cycles", scope="AIV_VEC", target=args.target,
                    source_commit=meta["source_commit"])
        predictions.append(dict(base, status="ok", value=48 + (7 if fp32 else 5) * rt,
                                evidence="manifest.json#source_files", repetition=""))
        measurements.extend(dict(base, status="pending", value="", evidence="", repetition=i) for i in range(5))
    write_csv(run / "predictions.csv", predictions, FIELDS)
    meta["predictions_sha256_before_measurement"] = hashlib.sha256((run / "predictions.csv").read_bytes()).hexdigest()
    (run / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    write_csv(run / "measurements.csv", measurements, FIELDS)
    for index, c in enumerate(cases):
        combo = "bool_float" if c["inputs"][0]["dtype"] == "float32" else "bool_half"
        count = c["params"]["count"]
        for rep in range(5):
            folder = run / "profiling" / c["case_id"] / str(rep)
            folder.mkdir(parents=True)
            row = measurements[index * 5 + rep]
            row["evidence"] = str(folder.relative_to(run))
            try:
                out = call(["msprof", "--parse=on", f"--output={folder}",
                            "--application=" + shlex.join([str(exe), combo, str(count), "1"])], folder / "execution.log")
                if re.search(r"^VERIFY,PASS," + re.escape(combo) + "," + str(count) + r"\s*$", out, re.M) is None:
                    raise ValueError("missing exact VERIFY,PASS record")
                if "VERIFY,FAILED" in out:
                    raise ValueError("correctness failure")
                row["value"], evidence = profile_value(folder)
                row.update(status="ok", evidence=str(evidence.relative_to(run)))
            except (ValueError, KeyError, RuntimeError, subprocess.TimeoutExpired) as exc:
                row.update(status="failed", value="")
                (folder / "error.txt").write_text(str(exc) + "\n")
            write_csv(run / "measurements.csv", measurements, FIELDS)
        print(f'{index + 1}/50 {c["case_id"]}', flush=True)
    summary = report(run)
    return 0 if all(g["status"] == "complete" for g in summary) else 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RuntimeError, ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
