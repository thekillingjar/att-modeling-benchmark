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
from bench import ROOT, FIELDS, prepare, report, write_csv
from environment import preflight
from model import load_profile, validate_soc
from profiler import profile_value
from prediction_io import populate_predictions
from native_cases import prepare_case, types_for, scope_for, verify_outputs, measurement_note, repeated_stage_input, CUBE


def call(cmd, log, timeout=600):
    try:
        p = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        output = exc.stdout or ""
        if isinstance(output, bytes):
            output = output.decode(errors="replace")
        log.write_text(output + "\nTIMEOUT\n")
        stages = re.findall(r"ATT_STAGE=([^\r\n]+)", output)
        stage = f"; last native stage={stages[-1]}" if stages else ""
        raise RuntimeError(f"timeout after {timeout}s{stage}; see {log}") from exc
    log.write_text(p.stdout)
    if p.returncode:
        raise RuntimeError(f"exit {p.returncode}; see {log}")
    return p.stdout


def compile_bench(key, run, profile):
    name, input_type, output_type = key
    build = run / "build" / (name + "_" + input_type + "_" + output_type)
    label = build.name
    call(["cmake", "-S", str(ROOT / "native"), "-B", str(build),
          "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_ASC_RUN_MODE=npu",
          f'-DCMAKE_ASC_ARCHITECTURES={profile["architecture"]}',
          f"-DBENCH_API={name}", f"-DBENCH_INPUT_TYPE={input_type}",
          f"-DBENCH_OUTPUT_TYPE={output_type}"], run / f"configure_{label}.log")
    call(["cmake", "--build", str(build), "-j", "8"], run / f"build_{label}.log")
    return build / "att_api_bench"


def materialize_case(case, run, profile="950"):
    return prepare_case(case, run, profile)


def case_command(case, executable, device, input_folder, output_folder):
    return ([str(executable), str(input_folder), str(output_folder), str(device)],
            f'RESULT,{case["instruction"]},EXECUTED', "att_api_kernel")


def observe_device(output, profile, device, run):
    records = re.findall(r"^ATT_DEVICE,(\d+),([^\r\n]+)\s*$", output, re.M)
    if len(records) != 1:
        raise ValueError("missing unique native ATT_DEVICE identity record")
    actual_device, soc = records[0]
    soc = soc.strip()
    if int(actual_device) != device:
        raise ValueError("native device index differs from selected device")
    validate_soc(load_profile(profile), soc)
    path = run / "device_identity.json"
    identity = dict(soc=soc, device=device, source="native_acl_runtime")
    if path.exists():
        if json.loads(path.read_text()) != identity:
            raise ValueError("actual device identity changed within this run")
    else:
        path.write_text(json.dumps(identity, indent=2) + "\n")
        manifest_path = run / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest.update(observed_soc=soc, device_identity_status="observed_in_native_runtime")
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        (run / "device.txt").write_text(f"{soc}\ndevice={device}\nsource=native_acl_runtime\n")


def collect_once(case, executable, device, input_folder, folder, msprof, profile, run):
    folder.mkdir(parents=True, exist_ok=True)
    command, expected, kernel = case_command(case, executable, device, input_folder, folder)
    invocation = [msprof, "--parse=on", "--aic-metrics=PipeUtilization", "--ai-core=on",
                  f"--output={folder}", "--application=" + shlex.join(command)]
    (folder / "command.json").write_text(json.dumps(invocation, indent=2) + "\n")
    output = call(invocation, folder / "execution.log")
    observe_device(output, profile, device, run)
    if re.search(r"^" + re.escape(expected) + r"\s*$", output, re.M) is None:
        raise ValueError("missing exact RESULT execution record")
    checks = verify_outputs(case, input_folder, folder)
    (folder / "verification.json").write_text(json.dumps(checks, indent=2) + "\n")
    return profile_value(folder, kernel, scope_for(case["instruction"]))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path, help="new results directory")
    p.add_argument("--profile", required=True, choices=["910b", "950"])
    p.add_argument("--device", type=int, default=0, help="logical ACL device index")
    p.add_argument("--instructions", nargs="+", help="default: all 75; architecture exclusions are explicitly recorded")
    p.add_argument("--prepare-only", action="store_true", help="prepare cases offline without CANN or hardware")
    p.add_argument("--build-only", action="store_true", help="compile every selected API/dtype without profiling")
    args = p.parse_args(argv)
    if args.prepare_only and args.build_only:
        raise ValueError("--prepare-only and --build-only cannot be combined")
    if args.device < 0:
        raise ValueError("device must be nonnegative")
    config = load_profile(args.profile)
    environment = None if args.prepare_only else preflight(args.profile, args.device, build_only=args.build_only)
    prepare(args.run, args.instructions, args.profile)
    run = args.run.resolve()
    cases = json.loads((run / "cases.json").read_text())
    if args.prepare_only:
        for case in cases:
            if case["instruction"] in config["native_apis"]:
                materialize_case(case, run, args.profile)
        counts = populate_predictions(run, args.profile, "offline:" + args.profile)
        report(run)
        print(f"Predictions: {counts['comparable']}/{counts['total']}; placeholders: {counts['placeholder']}")
        print(f"Prepared {args.profile} / CANN 9.2.0 cases, binary inputs and CPU goldens: {run}; no hardware measurements")
        return 0
    meta = json.loads((run / "manifest.json").read_text())
    meta.update(environment)
    meta.update(measurement="single-block cold kernel per-pipe cycles; total_cycles * pipe_ratio; see per-API measurement_note",
                input_mode="materialized case binary files; verified against host golden",
                model_validation="frozen baseline, not calibrated on CANN 9.2.0 measurements")
    meta["runner_files"] = {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest()
                            for f in [ROOT / "model.py", ROOT / "profiler.py", ROOT / "reference.py",
                                      ROOT / "native_cases.py", Path(__file__).resolve(),
                                      *sorted((ROOT / "native").rglob("*.asc")),
                                      *sorted((ROOT / "native").rglob("*.h"))]}
    (run / "device.txt").write_text(f'{meta["target"]}\ndevice={meta["device"]}\n')
    measurements = []
    for case in cases:
        base = dict(case_id=case["case_id"], unit="cycles", scope=scope_for(case["instruction"]), target=meta["target"],
                    source_commit=meta["source_commit"])
        status = "pending" if case["instruction"] in config["native_apis"] else "unsupported"
        measurements.extend(dict(base, status=status, value="", evidence="support.csv" if status == "unsupported" else "",
                                 repetition=i) for i in range(5))
    write_csv(run / "measurements.csv", measurements, FIELDS)
    (run / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    counts = populate_predictions(run, args.profile, meta["target"])
    print(f"Predictions before device work: {counts['comparable']}/{counts['total']}; upstream placeholders={counts['placeholder']}", flush=True)
    executables, build_errors = {}, {}
    kinds = {(c["instruction"], *types_for(c)) for c in cases if c["instruction"] in config["native_apis"]}
    for kind in sorted(kinds):
        print(f'Compiling {"/".join(kind)} for {args.profile}', flush=True)
        try:
            executables[kind] = compile_bench(kind, run, config)
        except RuntimeError as exc:
            build_errors[kind] = str(exc)
    (run / "build_errors.json").write_text(json.dumps({"/".join(k):v for k,v in build_errors.items()}, indent=2) + "\n")
    (run / "build_status.json").write_text(json.dumps({"/".join(k):
        dict(status="failed" if k in build_errors else "compiled", error=build_errors.get(k))
        for k in sorted(kinds)}, indent=2) + "\n")
    if args.build_only:
        excluded = sorted({c["instruction"] for c in cases if c["instruction"] not in config["native_apis"]})
        print(f"Compiled {len(executables)}/{len(kinds)} API/dtype variants; architecture exclusions={excluded}; {run / 'build_status.json'}")
        return 1 if build_errors else (2 if excluded else 0)
    for index, case in enumerate(cases):
        if case["instruction"] not in config["native_apis"]:
            continue
        kind = (case["instruction"], *types_for(case))
        if kind in build_errors:
            for row in measurements[index * 5:index * 5 + 5]:
                row.update(status="failed", evidence="build_errors.json")
            continue
        input_folder = materialize_case(case, run, args.profile)
        repeated = repeated_stage_input(input_folder) if case["instruction"] in CUBE else None
        for rep in range(5):
            folder = run / "profiling" / case["case_id"] / str(rep)
            folder.mkdir(parents=True)
            row = measurements[index * 5 + rep]
            row["evidence"] = str(folder.relative_to(run))
            try:
                if repeated:
                    control, control_path = collect_once(case, executables[kind], args.device, input_folder,
                                                         folder / "control", meta["tools"]["msprof"], args.profile, run)
                    sample, sample_path = collect_once(case, executables[kind], args.device, repeated,
                                                       folder / "sample", meta["tools"]["msprof"], args.profile, run)
                    value = (sample - control) / 8
                    if value <= 0:
                        raise ValueError("nonpositive paired stage difference; timing noise or unsupported counters")
                    evidence = folder / "difference.json"
                    evidence.write_text(json.dumps(dict(control=control, sample=sample, extra_repeats=8,
                        cycles_per_stage=value, control_profile=str(control_path.relative_to(run)),
                        sample_profile=str(sample_path.relative_to(run))), indent=2) + "\n")
                else:
                    value, evidence = collect_once(case, executables[kind], args.device, input_folder,
                                                    folder, meta["tools"]["msprof"], args.profile, run)
                row.update(value=value, status="ok", evidence=str(evidence.relative_to(run)))
            except (ValueError, KeyError, RuntimeError, OSError) as exc:
                row.update(status="failed", value="")
                (folder / "error.txt").write_text(str(exc) + "\n")
            write_csv(run / "measurements.csv", measurements, FIELDS)
        print(f'{index + 1}/{len(cases)} {case["case_id"]}', flush=True)
    write_csv(run / "measurements.csv", measurements, FIELDS)
    summary = report(run)
    print(f'{sum(g["valid"] for g in summary)}/{len(cases)} comparable points; measured={sum(g["measured_valid"] for g in summary)}, predicted={sum(g["prediction_valid"] for g in summary)}; {run / "report.md"}')
    return 0 if all(g["status"] == "complete" for g in summary) else 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
