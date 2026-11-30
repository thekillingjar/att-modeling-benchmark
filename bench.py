#!/usr/bin/env python3
"""ATT benchmark cases, input materialization and strict error reporting (stdlib only)."""
import argparse
import csv
import hashlib
import json
import math
import random
import statistics
import struct
import sys
from math import prod  # Compatibility for callers using `from bench import prod`.
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FIELDS = ["case_id", "status", "value", "unit", "scope", "target", "source_commit", "evidence", "repetition"]


def read_cases(root=ROOT):
    catalog = json.loads((root / "catalog.json").read_text())
    cases = []
    for item in catalog["inventory"]:
        rows = json.loads((root / "cases" / (item["instruction"] + ".json")).read_text())
        if len(rows) != item["cases"] or any(c["instruction"] != item["instruction"] for c in rows):
            raise ValueError(f'{item["instruction"]}: expected exactly {item["cases"]} matching cases')
        cases.extend(rows)
    if len({c["case_id"] for c in cases}) != len(cases):
        raise ValueError("duplicate case IDs")
    return catalog, cases


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def digest_cases(cases):
    return hashlib.sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest()


def prepare(output, instructions=None, profile=None):
    catalog, cases = read_cases()
    if instructions:
        names = set(instructions)
        if names - {c["instruction"] for c in cases}:
            raise ValueError("unknown instruction")
        cases = [c for c in cases if c["instruction"] in names]
    metadata = {}
    if profile:
        from model import load_profile, bundle_hash, support_matrix
        config = load_profile(profile)
        metadata = dict(profile=profile, architecture=config["architecture"], cann_version=None,
                        expected_cann_version=config["cann_version"], cann_version_checked=False,
                        model_family=config["model_family"], model_bundle_sha256=bundle_hash())
        # IDs identify the device profile, not the upstream version that first registered an API.
        cases = [dict(c, case_id=profile + "." + c["case_id"].split(".", 1)[1],
                      model_version=config["model_family"]) for c in cases]
    output.mkdir(parents=True, exist_ok=False)
    if profile:
        selected = {c["instruction"] for c in cases}
        matrix = [r for r in support_matrix(catalog, profile) if r["instruction"] in selected]
        write_csv(output / "support.csv", matrix, list(matrix[0]))
        # Bundle a copy: transported run artifacts do not depend on the original checkout.
        import shutil
        shutil.copytree(ROOT / "models", output / "models")
        shutil.copy2(ROOT / "profiles" / (profile + ".json"), output / "profile.json")
    (output / "cases.json").write_text(json.dumps(cases, indent=2) + "\n")
    (output / "manifest.json").write_text(json.dumps(dict(
        source_commit=catalog["source_commit"], source_files=catalog["source_files"],
        cases_sha256=digest_cases(cases), runs_per_case=5,
        note="Predictions must be frozen before measuring; no fitting on evaluation cases.", **metadata), indent=2) + "\n")
    rows = [dict(case_id=c["case_id"], status="pending", value="", unit="cycles", scope="",
                 target="", source_commit=catalog["source_commit"], evidence="", repetition="") for c in cases]
    write_csv(output / "predictions.csv", rows, FIELDS)
    # Empty value is intentional. Missing points must never be represented as zero.
    write_csv(output / "measurements.csv", [dict(r, repetition=i) for r in rows for i in range(5)], FIELDS)


def input_bytes(spec, seed, index_limit=None):
    rng = random.Random(seed)
    count = math.prod(spec["shape"])
    dtype, pattern = spec["dtype"], spec["pattern"]
    formats = {"float16": "e", "float32": "f", "int16": "h", "int32": "i", "int64": "q", "bool": "?"}
    out = bytearray()
    for i in range(count):
        if pattern == "special_values":
            value = [0.0, -0.0, 1.0, float("inf"), -1.0, -float("inf"), float("nan"), 0.5][i % 8]
        elif pattern == "alternating_bool":
            value = bool(i % 2)
        elif pattern == "indices":
            value = i % index_limit
        elif pattern == "small_integer":
            value = rng.randrange(0, 64)
        elif pattern == "argmax_ties":
            value = (i % 13) - 6
        elif pattern == "original_indices":
            value = i * 3 + 7
        elif pattern == "signed_finite":
            value = 0.0 if i % 8 == 0 else (rng.random() * 3.5 - 1.75)
        else:
            # Positive, finite and nonzero: valid domain for ln/sqrt/div/pow.
            value = 0.25 + rng.random() * (0.5 if pattern.endswith("shifted") else 0.75)
        out.extend(struct.pack("<" + formats[dtype], value))
    return bytes(out)


def materialize(output, instructions=None):
    _, cases = read_cases()
    if instructions:
        unknown = set(instructions) - {c["instruction"] for c in cases}
        if unknown:
            raise ValueError(f"unknown instructions: {unknown}")
        cases = [c for c in cases if c["instruction"] in instructions]
    output.mkdir(parents=True, exist_ok=False)
    for c in cases:
        folder = output / c["case_id"]
        folder.mkdir()
        metadata = dict(c, files=[])
        for i, spec in enumerate(c["inputs"]):
            payload = input_bytes(spec, c["seed"] + i, c["params"].get("index_limit"))
            name = f"input_{i}.bin"
            (folder / name).write_bytes(payload)
            metadata["files"].append(dict(file=name, bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest()))
        (folder / "case.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return len(cases)


def load_values(path, cases, commit, measured, expected_target=None):
    known = {c["case_id"] for c in cases}
    values, seen = {}, set()
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        if not set(FIELDS).issubset(reader.fieldnames or []):
            raise ValueError(f"{path}: missing columns")
        for line, row in enumerate(reader, 2):
            cid = row["case_id"]
            if cid not in known:
                raise ValueError(f"{path}:{line}: unknown case {cid}")
            rep = row["repetition"] if measured else "prediction"
            if measured and rep not in {"0", "1", "2", "3", "4"}:
                raise ValueError(f"{cid}: repetition must be 0..4")
            key = (cid, rep)
            if key in seen:
                raise ValueError(f"{cid}: duplicate {rep}")
            seen.add(key)
            if row["status"] not in {"pending", "failed", "unsupported", "ok"}:
                raise ValueError(f"{cid}: unknown status")
            if row["status"] != "ok":
                if row["value"].strip():
                    raise ValueError(f"{cid}: non-ok point must have empty value")
                continue
            v = float(row["value"])
            if not math.isfinite(v) or v < 0 or (measured and v == 0):
                raise ValueError(f"{cid}: invalid numeric value")
            if row["unit"] not in {"cycles", "us"}:
                raise ValueError(f"{cid}: unit must be cycles or us")
            if any(not row[k].strip() for k in ("scope", "target", "evidence")):
                raise ValueError(f"{cid}: scope, full target and evidence required")
            if expected_target and row["target"] != expected_target:
                raise ValueError(f"{cid}: target differs from run manifest")
            if row["source_commit"] != commit:
                raise ValueError(f"{cid}: source revision mismatch")
            values.setdefault(cid, []).append((v, row))
    return values


def metrics(errors):
    if not errors:
        return dict(mae=None, mse=None, rmse=None, bias=None)
    mse = statistics.fmean(e * e for e in errors)
    return dict(mae=statistics.fmean(abs(e) for e in errors), mse=mse,
                rmse=math.sqrt(mse), bias=statistics.fmean(errors))


def report(run):
    cases = json.loads((run / "cases.json").read_text())
    manifest = json.loads((run / "manifest.json").read_text())
    if digest_cases(cases) != manifest["cases_sha256"]:
        raise ValueError("case content changed after prepare")
    for frozen_key in ("predictions_sha256_before_measurement", "predictions_sha256_at_reevaluation"):
        if frozen_key not in manifest:
            continue
        actual = hashlib.sha256((run / "predictions.csv").read_bytes()).hexdigest()
        if actual != manifest[frozen_key]:
            raise ValueError("predictions changed after measurement started")
    kinds = {}
    prediction_details = {}
    if "prediction_details_sha256" in manifest:
        details_path = run / "prediction_details.json"
        if hashlib.sha256(details_path.read_bytes()).hexdigest() != manifest["prediction_details_sha256"]:
            raise ValueError("prediction details changed after freezing")
        kinds = {r["case_id"]: r.get("model_kind", "unspecified") for r in json.loads(details_path.read_text())}
        prediction_details = {r["case_id"]: r for r in json.loads(details_path.read_text())}
    pred = load_values(run / "predictions.csv", cases, manifest["source_commit"], False, manifest.get("target"))
    measured = load_values(run / "measurements.csv", cases, manifest["source_commit"], True, manifest.get("target"))
    groups, points = {}, []
    for c in cases:
        cid, name = c["case_id"], c["instruction"]
        g = groups.setdefault(name, dict(instruction=name, expected=0, valid=0, missing=0,
                                        measured_valid=0, prediction_valid=0,
                                        placeholder_predictions=0,
                                        errors=[], unit=None, scope=None, target=None))
        g["expected"] += 1
        pv, mv = pred.get(cid, []), measured.get(cid, [])
        point = dict(case_id=cid, instruction=name, predicted=None, measured=None, error=None,
                     raw_predicted=prediction_details.get(cid, {}).get("raw_value"),
                     raw_prediction_scope=prediction_details.get(cid, {}).get("raw_scope", prediction_details.get(cid, {}).get("scope", "")),
                     prediction_reason=prediction_details.get(cid, {}).get("reason", ""),
                     prediction_kind=kinds.get(cid, "unspecified"),
                     status="missing_prediction" if not pv else "incomplete_measurement")
        if pv:
            g["prediction_valid"] += 1
            g["placeholder_predictions"] += kinds.get(cid) == "upstream_placeholder"
            point["predicted"] = pv[0][0]
        if len(mv) == manifest["runs_per_case"]:
            reference = mv[0][1]
            if any(any(row[k] != reference[k] for k in ("unit", "scope", "target")) for _, row in mv):
                raise ValueError(f"{cid}: measurement repetitions have inconsistent metadata")
            g["measured_valid"] += 1
            point["measured"] = statistics.median(v for v, _ in mv)
        if pv and len(mv) == manifest["runs_per_case"]:
            reference = pv[0][1]
            for _, r in mv:
                if any(r[k] != reference[k] for k in ("unit", "scope", "target", "source_commit")):
                    raise ValueError(f"{cid}: prediction/measurement metadata mismatch")
            for k in ("unit", "scope", "target"):
                if g[k] is not None and g[k] != reference[k]:
                    raise ValueError(f"{name}: cannot mix {k} within instruction")
                g[k] = reference[k]
            p = pv[0][0]
            m = statistics.median(v for v, _ in mv)
            point.update(predicted=p, measured=m, error=p - m, status="ok")
            g["errors"].append(p - m)
            g["valid"] += 1
        else:
            g["missing"] += 1
        points.append(point)
    summary = []
    for g in groups.values():
        g.update(metrics(g.pop("errors")))
        g["status"] = "complete" if not g["missing"] else "incomplete"
        summary.append(g)
    # Preserve an audit of exactly which inputs produced this report.
    audit = {name: hashlib.sha256((run / name).read_bytes()).hexdigest()
             for name in ("cases.json", "manifest.json", "predictions.csv", "measurements.csv")}
    (run / "report.json").write_text(json.dumps(dict(summary=summary, points=points, input_sha256=audit,
        profile=manifest.get("profile"), cann_version=manifest.get("cann_version"),
        observed_soc=manifest.get("observed_soc"), device_identity_status=manifest.get("device_identity_status")), indent=2) + "\n")
    write_csv(run / "summary.csv", summary, list(summary[0]))
    write_csv(run / "points.csv", points, list(points[0]))
    lines = ["# ATT 预测误差报告", "", "每个样例取 5 次有效实测的中位数，再计算逐指令 MAE/MSE。",
             "MAE 单位与输入相同；MSE 单位为输入单位的平方。空值不参与误差计算。", "",
             "| 指令 | 可比较/已测/计划 | MAE | MSE | 单位 | 占位预测数 | 状态 |", "|---|---:|---:|---:|---|---:|---|"]
    for g in summary:
        fmt = lambda v: "—" if v is None else f"{v:.6g}"
        lines.append(f'| {g["instruction"]} | {g["valid"]}/{g["measured_valid"]}/{g["expected"]} | {fmt(g["mae"])} | {fmt(g["mse"])} | {g["unit"] or "—"} | {g["placeholder_predictions"]} | {g["status"]} |')
    (run / "report.md").write_text("\n".join(lines) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check")
    for cmd in ("prepare", "materialize"):
        p = sub.add_parser(cmd)
        p.add_argument("output", type=Path)
        p.add_argument("--instructions", nargs="+")
        if cmd == "prepare":
            p.add_argument("--profile", choices=["910b", "950"])
    p = sub.add_parser("report")
    p.add_argument("run", type=Path)
    args = parser.parse_args()
    if args.command == "check":
        catalog, cases = read_cases()
        print(f'{len(catalog["inventory"])} instructions, {len(cases)} cases; counts verified against catalog')
    elif args.command == "prepare":
        prepare(args.output, args.instructions, args.profile)
    elif args.command == "materialize":
        print(f"materialized {materialize(args.output, args.instructions)} cases")
    else:
        summary = report(args.run)
        print(f'{sum(g["valid"] for g in summary)}/{sum(g["expected"] for g in summary)} valid; {args.run / "report.md"}')
        return 0 if all(g["status"] == "complete" for g in summary) else 2
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
