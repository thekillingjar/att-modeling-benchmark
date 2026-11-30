#!/usr/bin/env python3
"""Compare per-device error reports without pooling distinct hardware populations."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import report, write_csv


def compare(first, second, output):
    runs = {}
    definitions = {}
    for folder in (first, second):
        manifest = json.loads((folder / "manifest.json").read_text())
        profile = manifest.get("profile")
        if profile not in {"910b", "950"} or profile in runs:
            raise ValueError("one 910b run and one 950 run are required")
        if manifest.get("cann_version") != "9.2.0":
            raise ValueError("both runs must use CANN 9.2.0")
        cases = json.loads((folder / "cases.json").read_text())
        definitions[profile] = {c["case_id"].split(".", 1)[1]:
                                {k: c[k] for k in ("instruction", "seed", "inputs", "output", "outputs", "params") if k in c}
                               for c in cases}
        runs[profile] = {r["instruction"]: r for r in report(folder)}
    if definitions["910b"] != definitions["950"]:
        raise ValueError("device runs must contain identical input cases")
    rows = []
    for name in sorted(runs["910b"]):
        row = {"instruction": name}
        for profile in ("910b", "950"):
            for key in ("valid", "measured_valid", "expected", "mae", "mse", "unit", "status"):
                row[f"{profile}_{key}"] = runs[profile][name][key]
        rows.append(row)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    write_csv(output, rows, list(rows[0]))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_910b", type=Path)
    p.add_argument("run_950", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    rows = compare(args.run_910b, args.run_950, args.output)
    print(f"{len(rows)} APIs; separate 910b/950 MAE and MSE: {args.output}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)
