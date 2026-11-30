#!/usr/bin/env python3
"""Export predictions offline or re-evaluate preserved measurements without running hardware."""
import argparse
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bench import ROOT, FIELDS, prepare, report, write_csv, digest_cases
from prediction_io import populate_predictions
from model import verify_bundle


def reevaluate(source,output,profile):
    source=source.resolve()
    meta=json.loads((source/"manifest.json").read_text())
    cases=json.loads((source/"cases.json").read_text())
    if digest_cases(cases)!=meta["cases_sha256"]:raise ValueError("source cases were modified")
    if meta.get("profile")!=profile:raise ValueError("profile differs from original run")
    if meta["source_commit"] != verify_bundle()["source_commit"]:
        raise ValueError("source run revision differs from bundled prediction baseline")
    with (source/"measurements.csv").open(newline="") as f:rows=list(csv.DictReader(f))
    targets={r["target"] for r in rows if r["status"]=="ok"}
    if len(targets)>1:raise ValueError("multiple targets in source run")
    target=meta.get("target") or next(iter(targets),"offline:"+profile)
    output.mkdir(parents=True,exist_ok=False)
    for name in ("manifest.json","cases.json","predictions.csv"):
        shutil.copy2(source/name,output/("original_"+name))
    shutil.copy2(source/"cases.json",output/"cases.json")
    shutil.copytree(ROOT/"models",output/"models")
    shutil.copy2(ROOT/"profiles"/(profile+".json"),output/"profile.json")
    # Keep original profiling in place. References explicitly point at original evidence, never fabricated copies.
    for r in rows:
        if r.get("evidence") and not Path(r["evidence"]).is_absolute():r["evidence"]=str(source/r["evidence"])
    write_csv(output/"measurements.csv",rows,FIELDS)
    meta.pop("predictions_sha256_before_measurement",None)
    meta["reevaluated_from"]=str(source)
    meta["original_measurements_sha256"]=hashlib.sha256((source/"measurements.csv").read_bytes()).hexdigest()
    (output/"manifest.json").write_text(json.dumps(meta,indent=2)+"\n")
    return target


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--profile",required=True,choices=["910b","950"])
    p.add_argument("--from-run",type=Path,help="preserved run; original data are never edited")
    p.add_argument("--instructions",nargs="+")
    args=p.parse_args()
    if args.from_run:
        if args.instructions:raise ValueError("reevaluation uses the original case set")
        target=reevaluate(args.from_run,args.output,args.profile)
    else:
        prepare(args.output,args.instructions,args.profile)
        target="offline:"+args.profile
    counts=populate_predictions(args.output,args.profile,target,retrospective=bool(args.from_run))
    summary=report(args.output)
    print(f"Predictions: {counts['comparable']}/{counts['total']}; upstream placeholders: {counts['placeholder']}")
    print(f"Measurements: {sum(g['measured_valid'] for g in summary)}; comparable measured points: {sum(g['valid'] for g in summary)}")
    print(args.output/"prediction_summary.json")
    return 0


if __name__=="__main__":
    try:sys.exit(main())
    except (ValueError,OSError,KeyError) as exc:
        print(f"ERROR: {exc}",file=sys.stderr);sys.exit(1)
