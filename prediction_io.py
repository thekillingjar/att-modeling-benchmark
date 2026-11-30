"""Freeze standalone predictions for a run, and summarize exclusions before device work."""
import hashlib
import json
from collections import Counter
from pathlib import Path

from bench import FIELDS, write_csv
from model import predict, bundle_hash, verify_bundle
from native_cases import scope_for, measurement_note


def populate_predictions(run, profile, target, retrospective=False):
    run=Path(run)
    cases=json.loads((run/"cases.json").read_text())
    meta=json.loads((run/"manifest.json").read_text())
    if meta["source_commit"] != verify_bundle()["source_commit"]:
        raise ValueError("run source revision differs from bundled prediction baseline")
    rows=[];details=[];groups={}; raw_rows=[]
    for c in cases:
        p=predict(c,profile)
        rows.append(dict(case_id=c["case_id"],status=p["status"],value=p["value"] if p["value"] is not None else "",
                         unit="cycles",scope=scope_for(c["instruction"]),target=target,
                         source_commit=meta["source_commit"],evidence="prediction_details.json",repetition=""))
        details.append(dict(case_id=c["case_id"],measurement_note=measurement_note(c["instruction"],profile),**p))
        raw_rows.append(dict(case_id=c["case_id"], raw_predicted=p.get("raw_value"),
                             scope=p.get("raw_scope",p.get("scope","")),
                             comparable=p["status"]=="ok",reason=p["reason"],source=p["source"]))
        g=groups.setdefault(c["instruction"],dict(instruction=c["instruction"],cases=0,comparable=0,
                                                placeholder=0,reasons=Counter(),sources=set()))
        g["cases"]+=1;g["comparable"]+=p["status"]=="ok";g["placeholder"]+=p["model_kind"]=="upstream_placeholder"
        if p["reason"]:g["reasons"][p["reason"]]+=1
        g["sources"].add(p["source"])
    summary=[]
    for g in groups.values():
        summary.append(dict(g,reasons=dict(g["reasons"]),sources=sorted(g["sources"])))
    write_csv(run/"predictions.csv",rows,FIELDS)
    write_csv(run/"raw_predictions.csv",raw_rows,list(raw_rows[0]))
    (run/"prediction_details.json").write_text(json.dumps(details,indent=2)+"\n")
    counts=dict(total=len(cases),comparable=sum(g["comparable"] for g in summary),
                placeholder=sum(g["placeholder"] for g in summary),apis=summary,
                evaluation_mode="retrospective_no_refitting" if retrospective else "frozen_before_measurement")
    (run/"prediction_summary.json").write_text(json.dumps(counts,indent=2)+"\n")
    lines=["# 独立预测覆盖", "", f"可比较预测：{counts['comparable']}/{counts['total']}；其中原始占位模型：{counts['placeholder']}。",
           "", "原始占位模型的值来自 ATT 注册表，不代表专用模型。排除原因不会被替换成零预测。", "",
           "| API | 可比较/计划 | 占位模型点数 | 排除原因 |", "|---|---:|---:|---|"]
    for g in summary:
        reasons="; ".join(f"{key} ({value})" for key,value in g['reasons'].items()) or "—"
        lines.append(f"| {g['instruction']} | {g['comparable']}/{g['cases']} | {g['placeholder']} | {reasons} |")
    (run/"prediction_coverage.md").write_text("\n".join(lines)+"\n")
    meta["prediction_evaluation_mode"]=counts["evaluation_mode"]
    meta["model_bundle_sha256"]=bundle_hash()
    meta["predictions_sha256_before_measurement" if not retrospective else "predictions_sha256_at_reevaluation"] = hashlib.sha256((run/"predictions.csv").read_bytes()).hexdigest()
    meta["prediction_details_sha256"]=hashlib.sha256((run/"prediction_details.json").read_bytes()).hexdigest()
    (run/"manifest.json").write_text(json.dumps(meta,indent=2)+"\n")
    return counts
