"""Standalone frozen ATT formula transcriptions, with explicit device boundaries."""
import hashlib
import json
import re
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load_profile(name):
    if name not in {"910b", "950"}:
        raise ValueError(f"unknown profile: {name}")
    return json.loads((ROOT / "profiles" / f"{name}.json").read_text())


def verify_bundle():
    provenance = json.loads((ROOT / "models/provenance.json").read_text())
    for name, expected in provenance["bundled_files"].items():
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("model bundle paths must stay inside models/")
        if hashlib.sha256((ROOT / "models" / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"frozen model checksum mismatch: {name}")
    expected = provenance.get("formula_engine_sha256")
    if expected and hashlib.sha256((ROOT / "att_predictions.py").read_bytes()).hexdigest() != expected:
        raise ValueError("prediction formula engine checksum mismatch")
    return provenance


def bundle_hash():
    verify_bundle()
    return hashlib.sha256((ROOT / "models/provenance.json").read_bytes()).hexdigest()


def validate_soc(profile, soc):
    if re.fullmatch(profile["soc_pattern"], soc) is None:
        raise ValueError(f"{soc!r} does not match {profile['name']}; do not relabel devices")


def predict(case, profile_name):
    """Evaluate a named ATT route, or return a precise source-backed comparability exclusion."""
    from att_predictions import common, predict_v1, predict_v2, NotComparable
    from native_cases import scope_for
    profile = load_profile(profile_name)
    verify_bundle()
    if case["params"].get("call_count") != 1 or case["params"].get("block_dim") != 1:
        raise ValueError("models require call_count=block_dim=1")
    if case["instruction"] in profile.get("unsupported_apis", {}):
        return dict(status="unsupported", reason="hardware_api_unavailable", value=None, raw_value=None,
                    source=profile["unsupported_apis"][case["instruction"]], model_kind="hardware_exclusion")
    try:
        value = common(case)
        if value is None:
            value = (predict_v1 if profile_name == "910b" else predict_v2)(case)
        if value["scope"] != scope_for(case["instruction"]):
            raise ValueError("predictor/measurement pipe mismatch")
        return value
    except NotComparable as exc:
        return dict(status="unsupported",reason=exc.reason,value=None,raw_value=exc.raw_value,
                    raw_scope="AIC_MTE2" if case["instruction"]=="MatMul" else scope_for(case["instruction"]),
                    source=exc.source,model_kind="comparability_exclusion")


def support_matrix(catalog, profile_name):
    profile = load_profile(profile_name)
    rows = []
    for item in catalog["inventory"]:
        cases = json.loads((ROOT / "cases" / (item["instruction"] + ".json")).read_text())
        predictions = [predict(c, profile_name) for c in cases]
        valid = sum(p["status"] == "ok" for p in predictions)
        rows.append(dict(instruction=item["instruction"], profile=profile_name, cases=len(cases),
                         native_source=f'native/api/{item["instruction"]}.asc',
                         native_adapter=item["instruction"] in profile["native_apis"],
                         exclusion=profile.get("unsupported_apis", {}).get(item["instruction"], ""),
                         predictor=valid > 0, prediction_cases=valid,
                         prediction_reasons=";".join(sorted({p["reason"] for p in predictions if p["reason"]})),
                         model_kinds=";".join(sorted({p["model_kind"] for p in predictions})),
                         hardware_validation="pending"))
    return rows
