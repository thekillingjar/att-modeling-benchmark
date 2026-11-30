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
        if Path(name).name != name:
            raise ValueError("model bundle filenames must be local")
        if hashlib.sha256((ROOT / "models" / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"frozen model checksum mismatch: {name}")
    return provenance


def bundle_hash():
    verify_bundle()
    return hashlib.sha256((ROOT / "models/provenance.json").read_bytes()).hexdigest()


def validate_soc(profile, soc):
    if re.fullmatch(profile["soc_pattern"], soc) is None:
        raise ValueError(f"{soc!r} does not match {profile['name']}; do not relabel devices")


def predict(case, profile_name):
    """A missing/ambiguous physical unit is not silently interpreted as cycles."""
    profile = load_profile(profile_name)
    verify_bundle()
    model = json.loads((ROOT / "models" / profile["model_file"]).read_text())
    name = case["instruction"]
    spec = model["apis"].get(name)
    if spec is None:
        return dict(status="unsupported", reason="model_not_ported", value=None, raw_value=None)
    count = case["params"]["count"]
    dtype = case["inputs"][0]["dtype"]
    if case["params"]["call_count"] != 1 or case["params"]["block_dim"] != 1:
        raise ValueError("bundled models require call_count=block_dim=1")
    if dtype not in {"float16", "float32"} or any(t["shape"] != [count] for t in case["inputs"]):
        raise ValueError("bundled models require contiguous 1-D fp16/fp32 inputs")
    output_dtype = "bool" if name == "IsInf" else dtype
    if case["output"]["shape"] != [count] or case["output"]["dtype"] != output_dtype:
        raise ValueError("unsupported output layout or dtype")
    if model["kind"] == "linear":
        coeff = spec["model_params"][dtype + "to" + output_dtype]
        # Upstream JSON parameters are read into float, not double.
        f32 = lambda value: struct.unpack("<f", struct.pack("<f", value))[0]
        value = f32(coeff["k"]) * count + f32(coeff["b"])
    else:
        repeat = (count + (127 if dtype == "float16" else 63)) // (128 if dtype == "float16" else 64)
        value = model["head"] + spec[dtype]["latency"] + spec[dtype]["throughput"] * repeat
    return dict(status="ok" if model["unit"] else "unsupported",
                reason="" if model["unit"] else "v1_physical_unit_unconfirmed",
                value=value if model["unit"] else None, raw_value=value,
                unit=model["unit"], scope=model["pipe"], model=profile["model_file"])


def support_matrix(catalog, profile_name):
    profile = load_profile(profile_name)
    model = json.loads((ROOT / "models" / profile["model_file"]).read_text())
    return [dict(instruction=item["instruction"], profile=profile_name, cases=50,
                 native_source=f'native/api/{item["instruction"]}.asc',
                 native_adapter=item["instruction"] in profile["native_apis"],
                 exclusion=profile.get("unsupported_apis", {}).get(item["instruction"], ""),
                 predictor=item["instruction"] in model["apis"],
                 unit_verified=bool(model["unit"]) and item["instruction"] in model["apis"],
                 hardware_validation="pending") for item in catalog["inventory"]]
