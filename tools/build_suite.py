#!/usr/bin/env python3
"""Freeze explicit ATT evaluator registrations and 50 input configurations per API."""
import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def classify(name):
    if name.startswith("Move") or name in {"Load", "Store", "Nddma", "Ub2ub"}:
        return "memory"
    if name.startswith(("Reduce", "ArgMax")) or name in {"Max", "Min", "Sum", "Mean", "Prod", "Any", "All"}:
        return "reduce"
    if name in {"Broadcast", "Transpose", "Gather", "RemovePad"}:
        return "layout"
    if name in {"MatMul", "DropOut", "FlashSoftmax"}:
        return "special"
    return "elementwise"


def tensor(shape, dtype, pattern="bounded_positive"):
    return dict(shape=shape, dtype=dtype, pattern=pattern)


def cases_for(item):
    name = item["instruction"]
    # 25 distinct sizes per dtype: tiny, register boundaries, tails, larger repeats.
    sizes = [1, 7, 8, 15, 16, 31, 32, 33, 63, 64, 65, 127, 128,
             129, 255, 256, 257, 511, 512, 513, 1023, 1024, 2048, 4096, 8192]
    binary = {"Add", "Sub", "Mul", "Div", "Pow", "Maximum", "Minimum", "Ge", "Eq", "Ne", "Gt", "Le", "Lt",
              "LogicalAnd", "LogicalOr", "BitwiseAnd"}
    comparisons = {"Ge", "Eq", "Ne", "Gt", "Le", "Lt"}
    result = []
    for i in range(50):
        dtype = "float16" if i < 25 else "float32"
        n = sizes[i % 25]
        if i >= 25 and (name.startswith("Logical") or name in {"Any", "All", "ReduceAny", "ReduceAll"}):
            n += 8192
        params = dict(count=n, call_count=1, block_dim=1)
        inputs = [tensor([n], dtype)]
        output = tensor([n], dtype)
        if name in binary:
            inputs.append(tensor([n], dtype, "bounded_positive_shifted"))
        if name in comparisons or name in {"Isnan", "IsFinite", "IsInf"}:
            output["dtype"] = "bool"
        if name in {"Isnan", "IsFinite", "IsInf"}:
            inputs[0]["pattern"] = "special_values"
        if name.startswith("Logical"):
            for t in inputs + [output]:
                t["dtype"] = "bool"
                t["pattern"] = "alternating_bool"
        if name == "BitwiseAnd":
            for t in inputs + [output]:
                t["dtype"] = "int16" if i < 25 else "int32"
                t["pattern"] = "small_integer"
        if name in {"Where", "Select"}:
            inputs = [tensor([n], "bool", "alternating_bool"), tensor([n], dtype),
                      tensor([n], dtype, "bounded_positive_shifted")]
        if name == "Cast":
            output["dtype"] = "float32" if dtype == "float16" else "float16"
        if name == "Ceil2Int":
            output["dtype"] = "int32"
        if item["category"] == "reduce":
            rows = 1 + i % 4
            inputs = [tensor([rows, n], dtype)]
            output = tensor([rows], "int32" if name.startswith("ArgMax") else dtype)
            params.update(axis=1, keepdims=False)
            if name in {"Any", "All", "ReduceAny", "ReduceAll"}:
                inputs[0].update(dtype="bool", pattern="alternating_bool")
                output["dtype"] = "bool"
        if name == "Broadcast":
            shape = [1, n] if i % 2 else [n, 1]
            inputs = [tensor(shape, dtype)]
            output = tensor([4, n] if i % 2 else [n, 4], dtype)
        if name == "Transpose":
            inputs = [tensor([4, n], dtype)]
            output = tensor([n, 4], dtype)
            params["perm"] = [1, 0]
        if name == "Gather":
            inputs = [tensor([n], dtype), tensor([n], "int32", "indices")]
            params.update(axis=0, index_limit=n)
        if name == "RemovePad":
            padded = ((n + 15) // 16) * 16 + 16
            inputs = [tensor([4, padded], dtype)]
            output = tensor([4, n], dtype)
            params.update(valid_width=n, padded_width=padded)
        if name == "Nddma":
            inputs = [tensor([4, n], dtype)]
            output = tensor([4, n], dtype)
            params.update(repeats=[4, n], gm_strides=[n + 16, 1], ub_strides=[n, 1])
        if name == "MatMul":
            m, k, width = 16 * (1 + i % 5), 16 * (1 + (i // 5) % 5), 16 * (1 + i // 25)
            inputs = [tensor([m, k], "float16"), tensor([k, width], "float16")]
            output = tensor([m, width], "float32")
            params.update(m=m, n=width, k=k, transpose_a=False, transpose_b=False)
        if name == "FlashSoftmax":
            inputs = [tensor([4, n], dtype)]
            output = tensor([4, n], dtype)
            params["axis"] = 1
        if name == "DropOut":
            inputs.append(tensor([n], "bool", "alternating_bool"))
            params["keep_probability"] = 0.5
        result.append(dict(case_id=f'{item["model_version"]}.{name}.{i + 1:03}', instruction=name,
                           model_version=item["model_version"], seed=20261130 + i,
                           inputs=inputs, output=output, params=params,
                           validation="ready" if name == "IsInf" else "adapter_validation_required"))
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    args = p.parse_args()
    source = args.source.resolve()
    const = (source / "autofuse/att/base/att_const_values.h").read_text()
    constants = dict(re.findall(r'\b(k\w+)\s*=\s*"([^\"]+)"', const))
    files = {
        "v35": "autofuse/v35/att/api_perf_register/ascir_api_perf_v2.cpp",
        "v1": "autofuse/att/gen_model_info/api_perf_register/v1/ascir_api_perf_v1.cpp",
        "common": "autofuse/att/gen_model_info/api_perf_register/ascendc_api_perf.cpp",
    }
    inventory, seen = [], set()
    for version, path in files.items():
        content = (source / path).read_text()
        for m in re.finditer(r'REGISTER_EVAL_FUNC(?:_TAG)?\((k\w+),\s*(?:V2,\s*)?([\w:]+)\)', content):
            key, function = m.groups()
            name = key[1:]
            if version == "common" and name not in {"MatMul", "DropOut"}:
                continue
            if name in seen:
                continue
            seen.add(name)
            inventory.append(dict(instruction=name, ascir_name=constants.get(key, name), model_version=version,
                                  category=classify(name), evaluator=function, source=path,
                                  line=content[:m.start()].count("\n") + 1,
                                  model_kind="explicit_evaluator", cases=50,
                                  adapter="isinf" if name == "IsInf" else "not_implemented"))
    # v35 deliberately reuses these v1 evaluators (no V2-tagged registration).
    for item in inventory:
        if item["instruction"] in {"Gather", "Ub2ub"}:
            item["model_version"] = "v35"
            item["model_kind"] = "reused_v1_evaluator"
    # Select is an ASCIR alias of Where, with the same evaluator.
    where = next(x for x in inventory if x["instruction"] == "Where")
    inventory = [x for x in inventory if x["instruction"] != "Select"]
    inventory.append(dict(where, instruction="Select", ascir_name="Select", model_kind="alias_of_Where"))
    inventory.sort(key=lambda x: (x["model_version"], x["instruction"]))
    paths = list(files.values()) + [
        "autofuse/v35/att/api_perf_register/ascendc_regbase_perf.cpp",
        "autofuse/v35/att/api_perf_register/perf_param_v2.cpp",
        "autofuse/v35/att/api_perf_register/perf_param_v2.h",
        "autofuse/att/gen_model_info/api_perf_register/soc_perf_config_data.cpp",
    ]
    manifest = dict(source_commit=subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip(),
                    source_dirty=bool(subprocess.check_output(["git", "-C", str(source), "status", "--porcelain"], text=True)),
                    source_files={path: hashlib.sha256((source / path).read_bytes()).hexdigest() for path in paths},
                    inventory=inventory, scope="Explicit v35 evaluators, earlier listed v1/common evaluators and Select alias; generic UnitVector excluded.")
    (ROOT / "catalog.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    (ROOT / "cases").mkdir(exist_ok=True)
    for item in inventory:
        (ROOT / "cases" / f'{item["instruction"]}.json').write_text(
            json.dumps(cases_for(item), indent=2, ensure_ascii=False) + "\n")
    print(f"{len(inventory)} APIs, {len(inventory) * 50} cases")


if __name__ == "__main__":
    main()
