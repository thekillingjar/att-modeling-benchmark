#!/usr/bin/env python3
"""Regenerate ten representative configurations per API, with a versioned large-input case identity."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def tensor(shape, dtype, pattern="bounded_positive"):
    return dict(shape=shape, dtype=dtype, pattern=pattern)


def cases_for(item):
    name = item["instruction"]
    sizes = [4096, 5120, 6144, 7168, 8192]
    matrix_pairs = [(64,64), (80,64), (96,64), (112,64), (128,64),
                    (64,96), (80,96), (96,96), (112,96), (128,96)]
    binary = {"Add", "Sub", "Mul", "Div", "FloorDiv", "Pow", "Maximum", "Minimum", "Ge", "Eq", "Ne", "Gt", "Le", "Lt",
              "LogicalAnd", "LogicalOr", "BitwiseAnd"}
    comparisons = {"Ge", "Eq", "Ne", "Gt", "Le", "Lt"}
    result = []
    for i in range(10):
        dtype = "float16" if i < 5 else "float32"
        n = sizes[i % 5]
        rows = 64
        width = [64,80,96,112,128][i % 5]
        if (item["category"] in {"layout", "reduce"} and name != "Gather") or name == "Nddma":
            n = width
        if name in {"Any", "All", "ReduceAny", "ReduceAll"} and i >= 5:
            n += 80
        if name.startswith("Logical") and i >= 5:
            n += 256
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
                t["dtype"] = "int16" if i < 5 else "int32"
                t["pattern"] = "small_integer"
        if name in {"Where", "Select"}:
            inputs = [tensor([n], "bool", "alternating_bool"), tensor([n], dtype),
                      tensor([n], dtype, "bounded_positive_shifted")]
        if name == "Cast":
            output["dtype"] = "float32" if dtype == "float16" else "float16"
        if name == "Ceil2Int":
            output["dtype"] = "int32"
        if name == "ClipByValue":
            params.update(minimum=0.375, maximum=0.75)
        if name == "LeakyRelu":
            params["alpha"] = 0.125
        if item["category"] == "reduce":
            inputs = [tensor([rows, n], dtype)]
            output = tensor([rows], "int32" if name.startswith("ArgMax") else dtype)
            params.update(axis=1, keepdims=False)
            if name in {"Any", "All", "ReduceAny", "ReduceAll"}:
                inputs[0].update(dtype="bool", pattern="alternating_bool")
                output["dtype"] = "bool"
        if name.startswith("ArgMax"):
            dtype = "float32" if i < 5 else "int32"
            inputs = [tensor([rows, n], dtype, "argmax_ties")]
            output = tensor([rows], "int64")
            if name == "ArgMaxMultiRPhase2":
                inputs.append(tensor([rows, n], "int64", "original_indices"))
        if name == "Broadcast":
            shape = [1, n] if i < 5 else [n, 1]
            inputs = [tensor(shape, dtype)]
            output = tensor([64, n] if i < 5 else [n, 64], dtype)
        if name == "Transpose":
            inputs = [tensor([rows, n], dtype)]
            output = tensor([n, rows], dtype)
            params["perm"] = [1, 0]
        if name == "Gather":
            inputs = [tensor([n], dtype), tensor([n], "int32", "indices")]
            params.update(axis=0, index_limit=n)
        if name == "RemovePad":
            padded = ((n + 15) // 16) * 16 + 16
            inputs = [tensor([rows, padded], dtype)]
            output = tensor([rows, n], dtype)
            params.update(valid_width=n, padded_width=padded)
        if name == "Nddma":
            inputs = [tensor([rows, n], dtype)]
            output = tensor([rows, n], dtype)
            params.update(repeats=[rows, n], gm_strides=[n + 16, 1], ub_strides=[n, 1])
        if name == "MatMul" or name.startswith("Move"):
            m, k = matrix_pairs[i]
            width = 32
            inputs = [tensor([m, k], "float16"), tensor([k, width], "float16")]
            output = tensor([m, width], "float32")
            params.update(m=m, n=width, k=k, transpose_a=False, transpose_b=False)
        if name == "FlashSoftmax":
            # The flash API consumes a padded matrix and returns exp(x-max), not normalized probabilities.
            rows, n = [(64,64),(80,64),(96,64),(112,64),(64,128)][i % 5]
            inputs = [tensor([rows, n], dtype)]
            output = tensor([rows, n], dtype)
            params.update(count=n, axis=1)
        if name == "DropOut":
            inputs.append(tensor([n], "bool", "alternating_bool"))
            params["keep_probability"] = 0.5
        if name in {"Abs","Add","Sub","Mul","Maximum","Minimum","Relu","LeakyRelu",
                    "Neg","Sign","Tanh","Sigmoid","Gelu","Erf"}:
            inputs[0]["pattern"] = "signed_finite"
        outputs = [output]
        if name == "ArgMaxMultiRPhase1":
            outputs.append(tensor([rows], dtype))
        if name == "FlashSoftmax":
            outputs.extend([tensor([rows], "float32"), tensor([rows], "float32")])
        result.append(dict(case_id=f'{item["model_version"]}.{name}.large.{i + 1:03}', instruction=name,
                           model_version=item["model_version"], seed=20261130 + i,
                           inputs=inputs, output=output, outputs=outputs, params=params,
                           validation="hardware_validation_pending"))
    return result


def main():
    p = argparse.ArgumentParser(description="Regenerate cases from this repository's frozen catalog; no upstream dependency")
    p.parse_args()
    catalog = json.loads((ROOT / "catalog.json").read_text())
    inventory = catalog["inventory"]
    for item in inventory:
        item["cases"] = 10
    (ROOT / "catalog.json").write_text(json.dumps(catalog, indent=2) + "\n")
    (ROOT / "cases").mkdir(exist_ok=True)
    for item in inventory:
        (ROOT / "cases" / f'{item["instruction"]}.json').write_text(
            json.dumps(cases_for(item), indent=2, ensure_ascii=False) + "\n")
    print(f"{len(inventory)} APIs, {len(inventory) * 10} cases")


if __name__ == "__main__":
    main()
