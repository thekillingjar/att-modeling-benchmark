#!/usr/bin/env python3
"""Regenerate ten representative configurations per API, preserving original case IDs."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def tensor(shape, dtype, pattern="bounded_positive"):
    return dict(shape=shape, dtype=dtype, pattern=pattern)


def cases_for(item):
    name = item["instruction"]
    # 25 distinct sizes per dtype: tiny, register boundaries, tails, larger repeats.
    sizes = [1, 7, 8, 15, 16, 31, 32, 33, 63, 64, 65, 127, 128,
             129, 255, 256, 257, 511, 512, 513, 1023, 1024, 2048, 4096, 8192]
    binary = {"Add", "Sub", "Mul", "Div", "FloorDiv", "Pow", "Maximum", "Minimum", "Ge", "Eq", "Ne", "Gt", "Le", "Lt",
              "LogicalAnd", "LogicalOr", "BitwiseAnd"}
    comparisons = {"Ge", "Eq", "Ne", "Gt", "Le", "Lt"}
    result = []
    for i in range(50):
        dtype = "float16" if i < 25 else "float32"
        n = sizes[i % 25]
        if item["category"] in {"layout", "reduce", "special"} and n == 8192:
            n = 4097
        if name == "Transpose" and n > 2048:
            # 910B Gather transpose holds input, output and uint32 offsets in UB simultaneously.
            n = 2049 if n == 4096 else 2050
        if i >= 25 and (name.startswith("Logical") or name in {"Any", "All", "ReduceAny", "ReduceAll"}):
            n += 8192
        if name == "ArgMaxMultiRPhase2":
            n = [1,2,3,4,7,8,15,16,17,31,32,33,63,64,65,127,128,129,255,256,257,511,512,513,1024][i % 25]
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
        if name == "ClipByValue":
            params.update(minimum=0.375, maximum=0.75)
        if name == "LeakyRelu":
            params["alpha"] = 0.125
        if item["category"] == "reduce":
            rows = 1 + i % 4
            inputs = [tensor([rows, n], dtype)]
            output = tensor([rows], "int32" if name.startswith("ArgMax") else dtype)
            params.update(axis=1, keepdims=False)
            if name in {"Any", "All", "ReduceAny", "ReduceAll"}:
                inputs[0].update(dtype="bool", pattern="alternating_bool")
                output["dtype"] = "bool"
        if name.startswith("ArgMax"):
            dtype = "float32" if i < 25 else "int32"
            inputs = [tensor([rows, n], dtype, "argmax_ties")]
            output = tensor([rows], "int64")
            if name == "ArgMaxMultiRPhase2":
                inputs.append(tensor([rows, n], "int64", "original_indices"))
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
        if name == "MatMul" or name.startswith("Move"):
            m, k, width = 16 * (1 + i % 5), 16 * (1 + (i // 5) % 5), 16 * (1 + i // 25)
            inputs = [tensor([m, k], "float16"), tensor([k, width], "float16")]
            output = tensor([m, width], "float32")
            params.update(m=m, n=width, k=k, transpose_a=False, transpose_b=False)
        if name == "FlashSoftmax":
            # The flash API consumes a padded matrix and returns exp(x-max), not normalized probabilities.
            n = 64 * (1 + i % 25)
            inputs = [tensor([4, n], dtype)]
            output = tensor([4, n], dtype)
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
            outputs.extend([tensor([4], "float32"), tensor([4], "float32")])
        result.append(dict(case_id=f'{item["model_version"]}.{name}.{i + 1:03}', instruction=name,
                           model_version=item["model_version"], seed=20261130 + i,
                           inputs=inputs, output=output, outputs=outputs, params=params,
                           validation="hardware_validation_pending"))
    # Preserve original IDs/seeds so old measurements can be matched without relabelling inputs.
    # fp16: 1/127/128/129/1024; fp32: 1/63/64/65/1024; specialized APIs retain their own parameters.
    selected = [0, 11, 12, 13, 21, 25, 33, 34, 35, 46]
    return [result[i] for i in selected]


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
