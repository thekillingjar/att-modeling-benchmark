"""CPU goldens for every API. No CANN, numpy or Graph-autofusion dependency."""
import math
import struct

FORMATS = {"float16": "e", "float32": "f", "int16": "h", "int32": "i", "int64": "q", "bool": "?"}


def unpack(payload, dtype):
    return [v[0] for v in struct.iter_unpack("<" + FORMATS[dtype], payload)]


def pack(values, dtype):
    fmt = "<" + FORMATS[dtype]
    result = bytearray()
    for value in values:
        try:
            result.extend(struct.pack(fmt, value))
        except OverflowError:
            if dtype not in {"float16", "float32"}:
                raise
            result.extend(struct.pack(fmt, math.copysign(math.inf, value)))
    return bytes(result)


def golden(case, payloads):
    name, params = case["instruction"], case["params"]
    arrays = [unpack(p, s["dtype"]) for p, s in zip(payloads, case["inputs"])]
    a = arrays[0]
    b = arrays[1] if len(arrays) > 1 else None
    unary = {"Abs": abs, "Neg": lambda x: -x, "Exp": math.exp, "Ln": math.log,
             "Sqrt": math.sqrt, "Rsqrt": lambda x: 1 / math.sqrt(x), "Reciprocal": lambda x: 1 / x,
             "Relu": lambda x: max(x, 0), "LeakyRelu": lambda x: max(x, params["alpha"] * x),
             "Erf": math.erf, "Tanh": math.tanh, "Sigmoid": lambda x: 1 / (1 + math.exp(-x)),
             "Sign": lambda x: (x > 0) - (x < 0), "LogicalNot": lambda x: not x,
             "Ceil2Int": math.ceil, "IsInf": math.isinf, "Isnan": math.isnan, "IsFinite": math.isfinite,
             "ZerosLike": lambda x: 0, "Cast": lambda x: x,
             "Gelu": lambda x: 0.5 * x * (1 + math.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x ** 3))),
             "ClipByValue": lambda x: min(max(x, params["minimum"]), params["maximum"])}
    binary = {"Add": lambda x, y: x + y, "Sub": lambda x, y: x - y, "Mul": lambda x, y: x * y,
              "Div": lambda x, y: x / y, "FloorDiv": lambda x, y: math.floor(x / y), "Pow": pow,
              "Maximum": max, "Minimum": min, "Eq": lambda x, y: x == y, "Ne": lambda x, y: x != y,
              "Gt": lambda x, y: x > y, "Ge": lambda x, y: x >= y, "Lt": lambda x, y: x < y,
              "Le": lambda x, y: x <= y, "LogicalAnd": lambda x, y: bool(x and y),
              "LogicalOr": lambda x, y: bool(x or y), "BitwiseAnd": lambda x, y: x & y}
    if name in unary:
        result = [[unary[name](x) for x in a]]
    elif name in binary:
        result = [[binary[name](x, y) for x, y in zip(a, b)]]
    elif name in {"Where", "Select"}:
        result = [[x if mask else y for mask, x, y in zip(a, b, arrays[2])]]
    elif name in {"Load", "Store", "Ub2ub", "Nddma", "RemovePad"}:
        if name == "RemovePad":
            width, padded = params["valid_width"], params["padded_width"]
            result = [[x for i, x in enumerate(a) if i % padded < width]]
        else:
            result = [a]
    elif name == "Gather":
        result = [[a[i] for i in b]]
    elif name == "Broadcast":
        shape = case["inputs"][0]["shape"]
        dst = case["output"]["shape"]
        result = [a * dst[0] if shape[0] == 1 else [x for x in a for _ in range(dst[1])]]
    elif name == "Transpose":
        rows, cols = case["inputs"][0]["shape"]
        result = [[a[r * cols + c] for c in range(cols) for r in range(rows)]]
    elif name == "DropOut":
        result = [[x / params["keep_probability"] if m else 0 for x, m in zip(a, b)]]
    elif name == "MatMul" or name.startswith("Move"):
        m, n, k = params["m"], params["n"], params["k"]
        result = [[sum(a[i * k + t] * b[t * n + j] for t in range(k)) for i in range(m) for j in range(n)]]
    else:
        rows, cols = case["inputs"][0]["shape"]
        slices = [a[i * cols:(i + 1) * cols] for i in range(rows)]
        op = name.removeprefix("Reduce")
        reductions = {"Max": max, "Min": min, "Sum": sum, "Mean": lambda xs: sum(xs) / len(xs),
                      "Prod": math.prod, "Any": any, "All": all}
        if op in reductions:
            result = [[reductions[op](xs) for xs in slices]]
        elif name.startswith("ArgMax"):
            indices = [max(range(cols), key=lambda i: xs[i]) for xs in slices]
            if name == "ArgMaxMultiRPhase2":
                result = [[b[row * cols + index] for row, index in enumerate(indices)]]
            else:
                result = [indices]
                if name == "ArgMaxMultiRPhase1":
                    result.append([xs[i] for xs, i in zip(slices, indices)])
        elif name == "FlashSoftmax":
            maxima = [max(xs) for xs in slices]
            exps = [[math.exp(x - m) for x in xs] for xs, m in zip(slices, maxima)]
            result = [[x for xs in exps for x in xs], [sum(xs) for xs in exps], maxima]
        else:
            raise ValueError(f"missing golden: {name}")
    outputs = case.get("outputs", [case["output"]])
    if len(result) != len(outputs) or any(len(v) != math.prod(s["shape"]) for v, s in zip(result, outputs)):
        raise ValueError(f"golden shape mismatch: {name}")
    return [pack(v, s["dtype"]) for v, s in zip(result, outputs)]
