"""Prepare native wire requests, physical input layouts and independent output verification."""
import hashlib
import json
import math
import struct
import shutil
from pathlib import Path

from bench import input_bytes
from reference import golden, pack, unpack

CPP_TYPES = {"float16": "half", "float32": "float", "bool": "uint8_t", "int16": "int16_t",
             "int32": "int32_t", "int64": "int64_t"}
WIDTHS = {"float16": 2, "float32": 4, "bool": 1, "int16": 2, "int32": 4, "int64": 8}
CUBE = {"MatMul", "MoveGmToL1", "MoveL2ToL1", "MoveL1ToL0a", "MoveL1ToL0b", "MoveL0cToGm", "MoveL0cToL2"}


def types_for(case):
    dtype = case["output"]["dtype"] if case["instruction"] in {"Where", "Select"} else case["inputs"][0]["dtype"]
    return CPP_TYPES[dtype], CPP_TYPES[case["output"]["dtype"]]


def scope_for(name):
    if name in {"Load", "Nddma"}: return "AIV_MTE2"
    if name == "Store": return "AIV_MTE3"
    if name == "MatMul": return "AIC_MAC"
    if name in {"MoveGmToL1", "MoveL2ToL1"}: return "AIC_MTE2"
    if name in {"MoveL1ToL0a", "MoveL1ToL0b"}: return "AIC_MTE1"
    if name in {"MoveL0cToGm", "MoveL0cToL2"}: return "AIC_FIXPIPE"
    return "AIV_VEC"


def measurement_note(name, profile):
    if name.startswith("Move"):
        return "paired_9_vs_1_target_stage_runs; (sample-control)/8; includes_stage_barriers; L2_residency_unverified"
    if name == "MatMul":
        return "paired_9_vs_1_Mmad_runs; (sample-control)/8; includes_stage_barriers"
    if name in {"ArgMaxMultiRPhase1", "ArgMaxMultiRPhase2"}:
        return "composite_phase_includes_scalar_index_processing; vector_cycles_not_total_latency"
    if name == "Transpose" and profile == "910b":
        return "gather_based_2d_transpose; not_a_dedicated_transpose_instruction"
    return "single_kernel_pipe_cycles; includes_wrapper_pipe_overhead"


def prepare_case(case, root, profile):
    name, params = case["instruction"], case["params"]
    directory = root / "inputs" / case["case_id"]
    directory.mkdir(parents=True)
    logical = [input_bytes(s, case["seed"] + i, params.get("index_limit")) for i, s in enumerate(case["inputs"])]
    expected = golden(case, logical)
    physical = list(logical)
    p = [0] * 7
    p[5] = 1
    scalar = [0.0] * 4
    shape = case["inputs"][0]["shape"]
    rows, cols = (shape[0], shape[-1]) if len(shape) == 2 else (1, shape[0])
    axis = 0
    if name in {"Where", "Select"}: rows, cols = 1, params["count"]
    if name == "Gather":
        size = WIDTHS[case["inputs"][0]["dtype"]]
        physical[1] = b"".join(struct.pack("<I", i * size) for i in unpack(logical[1], "int32"))
    if name == "Transpose" and profile == "910b":
        size = WIDTHS[case["inputs"][0]["dtype"]]
        physical.append(b"".join(struct.pack("<I", (r * cols + c) * size) for c in range(cols) for r in range(rows)))
    if name == "Nddma":
        p[0] = params["gm_strides"][0]
        size = WIDTHS[case["inputs"][0]["dtype"]]
        data = bytearray(rows * p[0] * size)
        for row in range(rows):
            data[row * p[0] * size:(row * p[0] + cols) * size] = logical[0][row * cols * size:(row + 1) * cols * size]
        physical[0] = bytes(data)
    if name == "RemovePad": p[0], p[1] = params["padded_width"], params["valid_width"]
    if name == "Broadcast":
        axis = 0 if shape[0] == 1 else 1
        p[0] = case["output"]["shape"][axis]
    if name == "ClipByValue": scalar[:2] = [params["minimum"], params["maximum"]]
    if name == "LeakyRelu": scalar[0] = params["alpha"]
    if name == "DropOut":
        # Official DropOut consumes a bit-packed mask, padded to 32 bytes.
        mask = unpack(logical[1], "bool")
        packed = bytearray(((len(mask) + 255) // 256) * 32)
        for i, value in enumerate(mask): packed[i // 8] |= int(value) << (i % 8)
        physical[1] = bytes(packed)
        p[0], scalar[0] = len(packed), params["keep_probability"]
    p[6] = 32 * 1024
    # Maximize the bounded scratch region for high-level APIs; account for all real buffers.
    local_inputs = [] if name in {"Load", "Nddma"} else physical
    allocated = sum((len(b) + 255) // 256 * 256 for b in local_inputs + expected)
    p[6] = min(96 * 1024, (160 * 1024 - allocated) // 256 * 256)
    if name in CUBE: p[6] = 0
    if p[6] < 4096 and name not in CUBE:
        raise ValueError(f"{case['case_id']}: insufficient UB scratch budget")
    fields = [params["count"], rows, cols, axis, params.get("m",0), params.get("n",0), params.get("k",0)]
    fields += [len(x) for x in physical] + [0] * (3 - len(physical))
    fields += [len(x) for x in expected] + [0] * (3 - len(expected))
    fields += p
    (directory / "request.bin").write_bytes(struct.pack("<20I4f", *fields, *scalar))
    files = []
    for prefix, blobs in (("input", physical), ("golden", expected)):
        for i, blob in enumerate(blobs):
            path = directory / f"{prefix}_{i}.bin"
            path.write_bytes(blob)
            files.append(dict(path=path.name, bytes=len(blob), sha256=hashlib.sha256(blob).hexdigest()))
    manifest = dict(case_id=case["case_id"], profile=profile, physical_layout="explicit request.bin + input files",
                    files=files, scratch_bytes=p[6], logical_case=case,
                    measurement_note=measurement_note(name,profile))
    (directory / "manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    return directory


def repeated_stage_input(directory, repeats=9):
    if repeats <= 1:
        raise ValueError("repeated-stage run needs more than one execution")
    result = directory / "repeated"
    result.mkdir()
    for path in directory.glob("*.bin"):
        if path.name != "request.bin": shutil.copy2(path, result / path.name)
    request = list(struct.unpack("<20I4f", (directory / "request.bin").read_bytes()))
    request[18] = repeats  # params[5], target stage repeats
    (result / "request.bin").write_bytes(struct.pack("<20I4f", *request))
    return result


def verify_outputs(case, inputs, outputs):
    checks = []
    for i, spec in enumerate(case.get("outputs", [case["output"]])):
        target = outputs / f"output_{i}.bin"
        if not target.is_file(): raise ValueError(f"missing output {i}")
        actual, expected = target.read_bytes(), (inputs / f"golden_{i}.bin").read_bytes()
        if len(actual) != len(expected): raise ValueError(f"output {i} size mismatch")
        dtype = spec["dtype"]
        if dtype in {"bool", "int16", "int32", "int64"}:
            if actual != expected: raise ValueError(f"output {i}: exact comparison failed")
        else:
            # Explicit tolerance for fp16 arithmetic/approximate math and tree reduction ordering.
            tolerance = 0.005 if dtype == "float16" else 0.0005
            for j, (a, b) in enumerate(zip(unpack(actual,dtype),unpack(expected,dtype))):
                if math.isnan(b):
                    if not math.isnan(a): raise ValueError(f"output {i}[{j}]: expected NaN")
                elif math.isinf(b):
                    if a != b: raise ValueError(f"output {i}[{j}]: infinity mismatch")
                elif not math.isfinite(a) or abs(a-b) > tolerance * (1 + abs(b)):
                    raise ValueError(f"output {i}[{j}]: expected {b}, got {a}")
        checks.append(dict(output=i, elements=math.prod(spec["shape"]), status="PASS"))
    return checks
