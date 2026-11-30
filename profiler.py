"""Read one single-block API launch from a fresh profiling directory."""
import csv
import math


def profile_value(folder, kernel="isinf_perf_kernel", scope="AIV_VEC"):
    counters = {"AIV_VEC": ("aiv_total_cycles", "aiv_vec_ratio"),
                "AIV_MTE2": ("aiv_total_cycles", "aiv_mte2_ratio"),
                "AIV_MTE3": ("aiv_total_cycles", "aiv_mte3_ratio"),
                "AIC_MAC": ("aic_total_cycles", "aic_mac_ratio"),
                "AIC_MTE1": ("aic_total_cycles", "aic_mte1_ratio"),
                "AIC_MTE2": ("aic_total_cycles", "aic_mte2_ratio"),
                "AIC_FIXPIPE": ("aic_total_cycles", "aic_fixpipe_ratio")}
    total_key, ratio_key = counters[scope]
    values = []
    for path in folder.rglob("op_summary*.csv"):
        with path.open(newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if kernel.lower() not in row.get("OP Type", "").lower():
                    continue
                required = {"Block Num", total_key, ratio_key}
                if not required.issubset(row):
                    raise ValueError(f"missing required {scope} counters in {path}; no duration/cycle fallback allowed")
                blocks = float(row["Block Num"])
                total = float(row[total_key])
                text = row[ratio_key].strip()
                ratio = float(text.rstrip("%")) / (100 if text.endswith("%") else 1)
                if blocks != 1 or not math.isfinite(total) or total <= 0 or not 0 < ratio <= 1:
                    raise ValueError(f"invalid profiler counters in {path}")
                values.append((total * ratio, path))
    if len(values) != 1:
        raise ValueError(f"expected one {kernel} row, got {len(values)} in {folder}")
    return values[0]
