#!/usr/bin/env python3
"""Convenience entry for standalone 950 IsInf (no upstream checkout required)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from profiler import profile_value
from tools.run_device import main


if __name__ == "__main__":
    try:
        sys.exit(main([*sys.argv[1:], "--profile", "950", "--instructions", "IsInf"]))
    except (RuntimeError, ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
