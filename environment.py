"""Validate the active CANN installation without importing any upstream project."""
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from model import ROOT, load_profile, validate_soc


def preflight(profile_name, device):
    profile = load_profile(profile_name)
    if platform.system() != "Linux":
        raise RuntimeError("device runs require Linux with Ascend driver and CANN; use --prepare-only here")
    if device < 0:
        raise ValueError("device must be nonnegative")
    home = os.environ.get("ASCEND_HOME_PATH")
    if not home:
        raise RuntimeError("source CANN set_env.sh first (ASCEND_HOME_PATH is missing)")
    executables = {}
    for name in ("msprof", "cmake"):
        path = shutil.which(name)
        if not path:
            raise RuntimeError(f"missing {name}")
        executables[name] = str(Path(path).resolve())
    # A stale PATH must not select msprof from a different toolkit installation.
    home_path = Path(home).resolve()
    toolkit_root = home_path.parent if home_path.name.endswith("-linux") else home_path
    try:
        Path(executables["msprof"]).relative_to(toolkit_root)
    except ValueError as exc:
        raise ValueError("msprof is outside the active CANN installation; reload set_env.sh") from exc
    process = subprocess.run([sys.executable, str(ROOT / "tools/probe_device.py"), str(device)],
                             capture_output=True, text=True, timeout=30)
    if process.returncode:
        raise RuntimeError(f"device probe failed: {process.stderr.strip()}")
    records_out = [line[len("ATT_DEVICE="):] for line in process.stdout.splitlines() if line.startswith("ATT_DEVICE=")]
    if len(records_out) != 1:
        raise RuntimeError("device probe returned no unique identity")
    identity = json.loads(records_out[0])
    validate_soc(profile, identity["soc"])
    return dict(target=identity["soc"], device=device, profile=profile_name, cann_version=None, cann_version_checked=False,
                acl_library=identity["library"], tools=executables,
                host=platform.node(), platform=platform.platform(),
                visible_devices=os.environ.get("ASCEND_RT_VISIBLE_DEVICES", ""))
