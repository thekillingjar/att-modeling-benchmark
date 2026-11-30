"""Validate the active CANN installation without importing any upstream project."""
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

from model import ROOT, load_profile, validate_soc


def cann_version(home):
    home = Path(home).resolve()
    candidates = [home / "version.info", home / "ascend_toolkit_install.info"]
    candidates.extend(home.glob("*-linux/ascend_toolkit_install.info"))
    if home.name.endswith("-linux"):
        candidates.append(home.parent / "version.info")
    records = []
    for path in candidates:
        if not path.is_file():
            continue
        text = path.read_text(errors="replace")
        versions = re.findall(r"^\s*(?:version|cann_version)\s*[:=]\s*([^\s]+)", text, re.I | re.M)
        records.extend(dict(path=str(path), version=v.strip('\"\''),
                            sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for v in versions)
    if not records:
        raise ValueError(f"cannot verify CANN version under {home}; expected version.info or ascend_toolkit_install.info")
    if any(r["version"] != "9.2.0" for r in records):
        raise ValueError(f"CANN 9.2.0 required, found {[r['version'] for r in records]}")
    return records


def preflight(profile_name, device):
    profile = load_profile(profile_name)
    if platform.system() != "Linux":
        raise RuntimeError("device runs require Linux with Ascend driver and CANN 9.2.0; use --prepare-only here")
    if device < 0:
        raise ValueError("device must be nonnegative")
    home = os.environ.get("ASCEND_HOME_PATH")
    if not home:
        raise RuntimeError("source CANN 9.2.0 set_env.sh first (ASCEND_HOME_PATH is missing)")
    records = cann_version(home)
    executables = {}
    for name in ("msprof", "npu-smi", "cmake"):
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
    info = subprocess.run([executables["npu-smi"], "info"], capture_output=True, text=True, timeout=30)
    if info.returncode:
        raise RuntimeError("npu-smi info failed")
    return dict(target=identity["soc"], device=device, profile=profile_name, cann_version="9.2.0",
                cann_version_evidence=records, acl_library=identity["library"], tools=executables,
                host=platform.node(), platform=platform.platform(), device_info=info.stdout,
                visible_devices=os.environ.get("ASCEND_RT_VISIBLE_DEVICES", ""))
