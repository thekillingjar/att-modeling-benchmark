"""Validate the active CANN installation without importing any upstream project."""
import os
import platform
import shutil
from pathlib import Path

from model import load_profile


def preflight(profile_name, device, build_only=False):
    load_profile(profile_name)
    if platform.system() != "Linux":
        raise RuntimeError("device runs require Linux with Ascend driver and CANN; use --prepare-only here")
    if device < 0:
        raise ValueError("device must be nonnegative")
    home = os.environ.get("ASCEND_HOME_PATH")
    if not home:
        raise RuntimeError("source CANN set_env.sh first (ASCEND_HOME_PATH is missing)")
    executables = {}
    for name in (("cmake",) if build_only else ("msprof", "cmake")):
        path = shutil.which(name)
        if not path:
            raise RuntimeError(f"missing {name}")
        executables[name] = str(Path(path).resolve())
    return dict(target="profile:" + profile_name, target_source="declared_profile",
                device_identity_status="not_observed", device=device, profile=profile_name,
                cann_version=None, cann_version_checked=False, tools=executables,
                host=platform.node(), platform=platform.platform(),
                visible_devices=os.environ.get("ASCEND_RT_VISIBLE_DEVICES", ""))
