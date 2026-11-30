#!/usr/bin/env python3
"""Isolated ACL process: report the actual selected SoC, never a user-supplied label."""
import ctypes
import json
import os
import sys
from pathlib import Path


def probe(device):
    home = Path(os.environ["ASCEND_HOME_PATH"]).resolve()
    candidates = [home / "lib64/libascendcl.so", *home.glob("*-linux/lib64/libascendcl.so")]
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        raise RuntimeError("libascendcl.so not found in active CANN installation")
    lib = ctypes.CDLL(str(path))
    lib.aclInit.argtypes = [ctypes.c_char_p]
    lib.aclInit.restype = ctypes.c_int
    lib.aclrtSetDevice.argtypes = [ctypes.c_int]
    lib.aclrtSetDevice.restype = ctypes.c_int
    lib.aclrtGetSocName.argtypes = []
    lib.aclrtGetSocName.restype = ctypes.c_char_p
    lib.aclrtResetDevice.argtypes = [ctypes.c_int]
    lib.aclrtResetDevice.restype = ctypes.c_int
    lib.aclFinalize.argtypes = []
    lib.aclFinalize.restype = ctypes.c_int
    if lib.aclInit(None) != 0:
        raise RuntimeError("aclInit failed")
    selected = False
    try:
        if lib.aclrtSetDevice(device) != 0:
            raise RuntimeError("aclrtSetDevice failed")
        selected = True
        soc = lib.aclrtGetSocName()
        if not soc:
            raise RuntimeError("aclrtGetSocName returned null")
        return dict(soc=soc.decode(), device=device, library=str(path.resolve()))
    finally:
        if selected:
            lib.aclrtResetDevice(device)
        lib.aclFinalize()


if __name__ == "__main__":
    try:
        print("ATT_DEVICE=" + json.dumps(probe(int(sys.argv[1]))))
    except (RuntimeError, OSError, KeyError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)
