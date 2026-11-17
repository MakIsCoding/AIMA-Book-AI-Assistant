"""Book study RAG.

Importing the package pins every cache and temp directory to the project folder, so model
downloads, CUDA kernel caches and temp files never land on the system drive.
"""
import os
import tempfile
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_LOCAL = {
    "HF_HOME": _ROOT / ".hf",
    "HF_HUB_CACHE": _ROOT / ".hf" / "hub",
    "TORCH_HOME": _ROOT / ".hf" / "torch",
    "XDG_CACHE_HOME": _ROOT / ".cache",
    "CUDA_CACHE_PATH": _ROOT / ".cache" / "nv",
    "PIP_CACHE_DIR": _ROOT / ".pip-cache",
    "npm_config_cache": _ROOT / ".npm-cache",
    "TMP": _ROOT / ".tmp",
    "TEMP": _ROOT / ".tmp",
    "TMPDIR": _ROOT / ".tmp",
}
if os.getenv("BOOKRAG_KEEP_SYSTEM_DIRS", "").lower() != "true":
    for _k, _v in _LOCAL.items():
        _v.mkdir(parents=True, exist_ok=True)
        os.environ[_k] = str(_v)
    tempfile.tempdir = str(_LOCAL["TMP"])
