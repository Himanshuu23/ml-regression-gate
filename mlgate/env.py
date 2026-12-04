import os
import re
import subprocess

from mlgate import inject


def run_command(args):
    try:
        out = subprocess.run(args, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return ""
    return out.stdout.strip()


def commit():
    sha = os.environ.get("GITHUB_SHA", "")
    if sha:
        return sha[:7]
    return run_command(["git", "rev-parse", "--short", "HEAD"]) or "local"


def driver_version():
    out = run_command(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]
    )
    return out.splitlines()[0] if out else "none"


def cuda_version():
    match = re.search(r"CUDA Version:\s*([\d.]+)", run_command(["nvidia-smi"]))
    return match.group(1) if match else "none"


def collect():
    import jax

    return {
        "commit": commit(),
        "device": jax.devices()[0].device_kind,
        "backend": jax.default_backend(),
        "jax": jax.__version__,
        "driver": driver_version(),
        "cuda": cuda_version(),
        "inject": inject.active(),
    }
