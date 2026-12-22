"""Explicit device policy and correctly labelled memory measurements."""

import platform
import random
import time

from .artifacts import environment


def resolve_device(preference="auto"):
    import torch
    mps = getattr(torch.backends, "mps", None)
    has_mps = bool(mps and mps.is_built() and mps.is_available())
    available = {"cpu": True, "mps": has_mps, "cuda": torch.cuda.is_available()}
    if preference == "auto":
        preference = next(name for name in ("cuda", "mps", "cpu") if available[name])
    if preference not in available or not available[preference]:
        raise ValueError(f"Requested device {preference!r} is unavailable")
    return torch.device(preference)


def synchronize(device):
    import torch
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def seed_everything(seed, threads=4):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def hardware_info(preference="auto"):
    import torch
    device = resolve_device(preference)
    return {"device": str(device), "os": platform.platform(),
            "architecture": platform.machine(), "python": platform.python_version(),
            "cuda_available": torch.cuda.is_available(),
            "mps_available": bool(getattr(torch.backends, "mps", None)
                                  and torch.backends.mps.is_available()),
            "packages": environment()}


def memory_stats(device):
    import torch
    result = {"unit": "MiB", "sampling": "current allocation at measurement time"}
    if device.type == "mps":
        result["mps_current_allocated_mib"] = torch.mps.current_allocated_memory() / 1024**2
        result["mps_driver_allocated_mib"] = torch.mps.driver_allocated_memory() / 1024**2
    elif device.type == "cuda":
        result["cuda_peak_allocated_mib"] = torch.cuda.max_memory_allocated(device) / 1024**2
        result["cuda_peak_reserved_mib"] = torch.cuda.max_memory_reserved(device) / 1024**2
    try:
        import psutil
        result["process_rss_mib"] = psutil.Process().memory_info().rss / 1024**2
    except ImportError:
        result["process_rss_mib"] = None
    return result


class Timer:
    def __init__(self, device):
        self.device = device

    def __enter__(self):
        synchronize(self.device)
        self.started = time.perf_counter()
        return self

    def __exit__(self, *exc):
        synchronize(self.device)
        self.seconds = time.perf_counter() - self.started
