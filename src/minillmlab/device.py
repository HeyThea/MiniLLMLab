"""Single-device runtime policy, preflight checks and memory measurements.

Keep torch imports lazy: configuration and CLI help work without training extras.
"""

from contextlib import nullcontext
from dataclasses import dataclass
import platform
import random
import re
import time

from .artifacts import environment


DTYPES = ("auto", "float32", "float16", "bfloat16")
ATTENTIONS = ("auto", "eager", "sdpa")


def validate_runtime_request(device, dtype="float32", attention="eager"):
    """Validate syntax/policy without inspecting hardware or importing torch."""
    if not isinstance(device, str) or not re.fullmatch(r"auto|cpu|mps|cuda(?::[0-9]+)?", device):
        raise ValueError("device must be auto, cpu, mps, cuda or cuda:N (a visible GPU index)")
    if dtype not in DTYPES:
        raise ValueError(f"dtype must be one of {DTYPES}")
    if attention not in ATTENTIONS:
        raise ValueError("attention must be auto, eager or sdpa; flash_attention_2 is not "
                         "supported by this pipeline yet")
    if device in ("cpu", "mps") and dtype not in ("auto", "float32"):
        raise ValueError("The CPU/MPS runtime requires float32; use dtype=auto or float32")


@dataclass(frozen=True)
class Runtime:
    requested_device: str
    requested_dtype: str
    requested_attention: str
    device: str
    dtype: str
    attention: str
    purpose: str
    rejected_candidates: tuple = ()

    @property
    def torch_device(self):
        import torch
        return torch.device(self.device)

    @property
    def parameter_dtype(self):
        # AMP needs FP32 master parameters (especially with FP16 GradScaler).
        return "float32" if self.purpose == "train" else self.dtype

    @property
    def mixed_precision(self):
        return ({"float16": "fp16", "bfloat16": "bf16"}.get(self.dtype, "no")
                if self.purpose == "train" else "no")

    def as_dict(self):
        return {
            "requested": {"device": self.requested_device, "dtype": self.requested_dtype,
                          "attention": self.requested_attention},
            "resolved": {"device": self.device, "dtype": self.dtype, "attention": self.attention,
                         "parameter_dtype": self.parameter_dtype,
                         "mixed_precision": self.mixed_precision},
            "purpose": self.purpose,
            "preflight": "small forward/backward probe passed" if self.purpose == "train"
                         else "small forward probe passed",
            "rejected_candidates": list(self.rejected_candidates),
        }


def _availability():
    import torch
    mps = getattr(torch.backends, "mps", None)
    return {"cpu": True, "mps": bool(mps and mps.is_built() and mps.is_available()),
            "cuda": torch.cuda.is_available()}


def _check_device(candidate):
    import torch
    device = torch.device(candidate)
    if not _availability()[device.type]:
        raise ValueError(f"{device.type} is unavailable in this PyTorch build/environment")
    if device.type == "cuda" and torch.version.hip is not None:
        raise ValueError("ROCm is not validated by this NVIDIA CUDA runtime")
    if device.type == "cuda" and device.index >= torch.cuda.device_count():
        raise ValueError(f"{device} is outside the {torch.cuda.device_count()} visible CUDA devices")
    return device


def _cuda_bf16_supported(device):
    import torch
    with torch.cuda.device(device):
        return torch.cuda.is_bf16_supported(including_emulation=False)


def _probe_runtime(runtime):
    """Bounded kernel check; this does not guarantee model fit or all model kernels."""
    import torch
    import torch.nn.functional as functional
    device = runtime.torch_device
    training = runtime.purpose == "train"
    precision = (torch.autocast("cuda", dtype=getattr(torch, runtime.dtype))
                 if training and runtime.mixed_precision != "no" else nullcontext())
    selection = torch.cuda.device(device) if device.type == "cuda" else nullcontext()
    with selection, torch.enable_grad(), precision:
        values = torch.ones((1, 2, 4, 8), device=device,
                            dtype=getattr(torch, runtime.parameter_dtype), requires_grad=training)
        # Includes a projection so the training probe exercises AMP, not just FP32 attention.
        query = values @ torch.eye(8, device=device, dtype=values.dtype)
        if runtime.attention == "sdpa":
            if not callable(getattr(functional, "scaled_dot_product_attention", None)):
                raise ValueError("PyTorch scaled_dot_product_attention is unavailable")
            result = functional.scaled_dot_product_attention(query, query, query, is_causal=True)
        else:
            scores = query @ query.transpose(-2, -1) / (8 ** 0.5)
            mask = torch.ones((4, 4), device=device, dtype=torch.bool).tril()
            result = scores.masked_fill(~mask, float("-inf")).softmax(-1) @ query
        if not torch.isfinite(result).all().item():
            raise ValueError("Nonfinite values from the runtime forward probe")
        if training:
            result.float().square().mean().backward()
            if values.grad is None or not torch.isfinite(values.grad).all().item():
                raise ValueError("Nonfinite or missing gradients from the runtime backward probe")
        synchronize(device)


def resolve_runtime(device="auto", dtype="float32", attention="eager", *, purpose="train"):
    """Choose CUDA → MPS → CPU, preserving every explicit precision/kernel request.

    Auto uses the first compatible visible CUDA device, then MPS, then CPU.
    Only startup probes can fall back; model loading/training errors are not retried.
    """
    import torch
    validate_runtime_request(device, dtype, attention)
    if purpose not in ("train", "evaluate"):
        raise ValueError("purpose must be train or evaluate")
    if device == "auto":
        count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        candidates = [f"cuda:{index}" for index in range(max(1, count))] + ["mps", "cpu"]
    else:
        candidates = ["cuda:0" if device == "cuda" else device]
    rejected = []
    for candidate in candidates:
        try:
            selected = _check_device(candidate)
            if selected.type in ("cpu", "mps") and dtype not in ("auto", "float32"):
                raise ValueError(f"{selected.type} requires float32, requested {dtype}")
            if selected.type == "cuda":
                bf16 = _cuda_bf16_supported(selected) if dtype in ("auto", "bfloat16") else False
                if dtype == "bfloat16" and not bf16:
                    raise ValueError(f"{selected} does not support native bfloat16")
                precisions = (["bfloat16", "float16", "float32"] if bf16 else
                              ["float16", "float32"]) if dtype == "auto" else [dtype]
            else:
                precisions = ["float32"]
        except (ValueError, RuntimeError, AssertionError) as error:
            rejected.append({"device": candidate, "reason": str(error)})
            continue
        for precision in precisions:
            for kernel in (("sdpa", "eager") if attention == "auto" else (attention,)):
                runtime = Runtime(device, dtype, attention, str(selected), precision, kernel, purpose,
                                  tuple(rejected))
                try:
                    _probe_runtime(runtime)
                    return runtime
                except (ValueError, RuntimeError, AssertionError, NotImplementedError) as error:
                    rejected.append({"device": str(selected), "dtype": precision,
                                     "attention": kernel, "reason": str(error)})
    details = "; ".join(f"{entry['device']}: {entry['reason']}" for entry in rejected)
    raise ValueError(f"No compatible runtime for device={device}, dtype={dtype}, "
                     f"attention={attention}. {details}")


def resolve_device(preference="auto"):
    """Backwards-compatible device-only entry point using the FP32/eager policy."""
    return resolve_runtime(preference).torch_device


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


def hardware_info(preference="auto", dtype="float32", attention="eager", *,
                  purpose="train", runtime=None):
    import torch
    runtime = runtime or resolve_runtime(preference, dtype, attention, purpose=purpose)
    device = runtime.torch_device
    return {"device": str(device), "runtime": runtime.as_dict(), "os": platform.platform(),
            "architecture": platform.machine(), "python": platform.python_version(),
            "cuda_available": _availability()["cuda"],
            "cuda_runtime_version": torch.version.cuda,
            "cuda_device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "mps_available": _availability()["mps"],
            "packages": environment()}


def memory_stats(device):
    import torch
    result = {"unit": "MiB", "sampling": "CUDA peak since run start; process RSS at measurement time"
              if device.type == "cuda" else "current allocation at measurement time"}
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
