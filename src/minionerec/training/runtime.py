"""Adapt the pinned Transformers/Accelerate versions to one selected device."""

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from functools import cached_property
import os

import torch
from accelerate.state import AcceleratorState, PartialState
from accelerate.utils import DistributedType
from transformers import TrainingArguments


def require_single_process():
    """Reject distributed launchers before they can initialize a process group."""
    ranks = ("LOCAL_RANK", "RANK", "OMPI_COMM_WORLD_RANK", "PMI_RANK", "MV2_COMM_WORLD_RANK")
    sizes = ("WORLD_SIZE", "LOCAL_WORLD_SIZE", "OMPI_COMM_WORLD_SIZE", "PMI_SIZE",
             "MV2_COMM_WORLD_SIZE")
    plugins = ("ACCELERATE_USE_DEEPSPEED", "ACCELERATE_USE_FSDP", "ACCELERATE_USE_MEGATRON_LM",
               "ACCELERATE_USE_SAGEMAKER")
    if (any(int(os.environ.get(key, "-1")) >= 0 for key in ranks)
            or any(int(os.environ.get(key, "1")) > 1 for key in sizes)
            or any(os.environ.get(key, "").lower() in ("1", "true", "yes") for key in plugins)
            or (torch.distributed.is_available() and torch.distributed.is_initialized())):
        raise ValueError("This pipeline supports one process and one device; run directly with "
                         "minimaconerec (without torchrun, distributed Accelerate, FSDP or DeepSpeed)")


@contextmanager
def training_runtime(runtime):
    """Scope device, precision and shared Accelerate state across sequential runs."""
    require_single_process()
    values = {"ACCELERATE_TORCH_DEVICE": runtime.device,
              "ACCELERATE_MIXED_PRECISION": runtime.mixed_precision,
              "ACCELERATE_USE_CPU": str(runtime.torch_device.type == "cpu").lower()}
    previous = {key: os.environ.get(key) for key in values}
    accelerator_state = AcceleratorState._shared_state.copy()
    partial_state = PartialState._shared_state.copy()
    selection = (torch.cuda.device(runtime.torch_device) if runtime.torch_device.type == "cuda"
                 else nullcontext())
    try:
        os.environ.update(values)
        AcceleratorState._reset_state(reset_partial_state=True)
        with selection:
            yield
    finally:
        AcceleratorState._reset_state(reset_partial_state=True)
        PartialState._shared_state.update(partial_state)
        AcceleratorState._shared_state.update(accelerator_state)
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@dataclass
class SingleDeviceTrainingArguments(TrainingArguments):
    runtime_device: str = "cpu"

    @cached_property
    def _setup_devices(self):
        # The base implementation reselects cuda:0 and sets n_gpu=device_count,
        # enabling DataParallel. Use PartialState's explicitly configured device.
        require_single_process()
        self.distributed_state = PartialState(cpu=self.use_cpu)
        selected = torch.device(self.runtime_device)
        if (self.distributed_state.distributed_type != DistributedType.NO
                or self.distributed_state.device != selected):
            raise ValueError(f"Accelerate selected {self.distributed_state.device}; "
                             f"expected single-device {selected}")
        self.local_rank = self.distributed_state.local_process_index
        self._n_gpu = 1 if selected.type == "cuda" else 0
        if selected.type == "cuda":
            torch.cuda.set_device(selected)
        return selected
