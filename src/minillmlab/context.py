"""Single-run training resources, independent of task and dataset."""

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from .device import Runtime, resolve_runtime, seed_everything


@dataclass(frozen=True)
class RunContext:
    directory: Path
    runtime: Runtime
    seed: int
    data_seed: int
    threads: int

    @classmethod
    def for_training(cls, directory, *, device, dtype, attention, seed, data_seed, threads):
        from .training.runtime import require_single_process
        require_single_process()
        runtime = resolve_runtime(device, dtype, attention, purpose="train")
        return cls(Path(directory), runtime, seed, data_seed, threads)

    @contextmanager
    def activate(self):
        import torch
        from .training.runtime import training_runtime
        seed_everything(self.seed, self.threads)
        with training_runtime(self.runtime):
            device = self.runtime.torch_device
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            yield self
