"""Run a fixed experiment plan in independent processes with per-stage logs."""

from datetime import datetime
from pathlib import Path
import subprocess
from typing import Protocol

from .artifacts import read_json, write_json


class GroupJob(Protocol):
    directory: Path

    def command(self, stage: str) -> list[str]: ...


class ExperimentGroup:
    """Jobs supply commands. The caller supplies the task's reuse and audit rules."""

    def __init__(self, root, jobs, *, cwd=None):
        self.root = Path(root).resolve()
        self.jobs: tuple[GroupJob, ...] = tuple(jobs)
        self.cwd = cwd
        paths = {job.directory.resolve() for job in self.jobs}
        if not paths or len(paths) != len(self.jobs) or any(
                self.root not in path.parents for path in paths):
            raise ValueError("Group jobs need unique output directories within the group root")

    def freeze_plan(self, plan):
        path = self.root / "experiment_plan.json"
        if path.exists():
            if read_json(path) != plan:
                raise ValueError("Experiment plan changed; choose a new output root")
        else:
            write_json(path, plan)

    def run_stage(self, stage, *, verified=None):
        for job in self.jobs:
            name = job.directory.resolve().relative_to(self.root)
            if verified is not None and verified(job):
                print(f"Reuse verified {stage} for {name}", flush=True)
                continue
            job.directory.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            log = job.directory / f"{stage}-{stamp}.log"
            print(f"{name} {stage} log: {log}", flush=True)
            with log.open("x") as stream:
                result = subprocess.run(job.command(stage), cwd=self.cwd, stdout=stream,
                                        stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(f"{stage} failed with exit {result.returncode}; read {log}")
