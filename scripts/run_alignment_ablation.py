#!/usr/bin/env python3
"""Compatibility entry point for the MiniLLMLab alignment experiment group."""

from pathlib import Path
import sys

from minillmlab.cli import main as lab_main
from minillmlab.recommendation.alignment import (
    ARMS as ARMS, Job as Job, METRICS as METRICS, TASK_ROWS as TASK_ROWS,
    audit_prepared as audit_prepared, audit_training as audit_training,
    build_jobs as build_jobs, evaluation_evidence as evaluation_evidence,
    object_digest as object_digest, summarize as summarize, write_configs as write_configs,
)


ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    return lab_main(["alignment-ablation", "--workspace", str(ROOT), *args])


if __name__ == "__main__":
    raise SystemExit(main())
