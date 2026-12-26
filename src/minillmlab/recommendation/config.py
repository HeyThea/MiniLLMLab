"""Load bundled or custom configurations without depending on repository paths."""

from copy import deepcopy
from importlib.resources import files
from pathlib import Path

import yaml

from ..artifacts import resolve_path as resolve_path
from ..device import validate_runtime_request
from .prompts import TASK_NAMES


def merge(base, overrides):
    result = deepcopy(base)
    for key, value in overrides.items():
        previous = result.get(key)
        if not isinstance(value, dict) or not isinstance(previous, dict):
            result[key] = deepcopy(value)
            continue
        # Hyperparameters can be inherited within a policy/architecture only.
        replace = (
            key == "adaptation" and "kind" in value and previous.get("kind") != value["kind"]
        ) or (key == "model" and (
            ("architecture" in value and previous.get("architecture") != value["architecture"])
            or ("pretrained" in value and "config" in previous)
            or ("config" in value and previous.get("pretrained") is not None)
        ))
        result[key] = deepcopy(value) if replace else merge(previous, value)
    return result


def load_config(name="mac_smoke", workspace=None, output_dir=None, *, overrides=None):
    path = Path(name).expanduser()
    custom = path.is_file()
    if custom:
        raw = yaml.safe_load(path.read_text())
    else:
        if name not in ("mac_smoke", "mac_baseline"):
            raise ValueError(f"Unknown config or missing file: {name}")
        raw = yaml.safe_load(files("minillmlab.recommendation.configs").joinpath(name + ".yaml").read_text())
    if not isinstance(raw, dict):
        raise ValueError("Configuration must be a mapping")
    parent = raw.pop("extends", None)
    if parent:
        raw = merge(load_config(parent), raw)
    if workspace is not None:
        root = Path(workspace).expanduser().resolve()
    elif custom and "workspace" in raw:
        root = (path.resolve().parent / raw["workspace"]).resolve()
    else:
        root = Path(raw.get("workspace", Path.cwd())).expanduser().resolve()
    raw["workspace"] = str(root)
    if output_dir is not None:
        raw["output_dir"] = str(output_dir)
    if overrides:
        raw = merge(raw, overrides)
    validate_config(raw)
    return raw


def validate_config(config):
    validate_runtime_request(config["device"], config["dtype"], config["attention"])
    if config["sid"]["layout"] not in ("all_new", "reuse"):
        raise ValueError("sid.layout must be all_new or reuse")
    if config["sid"]["initialization"] != "normal" or config["sid"]["standard_deviation"] <= 0:
        raise ValueError("SID initialization requires normal with a positive standard deviation")
    for key in ("max_steps", "micro_batch_size", "gradient_accumulation_steps"):
        if not isinstance(config["training"][key], int) or config["training"][key] < 1:
            raise ValueError(f"training.{key} must be a positive integer")
    if config["data"]["sampling"] not in ("uniform", "coverage"):
        raise ValueError("data.sampling must be uniform or coverage")
    for key in ("samples_per_task", "validation_samples", "cutoff_len"):
        if not isinstance(config["data"][key], int) or config["data"][key] < 1:
            raise ValueError(f"data.{key} must be a positive integer")
    count = config["data"]["test_samples"]
    if count is not None and (not isinstance(count, int) or count < 1):
        raise ValueError("data.test_samples must be null or positive")
    tasks = config["data"].get("tasks", list(TASK_NAMES))
    if (not isinstance(tasks, list) or not tasks
            or any(not isinstance(task, str) or task not in TASK_NAMES for task in tasks)
            or len(tasks) != len(set(tasks))):
        raise ValueError("data.tasks must be a nonempty list of unique supported task names")
    evaluation = config["evaluation"]
    if evaluation["top_k"] < 1 or evaluation["num_beams"] < evaluation["top_k"]:
        raise ValueError("num_beams must be >= top_k >= 1")
    if evaluation["batch_size"] < 1:
        raise ValueError("evaluation.batch_size must be positive")
    if evaluation["prompt_style"] not in ("shared", "legacy_eval"):
        raise ValueError("Unknown prompt style")
    if evaluation["history_mode"] not in ("original", "removed", "permuted"):
        raise ValueError("Unknown history mode")
    if config["training"]["sid_loss_weight"] <= 0:
        raise ValueError("sid_loss_weight must be positive")
    if any(value <= 0 for value in config["training"]["task_weights"].values()):
        raise ValueError("Task weights must be positive")
