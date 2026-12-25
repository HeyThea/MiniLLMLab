"""Small, auditable run artifacts; model and temporary caches remain separate."""

import hashlib
import importlib.metadata
import json
import subprocess
from pathlib import Path

import yaml


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def write_jsonl(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def read_jsonl(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def object_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False).encode()).hexdigest()


def environment():
    packages = {}
    for name in ("minillmlab", "minimaconerec", "torch", "transformers", "datasets", "accelerate",
                 "numpy", "pandas", "PyYAML", "psutil"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return packages


def source_fingerprint(workspace):
    root = Path(workspace)
    result = {}
    try:
        result["commit"] = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True,
            stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        result["commit"] = None
    source = Path(__file__).resolve().parents[1]
    result["package_files"] = {str(p.relative_to(source)): digest(p)
                               for p in sorted(source.rglob("*"))
                               if p.suffix in (".py", ".yaml")}
    result["package_sha256"] = object_digest(result["package_files"])
    framework = source.parent / "minillmlab"
    result["framework_files"] = {str(p.relative_to(framework)): digest(p)
                                 for p in sorted(framework.rglob("*.py"))}
    result["framework_sha256"] = object_digest(result["framework_files"])
    return result


def start_run(config, stage):
    from .config import resolve_path
    directory = resolve_path(config, config["output_dir"])
    directory.mkdir(parents=True, exist_ok=True)
    config_path = directory / f"{stage}_config.yaml"
    serialized = yaml.safe_dump(config, sort_keys=False)
    if config_path.exists() and config_path.read_text() != serialized:
        raise ValueError(f"Existing {stage} configuration differs; choose a new output directory")
    config_path.write_text(serialized)
    return directory, {
        "schema_version": 1, "stage": stage, "status": "running",
        "config_sha256": digest(config_path), "environment": environment(),
        "source": source_fingerprint(config["workspace"]),
    }
