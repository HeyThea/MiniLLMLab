"""Small, auditable run artifacts; model and temporary caches remain separate."""

from contextlib import contextmanager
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
    for name in ("minillmlab", "minimaconerec", "torch", "transformers", "peft", "datasets", "accelerate",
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
    source = Path(__file__).resolve().parent
    result["package_files"] = {str(p.relative_to(source)): digest(p)
                               for p in sorted(source.rglob("*"))
                               if p.suffix in (".py", ".yaml")}
    result["package_sha256"] = object_digest(result["package_files"])
    result["framework_files"] = {name: checksum for name, checksum in result["package_files"].items()
                                 if name.endswith(".py")}
    result["framework_sha256"] = object_digest(result["framework_files"])
    return result


def resolve_path(config, value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else Path(config["workspace"]) / path


def model_fingerprint(reference):
    from huggingface_hub import try_to_load_from_cache
    path = Path(reference)
    if not path.is_dir():
        cached = try_to_load_from_cache(reference, "config.json")
        path = Path(cached).parent if isinstance(cached, str) else None
    return {"reference": str(reference), "resolved_path": str(path) if path else None,
            "files": {p.relative_to(path).as_posix(): digest(p)
                      for p in sorted([*path.iterdir(), *path.glob("adapter/*")])
                      if p.is_file() and p.suffix in (".json", ".safetensors", ".model")}
            if path else {}}


def start_run(config, stage):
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


class ArtifactStore:
    """Claim one run directory, retain failures, and publish only a complete tree."""

    def __init__(self, destination):
        self.destination = Path(destination).expanduser().resolve()
        if self.destination.name.endswith(".incomplete"):
            raise ValueError("The .incomplete suffix is reserved for staging")
        self.staging = self.destination.with_name(self.destination.name + ".incomplete")

    @contextmanager
    def publish(self, manifest):
        if self.destination.exists():
            raise FileExistsError(f"Experiment already exists: {self.destination}")
        self.staging.mkdir(parents=True, exist_ok=False)
        path = self.staging / "experiment.json"
        try:
            # Recheck after acquiring the claim in case another publisher just finished.
            if self.destination.exists():
                raise FileExistsError(f"Experiment already exists: {self.destination}")
            manifest.update(schema_version=1, status="running", environment=environment(),
                            source=source_fingerprint(Path.cwd()))
            write_json(path, manifest)
            yield self.staging
            manifest.update(status="complete", files={
                str(p.relative_to(self.staging)): digest(p)
                for p in sorted(self.staging.rglob("*")) if p.is_file() and p != path})
            write_json(path, manifest)
            self.staging.rename(self.destination)
        except BaseException as error:
            manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
            write_json(path, manifest)
            raise

    @staticmethod
    def verify(path):
        path = Path(path).resolve()
        manifest = read_json(path / "experiment.json")
        if manifest.get("status") != "complete" or path.name.endswith(".incomplete"):
            raise ValueError("Experiment is not complete")
        if manifest.get("schema_version") != 1 or not isinstance(manifest.get("files"), dict):
            raise ValueError("Unsupported experiment manifest")
        if not manifest["files"]:
            raise ValueError("Experiment has no recorded artifacts")
        for name, checksum in manifest["files"].items():
            artifact = (path / name).resolve()
            if (not artifact.is_relative_to(path) or not artifact.is_file()
                    or digest(artifact) != checksum):
                raise ValueError(f"Experiment artifact changed: {name}")
        return manifest
