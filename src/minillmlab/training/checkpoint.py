"""Self-contained SFT inference bundles, including v0.2 single-directory checkpoints."""

from pathlib import Path

from ..artifacts import digest, read_json, write_json


def save_checkpoint(path, model, tokenizer, adaptation, params):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    adaptation.save(model, path)
    tokenizer.save_pretrained(path)
    files = {p.relative_to(path).as_posix(): digest(p)
             for p in sorted(path.rglob("*")) if p.is_file()}
    write_json(path / "estimator.json", {
        "schema_version": 2, "kind": "inference", "params": params, "files": files})
    return path


def load_parameters(path):
    path = Path(path).resolve()
    saved = read_json(path / "estimator.json")
    if saved.get("kind") != "inference" or saved.get("schema_version") not in (1, 2):
        raise ValueError("Unsupported checkpoint schema")
    files = saved.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("Missing checkpoint file manifest")
    params = saved.get("params")
    if not isinstance(params, dict):
        raise ValueError("Missing estimator parameters")
    policy = params.get("adaptation") if saved["schema_version"] == 2 else {"kind": "full"}
    if not isinstance(policy, dict) or not isinstance(policy.get("kind"), str):
        raise ValueError("Missing checkpoint adaptation policy")
    kind = policy["kind"]
    if kind in ("full", "lora") and (kind == "lora") != (path / "adapter").is_dir():
        raise ValueError("Checkpoint adaptation policy does not match adapter directory")
    actual = {p.relative_to(path).as_posix() for p in path.rglob("*")
              if p.is_file() and p != path / "estimator.json"}
    if actual != files.keys():
        raise ValueError("Checkpoint artifact list changed")
    for name, checksum in files.items():
        artifact = (path / name).resolve()
        if not artifact.is_relative_to(path) or digest(artifact) != checksum:
            raise ValueError(f"Checkpoint artifact changed: {name}")
    return params
