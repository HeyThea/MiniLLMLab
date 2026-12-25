"""Single-device SFT with observed updates, exposure counts and weighted objectives."""

from collections import Counter
from pathlib import Path

from minionerec.core.artifacts import (digest, object_digest, read_json, read_jsonl,
                                      start_run, write_json)
from minionerec.core.device import Timer, hardware_info, memory_stats, resolve_runtime, seed_everything
from minionerec.data.prepare import prepare_data
from minionerec.data.tasks import encode_record
from minionerec.sid.catalog import Catalog
from minionerec.sid.initialization import extend_sid
from .engine import fit_encoded, weighted_token_loss


def model_fingerprint(reference):
    from huggingface_hub import try_to_load_from_cache
    path = Path(reference)
    if not path.is_dir():
        cached = try_to_load_from_cache(reference, "config.json")
        path = Path(cached).parent if isinstance(cached, str) else None
    return {"reference": str(reference), "resolved_path": str(path) if path else None,
            "files": {p.name: digest(p) for p in sorted(path.iterdir())
                      if p.is_file() and p.suffix in (".json", ".safetensors", ".model")}
            if path else {}}


def train(config):
    from minionerec.core.config import validate_config
    from .runtime import require_single_process, training_runtime
    validate_config(config)
    require_single_process()
    runtime = resolve_runtime(config["device"], config["dtype"], config["attention"], purpose="train")
    with training_runtime(runtime):
        return _train(config, runtime)


def _train(config, runtime):
    import torch
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = runtime.torch_device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    prepared = prepare_data(config)
    directory, manifest = start_run(config, "train")
    manifest["runtime"] = runtime.as_dict()
    checkpoint = directory / "final_checkpoint"
    if checkpoint.exists():
        raise FileExistsError(f"Training checkpoint exists; choose a new output: {checkpoint}")
    write_json(directory / "training_manifest.json", manifest)
    seed_everything(config["seed"], config["threads"])
    catalog = Catalog.load(prepared / "index.json")
    parameters = config["training"]
    try:
        with Timer(device) as loading:
            tokenizer = AutoTokenizer.from_pretrained(config["model"],
                                                     local_files_only=config["local_files_only"])
            if tokenizer.eos_token_id is None:
                raise ValueError("The training tokenizer must define EOS")
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.padding_side = "left"
            model = AutoModelForCausalLM.from_pretrained(
                config["model"], local_files_only=config["local_files_only"],
                dtype=getattr(torch, runtime.parameter_dtype), attn_implementation=runtime.attention)
            initialization = extend_sid(model, tokenizer, catalog, config["sid"]["layout"],
                                        config["sid"]["standard_deviation"])
            model.config.use_cache = False
            model.to(device)
        write_json(directory / "sid_diagnostics.json", {**catalog.diagnostics(), **initialization})
        raw = read_jsonl(prepared / "training.jsonl")
        encoded = [encode_record(tokenizer, row, config["data"]["cutoff_len"]) for row in raw]
        validation = [encode_record(tokenizer, row, config["data"]["cutoff_len"])
                      for row in read_jsonl(prepared / "validation.jsonl")]
        training = Dataset.from_list(encoded).shuffle(seed=config["data_seed"])
        valid = Dataset.from_list(validation).shuffle(seed=config["data_seed"]).shuffle(
            seed=config["data_seed"])
        sid_ids = set(initialization["sid_token_ids"].values())
        supervised = Counter(value for row in encoded for value in row["labels"] if value in sid_ids)
        write_json(directory / "supervision.json", {
            "positive_sid_tokens": len(supervised), "catalog_sid_tokens": len(sid_ids),
            "positive_sid_positions": sum(supervised.values()),
            "per_token_positive_counts": {token: supervised[value]
                                         for token, value in initialization["sid_token_ids"].items()},
            "training_sequence_sha256": object_digest([
                [row["input_ids"], row["labels"]] for row in training]),
            "validation_sequence_sha256": object_digest([
                [row["input_ids"], row["labels"]] for row in valid]),
            "task_rows": dict(Counter(row["task"] for row in raw))})
        actual, validation_metrics, timing = fit_encoded(
            model, tokenizer, training, valid, parameters=parameters, runtime=runtime,
            seed=config["seed"], data_seed=config["data_seed"], directory=directory, sid_ids=sid_ids)
        checkpoint.mkdir()
        model.save_pretrained(checkpoint)
        tokenizer.save_pretrained(checkpoint)
        manifest.update(status="complete", hardware=hardware_info(runtime=runtime),
                        model_source=model_fingerprint(config["model"]),
                        checkpoint=model_fingerprint(str(checkpoint)),
                        prepared_manifest_sha256=digest(prepared / "manifest.json"),
                        model_seed=config["seed"], data_seed=config["data_seed"],
                        actual=actual, validation=validation_metrics,
                        timing={"loading_seconds": loading.seconds, **timing},
                        memory=memory_stats(device), checkpoint_selection="last update; no test selection")
        write_json(directory / "training_manifest.json", manifest)
        return checkpoint
    except Exception as error:
        manifest.update(status="failed", error=str(error))
        write_json(directory / "training_manifest.json", manifest)
        raise
