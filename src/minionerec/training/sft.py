"""Single-device SFT with observed updates, exposure counts and weighted objectives."""

import math
import tempfile
from collections import Counter
from pathlib import Path

from minionerec.core.artifacts import (digest, object_digest, read_json, read_jsonl,
                                      start_run, write_json)
from minionerec.core.device import Timer, hardware_info, memory_stats, resolve_device, seed_everything
from minionerec.data.prepare import prepare_data
from minionerec.data.tasks import encode_record
from minionerec.sid.catalog import Catalog
from minionerec.sid.initialization import extend_sid


def weighted_token_loss(logits, labels, task_weights, sid_ids, sid_weight):
    """Mean supervised-token loss per microbatch, with explicit floating weights."""
    import torch
    labels = labels[:, 1:]
    logits = logits[:, :-1].float()
    losses = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), labels.reshape(-1),
        ignore_index=-100, reduction="none").reshape(labels.shape)
    scale = task_weights.to(device=logits.device, dtype=logits.dtype).unsqueeze(1)
    scale = scale.expand_as(losses).clone()
    is_sid = torch.isin(labels, torch.tensor(sorted(sid_ids), device=labels.device))
    scale[is_sid] *= sid_weight
    scale *= labels != -100
    return (losses * scale).sum() / scale.sum().clamp_min(torch.finfo(scale.dtype).eps)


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
    import torch
    import transformers
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq

    prepared = prepare_data(config)
    directory, manifest = start_run(config, "train")
    checkpoint = directory / "final_checkpoint"
    if checkpoint.exists():
        raise FileExistsError(f"Training checkpoint exists; choose a new output: {checkpoint}")
    write_json(directory / "training_manifest.json", manifest)
    device = resolve_device(config["device"])
    if device.type in ("cpu", "mps") and config["dtype"] != "float32":
        raise ValueError("CPU/MPS training requires the validated float32 configuration")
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
                dtype=getattr(torch, config["dtype"]), attn_implementation=config["attention"])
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
        base_collator = DataCollatorForSeq2Seq(tokenizer, padding=True, pad_to_multiple_of=8)

        def collate(records):
            batch = base_collator([{key: row[key] for key in ("input_ids", "attention_mask", "labels")}
                                   for row in records])
            batch["task_weights"] = torch.tensor(
                [parameters["task_weights"].get(row["task"], 1) for row in records],
                dtype=torch.float32)
            batch["tasks"] = [row["task"] for row in records]
            return batch

        class ObservedTrainer(transformers.Trainer):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.exposures = 0
                self.actual_sid_counts = Counter()
                self.task_exposures = Counter()
                self.supervised_positions = Counter()
                self.sid_positions = Counter()
                self.input_positions = 0

            def training_step(self, model, inputs, num_items_in_batch=None):
                self.exposures += len(inputs["labels"])
                self.input_positions += int(inputs["attention_mask"].sum().item())
                for task, labels in zip(inputs["tasks"], inputs["labels"].detach().cpu().tolist()):
                    self.task_exposures[task] += 1
                    self.supervised_positions[task] += sum(value != -100 for value in labels)
                    positive = [value for value in labels if value in sid_ids]
                    self.sid_positions[task] += len(positive)
                    self.actual_sid_counts.update(positive)
                return super().training_step(model, inputs, num_items_in_batch)

            def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
                weights = inputs.pop("task_weights")
                inputs.pop("tasks")
                if (parameters["sid_loss_weight"] == 1
                        and all(value == 1 for value in parameters["task_weights"].values())):
                    return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
                outputs = model(**inputs)
                loss = weighted_token_loss(outputs.logits, inputs["labels"], weights,
                                           sid_ids, parameters["sid_loss_weight"])
                return (loss, outputs) if return_outputs else loss

        cache = Path.home() / ".cache/minionerec/training"
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as temporary:
            arguments = transformers.TrainingArguments(
                output_dir=temporary, seed=config["seed"], data_seed=config["data_seed"],
                use_cpu=device.type == "cpu", bf16=config["dtype"] == "bfloat16",
                fp16=config["dtype"] == "float16",
                per_device_train_batch_size=parameters["micro_batch_size"],
                per_device_eval_batch_size=parameters["micro_batch_size"],
                gradient_accumulation_steps=parameters["gradient_accumulation_steps"],
                max_steps=parameters["max_steps"], learning_rate=parameters["learning_rate"],
                warmup_steps=parameters["warmup_steps"], lr_scheduler_type="linear",
                gradient_checkpointing=parameters["gradient_checkpointing"], optim="adamw_torch",
                eval_strategy="no", save_strategy="no", load_best_model_at_end=False,
                logging_steps=1, disable_tqdm=True, report_to=[], remove_unused_columns=False,
                dataloader_pin_memory=False)
            if str(arguments.device) != str(device):
                raise ValueError(f"Trainer selected {arguments.device}, requested {device}")
            trainer = ObservedTrainer(model=model, args=arguments, train_dataset=training,
                                      eval_dataset=valid, data_collator=collate)
            if (parameters["sid_loss_weight"] != 1
                    or any(value != 1 for value in parameters["task_weights"].values())):
                # This objective normalizes within each microbatch and does not use
                # num_items_in_batch. Trainer must divide by accumulation steps.
                trainer.model_accepts_loss_kwargs = False
            with Timer(device) as training_time:
                trainer.train()
            with Timer(device) as validation_time:
                validation_metrics = trainer.evaluate()
            if trainer.state.global_step != parameters["max_steps"]:
                raise ValueError("Actual optimizer updates did not match requested max_steps")
            if not math.isfinite(validation_metrics["eval_loss"]):
                raise ValueError("Validation loss is not finite")
            actual = {"optimizer_updates": trainer.state.global_step,
                      "sample_exposures": trainer.exposures,
                      "sample_exposures_by_task": dict(trainer.task_exposures),
                      "input_token_positions": trainer.input_positions,
                      "supervised_token_positions": sum(trainer.supervised_positions.values()),
                      "supervised_token_positions_by_task": dict(trainer.supervised_positions),
                      "actual_epochs": trainer.exposures / len(training),
                      "effective_batch_size": parameters["micro_batch_size"]
                      * parameters["gradient_accumulation_steps"],
                      "actual_sid_positive_positions": sum(trainer.actual_sid_counts.values()),
                      "actual_sid_positive_positions_by_task": dict(trainer.sid_positions),
                      "actual_sid_positive_covered_tokens": len(trainer.actual_sid_counts)}
            write_json(directory / "training_log.json", trainer.state.log_history)
            checkpoint.mkdir()
            model.save_pretrained(checkpoint)
            tokenizer.save_pretrained(checkpoint)
        manifest.update(status="complete", hardware=hardware_info(str(device)),
                        model_source=model_fingerprint(config["model"]),
                        checkpoint=model_fingerprint(str(checkpoint)),
                        prepared_manifest_sha256=digest(prepared / "manifest.json"),
                        model_seed=config["seed"], data_seed=config["data_seed"],
                        actual=actual, validation=validation_metrics,
                        timing={"loading_seconds": loading.seconds, "training_seconds": training_time.seconds,
                                "validation_seconds": validation_time.seconds,
                                "training_exposures_per_second": trainer.exposures / training_time.seconds},
                        memory=memory_stats(device), checkpoint_selection="last update; no test selection")
        write_json(directory / "training_manifest.json", manifest)
        return checkpoint
    except Exception as error:
        manifest.update(status="failed", error=str(error))
        write_json(directory / "training_manifest.json", manifest)
        raise
