"""Task-independent single-device supervised training."""

import math
import tempfile
from collections import Counter
from pathlib import Path

from minionerec.core.artifacts import write_json
from minionerec.core.device import Timer


def weighted_token_loss(logits, labels, task_weights, sid_ids, sid_weight):
    """Normalize weighted, shifted supervision within one microbatch."""
    import torch
    labels = labels[:, 1:]
    logits = logits[:, :-1].float()
    losses = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), labels.reshape(-1),
        ignore_index=-100, reduction="none").reshape(labels.shape)
    scale = task_weights.to(device=logits.device, dtype=logits.dtype).unsqueeze(1)
    scale = scale.expand_as(losses).clone()
    is_sid = torch.isin(labels, torch.tensor(sorted(sid_ids), device=labels.device,
                                            dtype=labels.dtype))
    scale[is_sid] *= sid_weight
    scale *= labels != -100
    return (losses * scale).sum() / scale.sum().clamp_min(torch.finfo(scale.dtype).eps)


def fit_encoded(model, tokenizer, training, validation, *, parameters, runtime,
                seed, data_seed, directory, sid_ids=frozenset()):
    """Train already encoded datasets. Call inside training_runtime(runtime)."""
    import torch
    from transformers import DataCollatorForSeq2Seq, Trainer
    from .runtime import SingleDeviceTrainingArguments

    device = runtime.torch_device
    base_collator = DataCollatorForSeq2Seq(tokenizer, padding=True, pad_to_multiple_of=8)

    def collate(records):
        batch = base_collator([{key: row[key] for key in ("input_ids", "attention_mask", "labels")}
                               for row in records])
        batch["task_weights"] = torch.tensor(
            [parameters["task_weights"].get(row["task"], 1) for row in records],
            dtype=torch.float32)
        batch["tasks"] = [row["task"] for row in records]
        return batch

    weighted = (parameters["sid_loss_weight"] != 1
                or any(value != 1 for value in parameters["task_weights"].values()))

    class ObservedTrainer(Trainer):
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
            if not weighted:
                return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
            outputs = model(**inputs)
            loss = weighted_token_loss(outputs.logits, inputs["labels"], weights,
                                       sid_ids, parameters["sid_loss_weight"])
            return (loss, outputs) if return_outputs else loss

    cache = Path.home() / ".cache/minionerec/training"
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as temporary:
        arguments = SingleDeviceTrainingArguments(
            output_dir=temporary, seed=seed, data_seed=data_seed,
            runtime_device=str(device),
            use_cpu=device.type == "cpu", bf16=runtime.mixed_precision == "bf16",
            fp16=runtime.mixed_precision == "fp16",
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
                                  eval_dataset=validation, data_collator=collate)
        if (trainer.accelerator.device != device
                or trainer.accelerator.mixed_precision != runtime.mixed_precision):
            raise ValueError("Trainer/Accelerate device or precision differs from resolved runtime")
        if weighted:
            # The weighted objective normalizes each microbatch; let Trainer
            # divide by accumulation steps rather than global token counts.
            trainer.model_accepts_loss_kwargs = False
        with Timer(device) as training_time:
            trainer.train()
        with Timer(device) as validation_time:
            metrics = trainer.evaluate()
        if trainer.state.global_step != parameters["max_steps"]:
            raise ValueError("Actual optimizer updates did not match requested max_steps")
        if not math.isfinite(metrics["eval_loss"]):
            raise ValueError("Validation loss is not finite")
        actual = {
            "optimizer_updates": trainer.state.global_step,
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
            "actual_sid_positive_covered_tokens": len(trainer.actual_sid_counts),
        }
        write_json(Path(directory) / "training_log.json", trainer.state.log_history)
        return actual, metrics, {
            "training_seconds": training_time.seconds,
            "validation_seconds": validation_time.seconds,
            "training_exposures_per_second": trainer.exposures / training_time.seconds,
        }
