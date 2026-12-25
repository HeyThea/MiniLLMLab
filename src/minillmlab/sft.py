"""Reusable causal language model estimator for text and SID tasks."""

import math
from pathlib import Path

from minionerec.core.artifacts import digest, read_json, write_json
from .core import Estimator, check_splits

DEFAULT_TRAINING = {
    "max_steps": 2, "micro_batch_size": 2, "gradient_accumulation_steps": 1,
    "learning_rate": 0.001, "warmup_steps": 0, "gradient_checkpointing": False,
    "task_weights": {}, "sid_loss_weight": 1.0,
}


class SFT(Estimator):
    input_schema = "prompt_completion"

    def __init__(self, model, device="auto", dtype="float32", attention="eager",
                 training=None, cutoff_len=128, max_new_tokens=8, seed=42, data_seed=42,
                 threads=1, catalog=None, local_files_only=True):
        self.model = model
        self.device = device
        self.dtype = dtype
        self.attention = attention
        self.training = training
        self.cutoff_len = cutoff_len
        self.max_new_tokens = max_new_tokens
        self.seed = seed
        self.data_seed = data_seed
        self.threads = threads
        self.catalog = catalog
        self.local_files_only = local_files_only

    def validate(self):
        from minionerec.core.device import validate_runtime_request
        from minionerec.sid.catalog import Catalog
        validate_runtime_request(self.device, self.dtype, self.attention)
        parameters = {**DEFAULT_TRAINING, **(self.training or {})}
        if parameters.keys() != DEFAULT_TRAINING.keys():
            raise ValueError("Unknown SFT training parameter")
        for name, value in (
                [(key, parameters[key]) for key in
                 ("max_steps", "micro_batch_size", "gradient_accumulation_steps")]
                + [("cutoff_len", self.cutoff_len), ("max_new_tokens", self.max_new_tokens),
                   ("threads", self.threads)]):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name, value in [("learning_rate", parameters["learning_rate"]),
                            ("sid_loss_weight", parameters["sid_loss_weight"]),
                            *parameters["task_weights"].items()]:
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if type(parameters["warmup_steps"]) is not int or parameters["warmup_steps"] < 0:
            raise ValueError("warmup_steps must be a nonnegative integer")
        if self.catalog is not None:
            Catalog(self.catalog)
        return parameters

    def _encode(self, data, tokenizer):
        from minionerec.data.tasks import encode_text
        rows = []
        for row in data.records:
            if not isinstance(row.get("target"), str) or not row["target"].strip():
                raise ValueError("SFT requires a nonempty target")
            prompt = encode_text(tokenizer, row["prompt"], bos=True)
            target = encode_text(tokenizer, row["target"] + "\n", eos=True)
            if len(target) >= self.cutoff_len or not prompt:
                raise ValueError(f"Target cannot fit with context: {row['sample_id']}")
            prompt = prompt[-(self.cutoff_len - len(target)):]
            rows.append({"input_ids": prompt + target, "labels": [-100] * len(prompt) + target,
                         "attention_mask": [1] * (len(prompt) + len(target)),
                         "sample_id": row["sample_id"], "task": row["task"]})
        return rows

    def fit(self, train, *, validation, directory):
        self._clear_state()
        train.require("train", self.input_schema)
        validation.require("validation", self.input_schema)
        check_splits(train, validation)
        parameters = self.validate()
        from minionerec.core.device import resolve_runtime, seed_everything
        from minionerec.training.runtime import require_single_process, training_runtime
        require_single_process()
        runtime = resolve_runtime(self.device, self.dtype, self.attention, purpose="train")
        import torch
        from datasets import Dataset
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from minionerec.sid.catalog import Catalog
        from minionerec.sid.initialization import extend_sid
        from minionerec.training.engine import fit_encoded
        from minionerec.training.sft import model_fingerprint

        seed_everything(self.seed, self.threads)
        with training_runtime(runtime):
            tokenizer = AutoTokenizer.from_pretrained(self.model, local_files_only=self.local_files_only)
            if tokenizer.eos_token_id is None:
                raise ValueError("SFT requires an EOS token")
            tokenizer.pad_token, tokenizer.padding_side = tokenizer.eos_token, "left"
            model = AutoModelForCausalLM.from_pretrained(
                self.model, local_files_only=self.local_files_only,
                dtype=getattr(torch, runtime.parameter_dtype), attn_implementation=runtime.attention)
            initialization = (extend_sid(model, tokenizer, Catalog(self.catalog))
                              if self.catalog is not None else {})
            model.config.use_cache = False
            model.to(runtime.torch_device)
            encoded, valid = self._encode(train, tokenizer), self._encode(validation, tokenizer)
            actual, metrics, timing = fit_encoded(
                model, tokenizer, Dataset.from_list(encoded).shuffle(seed=self.data_seed),
                Dataset.from_list(valid), parameters=parameters, runtime=runtime,
                seed=self.seed, data_seed=self.data_seed, directory=directory,
                sid_ids=set(initialization.get("sid_token_ids", {}).values()))
        self.model_, self.tokenizer_, self.runtime_ = model.eval(), tokenizer, runtime
        self.report_ = {"actual": actual, "validation": metrics, "timing": timing,
                        "runtime": runtime.as_dict(), "initialization": initialization,
                        "model_source": model_fingerprint(self.model),
                        "train_sha256": train.fingerprint, "validation_sha256": validation.fingerprint}
        return self

    def predict(self, data):
        if not hasattr(self, "model_"):
            raise ValueError("SFT is not fitted")
        data.require(schema=self.input_schema)
        import torch
        from minionerec.data.tasks import encode_text
        from minionerec.evaluation.runner import generate_batch
        from minionerec.sid.catalog import Catalog
        result = []
        device = self.runtime_.torch_device
        self.model_.eval()
        for row in data.records:
            tokens = encode_text(self.tokenizer_, row["prompt"], bos=True)[-self.cutoff_len:]
            if not tokens:
                raise ValueError("Generation requires a nonempty prompt")
            if self.catalog is not None and row["task"] in ("history_to_sid", "title_to_sid"):
                prediction = generate_batch(self.model_, self.tokenizer_, [tokens],
                                            Catalog(self.catalog), device, top_k=1, num_beams=1)[0][0]
            else:
                ids = torch.tensor([tokens], device=device)
                with torch.inference_mode():
                    generated = self.model_.generate(
                        input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
                        max_new_tokens=self.max_new_tokens, use_cache=True,
                        eos_token_id=self.tokenizer_.eos_token_id,
                        pad_token_id=self.tokenizer_.pad_token_id)
                prediction = self.tokenizer_.decode(generated[0, len(tokens):],
                                                     skip_special_tokens=True).strip()
            result.append({"sample_id": row["sample_id"], "source_id": row["source_id"],
                           "prediction": prediction})
        return result

    def save(self, path):
        if not hasattr(self, "model_"):
            raise ValueError("SFT is not fitted")
        path = Path(path)
        path.mkdir(parents=True, exist_ok=False)
        self.model_.save_pretrained(path)
        self.tokenizer_.save_pretrained(path)
        write_json(path / "estimator.json", {
            "schema_version": 1, "kind": "inference", "params": self.get_params(deep=False),
            "files": {p.name: digest(p) for p in path.iterdir() if p.is_file()}})
        return path

    @classmethod
    def load(cls, path, *, device="auto", dtype="float32", attention="eager"):
        """Load inference weights only; optimizer/resume state is not supported."""
        from minionerec.core.device import resolve_runtime
        path = Path(path)
        saved = read_json(path / "estimator.json")
        if saved.get("kind") != "inference" or saved.get("schema_version") != 1:
            raise ValueError("Unsupported checkpoint schema")
        for name, checksum in saved["files"].items():
            if Path(name).name != name or digest(path / name) != checksum:
                raise ValueError(f"Checkpoint artifact changed: {name}")
        estimator = cls(**{**saved["params"], "device": device, "dtype": dtype, "attention": attention})
        estimator.validate()
        runtime = resolve_runtime(device, dtype, attention, purpose="evaluate")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        estimator.tokenizer_ = AutoTokenizer.from_pretrained(path, local_files_only=True)
        estimator.tokenizer_.padding_side = "left"
        estimator.model_ = AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, dtype=getattr(torch, runtime.parameter_dtype),
            attn_implementation=runtime.attention).to(runtime.torch_device).eval()
        estimator.runtime_ = runtime
        return estimator
