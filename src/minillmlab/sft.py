"""Reusable causal language model estimator for text and SID tasks."""

import math
from pathlib import Path

from .artifacts import digest, model_fingerprint, read_json, write_json
from .context import RunContext
from .device import Timer, memory_stats, resolve_runtime, validate_runtime_request
from .encoding import encode_completion, encode_prompt, encode_text
from .registry import components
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
                 threads=1, catalog=None, local_files_only=True, decoder=None,
                 sid_layout="all_new", sid_standard_deviation=0.02):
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
        self.decoder = decoder
        self.sid_layout = sid_layout
        self.sid_standard_deviation = sid_standard_deviation

    def _adapter(self):
        # Preserve the v0.2 constructor and checkpoint fields at this boundary.
        if self.catalog is None and self.decoder is None:
            return None
        return components.create("sid", mapping=self.catalog, layout=self.sid_layout,
                                 standard_deviation=self.sid_standard_deviation)

    def validate(self):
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
        adapter = self._adapter()
        if adapter is not None:
            adapter.validate(self.decoder)
        return parameters

    @staticmethod
    def _encode_prompt(tokenizer, prompt):
        if isinstance(prompt, tuple):
            return encode_prompt(tokenizer, prompt)
        return encode_text(tokenizer, prompt, bos=True)

    def _encode(self, data, tokenizer):
        rows = []
        for row in data.records:
            if not isinstance(row.get("target"), str) or not row["target"].strip():
                raise ValueError("SFT requires a nonempty target")
            prompt = self._encode_prompt(tokenizer, row["prompt"])
            rows.append(encode_completion(tokenizer, row, self.cutoff_len, prompt))
        return rows

    def fit(self, train, *, validation, directory):
        context = RunContext.for_training(directory, device=self.device, dtype=self.dtype,
                                          attention=self.attention, seed=self.seed,
                                          data_seed=self.data_seed, threads=self.threads)
        return self.fit_with_context(train, validation=validation, context=context)

    def fit_with_context(self, train, *, validation, context):
        self._clear_state()
        train.require("train", self.input_schema)
        validation.require("validation", self.input_schema)
        check_splits(train, validation)
        parameters = self.validate()
        import torch
        from datasets import Dataset
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from .training.engine import fit_encoded

        runtime = context.runtime
        adapter = self._adapter()
        with context.activate():
            with Timer(runtime.torch_device) as loading:
                tokenizer = AutoTokenizer.from_pretrained(self.model, local_files_only=self.local_files_only)
                if tokenizer.eos_token_id is None:
                    raise ValueError("SFT requires an EOS token")
                tokenizer.pad_token, tokenizer.padding_side = tokenizer.eos_token, "left"
                model = AutoModelForCausalLM.from_pretrained(
                    self.model, local_files_only=self.local_files_only,
                    dtype=getattr(torch, runtime.parameter_dtype), attn_implementation=runtime.attention)
                initialization = adapter.initialize(model, tokenizer) if adapter is not None else {}
                model.config.use_cache = False
                model.to(runtime.torch_device)
            encoded, valid = self._encode(train, tokenizer), self._encode(validation, tokenizer)
            if adapter is not None:
                training, validation_set, sid_ids = adapter.datasets(encoded, valid, initialization, context)
            else:
                training = Dataset.from_list(encoded).shuffle(seed=context.data_seed)
                validation_set = Dataset.from_list(valid)
                sid_ids = set()
            actual, metrics, timing = fit_encoded(
                model, tokenizer, training, validation_set, parameters=parameters, runtime=runtime,
                seed=context.seed, data_seed=context.data_seed, directory=context.directory, sid_ids=sid_ids)
            timing["loading_seconds"] = loading.seconds
        self.model_, self.tokenizer_, self.runtime_ = model.eval(), tokenizer, runtime
        self.report_ = {"actual": actual, "validation": metrics, "timing": timing,
                        "memory": memory_stats(runtime.torch_device),
                        "runtime": runtime.as_dict(), "initialization": initialization,
                        "model_source": model_fingerprint(self.model),
                        "train_sha256": train.fingerprint, "validation_sha256": validation.fingerprint}
        return self

    def predict(self, data):
        if not hasattr(self, "model_"):
            raise ValueError("SFT is not fitted")
        data.require(schema=self.input_schema)
        import torch
        adapter = self._adapter()
        result = []
        device = self.runtime_.torch_device
        self.model_.eval()
        if self.decoder is not None:
            return self.decoder.predict(self, data.records)
        for row in data.records:
            tokens = self._encode_prompt(self.tokenizer_, row["prompt"])[-self.cutoff_len:]
            if not tokens:
                raise ValueError("Generation requires a nonempty prompt")
            prediction = adapter.generate(self, row["task"], tokens) if adapter is not None else None
            if prediction is None:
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

    def runtime_metadata(self):
        return self.runtime_.as_dict()

    def load_options(self, *, evaluation=False):
        runtime = self.runtime_
        dtype = runtime.dtype if evaluation and self.decoder is not None else runtime.parameter_dtype
        return {"device": runtime.device, "dtype": dtype, "attention": runtime.attention}

    def release(self):
        self.__dict__.pop("model_", None)
        self.__dict__.pop("tokenizer_", None)

    def save(self, path):
        if not hasattr(self, "model_"):
            raise ValueError("SFT is not fitted")
        path = Path(path)
        path.mkdir(parents=True, exist_ok=False)
        self.model_.save_pretrained(path)
        self.tokenizer_.save_pretrained(path)
        params = self.get_params(deep=False)
        if self.decoder is not None:
            params["decoder"] = self.decoder.get_params()
        write_json(path / "estimator.json", {
            "schema_version": 1, "kind": "inference", "params": params,
            "files": {p.name: digest(p) for p in path.iterdir() if p.is_file()}})
        return path

    @classmethod
    def load(cls, path, *, device="auto", dtype="float32", attention="eager"):
        """Load inference weights only; optimizer/resume state is not supported."""
        path = Path(path)
        saved = read_json(path / "estimator.json")
        if saved.get("kind") != "inference" or saved.get("schema_version") != 1:
            raise ValueError("Unsupported checkpoint schema")
        for name, checksum in saved["files"].items():
            if Path(name).name != name or digest(path / name) != checksum:
                raise ValueError(f"Checkpoint artifact changed: {name}")
        params = saved["params"]
        if params.get("decoder") is not None:
            params["decoder"] = components.create("catalog_decoder", **params["decoder"])
        estimator = cls(**{**params, "device": device, "dtype": dtype, "attention": attention})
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
