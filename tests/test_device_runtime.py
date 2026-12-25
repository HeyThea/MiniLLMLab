"""Runtime decisions use mock hardware; execution tests below require real devices."""

from contextlib import contextmanager
import csv
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from minionerec.core import device as devices
from minionerec.core.artifacts import read_json, write_json
from minionerec.core.config import load_config, validate_config


@pytest.fixture
def hardware(monkeypatch):
    def configure(*, cuda=0, mps=False, bf16=()):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda > 0)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: cuda)
        monkeypatch.setattr(torch.backends.mps, "is_built", lambda: mps)
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
        monkeypatch.setattr(devices, "_cuda_bf16_supported", lambda device: device.index in bf16)
        monkeypatch.setattr(devices, "_probe_runtime", lambda runtime: None)
    return configure


@pytest.mark.parametrize("cuda,mps,expected", [(2, True, "cuda:0"), (0, True, "mps"), (0, False, "cpu")])
def test_auto_priority_and_canonical_devices(hardware, cuda, mps, expected):
    hardware(cuda=cuda, mps=mps)
    runtime = devices.resolve_runtime("auto")
    assert runtime.device == expected
    assert runtime.as_dict()["requested"]["device"] == "auto"
    assert str(devices.resolve_device("auto")) == expected


def test_indexed_cuda_and_invalid_indices(hardware):
    hardware(cuda=2)
    assert devices.resolve_runtime("cuda:1").device == "cuda:1"
    assert devices.resolve_runtime("cuda").device == "cuda:0"
    with pytest.raises(ValueError, match="outside the 2 visible"):
        devices.resolve_runtime("cuda:2")


@pytest.mark.parametrize("value", ["cuda:-1", "cuda:x", "cpu:0", "mps:0", "xpu", "gpu", None])
def test_device_syntax_rejected_without_loading_models(value):
    config = load_config()
    config["device"] = value
    with pytest.raises(ValueError, match="device must"):
        validate_config(config)


def test_auto_bf16_uses_selected_gpu_capabilities(hardware):
    hardware(cuda=2, bf16=(1,))
    assert devices.resolve_runtime("cuda:0", "auto").dtype == "float16"
    runtime = devices.resolve_runtime("cuda:1", "auto")
    assert (runtime.dtype, runtime.parameter_dtype, runtime.mixed_precision) == (
        "bfloat16", "float32", "bf16")
    # A native-bf16 request skips incompatible GPUs without changing precision.
    assert devices.resolve_runtime("auto", "bfloat16").device == "cuda:1"
    with pytest.raises(ValueError, match="native bfloat16"):
        devices.resolve_runtime("cuda:0", "bfloat16")
    evaluation = devices.resolve_runtime("cuda:1", "bfloat16", purpose="evaluate")
    assert evaluation.parameter_dtype == "bfloat16"
    assert evaluation.mixed_precision == "no"


def test_native_bf16_query_selects_and_restores_requested_gpu(monkeypatch):
    selected = []
    @contextmanager
    def select(device):
        selected.append(device.index)
        yield
        selected.append("restored")
    def supported(*, including_emulation):
        assert including_emulation is False
        assert selected[-1] == 1
        return True
    monkeypatch.setattr(torch.cuda, "device", select)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", supported)
    assert devices._cuda_bf16_supported(torch.device("cuda:1"))
    assert selected == [1, "restored"]


def test_auto_preserves_explicit_dtype_when_no_device_supports_it(hardware):
    hardware()
    with pytest.raises(ValueError, match="cpu requires float32"):
        devices.resolve_runtime("auto", "float16")
    assert devices.resolve_runtime("auto", "auto").dtype == "float32"
    with pytest.raises(ValueError, match="unavailable"):
        devices.resolve_runtime("mps")


def test_probe_failure_records_auto_fallback_but_explicit_request_fails(hardware, monkeypatch):
    hardware(cuda=1, mps=True)
    def probe(runtime):
        if runtime.device.startswith("cuda"):
            raise RuntimeError("CUDA driver cannot execute this kernel")
    monkeypatch.setattr(devices, "_probe_runtime", probe)
    runtime = devices.resolve_runtime("auto")
    assert runtime.device == "mps"
    assert "driver" in runtime.rejected_candidates[0]["reason"]
    with pytest.raises(ValueError, match="driver"):
        devices.resolve_runtime("cuda")


def test_auto_attention_falls_back_without_changing_explicit_attention(hardware, monkeypatch):
    hardware(mps=True)
    def probe(runtime):
        if runtime.attention == "sdpa":
            raise NotImplementedError("SDPA unavailable for this operation")
    monkeypatch.setattr(devices, "_probe_runtime", probe)
    runtime = devices.resolve_runtime("mps", attention="auto")
    assert runtime.attention == "eager"
    assert runtime.rejected_candidates[0]["attention"] == "sdpa"
    with pytest.raises(ValueError, match="SDPA"):
        devices.resolve_runtime("mps", attention="sdpa")
    with pytest.raises(ValueError, match="flash_attention_2 is not supported"):
        devices.resolve_runtime("auto", attention="flash_attention_2")


def test_auto_precision_can_fall_back_to_float32(hardware, monkeypatch):
    hardware(cuda=1, bf16=(0,))
    def probe(runtime):
        if runtime.dtype != "float32":
            raise RuntimeError("half precision kernel unavailable")
    monkeypatch.setattr(devices, "_probe_runtime", probe)
    runtime = devices.resolve_runtime("cuda", "auto")
    assert runtime.dtype == "float32"
    assert [entry["dtype"] for entry in runtime.rejected_candidates] == ["bfloat16", "float16"]
    with pytest.raises(ValueError, match="half precision"):
        devices.resolve_runtime("cuda", "float16")


def test_config_overrides_applied_before_runtime_validation(tmp_path):
    path = tmp_path / "custom.yaml"
    path.write_text("extends: mac_smoke\ndevice: cpu\ndtype: float16\n")
    with pytest.raises(ValueError, match="CPU/MPS"):
        load_config(path)
    config = load_config(path, overrides={"device": "cuda:1"})
    assert config["device"] == "cuda:1" and config["dtype"] == "float16"


@pytest.mark.parametrize("entry", ["train", "evaluate"])
def test_incompatible_runtime_fails_before_data_preparation(entry, tmp_path, monkeypatch, hardware):
    from minionerec.evaluation import runner
    from minionerec.training import sft
    hardware()
    config = load_config(workspace=tmp_path, output_dir="should-not-exist",
                         overrides={"device": "cuda:1"})
    module = sft if entry == "train" else runner
    monkeypatch.setattr(module, "prepare_data", lambda config: pytest.fail("data preparation ran"))
    with pytest.raises(ValueError, match="No compatible runtime"):
        getattr(module, entry)(config)
    assert not (tmp_path / "should-not-exist").exists()


def test_single_device_trainer_keeps_cuda_index_and_disables_data_parallel(monkeypatch, tmp_path):
    from minionerec.training import runtime as training
    from accelerate.utils import DistributedType
    state = SimpleNamespace(device=torch.device("cuda:1"), distributed_type=DistributedType.NO,
                            local_process_index=0)
    monkeypatch.setattr(training, "PartialState", lambda **kwargs: state)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    selected = []
    monkeypatch.setattr(torch.cuda, "set_device", selected.append)
    arguments = training.SingleDeviceTrainingArguments(
        output_dir=str(tmp_path), runtime_device="cuda:1", report_to=[])
    assert arguments.device == torch.device("cuda:1")
    assert arguments.n_gpu == 1
    assert arguments.train_batch_size == arguments.per_device_train_batch_size
    assert selected == [torch.device("cuda:1")]


def test_training_scope_restores_environment_and_shared_state_after_error(monkeypatch):
    from accelerate.state import AcceleratorState, PartialState
    from minionerec.training.runtime import SingleDeviceTrainingArguments, training_runtime
    runtime = devices.resolve_runtime("cpu")
    monkeypatch.setenv("ACCELERATE_MIXED_PRECISION", "fp16")
    monkeypatch.setenv("ACCELERATE_TORCH_DEVICE", "cuda:7")
    monkeypatch.setenv("ACCELERATE_USE_CPU", "false")
    accelerator_before = AcceleratorState._shared_state.copy()
    partial_before = PartialState._shared_state.copy()
    with pytest.raises(RuntimeError, match="injected"):
        with training_runtime(runtime):
            arguments = SingleDeviceTrainingArguments(output_dir="unused", use_cpu=True, report_to=[])
            assert arguments.device == torch.device("cpu")
            assert os.environ["ACCELERATE_MIXED_PRECISION"] == "no"
            raise RuntimeError("injected")
    assert os.environ["ACCELERATE_MIXED_PRECISION"] == "fp16"
    assert os.environ["ACCELERATE_TORCH_DEVICE"] == "cuda:7"
    assert os.environ["ACCELERATE_USE_CPU"] == "false"
    assert AcceleratorState._shared_state == accelerator_before
    assert PartialState._shared_state == partial_before


@pytest.mark.parametrize("key,value", [("LOCAL_RANK", "0"), ("WORLD_SIZE", "2"),
                                       ("ACCELERATE_USE_FSDP", "true")])
def test_distributed_launch_rejected_before_preparation(key, value, monkeypatch, tmp_path):
    from minionerec.training.sft import train
    monkeypatch.setenv(key, value)
    with pytest.raises(ValueError, match="one process and one device"):
        train(load_config(workspace=tmp_path, overrides={"device": "cpu"}))
    assert not list(tmp_path.iterdir())


@pytest.fixture
def tiny_config(tmp_path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
    base = tmp_path / "base"
    backend = Tokenizer(WordLevel({"[UNK]": 0, "[BOS]": 1, "[EOS]": 2}, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]",
                                       bos_token="[BOS]", eos_token="[EOS]")
    tokenizer.save_pretrained(base)
    torch.manual_seed(42)
    Qwen2ForCausalLM(Qwen2Config(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, tie_word_embeddings=True,
        bos_token_id=1, eos_token_id=2, pad_token_id=2,
    )).save_pretrained(base)
    write_json(tmp_path / "index.json", {str(i): [f"<a_{i}>"] for i in range(4)})
    write_json(tmp_path / "items.json", {str(i): {"title": f"Item {i}"} for i in range(4)})
    source = tmp_path / "source.csv"
    with source.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("user_id", "history_item_sid", "item_sid"))
        writer.writeheader()
        for i in range(8):
            writer.writerow({"user_id": str(i), "history_item_sid": str(["<a_0>"] * (i % 3)),
                             "item_sid": f"<a_{i % 4}>"})
    config = load_config(workspace=tmp_path, output_dir="run", overrides={"device": "cpu"})
    config.update(model=str(base), threads=1)
    config["data"].update(train=str(source), valid=str(source), test=str(source),
                          index="index.json", items="items.json", frozen_bundle=None,
                          tasks=["history_to_sid"], samples_per_task=4,
                          validation_samples=2, test_samples=2, cutoff_len=64)
    config["training"].update(max_steps=1, gradient_accumulation_steps=2, learning_rate=0.001,
                              warmup_steps=0, gradient_checkpointing=True)
    config["evaluation"].update(top_k=2, num_beams=2, batch_size=2)
    return config


REAL_CASES = [
    ("cpu", "float32", "eager"), ("cpu", "float32", "sdpa"),
    pytest.param("mps", "float32", "eager", marks=pytest.mark.mps),
    pytest.param("mps", "float32", "sdpa", marks=pytest.mark.mps),
    pytest.param("cuda:0", "float32", "eager", marks=pytest.mark.cuda),
    pytest.param("cuda:0", "float16", "sdpa", marks=pytest.mark.cuda),
    pytest.param("cuda:0", "bfloat16", "sdpa", marks=pytest.mark.cuda),
    pytest.param("cuda:1", "float16", "eager", marks=pytest.mark.cuda),
]


@pytest.mark.parametrize("device,dtype,attention", REAL_CASES)
def test_real_training_save_reload_decode_and_cross_device_load(
        tiny_config, device, dtype, attention, monkeypatch):
    from transformers import AutoModelForCausalLM
    from minionerec.evaluation.runner import evaluate, load_verified_predictions
    from minionerec.sid.initialization import tensor_digest
    from minionerec.training.sft import train
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("Real MPS hardware required")
    if device.startswith("cuda"):
        if not torch.cuda.is_available() or torch.cuda.device_count() <= int(device.split(":")[1]):
            pytest.skip(f"Real {device} hardware required")
        if dtype == "bfloat16" and not devices._cuda_bf16_supported(torch.device(device)):
            pytest.skip("Native CUDA bfloat16 required")
    config = tiny_config
    config.update(device=device, dtype=dtype, attention=attention)
    # Even a stale previous-run environment must not force FP16 onto CPU/MPS.
    monkeypatch.setenv("ACCELERATE_MIXED_PRECISION", "fp16")
    checkpoint = train(config)
    manifest = read_json(checkpoint.parent / "training_manifest.json")
    assert manifest["status"] == "complete"
    assert manifest["actual"]["optimizer_updates"] == 1
    assert manifest["actual"]["sample_exposures"] == 2
    assert manifest["runtime"]["resolved"]["device"] == device
    assert manifest["runtime"]["resolved"]["parameter_dtype"] == "float32"
    assert manifest["runtime"]["resolved"]["attention"] == attention
    assert os.environ["ACCELERATE_MIXED_PRECISION"] == "fp16"
    # Saved SID parameters really changed and reload as FP32, including CUDA AMP.
    audit = read_json(checkpoint.parent / "sid_diagnostics.json")
    restored = AutoModelForCausalLM.from_pretrained(checkpoint, local_files_only=True)
    weight = restored.get_input_embeddings().weight
    assert weight.dtype == torch.float32
    assert torch.isfinite(weight).all()
    assert tensor_digest(weight[sorted(audit["sid_token_ids"].values())]) != audit["sid_embedding_sha256"]
    output = evaluate(config, checkpoint)
    rows, evaluation, _, _ = load_verified_predictions(output, config)
    assert len(rows) == 2
    assert evaluation["hardware"]["device"] == device
    assert evaluation["runtime"]["resolved"]["parameter_dtype"] == dtype
    # A checkpoint saved by any backend remains loadable and decodable on CPU.
    config.update(device="cpu", dtype="float32", output_dir="cpu-reload")
    cross_output = evaluate(config, checkpoint)
    assert len(load_verified_predictions(cross_output, config)[0]) == 2


def test_doctor_reports_real_cpu_probe_and_help_keeps_torch_lazy(tmp_path):
    result = subprocess.run([sys.executable, "-m", "minionerec", "doctor", "--device", "cpu",
                             "--dtype", "auto", "--attention", "sdpa"],
                            cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["runtime"]["resolved"]["device"] == "cpu"
    assert report["runtime"]["resolved"]["dtype"] == "float32"
    result = subprocess.run([sys.executable, "-c",
                             "import sys; from minionerec.cli import build_parser; "
                             "from minionerec.core.config import load_config; "
                             "build_parser(); load_config(); assert 'torch' not in sys.modules"],
                            cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_failed_model_load_records_resolved_runtime(tiny_config, monkeypatch):
    from transformers import AutoTokenizer
    from minionerec.evaluation.runner import evaluate
    def fail(*args, **kwargs):
        raise ValueError("injected incompatible model")
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", fail)
    with pytest.raises(ValueError, match="incompatible model"):
        evaluate(tiny_config, "missing-model")
    from pathlib import Path
    output = Path(tiny_config["workspace"]) / tiny_config["output_dir"]
    manifest = read_json(output / "evaluation_manifest.json")
    assert manifest["status"] == "failed"
    assert manifest["runtime"]["resolved"]["device"] == "cpu"
    assert not (output / "predictions.jsonl").exists()


def test_real_cli_auto_training_and_evaluation(tiny_config, tmp_path):
    import yaml
    path = tmp_path / "auto-cli.yaml"
    path.write_text(yaml.safe_dump(tiny_config))
    # The file explicitly says CPU/FP32/eager; all three CLI overrides must reach execution.
    expected_device = devices.resolve_runtime("auto", "auto", "auto").device
    for command in ("train", "evaluate"):
        result = subprocess.run(
            [sys.executable, "-m", "minionerec", command, "--config", str(path),
             "--device", "auto", "--dtype", "auto", "--attention", "auto"],
            cwd=tmp_path, capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr
    for filename in ("training_manifest.json", "evaluation_manifest.json"):
        manifest = read_json(tmp_path / "run" / filename)
        assert manifest["status"] == "complete"
        assert manifest["runtime"]["requested"] == {
            "device": "auto", "dtype": "auto", "attention": "auto"}
        assert manifest["runtime"]["resolved"]["device"] == expected_device
    assert read_json(tmp_path / "run" / "metrics.json")["model"]["samples"] == 2


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Real CUDA hardware required")
def test_cpu_cuda_forward_parity(monkeypatch):
    from transformers import Qwen2Config, Qwen2ForCausalLM
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    torch.manual_seed(42)
    model = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, attn_implementation="eager")).eval()
    tokens = torch.tensor([[2, 3, 4, 5]])
    with torch.no_grad():
        cpu = model(tokens).logits
        cuda = model.to("cuda:0")(tokens.to("cuda:0")).logits.cpu()
    torch.testing.assert_close(cpu, cuda, atol=2e-5, rtol=2e-5)
