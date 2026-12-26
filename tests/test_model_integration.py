"""Exercise the public composition API, bundled checkpoint format and recipe boundary."""

import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from minillmlab import (
    SFT,
    Experiment,
    FullFineTuning,
    GenerationConfig,
    LoRA,
    ModelSpec,
)
from minillmlab.artifacts import digest, read_json, read_jsonl, write_json
from minillmlab.cli import main
from minillmlab.recipes import (
    build_recipe,
    recommendation_config,
    run_recipe,
    tiny_model,
)
from minillmlab.recommendation.initialization import tensor_digest


@pytest.mark.parametrize("name", ["text_sft_tiny", "rec_sft_tiny"])
@pytest.mark.parametrize("looped,policy", [(False, "lora"), (True, "full"), (True, "lora")])
def test_combinations_train_and_restore(name, looped, policy, tmp_path):
    import torch
    base = tiny_model(tmp_path / "base")
    model = (ModelSpec(architecture="looped_qwen2", config={"num_loops": 3}, tokenizer=base)
             if looped else ModelSpec(pretrained=base, architecture="qwen2"))
    adaptation = LoRA(rank=4) if policy == "lora" else FullFineTuning()
    path = run_recipe(name, tmp_path / "run", model=model, adaptation=adaptation,
                      device="cpu", max_steps=1)
    manifest = Experiment.verify(path)
    report = read_json(path / "training.json")
    assert manifest["reload_predictions_equal"] and manifest["actual"]["optimizer_updates"] == 1
    assert manifest["evaluation_runtime"]["generation"] == report["generation"] == {
        "use_cache": not looped}
    assert report["model_source"]["spec"] == model.to_dict()
    assert report["adaptation"]["kind"] == policy
    params = report["parameters"]
    groups = params["groups"]
    assert sum(groups.values()) == params["trainable"]
    if policy == "lora":
        assert 0 < params["trainable_fraction"] < 1
        assert groups == {"lora": 448, "tokens": 96 if name == "rec_sft_tiny" else 0, "other": 0}
    else:
        assert params["trainable"] == params["total"] == groups["other"]
    base.rename(tmp_path / "inaccessible-source")
    restored = SFT.load(path / "checkpoint", device="cpu")
    assert restored.model.to_dict() == model.to_dict()
    if looped:
        assert restored.model_.config.num_loops == 3
    if name == "rec_sft_tiny":
        before = report["initialization"]
        ids = sorted(before["sid_token_ids"].values())
        with torch.no_grad():
            weight = restored.model_.get_input_embeddings().weight
            assert tensor_digest(weight[ids]) != before["sid_embedding_sha256"]
            if policy == "lora":
                assert tensor_digest(weight[:ids[0]]) == before["base_embedding_sha256"]
    if looped and name == "rec_sft_tiny" and policy == "lora":
        script = """
import sys
import torch
from pathlib import Path
from minillmlab import SFT, RecommendationTask
from minillmlab.artifacts import read_jsonl
from minillmlab.recipes import recipe_data
torch.set_num_threads(1)
path = Path(sys.argv[1])
estimator = SFT.load(path / "checkpoint", device="cpu")
features = RecommendationTask().transform(recipe_data("rec_sft_tiny")[1])
assert estimator.model_.config.num_loops == 3
assert estimator.predict(features) == read_jsonl(path / "validation_predictions.jsonl")
"""
        subprocess.run([sys.executable, "-c", script, str(path)], check=True)
        adapter = path / "checkpoint" / "adapter" / "adapter_model.safetensors"
        adapter.write_bytes(b"changed")
        with pytest.raises(ValueError, match="artifact changed"):
            SFT.load(path / "checkpoint", device="cpu")


def test_v020_checkpoint_loads_without_original_source(tmp_path):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    original = tiny_model(tmp_path / "base")
    checkpoint = tmp_path / "legacy"
    AutoModelForCausalLM.from_pretrained(original).save_pretrained(checkpoint)
    AutoTokenizer.from_pretrained(original).save_pretrained(checkpoint)
    write_json(checkpoint / "estimator.json", {
        "kind": "inference", "schema_version": 1,
        "params": {"model": "unavailable", "max_new_tokens": 2, "decoder": None},
        "files": {p.name: digest(p) for p in checkpoint.iterdir() if p.is_file()}})
    loaded = SFT.load(checkpoint, device="cpu")
    assert isinstance(loaded.adaptation, FullFineTuning)
    assert loaded.max_new_tokens == 2
    assert loaded.runtime_metadata()["generation"]["use_cache"]


def test_amazon_yaml_cli_and_cache_policy(tmp_path):
    path = tmp_path / "lora.yaml"
    path.write_text(yaml.safe_dump({
        "extends": "mac_smoke", "device": "cpu", "threads": 1,
        "model": {"pretrained": str(tiny_model(tmp_path / "base")), "architecture": "qwen2"},
        "adaptation": {"kind": "lora", "rank": 2, "alpha": 4, "target_modules": ["q_proj"]},
        "generation": {"use_cache": True},
        "data": {"tasks": ["history_to_sid"], "validation_samples": 2},
        "evaluation": {"top_k": 3, "num_beams": 4},
    }))
    workspace = Path(__file__).resolve().parents[1]
    output = tmp_path / "run"
    assert main(["run", "--recipe", "rec_sft_local", "--config", str(path), "--no-cache",
                 "--workspace", str(workspace), "--output-dir", str(output), "--max-steps", "1"]) == 0
    assert set(Experiment.verify(output)["datasets"]) == {"train", "validation"}
    report = read_json(output / "training.json")
    assert report["parameters"]["groups"]["lora"] == 128
    assert report["parameters"]["groups"]["tokens"] > 0
    assert not report["generation"]["use_cache"]
    assert all(len(row["predicted_sids"]) == 3 for row in read_jsonl(output / "validation_predictions.jsonl"))
    settings = recommendation_config("rec_sft_local", config=path, workspace=workspace,
                                     adaptation="full", generation=GenerationConfig(False))
    assert settings["adaptation"] == {"kind": "full"}
    assert settings["generation"] == {"use_cache": False}


def test_nested_configuration_is_cloned_and_bad_policies_fail_before_fit(tmp_path):
    pipeline = build_recipe("text_sft_tiny", model=ModelSpec(pretrained="offline"), adaptation=LoRA())
    clone = pipeline.clone().set_params(model__adaptation__rank=2, model__generation__use_cache=False)
    assert clone.get_params()["model__adaptation__rank"] == 2
    assert pipeline.get_params()["model__adaptation__rank"] == 8
    assert pipeline.get_params()["model__generation__use_cache"] is None
    for value in ("unknown", "text", {"kind": "lora", "typo": 1}, {"kind": "lora", "rank": 0}):
        with pytest.raises(ValueError):
            SFT(model="offline", adaptation=value).validate()
    with pytest.raises(ValueError, match="use_cache"):
        SFT("offline", generation={"use_cache": 1}).validate()
    assert not list(tmp_path.iterdir())


def test_yaml_switch_and_set_params_normalize_component_inputs(tmp_path):
    from minillmlab.recommendation.config import merge
    base = {"adaptation": {"kind": "lora", "rank": 4},
            "model": {"pretrained": "base", "architecture": "qwen2"}}
    new = {"adaptation": {"kind": "full"},
           "model": {"architecture": "looped_qwen2", "config": {"num_loops": 2},
                     "tokenizer": "local"}}
    assert merge(base, new) == new
    assert merge(new, base) == base
    assert merge(base, {"adaptation": {"alpha": 4}})["adaptation"]["rank"] == 4
    estimator = SFT("before").set_params(
        model=new["model"], adaptation="lora", generation={"use_cache": False})
    estimator.validate()
    assert estimator.model.architecture == "looped_qwen2"
    assert isinstance(estimator.adaptation, LoRA)
    assert not estimator.generation.use_cache
    with pytest.raises(ValueError, match="model configuration"):
        estimator.set_params(model={"unknown": True})
    with pytest.raises(ValueError, match="use_cache"):
        estimator.set_params(generation={"cache_typo": False})


def test_incomplete_adapter_cannot_fall_back_to_base(tmp_path):
    from minillmlab.device import resolve_runtime
    from minillmlab.recommendation.evaluation import _evaluate

    (tmp_path / "adapter").mkdir()
    runtime = resolve_runtime("cpu", purpose="evaluate")
    with pytest.raises(ValueError, match="missing estimator.json"):
        _evaluate({"seed": 42, "threads": 1}, tmp_path, runtime, None, None, {})
    write_json(tmp_path / "estimator.json", {
        "kind": "inference", "schema_version": 2, "params": {"adaptation": {"kind": "full"}},
        "files": {"model.safetensors": "missing"}})
    with pytest.raises(ValueError, match="adaptation policy"):
        SFT.load(tmp_path, device="cpu")
