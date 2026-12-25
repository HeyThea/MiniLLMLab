"""Real SID commands, checkpoint exports, and dependency-free help."""

import importlib.util
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from minionerec.cli import SID_MODULES


def command(directory, method, *arguments):
    environment = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                       MKL_NUM_THREADS="1", POLARS_MAX_THREADS="2")
    result = subprocess.run(
        [sys.executable, "-B", "-m", "minimaconerec", "sid", "--method", method, "--", *map(str, arguments)],
        cwd=directory, text=True, capture_output=True, env=environment, timeout=90)
    return result


def require(*modules):
    if any(importlib.util.find_spec(module) is None for module in modules):
        pytest.skip(f"Optional SID dependencies required: {modules}")


@pytest.mark.parametrize("method", SID_MODULES)
def test_all_sid_commands_show_help_outside_checkout(tmp_path, method):
    result = command(tmp_path, method, "--help")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "usage:" in result.stdout


@pytest.mark.parametrize("method", ["rq_vae", "rq_kmeans_plus"])
def test_neural_export_help(tmp_path, method):
    result = command(tmp_path, method, "encode", "--help")
    assert result.returncode == 0, result.stderr
    assert "--checkpoint" in result.stdout


@pytest.mark.parametrize("module", [
    "rq.rqvae", "rq.rqkmeans_plus", "rq.rqkmeans_faiss", "rq.rqkmeans_constrained",
])
def test_legacy_help_does_not_load_optional_dependencies(tmp_path, module):
    script = """
import builtins, runpy, sys
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split('.')[0] in {'torch', 'torch_npu', 'faiss', 'sklearn', 'polars', 'k_means_constrained', 'ot'}:
        raise ImportError('optional dependency loaded during help: ' + name)
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
sys.argv = [sys.argv[1], '--help']
runpy.run_module(sys.argv[0], run_name='__main__')
"""
    result = subprocess.run([sys.executable, "-B", "-c", script, module], cwd=tmp_path,
                            text=True, capture_output=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout


@pytest.mark.parametrize("uniform", [False, True])
def test_faiss_cli_generates_index(tmp_path, uniform):
    require("faiss")
    if uniform:
        require("ot")
    embeddings = tmp_path / "toy.npy"
    np.save(embeddings, np.random.default_rng(7).normal(size=(64, 4)).astype(np.float32))
    output = tmp_path / "output"
    arguments = ["--dataset", "toy", "--data_path", embeddings, "--output_root", output,
                 "--num_levels", "2", "--codebook_size", "4"]
    result = command(tmp_path, "rq_kmeans", *arguments, *(["--uniform"] if uniform else []))
    assert result.returncode == 0, result.stdout + result.stderr
    index = json.loads((output / "toy" / "toy.faiss-rq.index.json").read_text())
    assert set(index) == {str(i) for i in range(64)}
    assert all(len(tokens) == 2 for tokens in index.values())
    assert all(tokens[0].startswith("<a_") and tokens[1].startswith("<b_") for tokens in index.values())


def test_constrained_cli_generates_codebooks_and_index(tmp_path):
    require("polars", "k_means_constrained")
    embeddings = tmp_path / "toy.npy"
    np.save(embeddings, np.random.default_rng(7).normal(size=(16, 4)).astype(np.float32))
    output = tmp_path / "output"
    result = command(tmp_path, "rq_kmeans_constrained", "--dataset", "toy",
                     "--data_path", embeddings, "--output-dir", output, "--k", "4", "--l", "2",
                     "--max_iter", "2")
    assert result.returncode == 0, result.stdout + result.stderr
    index = json.loads((output / "toy.index.json").read_text())
    assert set(index) == {str(i) for i in range(16)}
    assert len({tuple(tokens) for tokens in index.values()}) == 16
    with np.load(output / "toy.codebooks_constrained.npz") as codebooks:
        assert set(codebooks.files) == {"codebook_0", "codebook_1"}
        assert codebooks["codebook_0"].shape == (4, 4)


@pytest.mark.parametrize("method", ["rq_vae", "rq_kmeans_plus"])
def test_neural_cli_trains_and_exports_checkpoint(tmp_path, method):
    require("torch", "transformers", "sklearn")
    data = np.random.default_rng(7).normal(size=(16, 4)).astype(np.float32)
    data[-2:] = data[0]
    embeddings = tmp_path / "toy.emb.npy"
    np.save(embeddings, data)
    training = tmp_path / "training"
    arguments = ["fit", "--data_path", embeddings, "--device", "cpu", "--epochs", "1",
                 "--batch_size", "16", "--num_workers", "0", "--eval_step", "1",
                 "--warmup_epochs", "0", "--layers", "8", "--e_dim", "4",
                 "--num_emb_list", "4", "4", "--sk_epsilons", "0", "0",
                 "--kmeans_iters", "2", "--output-dir", training]
    if method == "rq_kmeans_plus":
        codebooks = tmp_path / "codebooks.npz"
        np.savez(codebooks, codebook_0=data[:4], codebook_1=data[4:8])
        arguments.extend(["--pretrained_codebook_path", codebooks])
    result = command(tmp_path, method, *arguments)
    assert result.returncode == 0, result.stdout + result.stderr
    checkpoints = list(training.glob("*/best_collision_model.pth"))
    assert len(checkpoints) == 1

    item_ids = [str(i + 100) for i in range(16)]
    mapping = tmp_path / "ids.json"
    mapping.write_text(json.dumps(item_ids))
    output = tmp_path / "export"
    arguments = ["encode", "--data_path", embeddings, "--checkpoint", checkpoints[0],
                 "--output-dir", output, "--item-ids", mapping, "--collision-iterations", "0"]
    result = command(tmp_path, method, *arguments)
    assert result.returncode == 0, result.stdout + result.stderr
    destination = output / "toy.index.json"
    index = json.loads(destination.read_text())
    assert list(index) == item_ids
    assert all(tokens[0].startswith("<a_") and tokens[1].startswith("<b_") for tokens in index.values())
    if method == "rq_kmeans_plus":
        assert len({tuple(tokens) for tokens in index.values()}) == 16
        assert any(len(tokens) == 3 for tokens in index.values())
    else:
        assert all(len(tokens) == 2 for tokens in index.values())
        assert index[item_ids[0]] == index[item_ids[-1]]
        retry_output = tmp_path / "retry-export"
        result = command(tmp_path, method, "encode", "--data_path", embeddings,
                         "--checkpoint", checkpoints[0], "--output-dir", retry_output,
                         "--collision-iterations", "1")
        assert result.returncode == 0, result.stdout + result.stderr
        assert len(json.loads((retry_output / "toy.index.json").read_text())) == 16
    before = destination.read_bytes()
    result = command(tmp_path, method, *arguments)
    assert result.returncode == 2
    assert "Index exists" in result.stderr
    assert destination.read_bytes() == before


def test_generator_failure_reaches_cli_exit_status(tmp_path):
    result = command(tmp_path, "rq_kmeans_constrained", "--dataset", "toy", "--k", "0")
    assert result.returncode == 2
    assert "must be positive" in result.stderr
