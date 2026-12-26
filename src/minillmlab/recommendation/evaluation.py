"""Directory-constrained recommendation and independent prediction verification."""

import csv
import random
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

from minillmlab.artifacts import (digest, object_digest, read_json, read_jsonl,
                                      start_run, write_json, write_jsonl)
from minillmlab.recommendation.config import resolve_path
from minillmlab.device import Timer, hardware_info, memory_stats, resolve_runtime, seed_everything
from minillmlab.inference import GenerationConfig, generate_tokens, generation_metadata
from minillmlab.recommendation.prepare import prepare_data, read_interactions, sample_identity
from minillmlab.recommendation.prompts import encode_prompt, parse_history, recommendation_prompt
from minillmlab.recommendation.metrics import ranking_cutoffs, ranking_metrics, ranking_table
from minillmlab.recommendation.catalog import Catalog


def popularity_records(train_path, testing, top_k):
    with open(train_path, newline="") as stream:
        counts = Counter(row["item_sid"] for row in csv.DictReader(stream))
    popular = [sid for sid, count in counts.most_common(top_k)]
    if len(popular) < top_k:
        raise ValueError("Training targets contain fewer unique SIDs than top_k")
    return [{**identity, "predicted_sids": popular}
            for identity in sample_identity(testing)]


def generate_batch(model, tokenizer, encoded, catalog, device, top_k=10, num_beams=10,
                   prefix_catalog=None, *, generation=None):
    if not encoded or top_k > len(catalog.sids) or num_beams < top_k:
        raise ValueError("Invalid batch or beam/candidate budget")
    allowed, maximum = prefix_catalog or catalog.allowed_prefixes(tokenizer)
    length = max(map(len, encoded))

    def constraint(batch_id, tokens):
        return allowed.get(tuple(tokens[length:].tolist()), [tokenizer.eos_token_id])

    beam_options = {"length_penalty": 0.0, "early_stopping": True} if num_beams > 1 else {}
    generated = generate_tokens(
        model, tokenizer, encoded, device, generation=generation, max_new_tokens=maximum,
        num_beams=num_beams, num_return_sequences=top_k, prefix_allowed_tokens_fn=constraint,
        **beam_options)
    texts = [text.strip() for text in tokenizer.batch_decode(generated, skip_special_tokens=True)]
    result = [texts[i * top_k:(i + 1) * top_k] for i in range(len(encoded))]
    for candidates in result:
        if len(candidates) != top_k or len(set(candidates)) != top_k:
            raise ValueError("Decoder returned duplicate or missing candidates")
        if any(sid not in catalog.sid_to_items for sid in candidates):
            raise ValueError("Decoder returned an invalid complete SID")
    return result


def decode_histories(model, tokenizer, rows, catalog, device, evaluation, cutoff_len, data_seed,
                     *, generation=None):
    """Return legal, ranked SID lists in source order, using only histories and sample IDs."""
    if not set(catalog.tokens) <= tokenizer.get_vocab().keys():
        raise ValueError("Checkpoint tokenizer does not contain all catalog SID tokens")
    prefix_catalog = catalog.allowed_prefixes(tokenizer)
    encoded = []
    for row in rows:
        history = list(row["history"])
        if evaluation["history_mode"] == "removed":
            history = []
        elif evaluation["history_mode"] == "permuted":
            random.Random(f"{data_seed}:{row['sample_id']}").shuffle(history)
        tokens = encode_prompt(tokenizer, recommendation_prompt(history, evaluation["prompt_style"]))
        encoded.append(tokens[-cutoff_len:])
    predictions, latencies = [], []
    batch_size = evaluation["batch_size"]
    with Timer(device) as total:
        for offset in range(0, len(rows), batch_size):
            with Timer(device) as batch_time:
                candidates = generate_batch(model, tokenizer, encoded[offset:offset + batch_size],
                                            catalog, device, evaluation["top_k"],
                                            evaluation["num_beams"], prefix_catalog,
                                            generation=generation)
            latencies.append({"batch_samples": len(candidates), "seconds": batch_time.seconds})
            predictions.extend(candidates)
            print(f"Evaluation: {len(predictions)}/{len(rows)}", flush=True)
    return predictions, {"decode_seconds": total.seconds,
                         "samples_per_second": len(predictions) / total.seconds,
                         "batch_latency": latencies}


def evaluation_protocol(evaluation, cutoff_len):
    return {"metric_unit": "complete SID", "candidate_filter": "none",
            "prompt_style": evaluation["prompt_style"], "history_mode": evaluation["history_mode"],
            "top_k": evaluation["top_k"], "num_beams": evaluation["num_beams"],
            "cutoff_len": cutoff_len}


def ranked_record(identity, sids, catalog):
    return {**identity, "predicted_sids": sids,
            "candidate_item_ids": [catalog.sid_to_items[sid] for sid in sids]}


def evaluate(config, checkpoint=None):
    import torch
    from minillmlab.recommendation.config import validate_config
    validate_config(config)
    runtime = resolve_runtime(config["device"], config["dtype"], config["attention"], purpose="evaluate")
    device = runtime.torch_device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    prepared = prepare_data(config)
    directory, manifest = start_run(config, "evaluate")
    manifest["runtime"] = runtime.as_dict()
    if (directory / "predictions.jsonl").exists():
        raise FileExistsError("Predictions exist; choose a new output or use compare to recompute metrics")
    checkpoint = str(checkpoint or directory / "final_checkpoint")
    write_json(directory / "evaluation_manifest.json", manifest)
    selection = torch.cuda.device(device) if device.type == "cuda" else nullcontext()
    try:
        with selection:
            return _evaluate(config, checkpoint, runtime, prepared, directory, manifest)
    except Exception as error:
        manifest.update(status="failed", error=str(error))
        write_json(directory / "evaluation_manifest.json", manifest)
        raise


def _evaluate(config, checkpoint, runtime, prepared, directory, manifest):
    from minillmlab.artifacts import model_fingerprint
    from minillmlab.models import ModelLoader
    from minillmlab.sft import SFT

    device = runtime.torch_device
    seed_everything(config["seed"], config["threads"])
    if (Path(checkpoint) / "estimator.json").is_file():
        estimator = SFT.load(checkpoint, device=runtime.device, dtype=runtime.dtype,
                             attention=runtime.attention)
        model, tokenizer, generation = estimator.model_, estimator.tokenizer_, estimator.generation
    else:
        # Historical MiniOneRec checkpoints contain only Hugging Face files.
        if (Path(checkpoint) / "adapter").exists():
            raise ValueError("Adapted checkpoint is missing estimator.json")
        loader = ModelLoader(checkpoint, local_files_only=config["local_files_only"])
        model, tokenizer = loader.load(runtime)
        model.to(device).eval()
        generation = None
    if config.get("generation") is not None:
        generation = GenerationConfig.from_config(config["generation"])
    catalog = Catalog.load(prepared / "index.json")
    testing = read_jsonl(prepared / "testing.jsonl")
    identities = sample_identity(testing)
    evaluation = config["evaluation"]
    candidates, timing = decode_histories(
        model, tokenizer, testing, catalog, device, evaluation,
        config["data"]["cutoff_len"], config["data_seed"], generation=generation)
    records = [ranked_record(identity, sids, catalog)
               for identity, sids in zip(identities, candidates, strict=True)]
    baseline = popularity_records(resolve_path(config, config["data"]["train"]), testing,
                                  evaluation["top_k"])
    manifest.update(status="complete", hardware=hardware_info(runtime=runtime),
                    checkpoint=model_fingerprint(checkpoint),
                    generation=generation_metadata(model, generation),
                    test_identity_sha256=object_digest(identities),
                    catalog_sha256=catalog.fingerprint,
                    protocol=evaluation_protocol(evaluation, config["data"]["cutoff_len"]),
                    sources=read_json(prepared / "manifest.json")["sources"],
                    timing=timing, memory=memory_stats(device))
    write_jsonl(directory / "predictions.jsonl", records)
    write_jsonl(directory / "popularity_predictions.jsonl", baseline)
    manifest["prediction_sha256"] = digest(directory / "predictions.jsonl")
    manifest["popularity_prediction_sha256"] = digest(directory / "popularity_predictions.jsonl")
    cutoffs = ranking_cutoffs(evaluation["top_k"])
    metrics = {"model": ranking_metrics(records, cutoffs, len(catalog.sids)),
               "popularity": ranking_metrics(baseline, cutoffs, len(catalog.sids)),
               "catalog": catalog.diagnostics()}
    write_json(directory / "metrics.json", metrics)
    write_json(directory / "evaluation_manifest.json", manifest)
    write_report(directory, metrics, manifest)
    return directory


def write_report(directory, metrics, manifest):
    top_k = manifest["protocol"]["top_k"]
    split = manifest.get("split")
    title = {"validation": "MiniLLMLab 验证集", "test": "MiniLLMLab 测试集"}.get(split, "MiniOneRec")
    rows = [f"# {title}评估结果", "",
            f"共 {metrics['model']['samples']} 条样本，按完整 SID 评估，保留全部候选。", ""]
    rows += ranking_table([(name, metrics[name]) for name in ("model", "popularity")], top_k)
    manifest_name = "validation_manifest.json" if split == "validation" else "evaluation_manifest.json"
    rows += ["", "候选与命中集中度：", "", "```json",
             __import__("json").dumps(metrics["model"]["diagnostics"], ensure_ascii=False, indent=2),
             "```", "", f"目录碰撞组数：{metrics['catalog']['collision_groups']}。"
             "存在碰撞时，SID 命中无法区分同编码的不同商品。",
             "", f"评估协议、数据指纹和运行信息见 {manifest_name}。"]
    report = "validation_report.md" if split == "validation" else "report.md"
    (Path(directory) / report).write_text("\n".join(rows) + "\n")


def load_verified_predictions(path, config):
    path = Path(path)
    if path.is_dir():
        path = path / ("test_predictions.jsonl" if (path / "experiment.json").exists()
                       else "predictions.jsonl")
    if path.name == "test_predictions.jsonl" and (path.parent / "experiment.json").exists():
        experiment = read_json(path.parent / "experiment.json")
        if path.parent.name.endswith(".incomplete") or experiment["status"] != "complete":
            raise ValueError("Experiment is not complete")
        for name in ("test_predictions.jsonl", "evaluation_manifest.json"):
            if name not in experiment["files"]:
                raise ValueError("Experiment has no final test results")
            if digest(path.parent / name) != experiment["files"][name]:
                raise ValueError(f"Experiment checksum mismatch: {name}")
    rows = read_jsonl(path)
    catalog = Catalog.load(resolve_path(config, config["data"]["index"]))
    testing = read_interactions(resolve_path(config, config["data"]["test"]), "test", catalog)
    if not rows:
        raise ValueError("Empty prediction file")
    legacy = "test_row" in rows[0] and "sample_id" not in rows[0]
    if legacy:
        metadata_path = path.parent / "evaluation_full.json"
        if not metadata_path.exists():
            raise ValueError("Legacy predictions require adjacent evaluation_full.json provenance")
        metadata = read_json(metadata_path)
        summary = metadata["summary"]
        if summary["test_csv_sha256"] != digest(resolve_path(config, config["data"]["test"])):
            raise ValueError("Legacy test CSV fingerprint mismatch")
        if metadata["predictions"] != rows:
            raise ValueError("Legacy prediction JSON/JSONL disagreement")
        protocol = {"metric_unit": "complete SID", "candidate_filter": "none",
                    "prompt_style": "legacy_eval", "history_mode": "original",
                    "top_k": 10, "num_beams": summary["num_beams"], "cutoff_len": None}
        records = []
        for row in rows:
            index = row["test_row"] - 1
            if index < 0 or index >= len(testing):
                raise ValueError("Legacy row outside the test set")
            identity = sample_identity([testing[index]])[0]
            if (str(row["user_id"]) != identity["user_id"] or row["target_sid"] != identity["target_sid"]
                    or parse_history(row["history_item_sid"]) != identity["history"]):
                raise ValueError("Legacy prediction does not match source identity")
            records.append({**identity, "predicted_sids": row["predicted_sids"]})
        manifest = {"status": "complete", "legacy_predictions_reused": True, "protocol": protocol,
                    "catalog_sha256": catalog.fingerprint,
                    "original_summary": summary, "prediction_sha256": digest(path)}
    else:
        records = rows
        manifest = read_json(path.parent / "evaluation_manifest.json")
        protocol = manifest["protocol"]
        if manifest["status"] != "complete" or manifest["catalog_sha256"] != catalog.fingerprint:
            raise ValueError("Evaluation manifest/catalog mismatch")
        if manifest.get("prediction_sha256") != digest(path):
            raise ValueError("Prediction file checksum mismatch")
        identities = [{key: row[key] for key in ("sample_id", "user_id", "history", "target_sid")}
                      for row in records]
        if object_digest(identities) != manifest["test_identity_sha256"]:
            raise ValueError("Evaluation sample selection/order mismatch")
        for name, entry in manifest["sources"].items():
            if digest(resolve_path(config, config["data"][name])) != entry["sha256"]:
                raise ValueError(f"Evaluation input changed: {name}")
    expected = {row["sample_id"]: row for row in sample_identity(testing)}
    if len({row["sample_id"] for row in records}) != len(records):
        raise ValueError("Duplicate prediction sample IDs")
    for row in records:
        if row["sample_id"] not in expected or any(
                row[key] != expected[row["sample_id"]][key]
                for key in ("user_id", "history", "target_sid")):
            raise ValueError("Prediction identity/target mismatch")
        options = row["predicted_sids"]
        if (len(options) != protocol["top_k"] or len(set(options)) != len(options)
                or any(sid not in catalog.sid_to_items for sid in options)):
            raise ValueError("Invalid, duplicate or incomplete prediction candidates")
        if "candidate_item_ids" in row and row["candidate_item_ids"] != [
                catalog.sid_to_items[sid] for sid in options]:
            raise ValueError("Candidate item/SID mapping mismatch")
    return records, manifest, catalog, testing
