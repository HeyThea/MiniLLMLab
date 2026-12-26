"""Prepare reproducible tasks using training-only selection and frozen sample IDs."""

import csv
import random
from collections import Counter
from dataclasses import dataclass

from minillmlab.artifacts import (digest, object_digest, read_json, read_jsonl,
                                      start_run, write_json, write_jsonl)
from minillmlab.recommendation.config import resolve_path
from minillmlab.recommendation.prompts import TASK_NAMES, parse_history
from minillmlab.recommendation.catalog import Catalog


def read_interactions(path, split, catalog):
    with open(path, newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"Empty {split} interactions")
    required = {"user_id", "history_item_sid", "item_sid"}
    if not required <= rows[0].keys():
        raise ValueError(f"Missing interaction columns: {required - rows[0].keys()}")
    for position, row in enumerate(rows, 1):
        row["sample_id"] = f"{split}:{position}"
        row["source_row"] = position
        row["history"] = parse_history(row["history_item_sid"])
        if row["item_sid"] not in catalog.sid_to_items or any(
                sid not in catalog.sid_to_items for sid in row["history"]):
            raise ValueError(f"Unknown target/history SID at {row['sample_id']}")
        if "item_id" in row and catalog.mapping.get(row["item_id"]) != catalog.mapping.get(
                catalog.sid_to_items[row["item_sid"]][0]):
            raise ValueError(f"Item/SID mismatch at {row['sample_id']}")
    return rows


def select_rows(rows, count, seed, coverage=False):
    import pandas as pd
    if count > len(rows):
        raise ValueError(f"Requested {count} rows from only {len(rows)}")
    if not coverage:
        return pd.DataFrame(rows).sample(count, random_state=seed).to_dict("records")
    remaining = {token for row in rows for token in _sid_parts(row["item_sid"])}
    selected, unused = [], set(range(len(rows)))
    frequencies = Counter(token for row in rows for token in _sid_parts(row["item_sid"]))
    while remaining and len(selected) < count:
        best = max(unused, key=lambda i: (
            len(set(_sid_parts(rows[i]["item_sid"])) & remaining),
            sum(1 / frequencies[token] for token in set(_sid_parts(rows[i]["item_sid"])) & remaining),
            -i))
        selected.append(best)
        unused.remove(best)
        remaining.difference_update(_sid_parts(rows[best]["item_sid"]))
    selected.extend(random.Random(seed).sample(sorted(unused), count - len(selected)))
    return [rows[i] for i in selected]


def _sid_parts(sid):
    import re
    return re.findall(r"<[^<>]+>", sid)


def sample_identity(rows):
    return [{"sample_id": row["sample_id"], "user_id": row["user_id"],
             "history": row["history"], "target_sid": row["item_sid"]} for row in rows]


@dataclass
class RecommendationRows:
    training: list
    interaction_sources: dict
    validation: list
    testing: list | None
    catalog: Catalog
    manifest: dict


def validation_records(rows):
    return [{"sample_id": row["sample_id"], "task": "history_to_sid",
             "history": row["history"], "target": row["item_sid"]} for row in rows]


def build_rows(config, *, include_test=False):
    """Select the same source records for both command paths, before any file publication."""
    keys = ["train", "valid", "index", "items"]
    if include_test:
        keys.append("test")
    paths = {key: resolve_path(config, config["data"][key]) for key in keys}
    manifest = {"sources": {key: {"path": str(path), "sha256": digest(path)}
                            for key, path in paths.items()}}
    catalog = Catalog.load(paths["index"])
    metadata = read_json(paths["items"])
    if not isinstance(metadata, dict):
        raise ValueError("Item metadata must be a mapping")
    train = read_interactions(paths["train"], "train", catalog)
    valid = read_interactions(paths["valid"], "valid", catalog)
    if not set(catalog.mapping) <= metadata.keys():
        raise ValueError("Item metadata does not cover the SID catalog")
    count = config["data"]["samples_per_task"]
    bundle = config["data"].get("frozen_bundle")
    if bundle:
        bundle = resolve_path(config, bundle)
        frozen = read_json(bundle / "manifest.json")
        if count != frozen["samples_per_task"] or config["data_seed"] != frozen["seed"]:
            raise ValueError("Frozen bundle count/data seed does not match configuration")
        for key in ("train", "index", "items"):
            if digest(paths[key]) != frozen["sources"][key]["sha256"]:
                raise ValueError(f"Frozen bundle source mismatch: {key}")
        for entry in frozen["files"].values():
            if digest(bundle / entry["filename"]) != entry["sha256"]:
                raise ValueError(f"Frozen bundle changed: {entry['filename']}")
        positions = frozen["main_selection"]["source_row_numbers_1_based"]
        if (len(positions) != count or len(set(positions)) != count
                or any(not isinstance(i, int) or not 1 <= i <= len(train) for i in positions)):
            raise ValueError("Invalid frozen training sample IDs")
        selected = [train[i - 1] for i in positions]
        alignment = read_jsonl(bundle / frozen["files"]["alignment"]["filename"])
        if len(alignment) != count:
            raise ValueError("Frozen alignment sample count does not match configuration")
        manifest["frozen_bundle_manifest_sha256"] = digest(bundle / "manifest.json")
    else:
        selected = select_rows(train, count, config["data_seed"],
                               config["data"]["sampling"] == "coverage")
        sid_titles, title_sids = {}, {}
        for item, parts in catalog.mapping.items():
            title = metadata[item].get("title")
            if not isinstance(title, str) or not title.strip():
                raise ValueError(f"Missing title for item {item}")
            sid_titles["".join(parts)] = title
            title_sids[title] = "".join(parts)
        alignment = ([{"task": "sid2title", "input": sid, "output": title}
                      for sid, title in sid_titles.items()]
                     + [{"task": "title2sid", "input": title, "output": sid}
                        for title, sid in title_sids.items()])
        if len(alignment) < count:
            raise ValueError("Alignment task has fewer available rows than requested")
        alignment = random.Random(config["data_seed"]).sample(alignment, count)
    sid_titles = {"".join(parts): metadata[item]["title"]
                  for item, parts in catalog.mapping.items()}
    main = [{"sample_id": f"history_to_sid:{row['sample_id']}", "task": "history_to_sid",
             "history": row["history"], "target": row["item_sid"]} for row in selected]
    aligned = [{"sample_id": f"alignment:{i}", "task": {"sid2title": "sid_to_title",
                "title2sid": "title_to_sid"}[row["task"]],
                "input": row["input"], "target": row["output"]}
               for i, row in enumerate(alignment, 1)]
    fusion = [{"sample_id": f"history_to_title:{row['sample_id']}", "task": "history_to_title",
               "history": row["history"], "target": sid_titles[row["item_sid"]]} for row in selected]
    active_tasks = config["data"].get("tasks", TASK_NAMES)
    training = [row for row in main + aligned + fusion if row["task"] in active_tasks]
    validation = select_rows(valid, config["data"]["validation_samples"], config["data_seed"])
    manifest.update(data_seed=config["data_seed"],
                    source_rows={"train": len(train), "valid": len(valid)},
                    active_tasks=list(active_tasks),
                    training_identity_sha256=object_digest(training),
                    validation_identity_sha256=object_digest(validation_records(validation)),
                    task_identity_sha256={
                        task: object_digest([row for row in training if row["task"] == task])
                        for task in active_tasks},
                    task_rows=dict(Counter(row["task"] for row in training)),
                    training_rows=len(training), validation_rows=len(validation),
                    catalog=catalog.diagnostics())
    testing = None
    if include_test:
        test = read_interactions(paths["test"], "test", catalog)
        test_count = config["data"]["test_samples"]
        if test_count is not None and test_count > len(test):
            raise ValueError("Requested more test samples than available")
        testing = test[:test_count]
        manifest["source_rows"]["test"] = len(test)
        manifest.update(test_rows=len(testing), test_identity_sha256=object_digest(sample_identity(testing)))
    interaction_sources = {example["sample_id"]: row["source_row"]
                           for examples in (main, fusion)
                           for example, row in zip(examples, selected, strict=True)}
    return RecommendationRows(training, interaction_sources, validation, testing, catalog, manifest)


def prepare_data(config):
    directory, manifest = start_run(config, "prepare")
    destination = directory / "prepared"
    # Do not silently replace a prepared corpus with different samples/configuration.
    if (destination / "manifest.json").exists():
        previous = read_json(destination / "manifest.json")
        if previous["config_sha256"] != manifest["config_sha256"]:
            raise ValueError("Prepared output already belongs to a different configuration")
        for name, checksum in previous["artifact_sha256"].items():
            if digest(destination / name) != checksum:
                raise ValueError(f"Prepared artifact changed: {name}")
        for name, entry in previous["sources"].items():
            if digest(entry["path"]) != entry["sha256"]:
                raise ValueError(f"Prepared input changed: {name}")
        return destination
    rows = build_rows(config, include_test=True)
    training, validation, testing = rows.training, rows.validation, rows.testing
    catalog = rows.catalog
    manifest.update(rows.manifest, status="complete")
    destination.mkdir(parents=True)
    write_jsonl(destination / "training.jsonl", training)
    write_jsonl(destination / "validation.jsonl", validation_records(validation))
    write_jsonl(destination / "testing.jsonl", testing)
    write_json(destination / "index.json", catalog.mapping)
    write_json(destination / "sample_ids.json", {
        "data_seed": config["data_seed"],
        "training": [row["sample_id"] for row in training],
        "validation": [row["sample_id"] for row in validation],
        "testing": [row["sample_id"] for row in testing]})
    manifest["artifact_sha256"] = {path.name: digest(path) for path in destination.iterdir()
                                   if path.is_file()}
    write_json(destination / "manifest.json", manifest)
    return destination
