"""Run the three frozen-data alignment arms in separate model processes."""

import csv
from dataclasses import dataclass
from pathlib import Path
import shlex
import statistics
import sys

import yaml

from ..experiment import Experiment
from ..group import ExperimentGroup
from minillmlab.artifacts import digest, object_digest, read_json, read_jsonl, write_json
from minillmlab.recommendation.config import load_config
from minillmlab.recommendation.metrics import paired_difference, ranking_metrics
from minillmlab.recommendation.evaluation import evaluation_protocol, load_verified_predictions


ARMS = {
    "a_main": ("alignment_a_main.yaml", "A：仅推荐"),
    "b_bidirectional": ("alignment_b_bidirectional.yaml", "B：加双向标题对齐"),
    "c_history_title": ("alignment_c_history_title.yaml", "C：再加历史→标题"),
}
TASK_ROWS = {"history_to_sid": 1000, "sid_to_title": 500,
             "title_to_sid": 500, "history_to_title": 1000}
METRICS = ("HR@1", "HR@10", "NDCG@10")


@dataclass
class Job:
    arm: str
    seed: int
    config: dict
    directory: Path

    @property
    def config_path(self):
        return self.directory / "config.yaml"

    @property
    def task_rows(self):
        return {task: TASK_ROWS[task] for task in self.config["data"]["tasks"]}

    @property
    def exposures(self):
        training = self.config["training"]
        return (training["max_steps"] * training["micro_batch_size"]
                * training["gradient_accumulation_steps"])

    @property
    def experiment(self):
        return self.directory / "experiment"

    @property
    def legacy(self):
        return (self.directory / "training_manifest.json").is_file() and not self.experiment.exists()

    @property
    def evaluation(self):
        return self.directory if self.legacy else self.directory / "test"

    def command(self, stage):
        cli = [sys.executable, "-m", "minillmlab"]
        if stage == "prepare" or (stage == "evaluate" and self.legacy):
            return [*cli, stage, "--config", str(self.config_path)]
        if stage == "train":
            return [*cli, "run", "--recipe", "rec_sft_baseline", "--config", str(self.config_path),
                    "--output-dir", str(self.experiment)]
        if stage == "evaluate":
            return [*cli, "evaluate-test", "--experiment", str(self.experiment),
                    "--output-dir", str(self.evaluation)]
        raise ValueError(f"Unknown stage: {stage}")


def build_jobs(args):
    if (len(set(args.seeds)) != len(args.seeds)
            or any(not 0 <= seed < 2**32 for seed in args.seeds)):
        raise ValueError("Seeds must be unique integers in [0, 2**32)")
    workspace = Path(getattr(args, "workspace", ".")).expanduser().resolve()
    root = Path(args.output_root).expanduser()
    root = (root if root.is_absolute() else workspace / root).resolve() / args.budget
    jobs = []
    for arm, (filename, _) in ARMS.items():
        for seed in args.seeds:
            directory = root / arm / f"seed{seed}"
            config = load_config(workspace / "configs" / filename, workspace, output_dir=str(directory))
            config["seed"] = seed
            if args.device:
                config["device"] = args.device
            if args.model:
                model = Path(args.model).expanduser()
                config["model"] = str(model.resolve()) if model.is_dir() else args.model
            if args.budget == "matched_main":
                training = config["training"]
                batch = training["micro_batch_size"] * training["gradient_accumulation_steps"]
                rows = sum(TASK_ROWS[task] for task in config["data"]["tasks"])
                if rows % batch:
                    raise ValueError("One-epoch exposure matching requires complete batches")
                training["max_steps"] = rows // batch
            jobs.append(Job(arm, seed, config, directory))
    return root, jobs


def write_configs(jobs):
    for job in jobs:
        serialized = yaml.safe_dump(job.config, sort_keys=False)
        if job.config_path.exists() and job.config_path.read_text() != serialized:
            raise ValueError(f"Configuration changed; choose a new output root: {job.config_path}")
        job.directory.mkdir(parents=True, exist_ok=True)
        job.config_path.write_text(serialized)


def audit_prepared(jobs):
    """Check actual task records, identities and source files across every arm/seed."""
    shared = None
    task_hashes = {}
    entries = []
    for job in jobs:
        prepared = job.directory / "prepared"
        manifest = read_json(prepared / "manifest.json")
        for name, checksum in manifest["artifact_sha256"].items():
            if digest(prepared / name) != checksum:
                raise ValueError(f"Prepared artifact changed: {prepared / name}")
        if manifest["task_rows"] != job.task_rows:
            raise ValueError(f"Unexpected task counts for {job.arm}/seed{job.seed}")
        signature = {
            "sources": manifest["sources"],
            "frozen_bundle_manifest_sha256": manifest["frozen_bundle_manifest_sha256"],
            "index_sha256": digest(prepared / "index.json"),
            "validation_sha256": digest(prepared / "validation.jsonl"),
            "testing_sha256": digest(prepared / "testing.jsonl"),
            "test_identity_sha256": manifest["test_identity_sha256"],
        }
        if shared is not None and signature != shared:
            raise ValueError("All arms/seeds require the same SID, sources, validation and test set")
        shared = signature
        rows = read_jsonl(prepared / "training.jsonl")
        for task in job.task_rows:
            selected = [row for row in rows if row["task"] == task]
            checksum = object_digest(selected)
            if len(selected) != job.task_rows[task] or (
                    task in task_hashes and task_hashes[task] != checksum):
                raise ValueError(f"Shared training records changed for task {task}")
            task_hashes[task] = checksum
        entries.append({"arm": job.arm, "seed": job.seed, "task_rows": job.task_rows,
                        "optimizer_updates": job.config["training"]["max_steps"],
                        "planned_sample_exposures": job.exposures,
                        "nominal_epochs": job.exposures / len(rows)})
    return {"shared": shared, "task_identity_sha256": task_hashes, "jobs": entries}


def training_evidence(job):
    """Read either a sealed MiniLLMLab run or the original staged artifacts."""
    if job.legacy:
        manifest = read_json(job.directory / "training_manifest.json")
        if (manifest["status"] != "complete"
                or manifest["config_sha256"] != digest(job.config_path)
                or manifest["prepared_manifest_sha256"]
                != digest(job.directory / "prepared" / "manifest.json")
                or not (job.directory / "final_checkpoint" / "config.json").is_file()):
            raise ValueError(f"Incomplete or mismatched training: {job.directory}")
        return manifest, read_json(job.directory / "sid_diagnostics.json")

    experiment = Experiment.verify(job.experiment)
    recipe = experiment["recipe"]
    expected = {**job.config, "output_dir": str(job.experiment)}
    if (recipe["name"] != "rec_sft_baseline" or recipe["config"] != expected
            or load_config(job.config_path) != job.config or "test" in experiment["datasets"]
            or not experiment["reload_predictions_equal"]):
        raise ValueError(f"Training configuration does not match plan: {job.directory}")
    prepared = job.directory / "prepared"
    selected = read_json(prepared / "manifest.json")
    data = recipe["data"]
    if (data["sources"] != {k: v for k, v in selected["sources"].items() if k != "test"}
            or data["training_identity_sha256"] != object_digest(read_jsonl(prepared / "training.jsonl"))
            or data["validation_identity_sha256"] != object_digest(read_jsonl(prepared / "validation.jsonl"))
            or any(data[key] != selected[key] for key in (
                "catalog", "task_rows", "data_seed", "frozen_bundle_manifest_sha256"))):
        raise ValueError(f"Training inputs do not match prepared records: {job.directory}")
    report = read_json(job.experiment / "training.json")
    checkpoint = read_json(job.experiment / "checkpoint" / "estimator.json")
    if (report["actual"] != experiment["actual"]
            or any(experiment["files"].get(f"checkpoint/{key}") != value
                   for key, value in checkpoint["files"].items())):
        raise ValueError(f"Training report/checkpoint mismatch: {job.directory}")
    return {**report, "source": experiment["source"], "environment": experiment["environment"],
            "checkpoint": checkpoint["files"]}, report["initialization"]


def evaluation_evidence(job, training=None):
    if not job.legacy:
        test = Experiment.verify(job.evaluation)
        if (test.get("stage") != "evaluate-test"
                or test.get("parent_sha256") != digest(job.experiment / "experiment.json")):
            raise ValueError(f"Evaluation does not match training experiment: {job.directory}")
    records, manifest, catalog, testing = load_verified_predictions(job.evaluation, job.config)
    if training is None:
        training, _ = training_evidence(job)
    prepared = read_json(job.directory / "prepared" / "manifest.json")
    expected = evaluation_protocol(job.config["evaluation"], job.config["data"]["cutoff_len"])
    if (manifest.get("checkpoint") != training["checkpoint"]
            or manifest["test_identity_sha256"] != prepared["test_identity_sha256"]
            or len(records) != prepared["test_rows"] or manifest["protocol"] != expected):
        raise ValueError(f"Evaluation does not match the trained checkpoint/protocol: {job.directory}")
    return records, manifest, catalog, testing


def audit_training(jobs, budget):
    """Require observed budgets and identical model/SID initialization per seed."""
    manifests = {}
    initializations = {}
    common_source = None
    for job in jobs:
        manifest, initialization = training_evidence(job)
        actual = manifest["actual"]
        if (actual["optimizer_updates"] != job.config["training"]["max_steps"]
                or actual["sample_exposures"] != job.exposures
                or sum(actual["sample_exposures_by_task"].values()) != job.exposures
                or not set(actual["sample_exposures_by_task"]) <= set(job.task_rows)):
            raise ValueError(f"Observed training budget/task mismatch: {job.directory}")
        if budget == "matched_main" and actual["sample_exposures_by_task"] != job.task_rows:
            raise ValueError("matched_main requires exactly one exposure of every task record")
        source = {key: manifest[key] for key in ("model_source", "source", "environment")}
        if common_source is not None and source != common_source:
            raise ValueError("Training runs used different base weights, source code or environments")
        common_source = source
        signature = {key: initialization[key] for key in (
            "sid_token_ids", "base_embedding_sha256", "sid_embedding_sha256")}
        if job.seed in initializations and initializations[job.seed] != signature:
            raise ValueError(f"Initial SID embeddings differ across arms for seed {job.seed}")
        initializations[job.seed] = signature
        manifests[(job.arm, job.seed)] = manifest
    return manifests


def stats(values):
    return {"mean": statistics.mean(values),
            "sample_standard_deviation": statistics.stdev(values) if len(values) > 1 else None}


def summarize(root, jobs, budget):
    audit_prepared(jobs)
    training = audit_training(jobs, budget)
    predictions, entries = {}, []
    reference = None
    for job in jobs:
        observed = training[(job.arm, job.seed)]
        records, manifest, catalog, _ = evaluation_evidence(job, observed)
        identity = [{key: row[key] for key in ("sample_id", "user_id", "history", "target_sid")}
                    for row in records]
        signature = (object_digest(identity), manifest["protocol"], catalog.fingerprint)
        if reference is not None and signature != reference:
            raise ValueError("Comparison requires identical ordered samples, targets and protocols")
        reference = signature
        predictions[(job.arm, job.seed)] = records
        entries.append({"arm": job.arm, "seed": job.seed,
                        "directory": str(job.evaluation),
                        "metrics": ranking_metrics(records, catalog_size=len(catalog.sids)),
                        "actual": observed["actual"], "timing": observed["timing"]})
    groups = {}
    for arm in ARMS:
        selected = [entry for entry in entries if entry["arm"] == arm]
        groups[arm] = {
            "seeds": [entry["seed"] for entry in selected],
            "metrics": {metric: stats([entry["metrics"][metric] for entry in selected])
                        for metric in METRICS},
            "budget": {key: stats([entry["actual"][key] for entry in selected]) for key in (
                "optimizer_updates", "sample_exposures", "input_token_positions",
                "supervised_token_positions", "actual_sid_positive_positions")},
            "task_exposures": {
                task: stats([entry["actual"]["sample_exposures_by_task"].get(task, 0)
                             for entry in selected]) for task in TASK_ROWS},
            "training_seconds": stats([entry["timing"]["training_seconds"] for entry in selected]),
        }
    pairs = {}
    for target, base in (("b_bidirectional", "a_main"),
                         ("c_history_title", "b_bidirectional"),
                         ("c_history_title", "a_main")):
        paired = []
        for seed in groups[target]["seeds"]:
            left, right = predictions[(target, seed)], predictions[(base, seed)]
            left_metrics, right_metrics = ranking_metrics(left), ranking_metrics(right)
            paired.append({
                "seed": seed,
                "metric_differences": {key: left_metrics[key] - right_metrics[key] for key in METRICS},
                "paired_hr": {key: paired_difference(left, right, cutoff)
                              for key, cutoff in (("HR@1", 1), ("HR@10", 10))},
            })
        pairs[f"{target}_minus_{base}"] = {
            "by_seed": paired,
            "metrics": {key: stats([row["metric_differences"][key] for row in paired])
                        for key in METRICS},
        }
    output = root / "comparison"
    report = {"budget_protocol": budget, "test_samples": len(next(iter(predictions.values()))),
              "test_identity_sha256": reference[0], "evaluation_protocol": reference[1],
              "groups": groups, "paired_differences": pairs, "runs": entries,
              "notes": [
                  "Aggregate only within an arm across model seeds; keep data_seed fixed at 42.",
                  "Seed standard deviations and per-seed normal intervals are not significance tests.",
                  "matched_steps matches optimizer updates and record exposures, not token counts or time.",
                  "matched_main matches one epoch of the original recommendation records, not compute.",
                  "Metrics use complete SIDs; items sharing a complete SID are indistinguishable.",
              ]}
    write_json(output / "comparison.json", report)
    with (output / "comparison.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["arm", "seeds", "test_samples",
                         *[f"{key}_{suffix}" for key in METRICS for suffix in ("mean", "std")],
                         "optimizer_updates", "sample_exposures", "main_exposures_mean",
                         "supervised_token_positions_mean", "input_token_positions_mean",
                         "training_seconds_mean"])
        for arm, group in groups.items():
            writer.writerow([
                arm, " ".join(map(str, group["seeds"])), report["test_samples"],
                *[group["metrics"][key][field] for key in METRICS
                  for field in ("mean", "sample_standard_deviation")],
                group["budget"]["optimizer_updates"]["mean"],
                group["budget"]["sample_exposures"]["mean"],
                group["task_exposures"]["history_to_sid"]["mean"],
                group["budget"]["supervised_token_positions"]["mean"],
                group["budget"]["input_token_positions"]["mean"],
                group["training_seconds"]["mean"],
            ])
    lines = ["# 标题对齐三组实验", "", f"预算模式：`{budget}`；共同测试样本：{report['test_samples']}。",
             "每组按模型 seed 汇总；不对不同任务方案求整体均值。", "",
             "| 方案 | seed 数 | HR@1 均值±标准差 | HR@10 均值±标准差 | NDCG@10 均值±标准差 |",
             "|---|---:|---:|---:|---:|"]
    for arm, group in groups.items():
        values = []
        for metric in METRICS:
            value = group["metrics"][metric]
            deviation = value["sample_standard_deviation"]
            values.append(f"{value['mean']:.6f} ± {deviation:.6f}" if deviation is not None
                          else f"{value['mean']:.6f}（单 seed）")
        lines.append(f"| {ARMS[arm][1]} | {len(group['seeds'])} | {' | '.join(values)} |")
    lines += ["", "| 方案 | 更新次数 | 总样本曝光 | 推荐任务曝光均值 | 监督 token 均值 | 输入 token 均值 | 训练秒数均值 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for arm, group in groups.items():
        numbers = [group["budget"][key]["mean"] for key in ("optimizer_updates", "sample_exposures")]
        numbers += [group["task_exposures"]["history_to_sid"]["mean"],
                    group["budget"]["supervised_token_positions"]["mean"],
                    group["budget"]["input_token_positions"]["mean"],
                    group["training_seconds"]["mean"]]
        lines.append(f"| {ARMS[arm][1]} | " + " | ".join(f"{value:.1f}" for value in numbers) + " |")
    lines += ["", "| 同 seed 配对差值 | HR@1 差值均值 | HR@10 差值均值 | NDCG@10 差值均值 |",
              "|---|---:|---:|---:|"]
    for name, pair in pairs.items():
        lines.append(f"| {name} | " + " | ".join(
            f"{pair['metrics'][key]['mean']:+.6f}" for key in METRICS) + " |")
    lines += ["", "标准差反映各模型 seed 的波动，不代表显著性。"
              "JSON 中逐 seed 的正态近似区间仅作诊断，未处理同一用户多条样本的相关性。",
              "更新预算一致时，推荐任务曝光和文本 token 数可能不同；"
              "应结合 matched_main 补充实验判断收益。完整 SID 碰撞仍无法区分商品。"]
    (output / "report.md").write_text("\n".join(lines) + "\n")
    return output


def add_arguments(parser):
    parser.add_argument("--workspace", default=".", help="Repository root with configs/ and data/")
    parser.add_argument("--stage", choices=("prepare", "train", "evaluate", "compare", "all"),
                        default="all")
    parser.add_argument("--budget", choices=("matched_steps", "matched_main"), default="matched_steps")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--device", help="auto, cpu, mps, cuda or cuda:N")
    parser.add_argument("--model", help="Override all arms with the same cached model or local directory")
    parser.add_argument("--output-root", default="outputs/mac/alignment-ablation")
    parser.add_argument("--dry-run", action="store_true", help="Print configs/budgets/commands without writing")


def run(args):
    root, jobs = build_jobs(args)
    stages = {"prepare": ("prepare",), "train": ("prepare", "train"),
              "evaluate": ("prepare", "evaluate"), "compare": (),
              "all": ("prepare", "train", "evaluate")}[args.stage]
    for job in jobs:
        print(f"{job.arm}/seed{job.seed}: rows={job.task_rows}; "
              f"updates={job.config['training']['max_steps']}; exposures={job.exposures}")
        if args.dry_run:
            for stage in stages:
                print(shlex.join(job.command(stage)))
    if args.dry_run:
        print(f"Comparison output: {root / 'comparison'}")
        return 0
    group = ExperimentGroup(root, jobs, cwd=jobs[0].config["workspace"])
    write_configs(jobs)
    if "prepare" in stages:
        group.run_stage("prepare")
    audit = audit_prepared(jobs)
    plan = {"budget_protocol": args.budget, "model_seeds": args.seeds, "data_seed": 42,
            "runner_sha256": digest(__file__), "data_audit": audit,
            "config_sha256": {f"{job.arm}/seed{job.seed}": digest(job.config_path) for job in jobs}}
    previous = root / "experiment_plan.json"
    if previous.exists() and all(job.legacy for job in jobs):
        # Allow readback of an older runner's plan, still checking data, seeds and YAML.
        plan["runner_sha256"] = read_json(previous)["runner_sha256"]
    group.freeze_plan(plan)

    def completed_training(job):
        if not (job.experiment.exists() or job.legacy):
            return False
        audit_training([job], args.budget)
        return True

    def completed_test(job):
        if not (job.evaluation / "evaluation_manifest.json").exists():
            return False
        evaluation_evidence(job, training[(job.arm, job.seed)])
        return True

    if "train" in stages:
        group.run_stage("train", verified=completed_training)
    if "train" in stages or "evaluate" in stages:
        training = audit_training(jobs, args.budget)
    if "evaluate" in stages:
        group.run_stage("evaluate", verified=completed_test)
    if args.stage == "evaluate":
        for job in jobs:
            evaluation_evidence(job, training[(job.arm, job.seed)])
    if args.stage in ("compare", "all"):
        print(summarize(root, jobs, args.budget))
    return 0
