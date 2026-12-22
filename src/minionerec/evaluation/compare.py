"""Matched comparisons, including verified historical full-test predictions."""

import csv
import statistics
from pathlib import Path

from minionerec.core.artifacts import digest, object_digest, write_json
from minionerec.core.config import resolve_path
from minionerec.evaluation.metrics import paired_difference, ranking_metrics
from minionerec.evaluation.runner import load_verified_predictions, popularity_records


def compare(paths, config, output, history_ablation=False):
    if not paths:
        raise ValueError("Comparison requires at least one prediction file")
    loaded = [load_verified_predictions(path, config) for path in paths]
    first, first_manifest, catalog, testing = loaded[0]
    identity = [{key: row[key] for key in ("sample_id", "user_id", "history", "target_sid")}
                for row in first]
    expected = object_digest(identity)
    protocol = dict(first_manifest["protocol"])
    if history_ablation:
        protocol.pop("history_mode")
        modes = [manifest["protocol"]["history_mode"] for _, manifest, _, _ in loaded]
        if sorted(modes) != ["original", "permuted", "removed"]:
            raise ValueError("History ablation requires original, removed and permuted runs")
        if any(manifest.get("checkpoint") != first_manifest.get("checkpoint")
               for _, manifest, _, _ in loaded) or not first_manifest.get("checkpoint"):
            raise ValueError("History ablation requires the same fingerprinted checkpoint")
    for records, manifest, _, _ in loaded:
        actual = [{key: row[key] for key in identity[0]} for row in records]
        candidate_protocol = dict(manifest["protocol"])
        if history_ablation:
            candidate_protocol.pop("history_mode")
        if object_digest(actual) != expected:
            raise ValueError("Comparison requires identical ordered samples, histories and targets")
        if candidate_protocol != protocol:
            raise ValueError("Comparison requires identical candidate and prompt protocols")
    by_id = {row["sample_id"]: row for row in testing}
    selected = [by_id[row["sample_id"]] for row in first]
    baseline = popularity_records(resolve_path(config, config["data"]["train"]), selected,
                                  first_manifest["protocol"]["top_k"])
    entries = []
    for path, (records, manifest, _, _) in zip(paths, loaded):
        metrics = ranking_metrics(records, catalog_size=len(catalog.sids))
        if manifest.get("legacy_predictions_reused"):
            for key, value in manifest["original_summary"]["model"].items():
                if key in metrics and abs(metrics[key] - value) > 1e-12:
                    raise ValueError(f"Historical metrics do not reproduce: {key}")
        entries.append({"name": str(path), "metrics": metrics,
                        "paired_vs_popularity": {f"HR@{k}": paired_difference(records, baseline, k)
                                                 for k in (1, 10)},
                        "manifest": manifest})
    base_metrics = ranking_metrics(baseline, catalog_size=len(catalog.sids))
    keys = ("HR@1", "HR@10", "NDCG@10")
    aggregate = {key: {"mean": statistics.mean(entry["metrics"][key] for entry in entries),
                       "sample_standard_deviation": statistics.stdev(
                           entry["metrics"][key] for entry in entries) if len(entries) > 1 else None}
                 for key in keys}
    report = {"samples": len(first), "test_identity_sha256": expected, "protocol": protocol,
              "catalog": catalog.diagnostics(), "entries": entries,
              "popularity": base_metrics, "aggregate": aggregate,
              "aggregation": ("unweighted across supplied runs; not a confidence interval"
                              if not history_ablation else "no averaging of different history modes"),
              "source_train_sha256": digest(resolve_path(config, config["data"]["train"]))}
    if history_ablation:
        original = loaded[modes.index("original")][0]
        report.pop("aggregate")
        report["history_effects"] = {}
        for mode, (records, _, _, _) in zip(modes, loaded):
            report["history_effects"][mode] = {
                "paired_vs_original": {f"HR@{k}": paired_difference(records, original, k)
                                       for k in (1, 10)},
                "changed_top1_samples": sum(a["predicted_sids"][0] != b["predicted_sids"][0]
                                            for a, b in zip(records, original)),
                "changed_top10_sets": sum(set(a["predicted_sids"]) != set(b["predicted_sids"])
                                          for a, b in zip(records, original))}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "comparison.json").exists():
        raise FileExistsError("Comparison exists; choose a new output")
    write_json(output / "comparison.json", report)
    with (output / "comparison.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["name", "samples", *keys])
        for entry in entries:
            writer.writerow([entry["name"], len(first), *[entry["metrics"][key] for key in keys]])
        writer.writerow(["popularity", len(first), *[base_metrics[key] for key in keys]])
        if not history_ablation:
            writer.writerow(["mean", len(first), *[aggregate[key]["mean"] for key in keys]])
    lines = ["# MiniOneRec 同样本实验对比", "", f"共同测试样本：{len(first)}；指标单位：完整 SID。", "",
             "| 方案 | HR@1 | HR@10 | NDCG@10 |", "|---|---:|---:|---:|"]
    for entry in entries:
        name = Path(entry["name"]).parent.name if Path(entry["name"]).suffix else Path(entry["name"]).name
        values = entry["metrics"]
        lines.append(f"| {name} | {values['HR@1']:.2%} | {values['HR@10']:.2%} | "
                     f"{values['NDCG@10']:.6f} |")
    lines.append(f"| 热门基线 | {base_metrics['HR@1']:.2%} | {base_metrics['HR@10']:.2%} | "
                 f"{base_metrics['NDCG@10']:.6f} |")
    if not history_ablation:
        lines.append(f"| supplied runs 均值 | {aggregate['HR@1']['mean']:.2%} | "
                     f"{aggregate['HR@10']['mean']:.2%} | {aggregate['NDCG@10']['mean']:.6f} |")
    if history_ablation:
        lines += ["", "固定同一 checkpoint，仅改变输入历史；变化不代表效果显著改善。",
                  "", "| 历史模式 | 首位变化样本数 | Top10 集合变化样本数 |",
                  "|---|---:|---:|"]
        for mode, effects in report["history_effects"].items():
            lines.append(f"| {mode} | {effects['changed_top1_samples']} | "
                         f"{effects['changed_top10_sets']} |")
    lines += ["", "配对差值区间保存在 comparison.json，使用正态近似；小样本区间仅作诊断。"
              "独立训练重复的标准差不是置信区间。",
              f"目录碰撞组数：{catalog.diagnostics()['collision_groups']}。"
              "指标不区分具有相同完整 SID 的商品。", "",
              "所有预测已核对测试来源、逐样本身份、候选合法性与独立重算指标。"
              "带 legacy_predictions_reused 标记的条目复用历史预测，未重新训练或推理。"]
    (output / "report.md").write_text("\n".join(lines) + "\n")
    return output
