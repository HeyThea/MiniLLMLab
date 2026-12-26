"""Exact full-SID ranking metrics, independent of model and accelerator imports."""

import math
from collections import Counter


def ranking_cutoffs(top_k):
    return sorted({k for k in (1, 3, 5, 10, top_k) if k <= top_k})


def summary_keys(top_k):
    return ["HR@1", *([f"HR@{top_k}"] if top_k > 1 else []), f"NDCG@{top_k}"]


def ranking_table(entries, top_k):
    keys = summary_keys(top_k)
    lines = ["| 方案 | " + " | ".join(keys) + " |", "|---|" + "---:|" * len(keys)]
    for name, metrics in entries:
        cells = [format(metrics[key], ".2%" if key.startswith("HR") else ".6f") for key in keys]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return lines


def ranking_metrics(records, cutoffs=(1, 3, 5, 10), catalog_size=None):
    if not records:
        raise ValueError("Cannot evaluate empty predictions")
    result = {"samples": len(records), "metric_unit": "complete SID"}
    for cutoff in cutoffs:
        if cutoff < 1:
            raise ValueError("Cutoffs must be positive")
        ranks = [row["predicted_sids"][:cutoff].index(row["target_sid"]) + 1
                 if row["target_sid"] in row["predicted_sids"][:cutoff] else 0 for row in records]
        result[f"HR@{cutoff}"] = sum(rank > 0 for rank in ranks) / len(records)
        result[f"NDCG@{cutoff}"] = sum(1 / math.log2(rank + 1) if rank else 0
                                     for rank in ranks) / len(records)
    hits = []
    for row in records:
        if row["target_sid"] in row["predicted_sids"]:
            hits.append((row["target_sid"], row["predicted_sids"].index(row["target_sid"]) + 1))
    candidates = {sid for row in records for sid in row["predicted_sids"]}
    top1 = Counter(row["predicted_sids"][0] for row in records if row["predicted_sids"])
    hit_items = Counter(sid for sid, rank in hits)
    result["diagnostics"] = {
        "distinct_candidate_sids": len(candidates),
        "catalog_candidate_coverage": len(candidates) / catalog_size if catalog_size else None,
        "distinct_top10_sets": len({tuple(sorted(row["predicted_sids"][:10])) for row in records}),
        "distinct_top1_sids": len(top1), "hits": len(hits), "distinct_hit_sids": len(hit_items),
        "top1_max_share": max(top1.values(), default=0) / len(records),
        "hit_max_item_share": max(hit_items.values(), default=0) / len(hits) if hits else 0,
        "hit_rank_counts": dict(sorted(Counter(rank for sid, rank in hits).items())),
    }
    return result


def paired_difference(left, right, cutoff=10):
    if [row["sample_id"] for row in left] != [row["sample_id"] for row in right]:
        raise ValueError("Paired metrics require identical sample IDs in the same order")
    if [row["target_sid"] for row in left] != [row["target_sid"] for row in right]:
        raise ValueError("Paired metrics require identical targets")
    differences = [float(a["target_sid"] in a["predicted_sids"][:cutoff])
                   - float(b["target_sid"] in b["predicted_sids"][:cutoff])
                   for a, b in zip(left, right)]
    mean = sum(differences) / len(differences)
    variance = sum((value - mean)**2 for value in differences) / max(1, len(differences) - 1)
    interval = 1.96 * math.sqrt(variance / len(differences))
    return {"metric": f"HR@{cutoff}", "difference": mean,
            "normal_approximation_95_interval": [mean - interval, mean + interval],
            "samples": len(differences)}
