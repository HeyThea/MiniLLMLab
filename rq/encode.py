"""Export trained RQ-VAE or RQ-KMeans+ checkpoints as MiniOneRec indexes."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re


def parse_args(argv=None, plus=False):
    parser = argparse.ArgumentParser(
        description=f"Export {'RQ-KMeans+' if plus else 'RQ-VAE'} checkpoint SIDs")
    parser.add_argument("--data_path", "--data-path", required=True, help="Item embeddings in row order")
    parser.add_argument("--ckpt_path", "--checkpoint", required=True)
    parser.add_argument("--output-dir", "--output_dir", help="Default: embedding directory")
    parser.add_argument("--dataset", help="Default: embedding filename before the first dot")
    parser.add_argument("--item-ids", help="JSON list of item IDs in embedding-row order")
    parser.add_argument("--num_emb_list", type=int, nargs="+")
    parser.add_argument("--e_dim", type=int)
    parser.add_argument("--layers", type=int, nargs="+")
    parser.add_argument("--batch_size", "--batch-size", type=int, default=2048)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--collision-iterations", type=int, default=20,
                        help="RQ-VAE: maximum last-level Sinkhorn collision retries")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def collision_groups(codes):
    groups = defaultdict(list)
    for position, row in enumerate(codes):
        groups[tuple(int(value) for value in row)].append(position)
    return [positions for positions in groups.values() if len(positions) > 1]


def main(argv=None, plus=False):
    args = parse_args(argv, plus)
    if args.batch_size < 1 or args.num_workers < 0 or args.collision_iterations < 0:
        raise ValueError("batch_size must be positive; num_workers and collision-iterations must be nonnegative")
    dataset = args.dataset or Path(args.data_path).name.split(".")[0]
    if not re.fullmatch(r"[A-Za-z0-9_-]+", dataset):
        raise ValueError("dataset must use letters, digits, underscores or hyphens")
    output = Path(args.output_dir) if args.output_dir else Path(args.data_path).parent
    destination = output / f"{dataset}.index.json"
    inputs = [args.data_path, args.ckpt_path, args.item_ids]
    if any(destination.resolve() == Path(path).resolve() for path in inputs if path):
        raise ValueError("Output index overlaps an input")
    if destination.exists() and not args.overwrite:
        raise FileExistsError(f"Index exists: {destination}; choose another output or use --overwrite")

    if __package__:
        from ._cli import enable_npu
    else:
        from _cli import enable_npu
    enable_npu()
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    if __package__:
        from .datasets import EmbDataset
        from .models.rqvae import RQVAE, ResidualEncoderWrapper
    else:
        from datasets import EmbDataset
        from models.rqvae import RQVAE, ResidualEncoderWrapper
    from sid_generation.sid_common import canonical_item_ids

    data = EmbDataset(args.data_path)
    if len(data) == 0:
        raise ValueError("Embeddings must contain at least one item")
    raw_ids = json.loads(Path(args.item_ids).read_text()) if args.item_ids else list(range(len(data)))
    if not isinstance(raw_ids, list):
        raise ValueError("--item-ids must contain a JSON list")
    item_ids = canonical_item_ids(raw_ids, len(data))
    checkpoint = torch.load(args.ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint must contain a state dictionary")
    saved = checkpoint.get("args", {})
    if isinstance(saved, argparse.Namespace):
        saved = vars(saved)
    if not isinstance(saved, dict):
        raise ValueError("Checkpoint args must be a mapping or argparse.Namespace")
    defaults = {
        "num_emb_list": [256, 256, 256], "e_dim": data.dim if plus else 32,
        "layers": [2048, 1024, 512, 256, 128, 64], "dropout_prob": 0.0,
        "bn": False, "loss_type": "mse", "quant_loss_weight": 1.0, "beta": 0.25,
        "kmeans_init": False, "kmeans_iters": 100, "sk_iters": 50,
    }
    parameters = {key: saved.get(key, default) for key, default in defaults.items()}
    for key in ("num_emb_list", "e_dim", "layers"):
        value = getattr(args, key)
        if value is not None:
            parameters[key] = value
    parameters["sk_epsilons"] = saved.get("sk_epsilons", [0.0] * len(parameters["num_emb_list"]))
    if len(parameters["sk_epsilons"]) != len(parameters["num_emb_list"]):
        raise ValueError("sk_epsilons and num_emb_list must have the same length")
    if plus and parameters["e_dim"] != data.dim:
        raise ValueError("RQ-KMeans+ e_dim must match embedding dimension")
    model = RQVAE(in_dim=data.dim, **parameters)
    if plus:
        model.encoder = ResidualEncoderWrapper(model.encoder)
    state = checkpoint.get("state_dict", checkpoint.get("model_state_dict", checkpoint))
    model.load_state_dict(state)
    model.to(args.device).eval()
    loader = DataLoader(data, batch_size=args.batch_size, num_workers=args.num_workers, shuffle=False)
    with torch.inference_mode():
        codes = np.concatenate([
            model.get_indices(batch.to(args.device), use_sk=False).cpu().numpy()
            for batch in loader
        ], axis=0)
        if not plus:
            # Preserve the original RQ-VAE export's last-level collision retries.
            for quantizer in model.rq.vq_layers[:-1]:
                quantizer.sk_epsilon = 0.0
            if model.rq.vq_layers[-1].sk_epsilon == 0.0:
                model.rq.vq_layers[-1].sk_epsilon = 0.003
            for _ in range(args.collision_iterations):
                groups = collision_groups(codes)
                if not groups:
                    break
                for positions in groups:
                    codes[positions] = model.get_indices(
                        data[positions].to(args.device), use_sk=True).cpu().numpy()

    groups = collision_groups(codes)
    suffixes = {position: rank for positions in groups
                for rank, position in enumerate(positions, 1)} if plus else {}
    index = {}
    for position, (item_id, row) in enumerate(zip(item_ids, codes)):
        sequence = [int(value) + int(plus) for value in row]
        if position in suffixes:
            sequence.append(suffixes[position])
        index[item_id] = [f"<{chr(97 + level)}_{value}>" for level, value in enumerate(sequence)]
    output.mkdir(parents=True, exist_ok=True)
    with destination.open("w" if args.overwrite else "x", encoding="utf-8") as stream:
        json.dump(index, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps({
        "index": str(destination.resolve()), "items": len(index),
        "semantic_tokens": codes.shape[1], "raw_collision_rate": (
            sum(len(group) - 1 for group in groups) / len(data)),
        "collision_resolution": "row-order ordinal suffix" if plus else "last-level Sinkhorn retries",
    }, indent=2))
    return 0
