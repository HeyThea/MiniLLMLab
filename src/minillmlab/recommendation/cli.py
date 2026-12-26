"""Lightweight command dispatch; model dependencies load only for model commands."""

import argparse
import copy
import subprocess
import sys


SID_MODULES = {
    "prq": "sid_generation.prq_kmeans",
    "rq_opq": "sid_generation.rq_opq",
    "simhash": "rq.flash_sid",
    "rq_vae": "rq.rqvae",
    "rq_kmeans": "rq.rqkmeans_faiss",
    "rq_kmeans_constrained": "rq.rqkmeans_constrained",
    "rq_kmeans_plus": "rq.rqkmeans_plus",
}


def add_commands(subcommands):
    from .alignment import add_arguments
    add_arguments(subcommands.add_parser("alignment-ablation", help="Run matched multi-seed SID experiments"))
    test = subcommands.add_parser("evaluate-test", help="Score a saved real-data recommendation run")
    test.add_argument("--experiment", required=True)
    test.add_argument("--output-dir", required=True)
    sid = subcommands.add_parser("sid", help="Run an installed SID generator")
    sid.add_argument("--method", required=True, choices=tuple(SID_MODULES))
    sid.add_argument("arguments", nargs=argparse.REMAINDER)
    for name in ("prepare", "train", "evaluate", "compare", "history-ablation"):
        command = subcommands.add_parser(name)
        command.add_argument("--config", default="mac_baseline" if name == "compare" else "mac_smoke")
        command.add_argument("--workspace")
        command.add_argument("--output-dir")
        command.add_argument("--device", help="auto, cpu, mps, cuda or cuda:N")
        command.add_argument("--dtype", choices=("auto", "float32", "float16", "bfloat16"))
        command.add_argument("--attention", choices=("auto", "eager", "sdpa"))
        if name in ("evaluate", "history-ablation"):
            command.add_argument("--checkpoint")
            command.add_argument("--test-samples", type=int)
            command.add_argument("--prompt-style", choices=("shared", "legacy_eval"))
        if name == "compare":
            command.add_argument("predictions", nargs="+")


def dispatch(args):
    if args.command == "alignment-ablation":
        from .alignment import run
        return run(args)
    if args.command == "evaluate-test":
        from .recipe import evaluate_test
        print(evaluate_test(args.experiment, args.output_dir))
        return 0
    if args.command == "sid":
        forwarded = args.arguments[1:] if args.arguments[:1] == ["--"] else args.arguments
        return subprocess.run([sys.executable, "-m", SID_MODULES[args.method], *forwarded]).returncode
    from minillmlab.recommendation.config import load_config, validate_config
    config = load_config(args.config, args.workspace, args.output_dir, overrides={
        key: getattr(args, key) for key in ("device", "dtype", "attention")
        if getattr(args, key) is not None})
    if getattr(args, "test_samples", None) is not None:
        config["data"]["test_samples"] = args.test_samples
    if getattr(args, "prompt_style", None):
        config["evaluation"]["prompt_style"] = args.prompt_style
    validate_config(config)
    if args.command == "prepare":
        from minillmlab.recommendation.prepare import prepare_data
        print(prepare_data(config))
    elif args.command == "train":
        from minillmlab.recommendation.training import train
        print(train(config))
    elif args.command == "evaluate":
        from minillmlab.recommendation.evaluation import evaluate
        print(evaluate(config, args.checkpoint))
    elif args.command == "compare":
        from ..artifacts import resolve_path
        from minillmlab.recommendation.compare import compare
        print(compare(args.predictions, config, resolve_path(config, config["output_dir"])))
    elif args.command == "history-ablation":
        if not args.checkpoint:
            raise ValueError("history-ablation requires a fixed --checkpoint")
        from ..artifacts import resolve_path
        from minillmlab.recommendation.compare import compare
        from minillmlab.recommendation.evaluation import evaluate
        root = resolve_path(config, config["output_dir"])
        directories = []
        for mode in ("original", "removed", "permuted"):
            run = copy.deepcopy(config)
            run["output_dir"] = str(root / mode)
            run["evaluation"]["history_mode"] = mode
            directories.append(evaluate(run, args.checkpoint))
        print(compare(directories, config, root / "comparison", history_ablation=True))
    return 0
