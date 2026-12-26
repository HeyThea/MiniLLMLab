"""Single argument parser for MiniLLMLab and its compatibility entry points."""

import argparse
import json
import sys

from .recommendation.cli import SID_MODULES as SID_MODULES, add_commands, dispatch


def build_parser(prog="minillmlab"):
    from .recipes import RECIPES
    parser = argparse.ArgumentParser(prog=prog, description="Modular local LLM experiments on CPU, MPS and CUDA")
    commands = parser.add_subparsers(dest="command", required=True)
    doctor = commands.add_parser("doctor", help="Check device and installed package versions")
    doctor.add_argument("--device", default="auto")
    doctor.add_argument("--dtype", choices=("auto", "float32", "float16", "bfloat16"), default="float32")
    doctor.add_argument("--attention", choices=("auto", "eager", "sdpa"), default="eager")
    doctor.add_argument("--purpose", choices=("train", "evaluate"), default="train")
    recipes = commands.add_parser("recipes", help="List implemented recipes and planned tracks")
    recipes.add_argument("--name", choices=tuple(RECIPES))
    run = commands.add_parser("run", help="Run a tiny or real-data experiment")
    run.add_argument("--recipe", required=True, choices=tuple(RECIPES))
    run.add_argument("--output-dir", required=True)
    run.add_argument("--config", help="Recommendation YAML or bundled configuration name")
    run.add_argument("--workspace", help="Root for recommendation data and relative output paths")
    run.add_argument("--model", help="Model directory or cached Hugging Face model ID")
    run.add_argument("--adaptation", choices=("full", "lora"),
                     help="Override the adaptation policy with full tuning or default LoRA")
    run.add_argument("--cache", action=argparse.BooleanOptionalAction,
                     help="Enable or disable the generation KV cache (default: model capability)")
    run.add_argument("--device")
    run.add_argument("--dtype", choices=("auto", "float32", "float16", "bfloat16"))
    run.add_argument("--attention", choices=("auto", "eager", "sdpa"))
    run.add_argument("--max-steps", type=int)
    run.add_argument("--seed", type=int)
    run.add_argument("--evaluate-test", action="store_true",
                     help="Explicit final test evaluation after fitting and validation")
    verify = commands.add_parser("verify", help="Verify a completed experiment and all artifact hashes")
    verify.add_argument("directory")
    add_commands(commands)
    return parser


def main(argv=None, *, prog="minillmlab"):
    argv = sys.argv[1:] if argv is None else argv
    args = build_parser(prog).parse_args(argv)
    try:
        if args.command == "doctor":
            from minillmlab.device import hardware_info
            print(json.dumps(hardware_info(args.device, args.dtype, args.attention,
                                           purpose=args.purpose), ensure_ascii=False, indent=2))
            return 0
        if args.command == "recipes":
            from .recipes import RECIPES, TRACKS
            print(json.dumps(RECIPES[args.name] if args.name else
                             {"tracks": TRACKS, "recipes": RECIPES}, indent=2))
        elif args.command == "run":
            from .recipes import run_recipe
            print(run_recipe(args.recipe, args.output_dir, evaluate_test=args.evaluate_test,
                             config=args.config, workspace=args.workspace, model=args.model,
                             adaptation=args.adaptation,
                             generation={"use_cache": args.cache} if args.cache is not None else None,
                             device=args.device, dtype=args.dtype, attention=args.attention,
                             max_steps=args.max_steps, seed=args.seed))
        elif args.command == "verify":
            from .experiment import Experiment
            print(json.dumps(Experiment.verify(args.directory), indent=2))
        else:
            return dispatch(args)
        return 0
    except (ValueError, OSError, ImportError, RuntimeError, KeyError) as error:
        print(f"{prog}: {error}", file=sys.stderr)
        return 2
