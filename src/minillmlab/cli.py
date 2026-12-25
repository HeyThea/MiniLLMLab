"""Unified new framework and compatible recommendation command entry point."""

import json
import sys


def build_parser():
    from minionerec.cli import build_parser as legacy_parser
    from .recipes import RECIPES
    parser = legacy_parser(prog="minillmlab")
    parser.description = "MiniLLMLab: modular local LLM experiments on CPU, MPS and CUDA"
    # The legacy parser exposes the subparser action for additive commands.
    commands = parser.command_parsers
    recipes = commands.add_parser("recipes", help="List implemented recipes and planned tracks")
    recipes.add_argument("--name", choices=tuple(RECIPES))
    run = commands.add_parser("run", help="Run a bundled offline tiny recipe")
    run.add_argument("--recipe", required=True, choices=tuple(RECIPES))
    run.add_argument("--output-dir", required=True)
    run.add_argument("--device", default="auto")
    run.add_argument("--dtype", default="float32", choices=("auto", "float32", "float16", "bfloat16"))
    run.add_argument("--attention", default="eager", choices=("auto", "eager", "sdpa"))
    run.add_argument("--max-steps", type=int, default=2)
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--evaluate-test", action="store_true",
                     help="Explicit final test evaluation after fitting and validation")
    verify = commands.add_parser("verify", help="Verify a completed experiment and all artifact hashes")
    verify.add_argument("directory")
    return parser


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    args = build_parser().parse_args(argv)
    try:
        if args.command == "recipes":
            from .recipes import RECIPES, TRACKS
            print(json.dumps(RECIPES[args.name] if args.name else
                             {"tracks": TRACKS, "recipes": RECIPES}, indent=2))
        elif args.command == "run":
            from .experiment import Experiment
            from .recipes import build_recipe, recipe_data
            from minionerec.core.device import resolve_runtime
            # Check runtime and budget before creating even the synthetic model.
            if args.max_steps < 1:
                raise ValueError("--max-steps must be positive")
            resolve_runtime(args.device, args.dtype, args.attention, purpose="train")
            pipeline = build_recipe(args.recipe, device=args.device, dtype=args.dtype,
                                    attention=args.attention, max_steps=args.max_steps, seed=args.seed)
            train, validation, test = recipe_data(args.recipe)
            print(Experiment(pipeline, args.output_dir).run(
                train, validation=validation, final_test=test if args.evaluate_test else None))
        elif args.command == "verify":
            from .experiment import Experiment
            print(json.dumps(Experiment.verify(args.directory), indent=2))
        else:
            from minionerec.cli import main as legacy_main
            return legacy_main(argv, prog="minillmlab")
        return 0
    except (ValueError, OSError, ImportError) as error:
        print(f"minillmlab: {error}", file=sys.stderr)
        return 2
