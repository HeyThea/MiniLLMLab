"""Shared, lightweight helpers for standalone and installed SID commands."""

import sys


def enable_npu():
    try:
        import torch_npu
        from torch_npu.contrib import transfer_to_npu
    except ImportError:
        pass


def training_arguments(argv):
    arguments = list(sys.argv[1:] if argv is None else argv)
    return arguments[1:] if arguments[:1] == ["fit"] else arguments


def run(main):
    try:
        return main()
    except ImportError as error:
        print(f"SID generator: {error}. Install with: "
              'python -m pip install "minimaconerec[train,faiss,sid]"', file=sys.stderr)
        return 2
    except (ValueError, RuntimeError, OSError) as error:
        print(f"SID generator: {error}", file=sys.stderr)
        return 2
